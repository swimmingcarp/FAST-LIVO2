#!/usr/bin/env python3
"""Presentation dashboard for live FAST-LIVO2 runs and deterministic replays."""

from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from nav_msgs.msg import Odometry
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import Image, Imu, PointCloud2, PointField
from sensor_msgs_py import point_cloud2


# OpenCV otherwise claims every host core for small dashboard operations.  A
# low fixed count avoids starving the concurrently running SLAM frontend.
cv2.setNumThreads(2)


WIDTH = 1280
HEIGHT = 720

BG = (17, 13, 8)
PANEL = (33, 25, 15)
PANEL_ALT = (43, 32, 18)
BORDER = (83, 69, 43)
GRID = (58, 48, 31)
WHITE = (238, 244, 246)
MUTED = (159, 169, 173)
CYAN = (227, 194, 45)
BLUE = (255, 143, 42)
GREEN = (104, 218, 92)
YELLOW = (49, 216, 245)
RED = (82, 92, 239)
ORANGE = (42, 162, 255)
MAGENTA = (255, 40, 255)


def clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def fmt_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def quaternion_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    norm = x * x + y * y + z * z + w * w
    if norm < 1e-12:
        return np.eye(3, dtype=np.float32)
    scale = 2.0 / norm
    return np.array(
        [
            [1.0 - scale * (y * y + z * z), scale * (x * y - z * w), scale * (x * z + y * w)],
            [scale * (x * y + z * w), 1.0 - scale * (x * x + z * z), scale * (y * z - x * w)],
            [scale * (x * z - y * w), scale * (y * z + x * w), 1.0 - scale * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class RateTracker:
    def __init__(self, horizon: float = 2.0) -> None:
        self.horizon = horizon
        self.samples: deque[float] = deque()
        self.last = 0.0
        self.source_timing = False
        self.lock = threading.Lock()

    def tick(self, source_stamp: float | None = None) -> None:
        now = time.monotonic()
        use_source = source_stamp is not None and source_stamp > 0.0 and math.isfinite(source_stamp)
        sample = float(source_stamp) if use_source else now
        with self.lock:
            self.last = now
            if self.samples and (use_source != self.source_timing or sample < self.samples[-1]):
                self.samples.clear()
            self.source_timing = use_source
            self.samples.append(sample)
            while self.samples and sample - self.samples[0] > self.horizon:
                self.samples.popleft()

    @property
    def hz(self) -> float:
        with self.lock:
            if len(self.samples) < 2:
                return 0.0
            span = self.samples[-1] - self.samples[0]
            return (len(self.samples) - 1) / span if span > 1e-6 else 0.0

    @property
    def active(self) -> bool:
        with self.lock:
            return self.last > 0.0 and time.monotonic() - self.last < 1.5

    @property
    def uses_source_time(self) -> bool:
        with self.lock:
            return self.source_timing


class FastLivoDashboard(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("fast_livo_demo_dashboard")
        self.args = args
        self.bridge = CvBridge()
        self.sensor_group = MutuallyExclusiveCallbackGroup()
        self.render_group = MutuallyExclusiveCallbackGroup()
        self.sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.imu_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=200,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        # The dashboard must remain an observer.  Reliable subscriptions to
        # the high-bandwidth image/cloud outputs can back-pressure FAST-LIVO
        # during replay when rendering falls behind, which in turn starves its
        # sensor callbacks and changes the odometry being demonstrated.  A
        # presentation view only needs the newest synchronized samples.
        self.image_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.cloud_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.rates = {name: RateTracker() for name in ("CAM", "IMU", "LIDAR", "ODOM")}

        self.camera_frame: np.ndarray | None = None
        self.camera_mode = "LEFT IR / FALSE COLOR"
        self.camera_buffer: deque[tuple[float, np.ndarray, np.ndarray, str]] = deque(
            maxlen=args.camera_buffer_size
        )
        self.camera_stamp: float | None = None
        self.cloud_stamp: float | None = None
        self.camera_cloud_delta_ms: float | None = None
        self.pending_scans: deque[tuple[float, np.ndarray]] = deque(maxlen=20)
        self.clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        self.previous_gray: np.ndarray | None = None
        self.tracks: list[list[tuple[float, float]]] = []
        self.map_points = np.empty((0, 3), dtype=np.float32)
        self.current_scan = np.empty((0, 3), dtype=np.float32)
        self.map_view_center: np.ndarray | None = None
        self.map_view_radius = 0.0
        self.map_revision = 0
        self.map_cache_key: tuple | None = None
        self.map_static_cache: np.ndarray | None = None
        self.map_projection: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None = None
        self.map_cache_radius = 1.5
        self.map_cache_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="fast-livo-map-render"
        )
        self.map_cache_future: Future | None = None
        self.live_projection_key: tuple | None = None
        self.live_pixels_cache = np.empty((0, 2), dtype=np.int32)
        self.last_map_update_stamp: float | None = None
        self.last_voxel_filter_stamp: float | None = None
        self.registered_cloud_seen = 0.0
        self.last_cloud_processed_stamp: float | None = None
        self.path: list[np.ndarray] = []
        self.distance_history: list[tuple[float, float]] = []
        self.position = np.zeros(3, dtype=np.float32)
        self.rotation = np.eye(3, dtype=np.float32)
        self.yaw = 0.0
        self.total_distance = 0.0
        self.return_distance = 0.0
        self.speed = 0.0
        self.started_at = 0.0
        self.source_started_stamp: float | None = None
        self.source_stamp: float | None = None
        self.last_odom_at = 0.0
        self.last_odom_stamp: float | None = None
        self.seen_odom = False
        self.rendered_frames = 0
        self.render_callback_count = 0
        self.render_callback_seconds = 0.0
        self.render_callback_max_seconds = 0.0
        self.writer: cv2.VideoWriter | None = None
        self.writer_path = ""
        self.writer_started_at = 0.0
        self.writer_last_frame_at = 0.0
        self.writer_source_started_stamp: float | None = None
        self.window_ready = False
        self.stop_requested = threading.Event()

        self.create_subscription(
            Image,
            args.image_topic,
            self.image_callback,
            self.image_qos if args.image_topic == "/rgb_img" else self.sensor_qos,
            callback_group=self.sensor_group,
        )
        self.create_subscription(
            Imu,
            args.imu_topic,
            self.imu_callback,
            self.imu_qos,
            callback_group=self.sensor_group,
        )
        if args.raw_cloud_fallback:
            self.create_subscription(
                PointCloud2,
                args.lidar_topic,
                self.raw_cloud_callback,
                self.sensor_qos,
                callback_group=self.sensor_group,
            )
        self.create_subscription(
            PointCloud2,
            args.cloud_topic,
            self.registered_cloud_callback,
            self.cloud_qos,
            callback_group=self.sensor_group,
        )
        self.create_subscription(
            Odometry,
            args.odom_topic,
            self.odom_callback,
            20,
            callback_group=self.sensor_group,
        )

        render_hz = args.fps / args.record_speed if args.output else args.fps
        self.render_timer = self.create_timer(
            1.0 / max(1.0, render_hz),
            self.render_callback,
            callback_group=self.render_group,
        )
        self.get_logger().info(
            f"Dashboard ready: {args.image_topic}, {args.lidar_topic}, {args.odom_topic}"
        )

    def image_callback(self, msg: Image) -> None:
        source_stamp = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        self.rates["CAM"].tick(source_stamp)
        if source_stamp > 0:
            if self.source_started_stamp is None:
                self.source_started_stamp = source_stamp
            if self.cloud_stamp is None:
                self.source_stamp = source_stamp
        try:
            display, gray, mode = self._decode_camera_frame(msg)
        except Exception as exc:
            self.get_logger().warning(f"Cannot decode camera frame: {exc}")
            return
        self.camera_buffer.append((source_stamp, display, gray, mode))
        # FAST-LIVO publishes the registered cloud immediately before its
        # synchronized image. Activate neither side until both timestamps are
        # present, otherwise the dashboard visibly flashes the previous image.
        self._activate_newest_synchronized_pair()

    def _activate_camera_frame(
        self, stamp: float, display: np.ndarray, gray: np.ndarray, mode: str
    ) -> None:
        if self.camera_stamp is not None and abs(stamp - self.camera_stamp) < 1e-7:
            return
        self._update_feature_tracks(gray)
        self.previous_gray = gray
        self.camera_frame = display
        self.camera_mode = mode
        self.camera_stamp = stamp

    def _sync_camera_to_cloud(
        self, cloud_stamp: float, max_delta_ms: float | None = None
    ) -> bool:
        if cloud_stamp <= 0.0 or not self.camera_buffer:
            return False
        best = min(self.camera_buffer, key=lambda item: abs(item[0] - cloud_stamp))
        delta = best[0] - cloud_stamp
        if max_delta_ms is not None and abs(delta * 1000.0) > max_delta_ms:
            return False
        self.camera_cloud_delta_ms = delta * 1000.0
        self._activate_camera_frame(*best)
        return True

    def _activate_newest_synchronized_pair(self) -> None:
        if not self.pending_scans or not self.camera_buffer:
            return
        selected_index = -1
        for index in range(len(self.pending_scans) - 1, -1, -1):
            stamp, _ = self.pending_scans[index]
            if self._sync_camera_to_cloud(stamp, self.args.sync_tolerance_ms):
                selected_index = index
                break
        if selected_index < 0:
            return
        stamp, scan = self.pending_scans[selected_index]
        self.current_scan = scan
        self.cloud_stamp = stamp
        self.source_stamp = stamp
        self._accumulate_map(scan, stamp)
        # A newer unmatched cloud may still be waiting for its image. Everything
        # older than the activated pair can be discarded.
        self.pending_scans = deque(
            list(self.pending_scans)[selected_index + 1 :], maxlen=20
        )

    @staticmethod
    def _to_u8(image: np.ndarray) -> np.ndarray:
        if image.dtype == np.uint8:
            return np.ascontiguousarray(image)
        finite = image[np.isfinite(image)]
        if finite.size == 0:
            return np.zeros(image.shape, dtype=np.uint8)
        low, high = np.percentile(finite, (1.0, 99.5))
        scaled = 255.0 * np.clip((image.astype(np.float32) - low) / max(1.0, high - low), 0, 1)
        return np.ascontiguousarray(scaled.astype(np.uint8))

    def _decode_camera_frame(self, msg: Image) -> tuple[np.ndarray, np.ndarray, str]:
        encoding = msg.encoding.lower()
        color_encodings = {"bgr8", "rgb8", "bgra8", "rgba8", "bgr16", "rgb16"}
        if encoding in color_encodings:
            display = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            if display is None or display.size == 0:
                raise ValueError("empty image")
            display = np.ascontiguousarray(display.astype(np.uint8))
            gray = cv2.cvtColor(display, cv2.COLOR_BGR2GRAY)
            # FAST-LIVO publishes the synchronized left-IR frame as bgr8 so it
            # can carry optional coloured feature annotations. With visual
            # processing disabled its three channels are identical; preserve
            # the honest IR labelling and presentation palette in that case.
            channel_spread = float(
                np.mean(cv2.absdiff(display[:, :, 0], display[:, :, 1]))
                + np.mean(cv2.absdiff(display[:, :, 1], display[:, :, 2]))
            )
            if channel_spread < 1.0:
                enhanced = self.clahe.apply(gray)
                if self.args.ir_style == "gray":
                    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR), gray, "LEFT IR / MONO"
                return cv2.applyColorMap(enhanced, cv2.COLORMAP_VIRIDIS), gray, "LEFT IR / FALSE COLOR"
            return display, gray, "RGB CAMERA / TRUE COLOR"

        raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        if raw.ndim == 3:
            display = self._to_u8(raw[:, :, :3])
            if encoding.startswith("rgb"):
                display = cv2.cvtColor(display, cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(display, cv2.COLOR_BGR2GRAY)
            return display, gray, "COLOR CAMERA"

        gray = self._to_u8(raw)
        enhanced = self.clahe.apply(gray)
        if self.args.ir_style == "gray":
            display = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
            mode = "LEFT IR / MONO"
        else:
            display = cv2.applyColorMap(enhanced, cv2.COLORMAP_VIRIDIS)
            mode = "LEFT IR / FALSE COLOR"
        return display, gray, mode

    def _update_feature_tracks(self, gray: np.ndarray) -> None:
        next_tracks: list[list[tuple[float, float]]] = []
        if self.previous_gray is not None and self.tracks:
            previous_points = np.float32([track[-1] for track in self.tracks]).reshape(-1, 1, 2)
            next_points, status, _ = cv2.calcOpticalFlowPyrLK(
                self.previous_gray,
                gray,
                previous_points,
                None,
                winSize=(21, 21),
                maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
            )
            if next_points is not None and status is not None:
                for track, point, good in zip(self.tracks, next_points.reshape(-1, 2), status.reshape(-1)):
                    if not good or not np.isfinite(point).all():
                        continue
                    displacement = float(np.linalg.norm(point - np.asarray(track[-1])))
                    if displacement < 18.0:
                        next_tracks.append((track + [(float(point[0]), float(point[1]))])[-5:])

        self.tracks = next_tracks
        if len(self.tracks) < 90:
            mask = np.full_like(gray, 255)
            for track in self.tracks:
                x, y = track[-1]
                cv2.circle(mask, (int(x), int(y)), 10, 0, -1)
            corners = cv2.goodFeaturesToTrack(
                gray,
                mask=mask,
                maxCorners=130 - len(self.tracks),
                qualityLevel=0.015,
                minDistance=10,
                blockSize=7,
            )
            if corners is not None:
                for x, y in corners.reshape(-1, 2):
                    self.tracks.append([(float(x), float(y))])

    def imu_callback(self, msg: Imu) -> None:
        stamp = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        self.rates["IMU"].tick(stamp)

    @staticmethod
    def _cloud_xyz(msg: PointCloud2, max_points: int = 0) -> np.ndarray:
        fields = {field.name: field for field in msg.fields}
        xyz_fields = [fields.get(name) for name in ("x", "y", "z")]
        count = int(msg.width) * int(msg.height)
        if (
            count > 0
            and all(field is not None and field.datatype == PointField.FLOAT32 for field in xyz_fields)
            and msg.point_step > 0
            and msg.row_step == msg.point_step * msg.width
        ):
            endian = ">" if msg.is_bigendian else "<"
            dtype = np.dtype(
                {
                    "names": ("x", "y", "z"),
                    "formats": (endian + "f4", endian + "f4", endian + "f4"),
                    "offsets": tuple(field.offset for field in xyz_fields),
                    "itemsize": msg.point_step,
                }
            )
            raw = np.frombuffer(msg.data, dtype=dtype, count=count)
            if max_points > 0 and len(raw) > max_points:
                step = max(1, math.ceil(len(raw) / max_points))
                raw = raw[::step][:max_points]
            points = np.column_stack((raw["x"], raw["y"], raw["z"])).astype(
                np.float32, copy=False
            )
            return points[np.isfinite(points).all(axis=1)]
        try:
            points = point_cloud2.read_points_numpy(
                msg, field_names=["x", "y", "z"], skip_nans=True
            )
            points = np.asarray(points)
            if points.dtype.fields:
                points = np.column_stack([points["x"], points["y"], points["z"]])
            points = points.reshape(-1, 3).astype(np.float32, copy=False)
            if max_points > 0 and len(points) > max_points:
                step = max(1, math.ceil(len(points) / max_points))
                points = points[::step][:max_points]
            return points[np.isfinite(points).all(axis=1)]
        except Exception:
            return np.empty((0, 3), dtype=np.float32)

    def _voxel_downsample(self, points: np.ndarray) -> np.ndarray:
        if len(points) < 2 or self.args.map_voxel_size <= 0:
            return points
        keys = np.floor(points / self.args.map_voxel_size).astype(np.int32)
        _, indices = np.unique(keys, axis=0, return_index=True)
        return points[np.sort(indices)]

    def _prepare_scan(self, points: np.ndarray, per_scan: int) -> np.ndarray:
        if points.size == 0:
            return np.empty((0, 3), dtype=np.float32)
        if len(points) > per_scan:
            step = max(1, math.ceil(len(points) / per_scan))
            points = points[::step][:per_scan]
        return self._voxel_downsample(points.astype(np.float32, copy=False))

    def _accumulate_map(self, points: np.ndarray, source_stamp: float) -> None:
        if points.size == 0:
            return
        if (
            self.last_map_update_stamp is not None
            and source_stamp >= self.last_map_update_stamp
            and source_stamp - self.last_map_update_stamp < self.args.map_update_period
        ):
            return
        if self.last_map_update_stamp is not None and source_stamp < self.last_map_update_stamp:
            self.last_voxel_filter_stamp = None
        self.last_map_update_stamp = source_stamp
        self.map_points = np.concatenate((self.map_points, points.astype(np.float32)), axis=0)
        if (
            self.last_voxel_filter_stamp is None
            or source_stamp < self.last_voxel_filter_stamp
            or source_stamp - self.last_voxel_filter_stamp >= self.args.map_filter_period
            or len(self.map_points) > int(self.args.max_map_points * 1.25)
        ):
            self.map_points = self._voxel_downsample(self.map_points)
            self.last_voxel_filter_stamp = source_stamp
        if len(self.map_points) > self.args.max_map_points:
            indices = np.linspace(
                0, len(self.map_points) - 1, self.args.max_map_points, dtype=np.int64
            )
            self.map_points = self.map_points[indices]
        self.map_revision += 1

    def raw_cloud_callback(self, msg: PointCloud2) -> None:
        stamp = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        self.rates["LIDAR"].tick(stamp)
        self.cloud_stamp = stamp
        self.source_stamp = stamp
        self._sync_camera_to_cloud(stamp)
        # Prefer FAST-LIVO's world-frame cloud. Raw points are a useful fallback
        # during bring-up or before /cloud_registered appears.
        if time.monotonic() - self.registered_cloud_seen < 1.5 or not self.seen_odom:
            return
        points = self._cloud_xyz(msg, 1800)
        if points.size:
            world = points @ self.rotation.T + self.position
            scan = self._prepare_scan(world, 1800)
            self.current_scan = scan
            self._accumulate_map(scan, stamp if stamp > 0.0 else time.monotonic())

    def registered_cloud_callback(self, msg: PointCloud2) -> None:
        now = time.monotonic()
        stamp = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        self.rates["LIDAR"].tick(stamp)
        self.registered_cloud_seen = now
        # Throttle against acquisition time, not CPU/publish time. This keeps
        # replay behaviour deterministic and avoids dropping alternating 10 Hz
        # scans when a 2x replay lands just below a wall-clock threshold.
        processing_stamp = stamp if stamp > 0.0 else now
        if (
            self.last_cloud_processed_stamp is not None
            and processing_stamp >= self.last_cloud_processed_stamp
            and processing_stamp - self.last_cloud_processed_stamp < self.args.cloud_period
        ):
            return
        self.last_cloud_processed_stamp = processing_stamp
        # Keep enough of the registered scan for a crisp presentation.  The
        # frontend already publishes a filtered world-frame cloud, so the old
        # fixed 7k cap threw away visible structure on walls and vegetation.
        points = self._cloud_xyz(msg, self.args.render_live_points)
        scan = self._prepare_scan(points, self.args.render_live_points)
        if scan.size:
            self.pending_scans.append((processing_stamp, scan))
            self._activate_newest_synchronized_pair()

    def odom_callback(self, msg: Odometry) -> None:
        now = time.monotonic()
        stamp = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        self.rates["ODOM"].tick(stamp)
        pose = msg.pose.pose
        position = np.array(
            [pose.position.x, pose.position.y, pose.position.z], dtype=np.float32
        )
        q = pose.orientation
        rotation = quaternion_matrix(q.x, q.y, q.z, q.w)
        yaw = yaw_from_quaternion(q.x, q.y, q.z, q.w)

        if not self.seen_odom:
            self.seen_odom = True
            self.started_at = now
            self.path.append(position.copy())
            self.last_odom_stamp = stamp
        else:
            delta = float(np.linalg.norm(position - self.position))
            if delta < 20.0:  # Reject only impossible display spikes.
                self.total_distance += delta
                dt = stamp - self.last_odom_stamp if self.last_odom_stamp is not None else 0.0
                if 1e-4 < dt < 2.0:
                    self.speed = 0.85 * self.speed + 0.15 * (delta / dt)
                if not self.path or np.linalg.norm(position - self.path[-1]) > 0.015:
                    self.path.append(position.copy())
                    if len(self.path) > 12000:
                        self.path = self.path[::2]
            self.last_odom_stamp = stamp

        self.position = position
        self.rotation = rotation
        self.yaw = yaw
        self.last_odom_at = now
        self.return_distance = float(np.linalg.norm(position - self.path[0])) if self.path else 0.0
        elapsed = self.elapsed_seconds()
        if not self.distance_history or elapsed - self.distance_history[-1][0] >= 0.12:
            self.distance_history.append((elapsed, self.return_distance))
            if len(self.distance_history) > 1600:
                self.distance_history = self.distance_history[::2]

    def elapsed_seconds(self) -> float:
        if self.source_started_stamp is not None and self.source_stamp is not None:
            return max(0.0, self.source_stamp - self.source_started_stamp)
        return time.monotonic() - self.started_at if self.seen_odom else 0.0

    @staticmethod
    def _panel(frame: np.ndarray, rect: tuple[int, int, int, int], title: str, subtitle: str = "") -> None:
        x, y, w, h = rect
        cv2.rectangle(frame, (x, y), (x + w, y + h), PANEL, -1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), BORDER, 1)
        cv2.putText(frame, title, (x + 14, y + 23), cv2.FONT_HERSHEY_DUPLEX, 0.48, WHITE, 1, cv2.LINE_AA)
        if subtitle:
            size = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)[0]
            cv2.putText(
                frame,
                subtitle,
                (x + w - size[0] - 12, y + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                MUTED,
                1,
                cv2.LINE_AA,
            )

    def _draw_header(self, frame: np.ndarray) -> None:
        cv2.putText(frame, "FAST-LIVO2", (18, 30), cv2.FONT_HERSHEY_DUPLEX, 0.83, WHITE, 1, cv2.LINE_AA)
        cv2.putText(frame, "REAL-TIME SENSOR FUSION", (185, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.46, CYAN, 1, cv2.LINE_AA)
        cv2.putText(frame, self.args.platform, (455, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.42, MUTED, 1, cv2.LINE_AA)
        x = 845
        for name in ("CAM", "IMU", "LIDAR", "ODOM"):
            rate = self.rates[name]
            color = GREEN if rate.active else RED
            cv2.circle(frame, (x + 7, 23), 4, color, -1, cv2.LINE_AA)
            rate_scale = 1.0 if rate.uses_source_time else (self.args.record_speed if self.args.output else 1.0)
            source_rate = rate.hz * rate_scale
            label = f"{name} {source_rate:4.1f}Hz"
            cv2.putText(frame, label, (x + 16, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.34, WHITE, 1, cv2.LINE_AA)
            x += 104
        cv2.line(frame, (16, 47), (1264, 47), BORDER, 1)

    def _draw_camera(self, frame: np.ndarray, rect: tuple[int, int, int, int]) -> None:
        if self.camera_cloud_delta_ms is None:
            sync_text = "SYNC --"
        else:
            sync_text = f"SYNC {self.camera_cloud_delta_ms:+.0f}ms"
        if self.camera_mode == "LEFT IR / FALSE COLOR":
            title = "GEMINI 336  /  LEFT IR"
            subtitle = f"FALSE COLOR  /  {len(self.tracks)} tracks  /  {sync_text}"
        elif self.camera_mode == "LEFT IR / MONO":
            title = "GEMINI 336  /  LEFT IR"
            subtitle = f"MONO  /  {len(self.tracks)} tracks  /  {sync_text}"
        else:
            title = "GEMINI 336  /  RGB"
            subtitle = f"TRUE COLOR  /  {len(self.tracks)} tracks  /  {sync_text}"
        self._panel(frame, rect, title)
        x, y, w, h = rect
        cv2.putText(
            frame,
            subtitle,
            (x + 10, y + 43),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.33,
            MUTED,
            1,
            cv2.LINE_AA,
        )
        content = (x + 8, y + 50, w - 16, h - 58)
        cx, cy, cw, ch = content
        if self.camera_frame is None:
            cv2.putText(frame, "WAITING FOR IMAGE", (cx + 84, cy + ch // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, MUTED, 1, cv2.LINE_AA)
            return
        image = self.camera_frame
        scale = min(cw / image.shape[1], ch / image.shape[0])
        resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ox = cx + (cw - resized.shape[1]) // 2
        oy = cy + (ch - resized.shape[0]) // 2
        frame[oy : oy + resized.shape[0], ox : ox + resized.shape[1]] = resized
        sx = resized.shape[1] / image.shape[1]
        sy = resized.shape[0] / image.shape[0]
        tracks = [track[:] for track in self.tracks]
        for track in tracks:
            points = np.int32([(ox + px * sx, oy + py * sy) for px, py in track])
            if len(points) > 1:
                cv2.polylines(frame, [points], False, WHITE, 1, cv2.LINE_AA)
            cv2.circle(frame, tuple(points[-1]), 2, YELLOW, -1, cv2.LINE_AA)
        label = "OPTICAL FLOW / LIVE"
        cv2.rectangle(frame, (ox + 8, oy + resized.shape[0] - 24), (ox + 137, oy + resized.shape[0] - 7), (12, 12, 12), -1)
        cv2.putText(frame, label, (ox + 13, oy + resized.shape[0] - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.3, WHITE, 1, cv2.LINE_AA)

    @staticmethod
    def _fit_topdown(points: np.ndarray, rect: tuple[int, int, int, int], pad: int = 24):
        x, y, w, h = rect
        if len(points) == 0:
            return np.empty((0, 2), dtype=np.int32), 1.0
        xy = points[:, :2].astype(np.float64)
        center = 0.5 * (xy.min(axis=0) + xy.max(axis=0))
        span = np.maximum(xy.max(axis=0) - xy.min(axis=0), 1.0)
        scale = min((w - 2 * pad) / span[0], (h - 2 * pad) / span[1])
        pixels = np.empty_like(xy)
        pixels[:, 0] = x + w * 0.5 + (xy[:, 0] - center[0]) * scale
        pixels[:, 1] = y + h * 0.5 - (xy[:, 1] - center[1]) * scale
        return np.int32(np.round(pixels)), scale

    def _draw_trajectory(self, frame: np.ndarray, rect: tuple[int, int, int, int]) -> None:
        self._panel(frame, rect, "2D TRAJECTORY", f"duration {fmt_duration(self.elapsed_seconds())}")
        x, y, w, h = rect
        plot = (x + 12, y + 35, w - 24, h - 47)
        px, py, pw, ph = plot
        for fraction in (0.25, 0.5, 0.75):
            cv2.line(frame, (px, int(py + ph * fraction)), (px + pw, int(py + ph * fraction)), GRID, 1)
            cv2.line(frame, (int(px + pw * fraction), py), (int(px + pw * fraction), py + ph), GRID, 1)
        points = np.asarray(self.path, dtype=np.float32)
        pixels, _ = self._fit_topdown(points, plot, pad=17)
        if len(pixels) > 1:
            cv2.polylines(frame, [pixels], False, CYAN, 2, cv2.LINE_AA)
        if len(pixels):
            cv2.circle(frame, tuple(pixels[0]), 6, GREEN, 2, cv2.LINE_AA)
            cv2.circle(frame, tuple(pixels[-1]), 5, YELLOW, -1, cv2.LINE_AA)
            cv2.putText(frame, "START", (pixels[0][0] + 8, pixels[0][1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.3, GREEN, 1, cv2.LINE_AA)
        cv2.putText(frame, f"X {self.position[0]:+.2f}m", (px + 8, py + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.36, WHITE, 1, cv2.LINE_AA)
        cv2.putText(frame, f"Y {self.position[1]:+.2f}m", (px + 96, py + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.36, WHITE, 1, cv2.LINE_AA)
        cv2.putText(frame, f"Z {self.position[2]:+.2f}m", (px + 184, py + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.36, WHITE, 1, cv2.LINE_AA)

    def _build_static_map(
        self,
        cache_key: tuple,
        points: np.ndarray,
        path: np.ndarray,
        plot: tuple[int, int, int, int],
        view_center: np.ndarray | None,
        view_radius: float,
    ) -> tuple:
        """Build the expensive grey map layer away from the render callback."""
        _, _, pw, ph = plot
        sources = [source for source in (points, path) if len(source)]
        all_world = np.concatenate(sources, axis=0)
        lo, hi = np.percentile(all_world, (1.0, 99.0), axis=0)
        desired_center = 0.5 * (lo + hi)
        desired_radius = max(1.5, 0.58 * float(np.linalg.norm(hi - lo)))
        if view_center is None:
            view_center = desired_center.astype(np.float32)
            view_radius = desired_radius
        else:
            required_radius = float(
                np.linalg.norm(desired_center - view_center)
                + 0.58 * np.linalg.norm(hi - lo)
            )
            view_radius = max(view_radius, required_radius)

        target = view_center.astype(np.float64)
        radius = max(1.5, view_radius)
        azimuth = math.radians(self.args.map_camera_azimuth)
        elevation = math.radians(self.args.map_camera_elevation)
        camera_direction = np.array(
            [
                math.cos(elevation) * math.cos(azimuth),
                math.cos(elevation) * math.sin(azimuth),
                math.sin(elevation),
            ],
            dtype=np.float64,
        )
        camera = target + camera_direction * (2.65 * radius)
        forward = target - camera
        forward /= max(1e-9, float(np.linalg.norm(forward)))
        # Camera right is forward x world-up.  The former reversed cross
        # product mirrored the entire LiDAR view horizontally, making vehicle
        # motion appear opposite to the physical direction.
        right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
        right /= max(1e-9, float(np.linalg.norm(right)))
        camera_up = np.cross(right, forward)
        camera_up /= max(1e-9, float(np.linalg.norm(camera_up)))
        focal = (
            0.5
            * ph
            / math.tan(math.radians(self.args.map_camera_fov) * 0.5)
            * self.args.map_camera_zoom
        )
        projection = (camera, forward, right, camera_up, focal)
        static_map = np.full((ph, pw, 3), (22, 18, 12), dtype=np.uint8)

        def project_static(world: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            relative = world.astype(np.float64, copy=False) - camera
            depth = relative @ forward
            horizontal = relative @ right
            vertical = relative @ camera_up
            safe_depth = np.maximum(depth, 1e-3)
            uv = np.empty((len(world), 2), dtype=np.float64)
            uv[:, 0] = pw * 0.5 + focal * horizontal / safe_depth
            uv[:, 1] = ph * 0.53 - focal * vertical / safe_depth
            return np.int32(np.round(uv)), depth, depth > 0.05

        xy_span = max(2.0, float(max(hi[0] - lo[0], hi[1] - lo[1])))
        rough_step = xy_span / 9.0
        magnitude = 10.0 ** math.floor(math.log10(max(rough_step, 1e-3)))
        ratio = rough_step / magnitude
        grid_step = magnitude * (1.0 if ratio < 1.5 else 2.0 if ratio < 3.5 else 5.0)
        grid_pad = max(grid_step * 2.0, xy_span * 0.25)
        xmin = math.floor((lo[0] - grid_pad) / grid_step) * grid_step
        xmax = math.ceil((hi[0] + grid_pad) / grid_step) * grid_step
        ymin = math.floor((lo[1] - grid_pad) / grid_step) * grid_step
        ymax = math.ceil((hi[1] + grid_pad) / grid_step) * grid_step
        floor_z = float(lo[2] - max(0.04, 0.02 * (hi[2] - lo[2])))
        grid_color = (48, 43, 34)
        for gx in np.arange(xmin, xmax + 0.5 * grid_step, grid_step):
            segment = np.array(((gx, ymin, floor_z), (gx, ymax, floor_z)), dtype=np.float32)
            uv, _, front = project_static(segment)
            if front.all():
                cv2.line(static_map, tuple(uv[0]), tuple(uv[1]), grid_color, 1, cv2.LINE_AA)
        for gy in np.arange(ymin, ymax + 0.5 * grid_step, grid_step):
            segment = np.array(((xmin, gy, floor_z), (xmax, gy, floor_z)), dtype=np.float32)
            uv, _, front = project_static(segment)
            if front.all():
                cv2.line(static_map, tuple(uv[0]), tuple(uv[1]), grid_color, 1, cv2.LINE_AA)

        if len(points):
            cloud_pixels, cloud_depth, cloud_front = project_static(points)
            valid = (
                cloud_front
                & (cloud_pixels[:, 0] >= 0)
                & (cloud_pixels[:, 0] < pw)
                & (cloud_pixels[:, 1] >= 0)
                & (cloud_pixels[:, 1] < ph)
            )
            cloud_pixels = cloud_pixels[valid]
            cloud_height = points[valid, 2]
            cloud_depth = cloud_depth[valid]
            if len(cloud_pixels):
                zlo, zhi = np.percentile(cloud_height, (3.0, 97.0))
                height_tone = np.clip(
                    (cloud_height - zlo) / max(0.2, zhi - zlo), 0, 1
                )
                dlo, dhi = np.percentile(cloud_depth, (2.0, 98.0))
                near_tone = 1.0 - np.clip(
                    (cloud_depth - dlo) / max(0.2, dhi - dlo), 0, 1
                )
                # Match the reference viewer's legible depth layering.  A
                # dense cloud made uniformly white turns walls into solid,
                # blooming sheets; darker distant points keep individual scan
                # structure visible after encoding and display scaling.
                tone = 0.40 * height_tone + 0.60 * near_tone
                # OpenGL's one-pixel points appear much dimmer than an opaque
                # software pixel.  A cubic response keeps most returns subtle
                # while preserving bright, sharp edges on nearby structure.
                shade = (35.0 + 190.0 * np.power(tone, 3.0)).astype(np.uint8)
                colors = np.column_stack(
                    (
                        np.minimum(shade.astype(np.int16) + 10, 255),
                        np.minimum(shade.astype(np.int16) + 5, 255),
                        shade,
                    )
                ).astype(np.uint8)
                # Software z-buffer: NumPy's repeated-index assignment keeps
                # an arbitrary point, so a distant return could overwrite a
                # nearby wall and make edges noisy.  Keep the nearest point at
                # every output pixel, just as RViz/OpenGL does.
                flat_pixels = cloud_pixels[:, 1].astype(np.int64) * pw + cloud_pixels[:, 0]
                order = np.lexsort((cloud_depth, flat_pixels))
                sorted_flat = flat_pixels[order]
                first = np.empty(len(order), dtype=bool)
                first[0] = True
                first[1:] = sorted_flat[1:] != sorted_flat[:-1]
                visible = order[first]
                visible_pixels = cloud_pixels[visible]
                static_map[visible_pixels[:, 1], visible_pixels[:, 0]] = colors[visible]

        return cache_key, static_map, projection, radius, view_center, view_radius

    def _adopt_finished_map_cache(self) -> None:
        if self.map_cache_future is None or not self.map_cache_future.done():
            return
        future = self.map_cache_future
        self.map_cache_future = None
        try:
            (
                self.map_cache_key,
                self.map_static_cache,
                self.map_projection,
                self.map_cache_radius,
                self.map_view_center,
                self.map_view_radius,
            ) = future.result()
            self.live_projection_key = None
        except Exception as exc:
            self.get_logger().warning(f"Cannot rebuild map presentation cache: {exc}")

    def _draw_map(self, frame: np.ndarray, rect: tuple[int, int, int, int]) -> None:
        self._panel(
            frame,
            rect,
            "3D LIDAR MAP / LIVE SCAN",
            f"{len(self.map_points):,} map  +  {len(self.current_scan):,} live",
        )
        x, y, w, h = rect
        plot = (x + 9, y + 32, w - 18, h - 41)
        px, py, pw, ph = plot
        roi = frame[py : py + ph, px : px + pw]
        points = self.map_points
        current_scan = self.current_scan
        if len(current_scan) > self.args.render_live_points:
            indices = np.linspace(
                0, len(current_scan) - 1, self.args.render_live_points, dtype=np.int64
            )
            current_scan = current_scan[indices]
        path = np.asarray(self.path, dtype=np.float32)
        if not len(points) and not len(path):
            roi[:] = (22, 18, 12)
            cv2.putText(frame, "WAITING FOR REGISTERED CLOUD", (px + 290, py + ph // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, MUTED, 1, cv2.LINE_AA)
            return

        self._adopt_finished_map_cache()
        cache_key = (
            self.map_revision,
            plot,
            len(path) if not len(points) else 0,
        )
        if self.map_cache_key != cache_key and self.map_cache_future is None:
            cache_points = points
            if len(cache_points) > self.args.render_map_points:
                indices = np.linspace(
                    0,
                    len(cache_points) - 1,
                    self.args.render_map_points,
                    dtype=np.int64,
                )
                cache_points = cache_points[indices]
            view_center = None if self.map_view_center is None else self.map_view_center.copy()
            self.map_cache_future = self.map_cache_executor.submit(
                self._build_static_map,
                cache_key,
                cache_points,
                path,
                plot,
                view_center,
                self.map_view_radius,
            )

        if self.map_static_cache is None or self.map_projection is None:
            roi[:] = (22, 18, 12)
            cv2.putText(frame, "BUILDING HIGH-DENSITY MAP", (px + 300, py + ph // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, MUTED, 1, cv2.LINE_AA)
            return
        roi[:] = self.map_static_cache
        camera, forward, right, camera_up, focal = self.map_projection
        radius = self.map_cache_radius

        def project(world: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            relative = world.astype(np.float64, copy=False) - camera
            depth = relative @ forward
            horizontal = relative @ right
            vertical = relative @ camera_up
            safe_depth = np.maximum(depth, 1e-3)
            uv = np.empty((len(world), 2), dtype=np.float64)
            uv[:, 0] = px + pw * 0.5 + focal * horizontal / safe_depth
            uv[:, 1] = py + ph * 0.53 - focal * vertical / safe_depth
            return np.int32(np.round(uv)), depth, depth > 0.05

        if len(current_scan):
            live_key = (self.cloud_stamp, self.map_cache_key)
            if self.live_projection_key != live_key:
                live_pixels, _, live_front = project(current_scan)
                valid = (
                    live_front
                    & (live_pixels[:, 0] >= px)
                    & (live_pixels[:, 0] < px + pw)
                    & (live_pixels[:, 1] >= py)
                    & (live_pixels[:, 1] < py + ph)
                )
                self.live_pixels_cache = live_pixels[valid]
                self.live_projection_key = live_key
            live_pixels = self.live_pixels_cache
            if len(live_pixels):
                rows = live_pixels[:, 1]
                cols = live_pixels[:, 0]
                under = frame[rows, cols].astype(np.float32)
                live_color = np.asarray(ORANGE, dtype=np.float32)
                frame[rows, cols] = np.uint8(
                    np.clip(0.30 * under + 0.70 * live_color, 0, 255)
                )

        if len(path):
            path_pixels, _, path_front = project(path)
            path_local = path_pixels - np.array((px, py), dtype=np.int32)
            if len(path_local) > 1 and path_front.any():
                cv2.polylines(roi, [path_local], False, MAGENTA, 3, cv2.LINE_AA)
            current = path[-1]
            axis_length = clip(radius * 0.08, 0.25, 1.0)
            axes = np.array(
                [
                    current,
                    current + axis_length * np.array((math.cos(self.yaw), math.sin(self.yaw), 0.0)),
                    current + axis_length * np.array((-math.sin(self.yaw), math.cos(self.yaw), 0.0)),
                    current + axis_length * np.array((0.0, 0.0, 1.0)),
                ],
                dtype=np.float32,
            )
            axis_pixels, _, axis_front = project(axes)
            axis_local = axis_pixels - np.array((px, py), dtype=np.int32)
            if axis_front.all():
                cv2.circle(roi, tuple(axis_local[0]), 4, MAGENTA, -1, cv2.LINE_AA)
                cv2.line(roi, tuple(axis_local[0]), tuple(axis_local[1]), RED, 2, cv2.LINE_AA)
                cv2.line(roi, tuple(axis_local[0]), tuple(axis_local[2]), GREEN, 2, cv2.LINE_AA)
                cv2.line(roi, tuple(axis_local[0]), tuple(axis_local[3]), (255, 120, 55), 2, cv2.LINE_AA)

        legend = "GREY MAP  /  ORANGE LIVE SCAN  /  MAGENTA TRAJECTORY"
        cv2.rectangle(roi, (6, ph - 24), (330, ph - 5), (22, 18, 12), -1)
        cv2.putText(roi, legend, (11, ph - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.30, WHITE, 1, cv2.LINE_AA)

    def _draw_loop_gauge(self, frame: np.ndarray, rect: tuple[int, int, int, int]) -> None:
        self._panel(frame, rect, "RETURN-TO-START", "live estimate")
        x, y, w, h = rect
        center = (x + w // 2, y + 130)
        max_radius = min(w, h - 48) // 2 - 13
        gauge_max = max(1.0, math.ceil(self.return_distance / 2.0) * 2.0)
        for fraction in (0.25, 0.5, 0.75, 1.0):
            radius = int(max_radius * fraction)
            cv2.circle(frame, center, radius, GRID if fraction < 1.0 else BORDER, 1, cv2.LINE_AA)
        cv2.line(frame, (center[0] - max_radius, center[1]), (center[0] + max_radius, center[1]), GRID, 1)
        cv2.line(frame, (center[0], center[1] - max_radius), (center[0], center[1] + max_radius), GRID, 1)
        if self.path:
            delta = self.position[:2] - self.path[0][:2]
            dx = int(max_radius * clip(float(delta[0]) / gauge_max, -1, 1))
            dy = int(max_radius * clip(float(delta[1]) / gauge_max, -1, 1))
            point = (center[0] + dx, center[1] - dy)
            cv2.line(frame, center, point, CYAN, 1, cv2.LINE_AA)
            cv2.circle(frame, point, 6, YELLOW, -1, cv2.LINE_AA)
        value = f"{self.return_distance:.3f} m"
        size = cv2.getTextSize(value, cv2.FONT_HERSHEY_DUPLEX, 0.6, 1)[0]
        cv2.putText(frame, value, (x + (w - size[0]) // 2, y + h - 15), cv2.FONT_HERSHEY_DUPLEX, 0.6, WHITE, 1, cv2.LINE_AA)

    def _metric_card(self, frame: np.ndarray, x: int, y: int, w: int, label: str, value: str, color) -> None:
        cv2.rectangle(frame, (x, y), (x + w, y + 54), PANEL_ALT, -1)
        cv2.rectangle(frame, (x, y), (x + w, y + 54), BORDER, 1)
        cv2.putText(frame, label, (x + 10, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.31, MUTED, 1, cv2.LINE_AA)
        cv2.putText(frame, value, (x + 10, y + 43), cv2.FONT_HERSHEY_DUPLEX, 0.55, color, 1, cv2.LINE_AA)

    def _draw_metrics(self, frame: np.ndarray, rect: tuple[int, int, int, int]) -> None:
        self._panel(frame, rect, "RUN METRICS", "computed from odometry")
        x, y, w, h = rect
        gap = 8
        card_w = (w - 28 - gap) // 2
        self._metric_card(frame, x + 10, y + 34, card_w, "TOTAL MILEAGE", f"{self.total_distance:.2f} m", CYAN)
        self._metric_card(frame, x + 10 + card_w + gap, y + 34, card_w, "SPEED", f"{self.speed:.2f} m/s", GREEN)
        self._metric_card(frame, x + 10, y + 96, card_w, "RETURN ERROR", f"{self.return_distance:.3f} m", YELLOW)
        self._metric_card(frame, x + 10 + card_w + gap, y + 96, card_w, "ELAPSED", fmt_duration(self.elapsed_seconds()), WHITE)
        if h < 270:
            return
        chart = (x + 10, y + 166, w - 20, h - 178)
        cx, cy, cw, ch = chart
        cv2.rectangle(frame, (cx, cy), (cx + cw, cy + ch), PANEL_ALT, -1)
        cv2.putText(frame, "DISTANCE TO START / TIME", (cx + 9, cy + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.31, MUTED, 1, cv2.LINE_AA)
        for fraction in (0.33, 0.66):
            cv2.line(frame, (cx + 7, int(cy + 24 + (ch - 31) * fraction)), (cx + cw - 7, int(cy + 24 + (ch - 31) * fraction)), GRID, 1)
        if len(self.distance_history) > 1:
            data = np.asarray(self.distance_history, dtype=np.float32)
            tmax = max(1.0, float(data[-1, 0]))
            dmax = max(0.5, float(np.percentile(data[:, 1], 99)) * 1.08)
            pixels = np.empty((len(data), 2), dtype=np.int32)
            pixels[:, 0] = cx + 8 + data[:, 0] / tmax * (cw - 16)
            pixels[:, 1] = cy + ch - 8 - np.clip(data[:, 1] / dmax, 0, 1) * (ch - 34)
            cv2.polylines(frame, [pixels], False, CYAN, 2, cv2.LINE_AA)
            cv2.circle(frame, tuple(pixels[-1]), 3, YELLOW, -1, cv2.LINE_AA)
            cv2.putText(frame, f"max {dmax:.1f}m", (cx + cw - 66, cy + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.28, MUTED, 1, cv2.LINE_AA)

    def compose_frame(self) -> np.ndarray:
        frame = np.full((HEIGHT, WIDTH, 3), BG, dtype=np.uint8)
        self._draw_header(frame)
        if self.args.layout == "map-focus":
            # Give the point cloud essentially the same pixel budget as the
            # full-frame reference viewer (926 x 603 plot pixels).  Camera,
            # trajectory and metrics remain visible in the side rail.
            self._draw_map(frame, (16, 60, 944, 644))
            self._draw_camera(frame, (974, 60, 290, 206))
            self._draw_trajectory(frame, (974, 278, 290, 206))
            self._draw_metrics(frame, (974, 496, 290, 208))
        else:
            self._draw_camera(frame, (16, 60, 360, 252))
            self._draw_trajectory(frame, (390, 60, 570, 252))
            self._draw_loop_gauge(frame, (974, 60, 290, 252))
            self._draw_map(frame, (16, 326, 944, 378))
            self._draw_metrics(frame, (974, 326, 290, 378))

        if self.args.output:
            intro_active = self.rendered_frames < self.args.fps * self.args.intro_seconds
        else:
            intro_active = self.seen_odom and time.monotonic() - self.started_at < self.args.intro_seconds
        if self.seen_odom and intro_active:
            alpha = 0.78
            overlay = frame.copy()
            cv2.rectangle(overlay, (220, 250), (1060, 470), (13, 15, 19), -1)
            cv2.rectangle(overlay, (220, 250), (1060, 470), CYAN, 1)
            frame = cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0)
            title = self.args.scene
            title_size = cv2.getTextSize(title, cv2.FONT_HERSHEY_DUPLEX, 1.02, 2)[0]
            cv2.putText(frame, title, ((WIDTH - title_size[0]) // 2, 339), cv2.FONT_HERSHEY_DUPLEX, 1.02, WHITE, 2, cv2.LINE_AA)
            subtitle = "LiDAR  +  IMU  +  Camera  /  FAST-LIVO2"
            subtitle_size = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 1)[0]
            cv2.putText(frame, subtitle, ((WIDTH - subtitle_size[0]) // 2, 382), cv2.FONT_HERSHEY_SIMPLEX, 0.54, CYAN, 1, cv2.LINE_AA)
            source = "LIVE" if not self.args.output else "DETERMINISTIC REPLAY"
            source_size = cv2.getTextSize(source, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)[0]
            cv2.putText(frame, source, ((WIDTH - source_size[0]) // 2, 424), cv2.FONT_HERSHEY_SIMPLEX, 0.38, MUTED, 1, cv2.LINE_AA)
        return frame

    def _open_writer(self) -> None:
        if self.writer is not None or not self.args.output:
            return
        output = Path(self.args.output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output), cv2.VideoWriter_fourcc(*"mp4v"), self.args.fps, (WIDTH, HEIGHT)
        )
        if not writer.isOpened():
            raise RuntimeError(f"Cannot open MP4 writer: {output}")
        self.writer = writer
        self.writer_path = str(output)
        self.writer_started_at = time.monotonic()
        self.writer_last_frame_at = self.writer_started_at
        self.get_logger().info(
            f"Recording {output} at {self.args.fps:.1f} fps, playback speed {self.args.record_speed:.2f}x"
        )

    def render_callback(self) -> None:
        render_started = time.perf_counter()
        if self.seen_odom:
            self._open_writer()
        frame = self.compose_frame()
        stream_active = any(self.rates[name].active for name in ("CAM", "IMU", "LIDAR", "ODOM"))
        if self.writer is not None and self.seen_odom and stream_active:
            # ROS callbacks can occasionally delay a display tick even though
            # composing one frame is comfortably inside its time budget.  The
            # sensors themselves are 10 Hz, so a 30 fps recording intentionally
            # holds each synchronized state for several video frames. Fill any
            # missed timer slots with that same state to preserve exact playback
            # duration without inventing interpolation or mixing timestamps.
            source_stamp = self.source_stamp
            if (
                source_stamp is not None
                and source_stamp > 0.0
                and math.isfinite(source_stamp)
            ):
                if self.writer_source_started_stamp is None:
                    self.writer_source_started_stamp = source_stamp
                recording_seconds = max(
                    0.0, source_stamp - self.writer_source_started_stamp
                )
            else:
                recording_seconds = (
                    time.monotonic() - self.writer_started_at
                ) / self.args.record_speed
            target_frames = max(
                1,
                int(recording_seconds * self.args.fps) + 1,
            )
            for _ in range(max(0, target_frames - self.rendered_frames)):
                self.writer.write(frame)
                self.rendered_frames += 1
            self.writer_last_frame_at = time.monotonic()
        if not self.args.headless:
            if not self.window_ready:
                cv2.namedWindow("FAST-LIVO2 Demo", cv2.WINDOW_NORMAL)
                if self.args.fullscreen:
                    cv2.setWindowProperty("FAST-LIVO2 Demo", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                else:
                    cv2.resizeWindow("FAST-LIVO2 Demo", WIDTH, HEIGHT)
                self.window_ready = True
            cv2.imshow("FAST-LIVO2 Demo", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                self.render_timer.cancel()
                self.stop_requested.set()
                return
        if (
            self.seen_odom
            and self.args.idle_exit_seconds > 0
            and time.monotonic() - self.last_odom_at > self.args.idle_exit_seconds
            and not stream_active
        ):
            self.get_logger().info("Odometry stream ended; finishing dashboard recording")
            self.render_timer.cancel()
            self.stop_requested.set()
        render_seconds = time.perf_counter() - render_started
        self.render_callback_count += 1
        self.render_callback_seconds += render_seconds
        self.render_callback_max_seconds = max(
            self.render_callback_max_seconds, render_seconds
        )

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
            duration = self.rendered_frames / self.args.fps
            wall_duration = max(
                1e-6, self.writer_last_frame_at - self.writer_started_at
            )
            wall_write_rate = self.rendered_frames / wall_duration
            average_render_ms = (
                1000.0 * self.render_callback_seconds / max(1, self.render_callback_count)
            )
            self.get_logger().info(
                f"Saved {self.writer_path}: {self.rendered_frames} frames, {duration:.1f}s; "
                f"sensor-timed at {self.args.fps:.1f} fps "
                f"({wall_write_rate:.1f} frames/s over {wall_duration:.1f}s wall time); "
                f"callback {average_render_ms:.1f} ms avg / "
                f"{1000.0 * self.render_callback_max_seconds:.1f} ms max"
            )
            self.writer = None
        self.map_cache_executor.shutdown(wait=True, cancel_futures=True)
        if self.window_ready:
            cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FAST-LIVO2 presentation dashboard and replay-to-MP4 recorder"
    )
    parser.add_argument(
        "--image-topic",
        default="/rgb_img",
        help="FAST-LIVO synchronized image output; use the raw camera topic only for sensor bring-up",
    )
    parser.add_argument("--ir-style", choices=("false-color", "gray"), default="false-color", help="Presentation style for mono/IR images; true RGB inputs remain true color")
    parser.add_argument("--imu-topic", default="/rslidar_imu_data")
    parser.add_argument("--lidar-topic", default="/rslidar_points")
    parser.add_argument("--cloud-topic", default="/cloud_registered")
    parser.add_argument("--odom-topic", default="/aft_mapped_to_init")
    parser.add_argument("--platform", default="FAIRY 96 + ORBBEC GEMINI 336")
    parser.add_argument("--scene", default="LOOP TRAJECTORY DEMO")
    parser.add_argument(
        "--layout",
        choices=("map-focus", "dashboard"),
        default="map-focus",
        help="Presentation layout; map-focus gives the 3D cloud most of the frame",
    )
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--record-speed", type=float, default=1.0, help="Render scheduling divisor for slow replay; MP4 timing follows sensor stamps")
    parser.add_argument("--intro-seconds", type=float, default=2.2)
    parser.add_argument("--idle-exit-seconds", type=float, default=8.0)
    # These limits apply only inside this observer process.  /cloud_registered
    # remains the frontend's downsampled, world-frame cloud, so increasing the
    # presentation density cannot add work or DDS backpressure to FAST-LIVO.
    # The former 220k/120k/16k limits discarded enough samples to make walls
    # look porous and blurred compared with RViz's one-pixel point rendering.
    parser.add_argument("--max-map-points", type=int, default=1200000)
    parser.add_argument("--render-map-points", type=int, default=500000)
    parser.add_argument("--render-live-points", type=int, default=120000)
    parser.add_argument("--map-voxel-size", type=float, default=0.02, help="World-map display voxel size in metres")
    parser.add_argument("--map-update-period", type=float, default=0.5, help="Sensor-time seconds between accumulated-map updates; live scans remain full-rate")
    parser.add_argument("--map-filter-period", type=float, default=2.0, help="Sensor-time seconds between global display-map voxel filters")
    parser.add_argument("--cloud-period", type=float, default=0.05, help="Minimum seconds between registered-cloud conversions")
    parser.add_argument("--camera-buffer-size", type=int, default=150, help="Decoded image frames retained for timestamp pairing")
    parser.add_argument("--sync-tolerance-ms", type=float, default=5.0, help="Maximum image/cloud acquisition-time difference allowed on screen")
    parser.add_argument("--map-camera-azimuth", type=float, default=45.0, help="3D map camera azimuth in degrees")
    parser.add_argument("--map-camera-elevation", type=float, default=32.0, help="3D map camera elevation in degrees")
    parser.add_argument("--map-camera-fov", type=float, default=50.0, help="3D map vertical field of view in degrees")
    parser.add_argument("--map-camera-zoom", type=float, default=2.35, help="3D map presentation zoom")
    parser.add_argument("--raw-cloud-fallback", action="store_true", help="Also subscribe to and accumulate the raw LiDAR topic")
    parser.add_argument("--output", default="", help="Write an MP4 file")
    parser.add_argument("--headless", action="store_true", help="Do not open a display window")
    parser.add_argument("--fullscreen", action="store_true")
    args = parser.parse_args(remove_ros_args(args=sys.argv)[1:])
    if (
        args.fps <= 0
        or args.record_speed <= 0
        or args.cloud_period <= 0
        or args.map_update_period <= 0
        or args.map_voxel_size <= 0
        or args.map_filter_period <= 0
        or args.max_map_points <= 0
        or args.render_map_points <= 0
        or args.render_live_points <= 0
        or args.camera_buffer_size <= 0
        or args.sync_tolerance_ms < 0
        or not 5.0 <= args.map_camera_elevation <= 85.0
        or not 20.0 <= args.map_camera_fov <= 100.0
        or not 0.5 <= args.map_camera_zoom <= 4.0
    ):
        parser.error("frame rates, periods, voxel size and point limits must be positive")
    if args.headless and not args.output:
        parser.error("--headless requires --output")
    return args


def main() -> None:
    args = parse_args()
    rclpy.init(args=sys.argv)
    node = FastLivoDashboard(args)
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        while rclpy.ok() and not node.stop_requested.is_set():
            executor.spin_once(timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
