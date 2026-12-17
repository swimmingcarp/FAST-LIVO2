#!/usr/bin/env python3
"""Native Qt/VTK viewer and controller for deterministic FAST-LIVO2 replay."""

from __future__ import annotations

import argparse
import math
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

# Tiny 3x3 transforms should not spawn one BLAS worker per CPU core.  Besides
# wasting CPU, that starves the Qt/VTK render thread during accelerated replay.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import numpy as np
import rclpy
import vtk
import yaml
from cv_bridge import CvBridge
from nav_msgs.msg import Odometry
from PyQt5.QtCore import QPoint, QPointF, Qt, QTimer
from PyQt5.QtGui import (
    QColor,
    QCursor,
    QFont,
    QImage,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QShortcut,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rosbag2_interfaces.srv import GetRate, IsPaused, Pause, Resume, SetRate
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from vtk.util.numpy_support import numpy_to_vtk
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor


SPEEDS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0)


def stamp_seconds(header: Any) -> float:
    return float(header.stamp.sec) + float(header.stamp.nanosec) * 1e-9


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def load_bag_timing(bag_path: Path) -> tuple[int, int]:
    metadata_path = bag_path / "metadata.yaml"
    document = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    info = document["rosbag2_bagfile_information"]
    start_ns = int(info["starting_time"]["nanoseconds_since_epoch"])
    duration_ns = int(info["duration"]["nanoseconds"])
    return start_ns, duration_ns


def quaternion_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    norm = x * x + y * y + z * z + w * w
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    scale = 2.0 / norm
    return np.array(
        [
            [1.0 - scale * (y * y + z * z), scale * (x * y - z * w), scale * (x * z + y * w)],
            [scale * (x * y + z * w), 1.0 - scale * (x * x + z * z), scale * (y * z - x * w)],
            [scale * (x * z - y * w), scale * (y * z + x * w), 1.0 - scale * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def cloud_xyz(msg: PointCloud2, max_points: int) -> np.ndarray:
    """Decode XYZ without copying unused fields from a large PointCloud2."""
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
            raw = raw[:: max(1, math.ceil(len(raw) / max_points))][:max_points]
        points = np.column_stack((raw["x"], raw["y"], raw["z"])).astype(
            np.float32, copy=False
        )
        return np.ascontiguousarray(points[np.isfinite(points).all(axis=1)])

    try:
        points = point_cloud2.read_points_numpy(
            msg, field_names=["x", "y", "z"], skip_nans=True
        )
        points = np.asarray(points)
        if points.dtype.fields:
            points = np.column_stack([points["x"], points["y"], points["z"]])
        points = points.reshape(-1, 3).astype(np.float32, copy=False)
        if max_points > 0 and len(points) > max_points:
            points = points[:: max(1, math.ceil(len(points) / max_points))][:max_points]
        return np.ascontiguousarray(points[np.isfinite(points).all(axis=1)])
    except Exception:
        return np.empty((0, 3), dtype=np.float32)


class SourceRate:
    def __init__(self, horizon_s: float = 2.0) -> None:
        self.horizon_s = horizon_s
        self.samples: deque[float] = deque()

    def tick(self, stamp: float) -> None:
        if self.samples and stamp < self.samples[-1]:
            self.samples.clear()
        self.samples.append(stamp)
        while self.samples and stamp - self.samples[0] > self.horizon_s:
            self.samples.popleft()

    @property
    def hz(self) -> float:
        if len(self.samples) < 2:
            return 0.0
        span = self.samples[-1] - self.samples[0]
        return (len(self.samples) - 1) / span if span > 1e-6 else 0.0


class ReplayDataNode(Node):
    """ROS observer and asynchronous bridge to replay-player control services."""

    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("fast_livo_native_replay_viewer")
        self.args = args
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.control_queue: queue.SimpleQueue[tuple[str, float | None]] = queue.SimpleQueue()
        self.control_clients: dict[str, Any] = {}
        self.player_prefix = ""
        self.controls_available = False
        self.paused = bool(args.start_paused)
        self.rate = float(args.replay_rate)
        self.control_message = "WAITING FOR REPLAY"
        self.last_pause_query = 0.0

        self.latest_cloud = np.empty((0, 3), dtype=np.float32)
        self.latest_image: np.ndarray | None = None
        self.cloud_revision = 0
        self.image_revision = 0
        self.odom_revision = 0
        self.path: list[np.ndarray] = []
        self.position = np.zeros(3, dtype=np.float64)
        self.rotation = np.eye(3, dtype=np.float64)
        self.total_distance = 0.0
        self.return_distance = 0.0
        self.speed = 0.0
        self.last_odom_stamp: float | None = None
        self.clock_ns = args.bag_start_ns
        self.rates = {name: SourceRate() for name in ("cloud", "image", "odom")}
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        odom_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=20,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        clock_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        if not args.fast_result:
            self.create_subscription(
                PointCloud2, args.cloud_topic, self._cloud_callback, sensor_qos
            )
            self.create_subscription(Image, args.image_topic, self._image_callback, sensor_qos)
            self.create_subscription(Odometry, args.odom_topic, self._odom_callback, odom_qos)
            self.create_subscription(Clock, "/clock", self._clock_callback, clock_qos)
        self.create_timer(0.15, self._service_tick)

    def _cloud_callback(self, msg: PointCloud2) -> None:
        points = cloud_xyz(msg, self.args.live_points)
        if not len(points):
            return
        stamp = stamp_seconds(msg.header)
        with self.lock:
            self.latest_cloud = points
            self.cloud_revision += 1
            self.rates["cloud"].tick(stamp)

    def _image_callback(self, msg: Image) -> None:
        try:
            image = np.asarray(self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough"))
            encoding = msg.encoding.lower()
            if image.ndim == 2:
                if image.dtype != np.uint8:
                    finite = image[np.isfinite(image)]
                    if finite.size:
                        low, high = np.percentile(finite, (1.0, 99.0))
                        image = np.uint8(
                            255.0
                            * np.clip(
                                (image.astype(np.float32) - low) / max(1.0, high - low),
                                0.0,
                                1.0,
                            )
                        )
                    else:
                        image = np.zeros(image.shape, dtype=np.uint8)
                image = self.clahe.apply(np.ascontiguousarray(image))
                display = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            elif encoding.startswith("rgb"):
                display = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            elif image.shape[2] == 4:
                display = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            else:
                display = np.ascontiguousarray(image[:, :, :3])
        except Exception as error:
            self.get_logger().warning(f"Cannot decode replay image: {error}")
            return

        stamp = stamp_seconds(msg.header)
        with self.lock:
            self.latest_image = display
            self.image_revision += 1
            self.rates["image"].tick(stamp)

    def inject_fast_image(self, msg: Image) -> None:
        """Decode the mono demo image at display resolution, avoiding CvBridge copies."""
        encoding = msg.encoding.lower()
        if encoding not in ("mono8", "8uc1") or msg.height <= 0 or msg.width <= 0:
            self._image_callback(msg)
            return
        try:
            raw = np.frombuffer(msg.data, dtype=np.uint8, count=msg.step * msg.height)
            image = raw.reshape(msg.height, msg.step)[:, : msg.width]
            if image.shape[1] > 720:
                scale = 720.0 / image.shape[1]
                image = cv2.resize(
                    image,
                    (720, max(1, int(round(image.shape[0] * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            enhanced = self.clahe.apply(np.ascontiguousarray(image))
            display = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        except Exception:
            self._image_callback(msg)
            return
        stamp = stamp_seconds(msg.header)
        with self.lock:
            self.latest_image = display
            self.image_revision += 1
            self.rates["image"].tick(stamp)

    def _odom_callback(self, msg: Odometry) -> None:
        stamp = stamp_seconds(msg.header)
        pose = msg.pose.pose
        position = np.array(
            [pose.position.x, pose.position.y, pose.position.z], dtype=np.float64
        )
        orientation = pose.orientation
        rotation = quaternion_matrix(
            orientation.x, orientation.y, orientation.z, orientation.w
        )
        self.inject_pose(position, rotation, stamp)

    def inject_cloud(self, points: np.ndarray, stamp: float) -> None:
        """Accept a world-frame cloud from the precomputed-result player."""
        if not len(points):
            return
        with self.lock:
            self.latest_cloud = np.ascontiguousarray(points, dtype=np.float32)
            self.cloud_revision += 1
            self.rates["cloud"].tick(stamp)

    def inject_pose(self, position: np.ndarray, rotation: np.ndarray, stamp: float) -> None:
        """Accept one already-estimated pose without routing it through DDS."""
        with self.lock:
            if not self.path:
                self.path.append(position.copy())
            else:
                delta = float(np.linalg.norm(position - self.position))
                if delta < 20.0:
                    self.total_distance += delta
                    if self.last_odom_stamp is not None:
                        dt = stamp - self.last_odom_stamp
                        if 1e-4 < dt < 2.0:
                            self.speed = 0.85 * self.speed + 0.15 * delta / dt
                    if np.linalg.norm(position - self.path[-1]) > 0.015:
                        self.path.append(position.copy())
                        if len(self.path) > 12_000:
                            self.path = self.path[::2]
            self.position = position
            self.rotation = rotation
            self.return_distance = float(np.linalg.norm(position - self.path[0]))
            self.last_odom_stamp = stamp
            self.rates["odom"].tick(stamp)
            self.odom_revision += 1

    def inject_clock(self, timestamp_ns: int) -> None:
        with self.lock:
            self.clock_ns = int(timestamp_ns)

    def set_local_control(
        self,
        *,
        available: bool,
        paused: bool,
        rate: float,
        message: str,
    ) -> None:
        with self.lock:
            self.controls_available = available
            self.paused = paused
            self.rate = float(rate)
            self.control_message = message

    def _clock_callback(self, msg: Clock) -> None:
        with self.lock:
            self.clock_ns = int(msg.clock.sec) * 1_000_000_000 + int(msg.clock.nanosec)

    def _discover_player(self) -> None:
        candidates: list[str] = []
        for name, types in self.get_service_names_and_types():
            if (
                name.endswith("/pause")
                and "rosbag2_interfaces/srv/Pause" in types
                and "fast_livo_replay_player_" in name
            ):
                candidates.append(name[: -len("/pause")])
        prefix = sorted(candidates)[-1] if candidates else ""
        if prefix == self.player_prefix:
            return
        for client in self.control_clients.values():
            self.destroy_client(client)
        self.control_clients.clear()
        self.player_prefix = prefix
        if not prefix:
            with self.lock:
                self.controls_available = False
            return
        self.control_clients = {
            "pause": self.create_client(Pause, prefix + "/pause"),
            "resume": self.create_client(Resume, prefix + "/resume"),
            "set_rate": self.create_client(SetRate, prefix + "/set_rate"),
            "get_rate": self.create_client(GetRate, prefix + "/get_rate"),
            "is_paused": self.create_client(IsPaused, prefix + "/is_paused"),
        }
        with self.lock:
            self.controls_available = True
            self.control_message = "LIVE REPLAY"

    def _control_done(self, kind: str, requested: float | None, future: Any) -> None:
        try:
            response = future.result()
            with self.lock:
                if kind == "pause":
                    self.paused = True
                    self.control_message = "PAUSED"
                elif kind == "resume":
                    self.paused = False
                    self.control_message = "LIVE REPLAY"
                elif kind == "set_rate" and response.success:
                    self.rate = float(requested)
                    self.control_message = f"LIVE REPLAY · {self.rate:g}×"
        except Exception as error:
            with self.lock:
                self.control_message = f"CONTROL ERROR: {error}"

    def _query_paused_done(self, future: Any) -> None:
        try:
            paused = bool(future.result().paused)
            with self.lock:
                self.paused = paused
        except Exception:
            pass

    def _service_tick(self) -> None:
        if self.args.fast_result:
            return
        self._discover_player()
        for _ in range(8):
            try:
                kind, value = self.control_queue.get_nowait()
            except queue.Empty:
                break
            client = self.control_clients.get(kind)
            if client is None or not client.service_is_ready():
                with self.lock:
                    self.control_message = "PLAYER CONTROL NOT READY"
                continue
            if kind == "pause":
                request = Pause.Request()
            elif kind == "resume":
                request = Resume.Request()
            elif kind == "set_rate":
                request = SetRate.Request()
                request.rate = float(value)
            else:
                continue
            future = client.call_async(request)
            future.add_done_callback(
                lambda result, kind=kind, value=value: self._control_done(kind, value, result)
            )

        now = time.monotonic()
        pause_client = self.control_clients.get("is_paused")
        if (
            pause_client is not None
            and pause_client.service_is_ready()
            and now - self.last_pause_query > 0.8
        ):
            self.last_pause_query = now
            future = pause_client.call_async(IsPaused.Request())
            future.add_done_callback(self._query_paused_done)

    def enqueue_control(self, kind: str, value: float | None = None) -> None:
        self.control_queue.put((kind, value))

    def reset_stream_state(self) -> None:
        with self.lock:
            self.latest_cloud = np.empty((0, 3), dtype=np.float32)
            self.latest_image = None
            self.cloud_revision += 1
            self.image_revision += 1
            self.odom_revision += 1
            self.path.clear()
            self.position = np.zeros(3, dtype=np.float64)
            self.rotation = np.eye(3, dtype=np.float64)
            self.total_distance = 0.0
            self.return_distance = 0.0
            self.speed = 0.0
            self.last_odom_stamp = None
            self.clock_ns = self.args.bag_start_ns
            self.rates = {name: SourceRate() for name in ("cloud", "image", "odom")}

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "cloud": self.latest_cloud,
                "image": self.latest_image,
                "cloud_revision": self.cloud_revision,
                "image_revision": self.image_revision,
                "odom_revision": self.odom_revision,
                "path": np.asarray(self.path, dtype=np.float32),
                "position": self.position.copy(),
                "rotation": self.rotation.copy(),
                "total_distance": self.total_distance,
                "return_distance": self.return_distance,
                "speed": self.speed,
                "clock_ns": self.clock_ns,
                "cloud_hz": self.rates["cloud"].hz,
                "image_hz": self.rates["image"].hz,
                "odom_hz": self.rates["odom"].hz,
                "controls_available": self.controls_available,
                "paused": self.paused,
                "rate": self.rate,
                "control_message": self.control_message,
            }


class FastResultSource:
    """Play a validated odometry result without rerunning the SLAM frontend.

    The deterministic replay remains the source of truth for validation.  This
    source pairs that saved trajectory with the original LiDAR/image messages
    and performs only the inexpensive rigid world transform needed by the
    viewer.  Playback speed is therefore controlled by the presentation
    timeline instead of the frontend's ICP throughput.
    """

    def __init__(self, args: argparse.Namespace, node: ReplayDataNode) -> None:
        self.args = args
        self.node = node
        self.condition = threading.Condition()
        self.stop_event = threading.Event()
        self.done_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.paused = bool(self.args.start_paused)
        self.rate = float(args.replay_rate)
        self.anchor_source_ns = float(args.bag_start_ns)
        self.anchor_wall = time.monotonic()
        self.anchor_ready = False
        self.error = ""
        self.ext_rotation, self.ext_translation = self._load_extrinsic()

    def _load_extrinsic(self) -> tuple[np.ndarray, np.ndarray]:
        config_path = (
            Path(self.args.config).expanduser().resolve()
            if self.args.config
            else Path(__file__).resolve().parents[1]
            / "config"
            / "fairy_orbbec_left_ir_livo_test.yaml"
        )
        document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        parameters = document["/**"]["ros__parameters"]["extrin_calib"]
        rotation = np.asarray(parameters["extrinsic_R"], dtype=np.float32).reshape(3, 3)
        translation = np.asarray(parameters["extrinsic_T"], dtype=np.float32).reshape(1, 3)
        return rotation, translation

    @staticmethod
    def _storage_id(path: Path) -> str:
        document = yaml.safe_load((path / "metadata.yaml").read_text(encoding="utf-8"))
        return str(
            document["rosbag2_bagfile_information"].get("storage_identifier", "sqlite3")
        )

    @staticmethod
    def _reader(path: Path, topics: list[str]) -> Any:
        import rosbag2_py

        metadata_text = (path / "metadata.yaml").read_text(encoding="utf-8")
        reader_type = (
            rosbag2_py.SequentialCompressionReader
            if "compression_mode: MESSAGE" in metadata_text
            else rosbag2_py.SequentialReader
        )
        reader = reader_type()
        reader.open(
            rosbag2_py.StorageOptions(
                uri=str(path), storage_id=FastResultSource._storage_id(path)
            ),
            rosbag2_py.ConverterOptions("cdr", "cdr"),
        )
        reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
        return reader

    def _odom_path(self) -> Path:
        root = Path(self.args.fast_result).expanduser().resolve()
        candidate = root / "odom"
        path = candidate if (candidate / "metadata.yaml").is_file() else root
        if not (path / "metadata.yaml").is_file():
            raise FileNotFoundError(f"No odometry bag under result: {root}")
        return path

    def _load_odometry(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from rclpy.serialization import deserialize_message

        reader = self._reader(self._odom_path(), [self.args.odom_topic])
        stamps: list[float] = []
        positions: list[tuple[float, float, float]] = []
        rotations: list[np.ndarray] = []
        while reader.has_next():
            topic, serialized, _record_ns = reader.read_next()
            if topic != self.args.odom_topic:
                continue
            message = deserialize_message(serialized, Odometry)
            pose = message.pose.pose
            stamps.append(stamp_seconds(message.header))
            positions.append((pose.position.x, pose.position.y, pose.position.z))
            orientation = pose.orientation
            rotations.append(
                quaternion_matrix(
                    orientation.x,
                    orientation.y,
                    orientation.z,
                    orientation.w,
                ).astype(np.float32)
            )
        if not stamps:
            raise RuntimeError(
                f"No {self.args.odom_topic} messages in {self._odom_path()}"
            )
        return (
            np.asarray(stamps, dtype=np.float64),
            np.asarray(positions, dtype=np.float64),
            np.asarray(rotations, dtype=np.float32),
        )

    def _lidar_alignment(self, first_odom_stamp: float) -> int:
        from rclpy.serialization import deserialize_message

        reader = self._reader(self.args.bag, [self.args.lidar_topic])
        stamps: list[float] = []
        while reader.has_next() and len(stamps) < 12:
            topic, serialized, _record_ns = reader.read_next()
            if topic != self.args.lidar_topic:
                continue
            message = deserialize_message(serialized, PointCloud2)
            stamps.append(stamp_seconds(message.header))
        if len(stamps) < 2:
            return 0
        period = float(np.median(np.diff(np.asarray(stamps, dtype=np.float64))))
        if period <= 1e-6:
            return 0
        # The odometry stamp lies inside the scan that produced it.  Flooring
        # selects that scan's start rather than the following scan.
        return max(0, int(math.floor((first_odom_stamp - stamps[0]) / period + 1e-4)))

    def start(self) -> None:
        if self.thread is not None and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.done_event.clear()
        self.error = ""
        self.paused = bool(self.args.start_paused)
        self.anchor_ready = False
        self.node.set_local_control(
            available=True,
            paused=self.paused,
            rate=self.rate,
            message=(
                "LOADING VALIDATED RESULT · PAUSED"
                if self.paused
                else f"LOADING VALIDATED RESULT · {self.rate:g}×"
            ),
        )
        self.thread = threading.Thread(
            target=self._run,
            name="fast-result-replay",
            daemon=True,
        )
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        with self.condition:
            self.condition.notify_all()

    def join(self, timeout: float = 3.0) -> None:
        if self.thread is not None:
            self.thread.join(timeout=timeout)

    def is_alive(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def _rebase_locked(self, now: float) -> None:
        if self.anchor_ready and not self.paused:
            elapsed = max(0.0, now - self.anchor_wall)
            self.anchor_source_ns += elapsed * self.rate * 1_000_000_000.0
        self.anchor_wall = now

    def set_rate(self, rate: float) -> None:
        if not math.isfinite(rate) or rate <= 0.0:
            return
        with self.condition:
            self._rebase_locked(time.monotonic())
            self.rate = float(rate)
            self.condition.notify_all()
        self.node.set_local_control(
            available=True,
            paused=self.paused,
            rate=self.rate,
            message=("PAUSED" if self.paused else f"FAST RESULT · {self.rate:g}×"),
        )

    def toggle_pause(self) -> None:
        with self.condition:
            now = time.monotonic()
            if self.paused:
                self.anchor_wall = now
                self.paused = False
            else:
                self._rebase_locked(now)
                self.paused = True
            self.condition.notify_all()
        self.node.set_local_control(
            available=True,
            paused=self.paused,
            rate=self.rate,
            message=("PAUSED" if self.paused else f"FAST RESULT · {self.rate:g}×"),
        )

    def _wait_until(self, timestamp_ns: int) -> bool:
        with self.condition:
            if not self.anchor_ready:
                self.anchor_source_ns = float(timestamp_ns)
                self.anchor_wall = time.monotonic()
                self.anchor_ready = True
            while not self.stop_event.is_set():
                if self.paused:
                    self.condition.wait(timeout=0.25)
                    continue
                target_wall = self.anchor_wall + (
                    float(timestamp_ns) - self.anchor_source_ns
                ) / (self.rate * 1_000_000_000.0)
                remaining = target_wall - time.monotonic()
                if remaining <= 0.0:
                    return True
                self.condition.wait(timeout=min(remaining, 0.25))
            return False

    def _transform_cloud(
        self,
        message: PointCloud2,
        position: np.ndarray,
        rotation: np.ndarray,
    ) -> np.ndarray:
        points = cloud_xyz(message, self.args.fast_points)
        if not len(points):
            return points
        points_imu = points @ self.ext_rotation.T + self.ext_translation
        world = points_imu @ rotation.T + position.reshape(1, 3)
        return np.ascontiguousarray(world, dtype=np.float32)

    def _indexed_events(self) -> tuple[list[Any], list[tuple[int, int, int, int, str]]]:
        """Index message rowids without loading multi-megabyte payloads.

        rosbag2's sequential API materializes every selected cloud and image,
        including frames that a high-speed display must skip.  SQLite rowids
        let the presentation player fetch only the 20 Hz frames it can show.
        """
        import sqlite3

        metadata = yaml.safe_load(
            (self.args.bag / "metadata.yaml").read_text(encoding="utf-8")
        )["rosbag2_bagfile_information"]
        if str(metadata.get("storage_identifier", "sqlite3")) != "sqlite3":
            raise RuntimeError("Fast-result playback currently requires a sqlite3 bag")
        connections: list[Any] = []
        events: list[tuple[int, int, int, int, str]] = []
        topic_order = {self.args.lidar_topic: 0, self.args.raw_image_topic: 1}
        for database_index, relative_path in enumerate(metadata["relative_file_paths"]):
            database_path = (self.args.bag / relative_path).resolve()
            connection = sqlite3.connect(
                f"file:{database_path}?mode=ro", uri=True, check_same_thread=False
            )
            connections.append(connection)
            rows = connection.execute(
                """
                SELECT messages.timestamp, messages.id, topics.name
                FROM messages
                JOIN topics ON topics.id = messages.topic_id
                WHERE topics.name IN (?, ?)
                ORDER BY messages.timestamp, messages.id
                """,
                (self.args.lidar_topic, self.args.raw_image_topic),
            )
            for timestamp_ns, message_id, topic in rows:
                events.append(
                    (
                        int(timestamp_ns),
                        topic_order[str(topic)],
                        database_index,
                        int(message_id),
                        str(topic),
                    )
                )
        events.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        return connections, events

    def _run(self) -> None:
        from rclpy.serialization import deserialize_message

        connections: list[Any] = []
        try:
            odom_stamps, positions, rotations = self._load_odometry()
            scan_shift = self._lidar_alignment(float(odom_stamps[0]))
            connections, events = self._indexed_events()
            lidar_index = 0
            last_cloud_stamp = -math.inf
            last_image_stamp = -math.inf
            self.node.set_local_control(
                available=True,
                paused=self.paused,
                rate=self.rate,
                message=("PAUSED" if self.paused else f"FAST RESULT · {self.rate:g}×"),
            )

            for record_ns, _topic_order, database_index, message_id, topic in events:
                if self.stop_event.is_set():
                    break
                if not self._wait_until(int(record_ns)):
                    break
                self.node.inject_clock(int(record_ns))
                with self.condition:
                    rate = self.rate
                # Bound expensive image/cloud decoding to about 20 displayed
                # frames/s while retaining every saved pose for exact metrics.
                minimum_source_gap = max(0.0, rate / 20.0)

                if topic == self.args.lidar_topic:
                    pose_index = lidar_index - scan_shift
                    lidar_index += 1
                    if not (0 <= pose_index < len(odom_stamps)):
                        continue
                    pose_stamp = float(odom_stamps[pose_index])
                    position = positions[pose_index]
                    rotation = rotations[pose_index]
                    self.node.inject_pose(position, rotation, pose_stamp)
                    if pose_stamp - last_cloud_stamp + 1e-9 < minimum_source_gap:
                        continue
                    row = connections[database_index].execute(
                        "SELECT data FROM messages WHERE id = ?", (message_id,)
                    ).fetchone()
                    if row is None:
                        continue
                    serialized = bytes(row[0])
                    message = deserialize_message(serialized, PointCloud2)
                    world = self._transform_cloud(message, position, rotation)
                    self.node.inject_cloud(world, pose_stamp)
                    last_cloud_stamp = pose_stamp
                elif topic == self.args.raw_image_topic:
                    source_stamp = float(record_ns) * 1e-9
                    if source_stamp - last_image_stamp + 1e-9 < minimum_source_gap:
                        continue
                    row = connections[database_index].execute(
                        "SELECT data FROM messages WHERE id = ?", (message_id,)
                    ).fetchone()
                    if row is None:
                        continue
                    serialized = bytes(row[0])
                    message = deserialize_message(serialized, Image)
                    self.node.inject_fast_image(message)
                    last_image_stamp = source_stamp

            if not self.stop_event.is_set():
                self.node.inject_clock(self.args.bag_start_ns + self.args.bag_duration_ns)
                self.node.set_local_control(
                    available=False,
                    paused=False,
                    rate=self.rate,
                    message="FAST RESULT DONE",
                )
        except Exception as error:
            self.error = str(error)
            self.node.set_local_control(
                available=False,
                paused=False,
                rate=self.rate,
                message=f"RESULT ERROR: {error}",
            )
        finally:
            for connection in connections:
                connection.close()
            self.done_event.set()


class TrajectoryWidget(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.path = np.empty((0, 3), dtype=np.float32)
        self.setMinimumHeight(190)

    def set_path(self, path: np.ndarray) -> None:
        self.path = path
        self.update()

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#0b1017"))
        margin = 20
        plot = self.rect().adjusted(margin, margin, -margin, -margin)
        painter.setPen(QPen(QColor("#24303d"), 1))
        for fraction in (0.25, 0.5, 0.75):
            x = plot.left() + fraction * plot.width()
            y = plot.top() + fraction * plot.height()
            painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))

        if len(self.path) > 1:
            xy = self.path[:, :2].astype(np.float64)
            lo = xy.min(axis=0)
            hi = xy.max(axis=0)
            span = np.maximum(hi - lo, 0.5)
            center = 0.5 * (lo + hi)
            scale = min(plot.width() / span[0], plot.height() / span[1]) * 0.90
            pixels = np.empty_like(xy)
            pixels[:, 0] = plot.center().x() + (xy[:, 0] - center[0]) * scale
            pixels[:, 1] = plot.center().y() - (xy[:, 1] - center[1]) * scale
            curve = QPainterPath(QPointF(*pixels[0]))
            for point in pixels[1:]:
                curve.lineTo(QPointF(*point))
            painter.setPen(QPen(QColor("#29d7e2"), 2.2, Qt.SolidLine, Qt.RoundCap))
            painter.drawPath(curve)
            painter.setPen(QPen(QColor("#61e294"), 2))
            painter.setBrush(QColor("#0b1017"))
            painter.drawEllipse(QPointF(*pixels[0]), 5, 5)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor("#ffbf3f"))
            painter.drawEllipse(QPointF(*pixels[-1]), 5, 5)

        painter.setPen(QColor("#7f91a6"))
        painter.setFont(QFont("Sans Serif", 8))
        painter.drawText(8, 14, "TOP VIEW  ·  +X →  +Y ↑")
        painter.end()


def height_colors(points: np.ndarray) -> np.ndarray:
    if not len(points):
        return np.empty((0, 3), dtype=np.uint8)
    z = points[:, 2]
    low, high = np.percentile(z, (2.0, 98.0))
    normalized = np.clip((z - low) / max(0.15, high - low), 0.0, 1.0)
    stops = np.array(
        [
            [24, 71, 118],
            [30, 160, 185],
            [80, 220, 165],
            [244, 208, 63],
            [244, 112, 67],
        ],
        dtype=np.float32,
    )
    scaled = normalized * (len(stops) - 1)
    indices = np.minimum(scaled.astype(np.int32), len(stops) - 2)
    blend = (scaled - indices)[:, None]
    return np.uint8(stops[indices] * (1.0 - blend) + stops[indices + 1] * blend)


def point_polydata(points: np.ndarray, colors: np.ndarray | None = None) -> vtk.vtkPolyData:
    points = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 3)
    vtk_points = vtk.vtkPoints()
    vtk_coordinates = numpy_to_vtk(points, deep=True, array_type=vtk.VTK_FLOAT)
    vtk_coordinates.SetNumberOfComponents(3)
    vtk_points.SetData(vtk_coordinates)
    input_data = vtk.vtkPolyData()
    input_data.SetPoints(vtk_points)
    glyph = vtk.vtkVertexGlyphFilter()
    glyph.SetInputData(input_data)
    glyph.Update()
    output = vtk.vtkPolyData()
    output.ShallowCopy(glyph.GetOutput())
    if colors is not None and len(colors) == len(points):
        vtk_colors = numpy_to_vtk(
            np.ascontiguousarray(colors, dtype=np.uint8),
            deep=True,
            array_type=vtk.VTK_UNSIGNED_CHAR,
        )
        vtk_colors.SetNumberOfComponents(3)
        vtk_colors.SetName("point_color")
        output.GetPointData().SetScalars(vtk_colors)
    return output


def line_polydata(points: np.ndarray) -> vtk.vtkPolyData:
    points = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 3)
    polydata = vtk.vtkPolyData()
    vtk_points = vtk.vtkPoints()
    vtk_coordinates = numpy_to_vtk(points, deep=True, array_type=vtk.VTK_FLOAT)
    vtk_coordinates.SetNumberOfComponents(3)
    vtk_points.SetData(vtk_coordinates)
    polydata.SetPoints(vtk_points)
    if len(points) > 1:
        line = vtk.vtkPolyLine()
        line.GetPointIds().SetNumberOfIds(len(points))
        for index in range(len(points)):
            line.GetPointIds().SetId(index, index)
        cells = vtk.vtkCellArray()
        cells.InsertNextCell(line)
        polydata.SetLines(cells)
    return polydata


def build_grid(size: float = 100.0, step: float = 2.0) -> vtk.vtkPolyData:
    values = np.arange(-size, size + step * 0.5, step, dtype=np.float32)
    points: list[tuple[float, float, float]] = []
    lines = vtk.vtkCellArray()
    for value in values:
        for start, end in (
            ((value, -size, 0.0), (value, size, 0.0)),
            ((-size, value, 0.0), (size, value, 0.0)),
        ):
            offset = len(points)
            points.extend((start, end))
            line = vtk.vtkLine()
            line.GetPointIds().SetId(0, offset)
            line.GetPointIds().SetId(1, offset + 1)
            lines.InsertNextCell(line)
    polydata = vtk.vtkPolyData()
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(
        numpy_to_vtk(np.asarray(points, dtype=np.float32), deep=True, array_type=vtk.VTK_FLOAT)
    )
    polydata.SetPoints(vtk_points)
    polydata.SetLines(lines)
    return polydata


def merge_map(
    base: np.ndarray,
    chunks: list[np.ndarray],
    voxel_size: float,
    max_points: int,
) -> np.ndarray:
    sources = ([base] if len(base) else []) + [chunk for chunk in chunks if len(chunk)]
    if not sources:
        return np.empty((0, 3), dtype=np.float32)
    points = np.concatenate(sources, axis=0)
    if len(points) > max_points * 3:
        points = points[:: math.ceil(len(points) / (max_points * 3))]
    keys = np.floor(points / voxel_size).astype(np.int64)
    # Pack three signed 21-bit voxel coordinates into one exact 63-bit key.
    # A 1-D unique is substantially cheaper than sorting an N x 3 matrix and
    # still covers a +/-57 km scene even with 5.5 cm voxels.
    mask = np.int64((1 << 21) - 1)
    packed = (
        (keys[:, 0] & mask)
        | ((keys[:, 1] & mask) << np.int64(21))
        | ((keys[:, 2] & mask) << np.int64(42))
    )
    _, indices = np.unique(packed, return_index=True)
    points = points[np.sort(indices)]
    if len(points) > max_points:
        indices = np.linspace(0, len(points) - 1, max_points, dtype=np.int64)
        points = points[indices]
    return np.ascontiguousarray(points, dtype=np.float32)


class NativeReplayWindow(QMainWindow):
    def __init__(self, args: argparse.Namespace, node: ReplayDataNode) -> None:
        super().__init__()
        self.args = args
        self.node = node
        self.process: subprocess.Popen[Any] | None = None
        self.fast_source: FastResultSource | None = None
        self.process_log: Any = None
        self.pending_restart = False
        self.stop_requested_at = 0.0
        self.last_cloud_revision = -1
        self.last_image_revision = -1
        self.last_odom_revision = -1
        self.map_points = np.empty((0, 3), dtype=np.float32)
        self.map_chunks: list[np.ndarray] = []
        self.map_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vtk-map")
        self.map_future: Future[np.ndarray] | None = None
        self.last_map_submit = 0.0
        self.auto_fit_camera = True
        self.camera_fit_center: np.ndarray | None = None
        self.camera_fit_radius = 0.0

        self.setWindowTitle(f"FAST-LIVO2 Native Replay · {args.bag.name}")
        self.resize(1500, 900)
        self.setMinimumSize(980, 620)
        self._build_ui()
        self._build_vtk_scene()
        self._apply_style()
        # Window managers on the remote demo desktop sometimes cascade a new
        # 1500x900 window below the visible 2160 px desktop.  In that state the
        # playback bar is off-screen, which makes a start-paused presentation
        # look frozen and impossible to resume.
        QTimer.singleShot(0, self._place_on_primary_screen)
        QTimer.singleShot(200, self._sync_vtk_cursor_from_qt)

        self.update_timer = QTimer(self)
        self.update_timer.timeout.connect(self._update_from_ros)
        self.update_timer.start(33)
        self.process_timer = QTimer(self)
        self.process_timer.timeout.connect(self._poll_process)
        self.process_timer.start(400)

        if not args.attach:
            QTimer.singleShot(250, self.start_replay)
        if args.screenshot:
            QTimer.singleShot(
                max(100, int(args.screenshot_after * 1000.0)),
                self.save_screenshot,
            )

    def _panel_title(self, title: str, subtitle: str = "") -> QWidget:
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(10, 7, 10, 5)
        label = QLabel(title)
        label.setObjectName("panelTitle")
        layout.addWidget(label)
        layout.addStretch(1)
        if subtitle:
            detail = QLabel(subtitle)
            detail.setObjectName("panelSubtitle")
            layout.addWidget(detail)
        return widget

    def _metric_card(self, title: str) -> tuple[QFrame, QLabel]:
        frame = QFrame()
        frame.setObjectName("metricCard")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(10, 7, 10, 7)
        layout.setSpacing(2)
        name = QLabel(title)
        name.setObjectName("metricName")
        value = QLabel("—")
        value.setObjectName("metricValue")
        layout.addWidget(name)
        layout.addWidget(value)
        return frame, value

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        splitter = QSplitter(Qt.Horizontal)
        map_panel = QFrame()
        map_panel.setObjectName("panel")
        map_layout = QVBoxLayout(map_panel)
        map_layout.setContentsMargins(0, 0, 0, 0)
        map_layout.setSpacing(0)
        map_layout.addWidget(self._panel_title("3D LIDAR MAP", "GPU / LIVE ROS"))
        self.vtk_widget = QVTKRenderWindowInteractor(map_panel)
        self.vtk_widget.setMouseTracking(True)
        # The remote desktop does not reliably composite the X11 hardware
        # pointer over this native OpenGL child.  Hide that pointer here and
        # draw an equivalent cursor in the VTK foreground instead.
        self.vtk_widget.setCursor(Qt.BlankCursor)
        map_layout.addWidget(self.vtk_widget, 1)

        side = QFrame()
        side.setObjectName("sidePanel")
        side.setMinimumWidth(330)
        side.setMaximumWidth(470)
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(0, 0, 0, 0)
        side_layout.setSpacing(8)

        camera_panel = QFrame()
        camera_panel.setObjectName("panel")
        camera_layout = QVBoxLayout(camera_panel)
        camera_layout.setContentsMargins(0, 0, 0, 0)
        camera_layout.setSpacing(0)
        camera_layout.addWidget(self._panel_title("CAMERA", "LEFT IR / MONO"))
        self.camera_label = QLabel("WAITING FOR SYNCHRONIZED IMAGE")
        self.camera_label.setAlignment(Qt.AlignCenter)
        self.camera_label.setMinimumHeight(220)
        self.camera_label.setObjectName("camera")
        camera_layout.addWidget(self.camera_label, 1)
        side_layout.addWidget(camera_panel, 3)

        trajectory_panel = QFrame()
        trajectory_panel.setObjectName("panel")
        trajectory_layout = QVBoxLayout(trajectory_panel)
        trajectory_layout.setContentsMargins(0, 0, 0, 0)
        trajectory_layout.setSpacing(0)
        trajectory_layout.addWidget(self._panel_title("TRAJECTORY", "WORLD FRAME"))
        self.trajectory_widget = TrajectoryWidget()
        trajectory_layout.addWidget(self.trajectory_widget, 1)
        side_layout.addWidget(trajectory_panel, 2)

        metrics = QFrame()
        metrics.setObjectName("panel")
        metrics_layout = QGridLayout(metrics)
        metrics_layout.setContentsMargins(8, 8, 8, 8)
        metrics_layout.setSpacing(7)
        card, self.mileage_value = self._metric_card("TOTAL MILEAGE")
        metrics_layout.addWidget(card, 0, 0)
        card, self.return_value = self._metric_card("RETURN TO START")
        metrics_layout.addWidget(card, 0, 1)
        card, self.speed_value = self._metric_card("SPEED")
        metrics_layout.addWidget(card, 1, 0)
        card, self.sensor_value = self._metric_card("OUTPUT RATE")
        metrics_layout.addWidget(card, 1, 1)
        side_layout.addWidget(metrics, 2)

        splitter.addWidget(map_panel)
        splitter.addWidget(side)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([1080, 390])
        root.addWidget(splitter, 1)

        controls = QFrame()
        controls.setObjectName("controls")
        controls_layout = QHBoxLayout(controls)
        controls_layout.setContentsMargins(12, 8, 12, 8)
        controls_layout.setSpacing(8)
        self.restart_button = QPushButton("Restart")
        self.play_button = QPushButton("Pause")
        self.play_button.setEnabled(False)
        self.speed_box = QComboBox()
        for speed in SPEEDS:
            self.speed_box.addItem(f"{speed:g}×", speed)
        initial_index = min(
            range(len(SPEEDS)),
            key=lambda i: abs(SPEEDS[i] - self.args.replay_rate),
        )
        self.speed_box.setCurrentIndex(initial_index)
        self.progress = QSlider(Qt.Horizontal)
        self.progress.setRange(0, 10_000)
        self.progress.setValue(0)
        self.progress.setEnabled(False)
        self.time_value = QLabel(
            "00:00 / " + format_duration(self.args.bag_duration_ns * 1e-9)
        )
        self.time_value.setMinimumWidth(115)
        self.status_value = QLabel("STARTING")
        self.status_value.setObjectName("status")
        self.view_3d_button = QPushButton("3D View")
        self.top_view_button = QPushButton("Top View")
        self.reset_view_button = QPushButton("Fit Map")

        controls_layout.addWidget(self.restart_button)
        controls_layout.addWidget(self.play_button)
        controls_layout.addWidget(QLabel("Speed"))
        controls_layout.addWidget(self.speed_box)
        controls_layout.addWidget(self.progress, 1)
        controls_layout.addWidget(self.time_value)
        controls_layout.addWidget(self.status_value)
        controls_layout.addWidget(self.view_3d_button)
        controls_layout.addWidget(self.top_view_button)
        controls_layout.addWidget(self.reset_view_button)
        root.addWidget(controls)

        self.restart_button.clicked.connect(self.restart_replay)
        self.play_button.clicked.connect(self.toggle_pause)
        self.speed_box.currentIndexChanged.connect(self.change_rate)
        self.view_3d_button.clicked.connect(self.set_3d_view)
        self.top_view_button.clicked.connect(self.set_top_view)
        self.reset_view_button.clicked.connect(self.fit_map)
        self.pause_shortcut = QShortcut(QKeySequence(Qt.Key_Space), self)
        self.pause_shortcut.setContext(Qt.ApplicationShortcut)
        self.pause_shortcut.activated.connect(self.toggle_pause)
        self.setCentralWidget(central)

    def _place_on_primary_screen(self) -> None:
        """Keep the full control bar visible on the shared demo desktop."""
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        available = screen.availableGeometry()
        margin = 32
        width = min(1500, max(self.minimumWidth(), available.width() - 2 * margin))
        height = min(900, max(self.minimumHeight(), available.height() - 2 * margin))
        self.resize(width, height)
        self.move(available.x() + margin, available.y() + margin)

    def _build_vtk_scene(self) -> None:
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(0.018, 0.027, 0.040)
        render_window = self.vtk_widget.GetRenderWindow()
        render_window.SetMultiSamples(0)
        render_window.SetPointSmoothing(False)
        render_window.SetLineSmoothing(False)
        render_window.AddRenderer(self.renderer)
        interactor = render_window.GetInteractor()
        interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
        interactor.AddObserver("StartInteractionEvent", self._manual_camera_interaction)
        interactor.AddObserver("MouseMoveEvent", self._vtk_cursor_move, 1.0)
        interactor.AddObserver("EnterEvent", self._vtk_cursor_enter, 1.0)
        interactor.AddObserver("LeaveEvent", self._vtk_cursor_leave, 1.0)

        self.map_mapper = vtk.vtkPolyDataMapper()
        self.map_mapper.SetColorModeToDirectScalars()
        self.map_mapper.SetScalarModeToUsePointData()
        self.map_actor = vtk.vtkActor()
        self.map_actor.SetMapper(self.map_mapper)
        self.map_actor.GetProperty().SetPointSize(1.0)
        self.map_actor.GetProperty().SetOpacity(1.0)
        self.renderer.AddActor(self.map_actor)

        self.live_mapper = vtk.vtkPolyDataMapper()
        self.live_mapper.ScalarVisibilityOff()
        self.live_actor = vtk.vtkActor()
        self.live_actor.SetMapper(self.live_mapper)
        self.live_actor.GetProperty().SetColor(1.0, 0.46, 0.12)
        self.live_actor.GetProperty().SetPointSize(2.0)
        self.renderer.AddActor(self.live_actor)

        self.path_mapper = vtk.vtkPolyDataMapper()
        self.path_mapper.ScalarVisibilityOff()
        self.path_actor = vtk.vtkActor()
        self.path_actor.SetMapper(self.path_mapper)
        self.path_actor.GetProperty().SetColor(1.0, 0.12, 0.82)
        self.path_actor.GetProperty().SetLineWidth(3.0)
        self.renderer.AddActor(self.path_actor)

        grid_mapper = vtk.vtkPolyDataMapper()
        grid_mapper.SetInputData(build_grid())
        grid_actor = vtk.vtkActor()
        grid_actor.SetMapper(grid_mapper)
        grid_actor.GetProperty().SetColor(0.12, 0.17, 0.22)
        grid_actor.GetProperty().SetOpacity(0.48)
        grid_actor.GetProperty().SetLineWidth(1.0)
        self.renderer.AddActor(grid_actor)

        self.pose_axes = vtk.vtkAxesActor()
        self.pose_axes.SetTotalLength(0.8, 0.8, 0.8)
        self.pose_axes.SetShaftTypeToCylinder()
        self.pose_axes.SetCylinderRadius(0.025)
        self.pose_axes.AxisLabelsOff()
        self.renderer.AddActor(self.pose_axes)

        # A software cursor in display coordinates is part of the OpenGL
        # framebuffer, so it stays visible in remote-desktop viewers and in
        # VTK screenshots.  The black outer stroke and cyan inner stroke keep
        # it legible over both dark space and bright point clouds.
        self.cursor_points = vtk.vtkPoints()
        self.cursor_points.SetNumberOfPoints(7)

        cursor_fill = vtk.vtkPolyData()
        cursor_fill.SetPoints(self.cursor_points)
        cursor_polygon = vtk.vtkPolygon()
        cursor_polygon.GetPointIds().SetNumberOfIds(7)
        for index in range(7):
            cursor_polygon.GetPointIds().SetId(index, index)
        cursor_polygons = vtk.vtkCellArray()
        cursor_polygons.InsertNextCell(cursor_polygon)
        cursor_fill.SetPolys(cursor_polygons)

        cursor_outline = vtk.vtkPolyData()
        cursor_outline.SetPoints(self.cursor_points)
        cursor_line = vtk.vtkPolyLine()
        cursor_line.GetPointIds().SetNumberOfIds(8)
        for index in range(7):
            cursor_line.GetPointIds().SetId(index, index)
        cursor_line.GetPointIds().SetId(7, 0)
        cursor_lines = vtk.vtkCellArray()
        cursor_lines.InsertNextCell(cursor_line)
        cursor_outline.SetLines(cursor_lines)

        outline_mapper = vtk.vtkPolyDataMapper2D()
        outline_mapper.SetInputData(cursor_outline)
        self.cursor_outline_actor = vtk.vtkActor2D()
        self.cursor_outline_actor.SetMapper(outline_mapper)
        self.cursor_outline_actor.GetProperty().SetColor(0.01, 0.02, 0.025)
        self.cursor_outline_actor.GetProperty().SetLineWidth(5.0)
        self.cursor_outline_actor.GetProperty().SetDisplayLocationToForeground()
        self.cursor_outline_actor.VisibilityOff()
        self.renderer.AddActor2D(self.cursor_outline_actor)

        fill_mapper = vtk.vtkPolyDataMapper2D()
        fill_mapper.SetInputData(cursor_fill)
        self.cursor_fill_actor = vtk.vtkActor2D()
        self.cursor_fill_actor.SetMapper(fill_mapper)
        self.cursor_fill_actor.GetProperty().SetColor(1.0, 1.0, 1.0)
        self.cursor_fill_actor.GetProperty().SetDisplayLocationToForeground()
        self.cursor_fill_actor.VisibilityOff()
        self.renderer.AddActor2D(self.cursor_fill_actor)

        accent_mapper = vtk.vtkPolyDataMapper2D()
        accent_mapper.SetInputData(cursor_outline)
        self.cursor_accent_actor = vtk.vtkActor2D()
        self.cursor_accent_actor.SetMapper(accent_mapper)
        self.cursor_accent_actor.GetProperty().SetColor(0.0, 0.84, 0.85)
        self.cursor_accent_actor.GetProperty().SetLineWidth(1.5)
        self.cursor_accent_actor.GetProperty().SetDisplayLocationToForeground()
        self.cursor_accent_actor.VisibilityOff()
        self.renderer.AddActor2D(self.cursor_accent_actor)

        corner_axes = vtk.vtkAxesActor()
        corner_axes.SetShaftTypeToCylinder()
        self.orientation_widget = vtk.vtkOrientationMarkerWidget()
        self.orientation_widget.SetOrientationMarker(corner_axes)
        self.orientation_widget.SetInteractor(interactor)
        self.orientation_widget.SetViewport(0.0, 0.0, 0.12, 0.18)
        self.orientation_widget.SetEnabled(1)
        self.orientation_widget.InteractiveOff()

        self.vtk_widget.Initialize()
        camera = self.renderer.GetActiveCamera()
        camera.SetViewUp(0.0, 0.0, 1.0)
        camera.SetPosition(16.0, -18.0, 12.0)
        camera.SetFocalPoint(0.0, 0.0, 0.0)
        camera.SetClippingRange(0.02, 500.0)
        render_window.Render()

    def _set_vtk_cursor(self, x: int, y: int, visible: bool) -> None:
        actors = (
            self.cursor_outline_actor,
            self.cursor_fill_actor,
            self.cursor_accent_actor,
        )
        if not visible:
            for actor in actors:
                actor.VisibilityOff()
            self.vtk_widget.GetRenderWindow().Render()
            return

        # VTK display coordinates use a bottom-left origin.  Keep the cursor
        # tip at the exact interaction position and extend the arrow down and
        # to the right, matching a normal desktop pointer.
        offsets = (
            (0.0, 0.0),
            (2.0, -24.0),
            (8.0, -18.0),
            (13.0, -29.0),
            (18.0, -26.0),
            (13.0, -16.0),
            (22.0, -16.0),
        )
        for index, (dx, dy) in enumerate(offsets):
            self.cursor_points.SetPoint(index, float(x) + dx, float(y) + dy, 0.0)
        self.cursor_points.Modified()
        for actor in actors:
            actor.VisibilityOn()
        self.vtk_widget.GetRenderWindow().Render()

    def _vtk_cursor_move(self, interactor: Any, _event: str) -> None:
        x, y = interactor.GetEventPosition()
        self._set_vtk_cursor(x, y, True)

    def _vtk_cursor_enter(self, interactor: Any, _event: str) -> None:
        x, y = interactor.GetEventPosition()
        self._set_vtk_cursor(x, y, True)

    def _vtk_cursor_leave(self, _interactor: Any, _event: str) -> None:
        self._set_vtk_cursor(0, 0, False)

    def _sync_vtk_cursor_from_qt(self) -> None:
        """Seed the software cursor when the pointer was already in the view."""
        local = self.vtk_widget.mapFromGlobal(QCursor.pos())
        visible = self.vtk_widget.rect().contains(local)
        if visible:
            pixel_ratio = float(self.vtk_widget.devicePixelRatioF())
            x = int(round(local.x() * pixel_ratio))
            y = int(round((self.vtk_widget.height() - local.y() - 1) * pixel_ratio))
            self._set_vtk_cursor(x, y, True)

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #0b1017; color: #e8eef5; }
            QFrame#panel, QFrame#sidePanel, QFrame#controls {
                background: #101722; border: 1px solid #263446; border-radius: 5px;
            }
            QLabel#panelTitle { color: #f2f6fb; font-size: 13px; font-weight: 700; }
            QLabel#panelSubtitle, QLabel#metricName { color: #7f91a6; font-size: 10px; }
            QLabel#camera { background: #05070a; color: #64758a; border: 0; }
            QFrame#metricCard { background: #151f2b; border: 1px solid #29384a; border-radius: 4px; }
            QLabel#metricValue { color: #37d7df; font-size: 16px; font-weight: 700; }
            QLabel#status { color: #ffbf3f; font-size: 11px; font-weight: 700; min-width: 110px; }
            QPushButton, QComboBox {
                background: #1d2936; border: 1px solid #35485d; border-radius: 4px;
                padding: 6px 10px; min-height: 20px;
            }
            QPushButton:hover, QComboBox:hover { border-color: #29d7e2; }
            QPushButton:pressed { background: #13232a; }
            QPushButton:disabled { color: #657486; border-color: #263341; }
            QSlider::groove:horizontal { height: 5px; background: #283543; border-radius: 2px; }
            QSlider::sub-page:horizontal { background: #27cbd5; border-radius: 2px; }
            QSlider::handle:horizontal {
                width: 12px; margin: -4px 0; background: #ffbf3f; border-radius: 6px;
            }
            QSplitter::handle { background: #0b1017; width: 7px; }
            """
        )

    def _locate_replay(self) -> Path:
        source_candidate = Path(__file__).resolve().parents[1] / "replay" / "run.py"
        if source_candidate.is_file():
            return source_candidate
        installed_candidate = Path(sys.argv[0]).resolve().with_name("fast_livo_replay")
        if installed_candidate.is_file():
            return installed_candidate
        raise FileNotFoundError("Cannot locate fast_livo_replay executable")

    def _replay_command(self) -> list[str]:
        command = [
            sys.executable,
            str(self._locate_replay()),
            "--input",
            str(self.args.bag),
            "--output",
            str(self.args.output),
            "--replay-rate",
            str(self.speed_box.currentData()),
        ]
        if self.args.config:
            command.extend(("--config", self.args.config))
        if self.args.camera_config:
            command.extend(("--camera-config", self.args.camera_config))
        return command

    def start_replay(self) -> None:
        if self.args.fast_result:
            if self.fast_source is not None and self.fast_source.is_alive():
                return
            self.node.reset_stream_state()
            self._reset_visual_state()
            self.fast_source = FastResultSource(self.args, self.node)
            self.fast_source.start()
            self.status_value.setText("LOADING RESULT")
            self.restart_button.setText("Restart")
            return
        if self.process is not None and self.process.poll() is None:
            return
        self.args.output.mkdir(parents=True, exist_ok=True)
        self.node.reset_stream_state()
        self._reset_visual_state()
        log_path = self.args.output / "interactive-launch.log"
        self.process_log = log_path.open("w", encoding="utf-8", errors="replace")
        self.process = subprocess.Popen(
            self._replay_command(),
            stdout=self.process_log,
            stderr=subprocess.STDOUT,
            text=True,
            preexec_fn=os.setsid,
        )
        self.status_value.setText("STARTING SLAM")
        self.restart_button.setText("Restart")

    def _request_stop(self) -> None:
        if self.fast_source is not None:
            self.fast_source.stop()
        if self.process is None or self.process.poll() is not None:
            return
        try:
            os.killpg(self.process.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        self.stop_requested_at = time.monotonic()

    def restart_replay(self) -> None:
        if self.args.fast_result:
            if self.fast_source is not None:
                self.fast_source.stop()
                self.fast_source.join(timeout=3.0)
                self.fast_source = None
            self.start_replay()
            return
        if self.process is None or self.process.poll() is not None:
            self.start_replay()
            return
        self.pending_restart = True
        self.restart_button.setText("Restarting…")
        self.status_value.setText("STOPPING")
        self._request_stop()

    def _poll_process(self) -> None:
        if self.fast_source is not None:
            snapshot = self.node.snapshot()
            self.status_value.setText(snapshot["control_message"])
            if self.fast_source.done_event.is_set():
                self.play_button.setEnabled(False)
            return
        if self.process is None:
            return
        exit_code = self.process.poll()
        if exit_code is None:
            if self.stop_requested_at and time.monotonic() - self.stop_requested_at > 12.0:
                try:
                    os.killpg(self.process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            return
        if self.process_log is not None:
            self.process_log.close()
            self.process_log = None
        self.process = None
        self.stop_requested_at = 0.0
        if self.pending_restart:
            self.pending_restart = False
            QTimer.singleShot(300, self.start_replay)
            return
        metrics_path = self.args.output / "metrics.json"
        if metrics_path.is_file():
            try:
                import json

                status = json.loads(metrics_path.read_text(encoding="utf-8")).get("status", "DONE")
            except Exception:
                status = "DONE"
            self.status_value.setText(status)
        else:
            self.status_value.setText("DONE" if exit_code == 0 else f"EXIT {exit_code}")
        self.play_button.setEnabled(False)

    def toggle_pause(self) -> None:
        if self.fast_source is not None:
            self.fast_source.toggle_pause()
            return
        snapshot = self.node.snapshot()
        self.node.enqueue_control("resume" if snapshot["paused"] else "pause")

    def change_rate(self, _index: int) -> None:
        rate = float(self.speed_box.currentData())
        if self.fast_source is not None:
            self.fast_source.set_rate(rate)
            return
        self.node.enqueue_control("set_rate", rate)

    def _reset_visual_state(self) -> None:
        self.last_cloud_revision = -1
        self.last_image_revision = -1
        self.last_odom_revision = -1
        self.map_points = np.empty((0, 3), dtype=np.float32)
        self.map_chunks.clear()
        self.auto_fit_camera = True
        self.camera_fit_center = None
        self.camera_fit_radius = 0.0
        self.map_mapper.SetInputData(point_polydata(self.map_points))
        self.live_mapper.SetInputData(point_polydata(self.map_points))
        self.path_mapper.SetInputData(line_polydata(self.map_points))
        self.camera_label.clear()
        self.camera_label.setText("WAITING FOR SYNCHRONIZED IMAGE")
        self.trajectory_widget.set_path(self.map_points)
        self.vtk_widget.GetRenderWindow().Render()

    def _adopt_map_future(self) -> bool:
        if self.map_future is None or not self.map_future.done():
            return False
        try:
            self.map_points = self.map_future.result()
            colors = height_colors(self.map_points)
            self.map_mapper.SetInputData(point_polydata(self.map_points, colors))
            self._maybe_auto_fit_camera()
        except Exception as error:
            self.status_value.setText(f"MAP ERROR: {error}")
            return False
        finally:
            self.map_future = None
        return True

    def _submit_map_update(self) -> None:
        if self.map_future is not None or not self.map_chunks:
            return
        now = time.monotonic()
        if now - self.last_map_submit < self.args.map_update_period:
            return
        chunks = self.map_chunks
        self.map_chunks = []
        base = self.map_points
        self.map_future = self.map_executor.submit(
            merge_map,
            base,
            chunks,
            self.args.map_voxel,
            self.args.max_map_points,
        )
        self.last_map_submit = now

    def _update_image(self, image: np.ndarray) -> None:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        qimage = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qimage).scaled(
            self.camera_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.camera_label.setPixmap(pixmap)

    def _update_pose(self, position: np.ndarray, rotation: np.ndarray) -> None:
        matrix = vtk.vtkMatrix4x4()
        for row in range(3):
            for column in range(3):
                matrix.SetElement(row, column, float(rotation[row, column]))
            matrix.SetElement(row, 3, float(position[row]))
        transform = vtk.vtkTransform()
        transform.SetMatrix(matrix)
        self.pose_axes.SetUserTransform(transform)

    def _update_from_ros(self) -> None:
        snapshot = self.node.snapshot()
        needs_render = self._adopt_map_future()
        if snapshot["cloud_revision"] != self.last_cloud_revision:
            self.last_cloud_revision = snapshot["cloud_revision"]
            cloud = snapshot["cloud"]
            if len(cloud):
                self.live_mapper.SetInputData(point_polydata(cloud))
                map_chunk = cloud
                if len(map_chunk) > self.args.map_points_per_scan:
                    step = math.ceil(len(map_chunk) / self.args.map_points_per_scan)
                    map_chunk = map_chunk[::step]
                self.map_chunks.append(np.ascontiguousarray(map_chunk))
                if len(self.map_chunks) > 40:
                    self.map_chunks = self.map_chunks[-40:]
                needs_render = True
        self._submit_map_update()

        if (
            snapshot["image_revision"] != self.last_image_revision
            and snapshot["image"] is not None
        ):
            self.last_image_revision = snapshot["image_revision"]
            self._update_image(snapshot["image"])

        if snapshot["odom_revision"] != self.last_odom_revision:
            self.last_odom_revision = snapshot["odom_revision"]
            path = snapshot["path"]
            self.path_mapper.SetInputData(line_polydata(path))
            self.trajectory_widget.set_path(path)
            self._update_pose(snapshot["position"], snapshot["rotation"])
            needs_render = True

        self.mileage_value.setText(f"{snapshot['total_distance']:.2f} m")
        self.return_value.setText(f"{snapshot['return_distance']:.3f} m")
        self.speed_value.setText(f"{snapshot['speed']:.2f} m/s")
        self.sensor_value.setText(
            f"{snapshot['cloud_hz']:.1f} / {snapshot['image_hz']:.1f} Hz"
        )
        elapsed_ns = max(0, min(self.args.bag_duration_ns, snapshot["clock_ns"] - self.args.bag_start_ns))
        progress = int(10_000 * elapsed_ns / max(1, self.args.bag_duration_ns))
        self.progress.setValue(progress)
        self.time_value.setText(
            f"{format_duration(elapsed_ns * 1e-9)} / "
            f"{format_duration(self.args.bag_duration_ns * 1e-9)}"
        )
        self.play_button.setEnabled(bool(snapshot["controls_available"]))
        self.play_button.setText("Resume" if snapshot["paused"] else "Pause")
        if self.fast_source is not None or (
            self.process is not None and self.process.poll() is None
        ):
            self.status_value.setText(snapshot["control_message"])
        if needs_render:
            self.vtk_widget.GetRenderWindow().Render()

    def _manual_camera_interaction(self, _caller: Any, _event: str) -> None:
        self.auto_fit_camera = False

    def _map_view_bounds(self) -> tuple[np.ndarray, float] | None:
        if not len(self.map_points):
            return None
        points = self.map_points
        if len(points) > 250_000:
            points = points[:: math.ceil(len(points) / 250_000)]
        # Frame the dense scene, not a few isolated long-range returns.
        low, high = np.percentile(points, (3.0, 97.0), axis=0)
        center = 0.5 * (low + high)
        radius = max(1.8, 0.50 * float(np.linalg.norm(high - low)))
        return center, radius

    def _fit_camera_to_map(self) -> None:
        bounds = self._map_view_bounds()
        if bounds is None:
            return
        center, radius = bounds
        direction = np.asarray((0.78, -1.0, 0.62), dtype=np.float64)
        direction /= np.linalg.norm(direction)
        view_angle = 34.0
        distance = 1.04 * radius / math.sin(math.radians(view_angle * 0.5))
        camera = self.renderer.GetActiveCamera()
        camera.ParallelProjectionOff()
        camera.SetViewAngle(view_angle)
        camera.SetFocalPoint(*center)
        camera.SetPosition(*(center + direction * distance))
        camera.SetViewUp(0.0, 0.0, 1.0)
        camera.OrthogonalizeViewUp()
        self.renderer.ResetCameraClippingRange()
        self.camera_fit_center = center
        self.camera_fit_radius = radius

    def _maybe_auto_fit_camera(self) -> None:
        if not self.auto_fit_camera:
            return
        bounds = self._map_view_bounds()
        if bounds is None:
            return
        center, radius = bounds
        center_shift = (
            math.inf
            if self.camera_fit_center is None
            else float(np.linalg.norm(center - self.camera_fit_center))
        )
        if (
            self.camera_fit_center is None
            or radius > 1.22 * self.camera_fit_radius
            or center_shift > 0.28 * max(self.camera_fit_radius, 1.0)
        ):
            self._fit_camera_to_map()

    def fit_map(self) -> None:
        self.auto_fit_camera = False
        self._fit_camera_to_map()
        self.vtk_widget.GetRenderWindow().Render()

    def set_3d_view(self) -> None:
        self.auto_fit_camera = False
        self._fit_camera_to_map()
        self.vtk_widget.GetRenderWindow().Render()

    def set_top_view(self) -> None:
        self.auto_fit_camera = False
        if len(self.map_points):
            center = np.median(self.map_points, axis=0)
            span = max(5.0, float(np.linalg.norm(np.ptp(self.map_points[:, :2], axis=0))))
        else:
            center = np.zeros(3)
            span = 20.0
        camera = self.renderer.GetActiveCamera()
        camera.ParallelProjectionOn()
        camera.SetFocalPoint(*center)
        camera.SetPosition(center[0], center[1], center[2] + span)
        camera.SetViewUp(0.0, 1.0, 0.0)
        camera.SetParallelScale(0.55 * span)
        self.renderer.ResetCameraClippingRange()
        self.vtk_widget.GetRenderWindow().Render()

    def save_screenshot(self) -> None:
        if not self.args.screenshot:
            return
        path = Path(self.args.screenshot).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        render_path = path.with_name(path.stem + "-3d" + path.suffix)
        window_filter = vtk.vtkWindowToImageFilter()
        window_filter.SetInput(self.vtk_widget.GetRenderWindow())
        window_filter.SetInputBufferTypeToRGB()
        window_filter.ReadFrontBufferOff()
        window_filter.Update()
        writer = vtk.vtkPNGWriter()
        writer.SetFileName(str(render_path))
        writer.SetInputConnection(window_filter.GetOutputPort())
        writer.Write()
        # QWidget.grab() cannot read a native OpenGL child's framebuffer on
        # every X11 compositor.  Composite the direct VTK capture into the Qt
        # window grab so screenshots match what is visible on screen.
        window_capture = self.grab()
        render_capture = QPixmap(str(render_path)).scaled(
            self.vtk_widget.size(), Qt.IgnoreAspectRatio, Qt.FastTransformation
        )
        painter = QPainter(window_capture)
        painter.drawPixmap(self.vtk_widget.mapTo(self, QPoint(0, 0)), render_capture)
        painter.end()
        ui_saved = window_capture.save(str(path))
        if ui_saved and render_path.is_file():
            self.status_value.setText(f"SAVED {path.name}")
        else:
            self.status_value.setText("SCREENSHOT FAILED")
        if self.args.exit_after_screenshot:
            QApplication.instance().quit()

    def closeEvent(self, event: Any) -> None:
        self._request_stop()
        self.update_timer.stop()
        self.process_timer.stop()
        self.map_executor.shutdown(wait=False, cancel_futures=True)
        event.accept()

    def shutdown_replay(self) -> None:
        """Stop the complete replay process group before the viewer exits."""
        self._request_stop()
        if self.fast_source is not None:
            self.fast_source.join(timeout=5.0)
            self.fast_source = None
        if self.process is None:
            return
        try:
            self.process.wait(timeout=15.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.process.wait(timeout=3.0)
        if self.process_log is not None:
            self.process_log.close()
            self.process_log = None
        self.process = None


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", help="ROS 2 bag directory to replay")
    parser.add_argument("--output", help="Replay evidence directory")
    parser.add_argument("--config", default="", help="FAST-LIVO2 mapping YAML")
    parser.add_argument("--camera-config", default="", help="Camera calibration YAML")
    parser.add_argument("--replay-rate", type=float, default=0.5)
    parser.add_argument("--cloud-topic", default="/cloud_registered")
    parser.add_argument("--image-topic", default="/rgb_img")
    parser.add_argument("--odom-topic", default="/aft_mapped_to_init")
    parser.add_argument("--lidar-topic", default="/rslidar_points")
    parser.add_argument("--raw-image-topic", default="/orbbec/left_ir/image_raw")
    parser.add_argument(
        "--fast-result",
        help="Play an existing validated result at presentation speed instead of rerunning SLAM",
    )
    parser.add_argument(
        "--fast-points",
        type=int,
        default=65_000,
        help="Maximum raw LiDAR points transformed per fast-result frame",
    )
    parser.add_argument(
        "--fast-map-points",
        type=int,
        default=12_000,
        help="Map samples retained from each accelerated display frame",
    )
    parser.add_argument("--live-points", type=int, default=140_000)
    parser.add_argument("--map-points-per-scan", type=int, default=45_000)
    parser.add_argument("--max-map-points", type=int, default=1_400_000)
    parser.add_argument("--map-voxel", type=float, default=0.055)
    parser.add_argument("--map-update-period", type=float, default=0.7)
    parser.add_argument("--attach", action="store_true", help="Only view existing ROS topics")
    parser.add_argument(
        "--start-paused",
        action="store_true",
        help="Open a fast-result presentation at its first frame and wait for Resume",
    )
    parser.add_argument("--screenshot", help="Save a full-window PNG after startup")
    parser.add_argument("--screenshot-after", type=float, default=5.0)
    parser.add_argument("--exit-after-screenshot", action="store_true")
    args = parser.parse_args(argv)
    args.bag = Path(args.bag).expanduser().resolve()
    if not (args.bag / "metadata.yaml").is_file():
        parser.error(f"not a ROS 2 bag directory: {args.bag}")
    if args.replay_rate <= 0.0:
        parser.error("--replay-rate must be positive")
    if min(
        args.live_points,
        args.map_points_per_scan,
        args.max_map_points,
        args.fast_points,
        args.fast_map_points,
    ) <= 0:
        parser.error("point limits must be positive")
    if args.map_voxel <= 0.0 or args.map_update_period <= 0.0:
        parser.error("map voxel and update period must be positive")
    if args.screenshot_after <= 0.0:
        parser.error("--screenshot-after must be positive")
    args.bag_start_ns, args.bag_duration_ns = load_bag_timing(args.bag)
    args.fast_result = (
        Path(args.fast_result).expanduser().resolve() if args.fast_result else None
    )
    if args.fast_result and args.attach:
        parser.error("--fast-result and --attach are mutually exclusive")
    if args.fast_result and not (
        (args.fast_result / "metadata.yaml").is_file()
        or (args.fast_result / "odom" / "metadata.yaml").is_file()
    ):
        parser.error(f"validated result has no odometry bag: {args.fast_result}")
    if args.fast_result:
        args.map_points_per_scan = min(args.map_points_per_scan, args.fast_map_points)
        args.max_map_points = min(args.max_map_points, 900_000)
        args.map_voxel = max(args.map_voxel, 0.065)
    args.output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else Path.home() / "fast-livo-workspace" / "replay-results" / "interactive" / args.bag.name
    )
    return args


def main() -> int:
    args = parse_args(sys.argv[1:])
    rclpy.init(args=[])
    node = ReplayDataNode(args)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    ros_thread = threading.Thread(target=executor.spin, name="replay-ros", daemon=True)
    ros_thread.start()
    exit_code = 1
    window: NativeReplayWindow | None = None
    try:
        application = QApplication([sys.argv[0]])
        application.setApplicationName("FAST-LIVO2 Native Replay")
        window = NativeReplayWindow(args, node)
        window.show()
        exit_code = application.exec_()
    finally:
        if window is not None:
            window.shutdown_replay()
        executor.shutdown(timeout_sec=3.0)
        ros_thread.join(timeout=3.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return int(exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
