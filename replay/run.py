#!/usr/bin/env python3
"""Run FAST-LIVO2 against recorded ROS 2 bags and save replay evidence."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import heapq
import json
import math
import os
import re
import shlex
import shutil
import signal
import sqlite3
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


DEFAULT_LIDAR_TOPIC = "/rslidar_points"
DEFAULT_IMU_TOPIC = "/rslidar_imu_data"
DEFAULT_IMAGE_TOPIC = "/orbbec/left_ir/image_raw"
DEFAULT_ODOM_TOPIC = "/aft_mapped_to_init"
DEFAULT_REGISTERED_CLOUD_TOPIC = "/cloud_registered"
DEFAULT_LAUNCH = "fast_livo replay_fairy_orbbec.launch.py"
GENERATED_OUTPUTS = (
    "input_info.txt",
    "input_delivery.json",
    "manifest.json",
    "metrics.json",
    "replay_qos.yaml",
    "report.md",
    "logs",
    "odom",
)


def expand_path(value: str | Path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(value)))).resolve()


def console(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def discover_bags(input_path: Path) -> list[Path]:
    if (input_path / "metadata.yaml").is_file():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    bags = sorted(path for path in input_path.iterdir() if (path / "metadata.yaml").is_file())
    if bags:
        return bags
    raise FileNotFoundError(
        f"No ROS 2 bag metadata.yaml found in {input_path} or its immediate child directories"
    )


def load_metadata(bag_path: Path) -> dict[str, Any]:
    metadata_path = bag_path / "metadata.yaml"
    with metadata_path.open(encoding="utf-8") as metadata_file:
        document = yaml.safe_load(metadata_file)
    try:
        return document["rosbag2_bagfile_information"]
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid rosbag metadata: {metadata_path}") from error


def topic_metadata(metadata: dict[str, Any]) -> dict[str, dict[str, Any]]:
    topics: dict[str, dict[str, Any]] = {}
    for entry in metadata.get("topics_with_message_count", []):
        topic = entry.get("topic_metadata", {})
        name = topic.get("name")
        if name:
            topics[str(name)] = {
                "type": topic.get("type"),
                "message_count": entry.get("message_count", 0),
            }
    return topics


def validate_sensor_contract(
    bag_path: Path,
    metadata: dict[str, Any],
    lidar_topic: str,
    imu_topic: str,
    image_topic: str,
) -> dict[str, dict[str, Any]]:
    topics = topic_metadata(metadata)
    required = {
        lidar_topic: "sensor_msgs/msg/PointCloud2",
        imu_topic: "sensor_msgs/msg/Imu",
        image_topic: "sensor_msgs/msg/Image",
    }
    for name, expected_type in required.items():
        actual_type = topics.get(name, {}).get("type")
        if actual_type != expected_type:
            raise ValueError(
                f"{bag_path} does not provide {name} as {expected_type}; found {actual_type!r}"
            )
    return topics


def find_workspace_setup() -> Path:
    override = os.environ.get("FAST_LIVO_WORKSPACE_SETUP")
    if override:
        return expand_path(override)

    script_path = Path(__file__).resolve()
    candidates = [Path.cwd(), *Path.cwd().parents, *script_path.parents]
    for candidate in candidates:
        direct = candidate / "setup.bash" if candidate.name == "install" else candidate / "install" / "setup.bash"
        if direct.is_file():
            return direct
    return Path("~/fast-livo-workspace/install/setup.bash").expanduser()


def source_prefix(ros_setup: Path, workspace_setup: Path) -> str:
    if not ros_setup.is_file():
        raise FileNotFoundError(f"ROS setup file not found: {ros_setup}")
    if not workspace_setup.is_file():
        raise FileNotFoundError(
            f"Workspace setup file not found: {workspace_setup}. Build FAST-LIVO2 first, then source it."
        )
    return f"source {shlex.quote(str(ros_setup))} && source {shlex.quote(str(workspace_setup))}"


def sourced_command(prefix: str, argv: list[str]) -> str:
    return f"{prefix} && exec {shlex.join(argv)}"


def run_sourced(prefix: str, argv: list[str], timeout: float = 30.0) -> str:
    result = subprocess.run(
        ["bash", "-lc", sourced_command(prefix, argv)],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Command failed ({result.returncode}): {shlex.join(argv)}\n{result.stdout}")
    return result.stdout


def run_sourced_optional(
    prefix: str,
    argv: list[str],
    timeout: float = 30.0,
) -> tuple[int, str]:
    result = subprocess.run(
        ["bash", "-lc", sourced_command(prefix, argv)],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
    return result.returncode, result.stdout


def start_sourced(prefix: str, argv: list[str], log_path: Path) -> subprocess.Popen[Any]:
    log_file = log_path.open("w", encoding="utf-8", errors="replace")
    return subprocess.Popen(
        ["bash", "-lc", sourced_command(prefix, argv)],
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
        preexec_fn=os.setsid,
    )


def terminate_process(process: subprocess.Popen[Any] | None, timeout: float = 10.0) -> int | None:
    if process is None or process.poll() is not None:
        return None if process is None else process.returncode
    try:
        os.killpg(process.pid, signal.SIGINT)
        return process.wait(timeout=timeout)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        pass
    try:
        os.killpg(process.pid, signal.SIGTERM)
        return process.wait(timeout=3.0)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return process.wait(timeout=3.0)


def acquire_lock(timeout_s: float = 600.0) -> Any:
    lock_path = Path("/tmp/fast_livo_replay.lock")
    lock_file = lock_path.open("w", encoding="utf-8")
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock_file.seek(0)
            lock_file.truncate()
            lock_file.write(f"pid={os.getpid()} cwd={Path.cwd()}\n")
            lock_file.flush()
            return lock_file
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for exclusive replay lock: {lock_path}")
            time.sleep(0.25)


def cleanup_old_processes() -> None:
    for pattern in (
        "[r]slidar_sdk_node",
        "[f]astlivo_mapping",
        "[p]arameter_blackboard",
        "[r]os2 bag play",
        "[r]os2 bag record",
        "[f]ast_livo_replay.*__play_deterministic",
    ):
        subprocess.run(["pkill", "-f", pattern], check=False, stdout=subprocess.DEVNULL)


def prepare_output_dir(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in GENERATED_OUTPUTS:
        path = output_dir / name
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
    (output_dir / "logs").mkdir()


def parse_count(topic_info: str, label: str) -> int:
    match = re.search(rf"^{re.escape(label)} count:\s+(\d+)\s*$", topic_info, re.MULTILINE)
    return int(match.group(1)) if match else 0


def wait_for_frontend(
    prefix: str,
    frontend: subprocess.Popen[Any],
    topics: list[str],
    timeout_s: float,
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if frontend.poll() is not None:
            raise RuntimeError(f"FAST-LIVO launch stopped during startup (exit {frontend.returncode})")
        nodes = run_sourced(prefix, ["ros2", "node", "list"], timeout=10.0)
        if "/laserMapping" in nodes and "/parameter_blackboard" in nodes:
            subscriptions_ready = True
            for topic in topics:
                return_code, info = run_sourced_optional(
                    prefix,
                    ["ros2", "topic", "info", topic],
                    timeout=10.0,
                )
                subscriptions_ready &= return_code == 0 and parse_count(info, "Subscription") >= 1
            if subscriptions_ready:
                return
        time.sleep(0.25)
    raise TimeoutError("FAST-LIVO did not subscribe to every replay input topic before timeout")


def wait_for_recorder(prefix: str, topic: str, process: subprocess.Popen[Any], timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"Replay-result recorder stopped during startup (exit {process.returncode})"
            )
        return_code, info = run_sourced_optional(
            prefix,
            ["ros2", "topic", "info", topic],
            timeout=10.0,
        )
        if return_code == 0 and parse_count(info, "Subscription") >= 1:
            return
        time.sleep(0.25)
    raise TimeoutError(
        f"Replay-result recorder did not subscribe to {topic} before timeout"
    )


def wait_for_service(
    prefix: str,
    service: str,
    process: subprocess.Popen[Any],
    timeout_s: float,
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Replay player stopped during startup (exit {process.returncode})")
        services = run_sourced(prefix, ["ros2", "service", "list"], timeout=10.0)
        if service in services.splitlines():
            return
        time.sleep(0.25)
    raise TimeoutError(f"Replay player service did not appear: {service}")


def play_deterministic_bag(args: argparse.Namespace) -> int:
    """Publish one bag in a stable total order and audit DDS delivery."""
    import rclpy
    import rosbag2_py
    from rclpy.duration import Duration
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.serialization import deserialize_message
    from rosbag2_interfaces.srv import Resume
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import Image, Imu, PointCloud2

    if not math.isfinite(args.replay_rate) or args.replay_rate <= 0.0:
        raise ValueError("--replay-rate must be positive")

    message_types = {
        args.lidar_topic: PointCloud2,
        args.imu_topic: Imu,
        args.image_topic: Image,
    }
    metadata_text = (expand_path(args.bag) / "metadata.yaml").read_text(encoding="utf-8")
    reader_type = (
        rosbag2_py.SequentialCompressionReader
        if "compression_mode: MESSAGE" in metadata_text
        else rosbag2_py.SequentialReader
    )
    reader = reader_type()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(expand_path(args.bag)), storage_id="sqlite3"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    reader.set_filter(rosbag2_py.StorageFilter(topics=sorted(message_types)))

    queued: list[tuple[int, int, int, str, bytes]] = []
    source_sequence = 0

    def enqueue_next() -> None:
        nonlocal source_sequence
        while reader.has_next():
            topic, serialized, timestamp_ns = reader.read_next()
            if topic not in message_types:
                continue
            # Define one total order for tied storage timestamps.  IMU is made
            # available before LiDAR, and LiDAR before the image boundary.
            topic_order = {
                args.imu_topic: 0,
                args.lidar_topic: 1,
                args.image_topic: 2,
            }[topic]
            heapq.heappush(
                queued,
                (int(timestamp_ns), topic_order, source_sequence, topic, serialized),
            )
            source_sequence += 1
            return

    enqueue_next()
    if not queued:
        raise RuntimeError("No replay input messages found")

    first_timestamp_ns = queued[0][0]
    input_qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=50_000,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.VOLATILE,
    )
    clock_qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.VOLATILE,
    )

    rclpy.init()
    node = rclpy.create_node(args.node_name)
    audit_node = rclpy.create_node(f"{args.node_name}_audit")
    publishers = {
        topic: node.create_publisher(message_type, topic, input_qos)
        for topic, message_type in message_types.items()
    }
    clock_publisher = node.create_publisher(Clock, "/clock", clock_qos)

    published_counts = {topic: 0 for topic in message_types}
    delivered_counts = {topic: 0 for topic in message_types}
    published_hashes = {topic: hashlib.sha256() for topic in message_types}
    delivered_hashes = {topic: hashlib.sha256() for topic in message_types}
    published_order_hash = hashlib.sha256()
    delivered_order_hash = hashlib.sha256()
    resume_requested = False

    def stamp_ns(message: Any) -> int:
        return int(message.header.stamp.sec) * 1_000_000_000 + int(message.header.stamp.nanosec)

    def update_semantic_hash(digest: Any, message: Any) -> None:
        """Hash ROS fields without non-semantic CDR alignment padding."""
        header = [stamp_ns(message), message.header.frame_id]
        binary_data = b""
        if isinstance(message, PointCloud2):
            metadata = header + [
                message.height,
                message.width,
                [
                    [field.name, field.offset, field.datatype, field.count]
                    for field in message.fields
                ],
                message.is_bigendian,
                message.point_step,
                message.row_step,
                message.is_dense,
            ]
            binary_data = bytes(message.data)
        elif isinstance(message, Image):
            metadata = header + [
                message.height,
                message.width,
                message.encoding,
                message.is_bigendian,
                message.step,
            ]
            binary_data = bytes(message.data)
        elif isinstance(message, Imu):
            metadata = header + [
                [message.orientation.x, message.orientation.y, message.orientation.z, message.orientation.w],
                list(message.orientation_covariance),
                [message.angular_velocity.x, message.angular_velocity.y, message.angular_velocity.z],
                list(message.angular_velocity_covariance),
                [message.linear_acceleration.x, message.linear_acceleration.y, message.linear_acceleration.z],
                list(message.linear_acceleration_covariance),
            ]
        else:
            raise TypeError(f"Unsupported replay message: {type(message)!r}")
        metadata_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
        digest.update(len(metadata_bytes).to_bytes(8, "little"))
        digest.update(metadata_bytes)
        digest.update(len(binary_data).to_bytes(8, "little"))
        digest.update(binary_data)

    def audit_callback(topic: str, message: Any) -> None:
        delivered_counts[topic] += 1
        update_semantic_hash(delivered_hashes[topic], message)
        delivered_order_hash.update(topic.encode("utf-8") + b"\0")
        delivered_order_hash.update(stamp_ns(message).to_bytes(8, "little", signed=True))

    audit_subscriptions = [
        audit_node.create_subscription(
            message_type,
            topic,
            lambda message, topic=topic: audit_callback(topic, message),
            input_qos,
        )
        for topic, message_type in message_types.items()
    ]
    audit_executor = SingleThreadedExecutor()
    audit_executor.add_node(audit_node)
    audit_thread = threading.Thread(target=audit_executor.spin, daemon=True)
    audit_thread.start()

    def request_resume(_request: Resume.Request, response: Resume.Response) -> Resume.Response:
        nonlocal resume_requested
        resume_requested = True
        return response

    resume_service = node.create_service(Resume, "~/resume", request_resume)

    def publish_clock(timestamp_ns: int) -> None:
        clock = Clock()
        clock.clock.sec = timestamp_ns // 1_000_000_000
        clock.clock.nanosec = timestamp_ns % 1_000_000_000
        clock_publisher.publish(clock)

    exit_code = 1
    try:
        match_deadline: float | None = None
        playback_start: float | None = None
        next_clock_publish = 0.0
        clock_period = 0.01
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.001)
            now = time.monotonic()
            if not resume_requested:
                continue

            if playback_start is None:
                if match_deadline is None:
                    match_deadline = now + args.match_timeout
                subscription_counts = {
                    topic: publisher.get_subscription_count()
                    for topic, publisher in publishers.items()
                }
                # One subscription is the player's own delivery auditor; a
                # second one proves that the frontend has matched.
                if all(count >= 2 for count in subscription_counts.values()):
                    playback_start = now
                    next_clock_publish = now
                    publish_clock(first_timestamp_ns)
                    node.get_logger().info(
                        "Deterministic playback started with matched subscriptions: "
                        + ", ".join(
                            f"{topic}={count}" for topic, count in subscription_counts.items()
                        )
                    )
                elif now >= match_deadline:
                    node.get_logger().error(
                        "Timed out waiting for frontend subscriptions: "
                        + ", ".join(
                            f"{topic}={count}" for topic, count in subscription_counts.items()
                        )
                    )
                    return 1
                continue

            elapsed_ns = int((now - playback_start) * args.replay_rate * 1_000_000_000)
            simulated_timestamp_ns = first_timestamp_ns + elapsed_ns
            if now >= next_clock_publish:
                publish_clock(simulated_timestamp_ns)
                next_clock_publish = now + clock_period

            while queued and queued[0][0] <= simulated_timestamp_ns:
                timestamp_ns, _topic_order, sequence, topic, serialized = heapq.heappop(queued)
                message = deserialize_message(serialized, message_types[topic])
                publishers[topic].publish(message)
                published_counts[topic] += 1
                update_semantic_hash(published_hashes[topic], message)
                published_order_hash.update(timestamp_ns.to_bytes(8, "little", signed=True))
                published_order_hash.update(sequence.to_bytes(8, "little"))
                published_order_hash.update(topic.encode("utf-8") + b"\0")
                published_order_hash.update(stamp_ns(message).to_bytes(8, "little", signed=True))
                enqueue_next()

            if not queued:
                publish_clock(simulated_timestamp_ns)
                for publisher in publishers.values():
                    publisher.wait_for_all_acked(Duration(seconds=30.0))
                audit_deadline = time.monotonic() + args.audit_timeout
                while delivered_counts != published_counts and time.monotonic() < audit_deadline:
                    time.sleep(0.01)
                exit_code = 0 if delivered_counts == published_counts else 2
                break

            next_message_time = (
                playback_start
                + (queued[0][0] - first_timestamp_ns) / 1_000_000_000 / args.replay_rate
            )
            time.sleep(max(0.0, min(clock_period, next_message_time - time.monotonic())))
    except KeyboardInterrupt:
        exit_code = 130
    finally:
        published_hash_values = {
            topic: digest.hexdigest() for topic, digest in published_hashes.items()
        }
        delivered_hash_values = {
            topic: digest.hexdigest() for topic, digest in delivered_hashes.items()
        }
        if exit_code == 0 and published_hash_values != delivered_hash_values:
            exit_code = 3
        result = {
            "status": "PASS" if exit_code == 0 else "FAILED",
            "published_message_counts": published_counts,
            "delivered_message_counts": delivered_counts,
            "published_topic_hashes": published_hash_values,
            "delivered_topic_hashes": delivered_hash_values,
            "published_order_hash": published_order_hash.hexdigest(),
            "delivered_order_hash": delivered_order_hash.hexdigest(),
        }
        expand_path(args.result).write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        node.get_logger().info(
            f"Deterministic playback complete: status={result['status']}, "
            f"published={published_counts}, delivered={delivered_counts}"
        )
        # Keep these alive until node teardown.
        _ = audit_subscriptions
        resume_service.destroy()
        audit_executor.shutdown(timeout_sec=5.0)
        audit_thread.join(timeout=5.0)
        audit_node.destroy_node()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return exit_code


def wait_for_topic_drain(
    prefix: str,
    topic: str,
    silence_s: float,
    timeout_s: float,
) -> float:
    start = time.monotonic()
    deadline = start + timeout_s
    silent_probes = 0
    while time.monotonic() < deadline:
        try:
            result = subprocess.run(
                [
                    "bash",
                    "-lc",
                    sourced_command(
                        prefix,
                        ["ros2", "topic", "echo", "--once", "--no-arr", topic],
                    ),
                ],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=silence_s,
            )
        except subprocess.TimeoutExpired:
            silent_probes += 1
            if silent_probes >= 2:
                break
            continue
        if result.returncode == 0:
            silent_probes = 0
        else:
            time.sleep(0.5)
    return time.monotonic() - start


def select_qos_overrides(
    bag_path: Path,
    output_dir: Path,
    value: str | None,
    lidar_topic: str,
    imu_topic: str,
    image_topic: str,
) -> Path:
    if value:
        path = expand_path(value)
        if not path.is_file():
            raise FileNotFoundError(f"QoS override file not found: {path}")
        return path
    auto_path = bag_path / "rosbag_qos.yaml"
    if auto_path.is_file():
        return auto_path

    generated_path = output_dir / "replay_qos.yaml"
    profiles = {
        lidar_topic: {
            "history": "keep_last",
            "depth": 100,
            "reliability": "reliable",
            "durability": "volatile",
        },
        imu_topic: {
            "history": "keep_last",
            "depth": 200,
            "reliability": "reliable",
            "durability": "volatile",
        },
        image_topic: {
            "history": "keep_last",
            "depth": 30,
            "reliability": "reliable",
            "durability": "volatile",
        },
    }
    generated_path.write_text(
        yaml.safe_dump(profiles, sort_keys=False),
        encoding="utf-8",
    )
    return generated_path


def recorded_metrics(
    odom_dir: Path,
    odom_topic: str,
    registered_cloud_topic: str,
) -> dict[str, Any]:
    if not (odom_dir / "metadata.yaml").is_file():
        return {
            "odom_message_count": 0,
            "odom_duration_s": 0.0,
            "odom_sequence_hash": None,
            "odom_serialized_hash": None,
            "odom_header_stamp_hash": None,
            "registered_cloud_message_count": 0,
            "registered_cloud_header_stamp_hash": None,
        }
    metadata = load_metadata(odom_dir)
    odom = topic_metadata(metadata).get(odom_topic, {})
    registered_cloud = topic_metadata(metadata).get(registered_cloud_topic, {})
    duration_ns = metadata.get("duration", {}).get("nanoseconds", 0)
    return {
        "odom_message_count": int(odom.get("message_count", 0)),
        "odom_duration_s": round(float(duration_ns) / 1_000_000_000.0, 6),
        "odom_sequence_hash": odometry_state_hash(odom_dir, odom_topic),
        "odom_serialized_hash": serialized_topic_hash(odom_dir, metadata, odom_topic),
        "odom_header_stamp_hash": header_stamp_sequence_hash(
            odom_dir, metadata, odom_topic
        ),
        "registered_cloud_message_count": int(
            registered_cloud.get("message_count", 0)
        ),
        "registered_cloud_header_stamp_hash": header_stamp_sequence_hash(
            odom_dir, metadata, registered_cloud_topic
        ),
    }


def odometry_state_hash(bag_path: Path, topic_name: str) -> str | None:
    import rosbag2_py
    from nav_msgs.msg import Odometry
    from rclpy.serialization import deserialize_message

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_path), storage_id="sqlite3"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic_name]))
    digest = hashlib.sha256()
    message_count = 0
    while reader.has_next():
        topic, serialized_message, _storage_timestamp = reader.read_next()
        if topic != topic_name:
            continue
        message = deserialize_message(serialized_message, Odometry)
        position = message.pose.pose.position
        orientation = message.pose.pose.orientation
        linear = message.twist.twist.linear
        angular = message.twist.twist.angular
        values = [
            position.x,
            position.y,
            position.z,
            orientation.x,
            orientation.y,
            orientation.z,
            orientation.w,
            *message.pose.covariance,
            linear.x,
            linear.y,
            linear.z,
            angular.x,
            angular.y,
            angular.z,
            *message.twist.covariance,
        ]
        digest.update(struct.pack(f"<{len(values)}d", *values))
        message_count += 1
    return digest.hexdigest() if message_count else None


def serialized_topic_hash(
    bag_path: Path,
    metadata: dict[str, Any],
    topic_name: str,
) -> str | None:
    relative_paths = metadata.get("relative_file_paths", [])
    if not relative_paths:
        relative_paths = [entry["path"] for entry in metadata.get("files", [])]

    digest = hashlib.sha256()
    message_count = 0
    for relative_path in relative_paths:
        database_path = bag_path / relative_path
        with sqlite3.connect(database_path) as connection:
            topic_rows = connection.execute(
                "SELECT id FROM topics WHERE name = ? ORDER BY id",
                (topic_name,),
            ).fetchall()
            if not topic_rows:
                continue
            topic_ids = [row[0] for row in topic_rows]
            placeholders = ",".join("?" for _ in topic_ids)
            query = (
                "SELECT data FROM messages "
                f"WHERE topic_id IN ({placeholders}) ORDER BY timestamp, id"
            )
            for (serialized_message,) in connection.execute(query, topic_ids):
                digest.update(len(serialized_message).to_bytes(8, byteorder="little"))
                digest.update(serialized_message)
                message_count += 1
    return digest.hexdigest() if message_count else None


def serialized_header_stamp_ns(serialized_message: bytes) -> int:
    """Read a leading std_msgs/Header timestamp from a CDR message."""
    if len(serialized_message) < 12:
        raise ValueError("Serialized ROS message is too short for a Header")
    encapsulation = bytes(serialized_message[:2])
    if encapsulation == b"\x00\x01":
        byte_order = "<"
    elif encapsulation == b"\x00\x00":
        byte_order = ">"
    else:
        raise ValueError(f"Unsupported CDR encapsulation: {encapsulation.hex()}")
    seconds, nanoseconds = struct.unpack_from(
        byte_order + "iI", serialized_message, 4
    )
    if nanoseconds >= 1_000_000_000:
        raise ValueError(f"Invalid Header nanoseconds field: {nanoseconds}")
    return int(seconds) * 1_000_000_000 + int(nanoseconds)


def header_stamp_sequence_hash(
    bag_path: Path,
    metadata: dict[str, Any],
    topic_name: str,
) -> str | None:
    """Hash one topic's Header timestamp sequence in recorded order."""
    relative_paths = metadata.get("relative_file_paths", [])
    if not relative_paths:
        relative_paths = [entry["path"] for entry in metadata.get("files", [])]

    digest = hashlib.sha256()
    message_count = 0
    for relative_path in relative_paths:
        database_path = bag_path / relative_path
        with sqlite3.connect(database_path) as connection:
            topic_rows = connection.execute(
                "SELECT id FROM topics WHERE name = ? ORDER BY id",
                (topic_name,),
            ).fetchall()
            if not topic_rows:
                continue
            topic_ids = [row[0] for row in topic_rows]
            placeholders = ",".join("?" for _ in topic_ids)
            query = (
                "SELECT substr(data, 1, 12) FROM messages "
                f"WHERE topic_id IN ({placeholders}) ORDER BY timestamp, id"
            )
            for (serialized_message,) in connection.execute(query, topic_ids):
                timestamp_ns = serialized_header_stamp_ns(serialized_message)
                digest.update(struct.pack("<q", timestamp_ns))
                message_count += 1
    return digest.hexdigest() if message_count else None


def write_report(output_dir: Path, manifest: dict[str, Any], metrics: dict[str, Any]) -> None:
    status = metrics["status"]
    lines = [
        "# FAST-LIVO2 Replay Report",
        "",
        f"Status: **{status}**",
        "",
        "## Input",
        "",
        f"- Bag: `{manifest['bag']}`",
        f"- LiDAR topic: `{manifest['lidar_topic']}`",
        f"- IMU topic: `{manifest['imu_topic']}`",
        f"- Image topic: `{manifest['image_topic']}`",
        f"- Odometry topic: `{manifest['odom_topic']}`",
        f"- QoS overrides: `{manifest['qos_overrides'] or 'none'}`",
        "",
        "## Results",
        "",
        f"- Input LiDAR messages: {metrics['input_lidar_message_count']}",
        f"- Input delivery audit: {metrics['input_delivery_status']}",
        f"- Published input order hash: `{metrics['input_published_order_hash'] or 'none'}`",
        f"- Delivered input order hash: `{metrics['input_delivered_order_hash'] or 'none'}`",
        f"- Recorded odometry messages: {metrics['odom_message_count']}",
        f"- Recorded registered-cloud messages: {metrics['registered_cloud_message_count']}",
        f"- Registered cloud / odometry exact timestamp match: {metrics['registered_cloud_matches_odometry']}",
        f"- Odometry sequence hash: `{metrics['odom_sequence_hash'] or 'none'}`",
        f"- Minimum coverage: {manifest['minimum_coverage']:.3f}",
        f"- Odometry / LiDAR coverage: {metrics['odom_coverage_ratio']:.3f}",
        f"- Bag player exit code: {metrics['play_exit_code']}",
        "",
        "The recorded odometry bag is in `odom/`; process logs are in `logs/`.",
    ]
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def replay_bag(args: argparse.Namespace, prefix: str, bag_path: Path, output_dir: Path) -> dict[str, Any]:
    prepare_output_dir(output_dir)
    metadata = load_metadata(bag_path)
    topics = validate_sensor_contract(
        bag_path, metadata, args.lidar_topic, args.imu_topic, args.image_topic
    )
    qos_overrides = select_qos_overrides(
        bag_path,
        output_dir,
        args.qos_overrides,
        args.lidar_topic,
        args.imu_topic,
        args.image_topic,
    )
    (output_dir / "input_info.txt").write_text(
        run_sourced(prefix, ["ros2", "bag", "info", str(bag_path)]), encoding="utf-8"
    )

    logs_dir = output_dir / "logs"
    odom_dir = output_dir / "odom"
    frontend_args = ["ros2", "launch", *shlex.split(args.frontend_launch)]
    frontend_args.extend([
        f"params_file:={expand_path(args.config)}",
        f"camera_params_file:={expand_path(args.camera_config)}",
    ])
    frontend = start_sourced(prefix, frontend_args, logs_dir / "frontend.log")
    recorder: subprocess.Popen[Any] | None = None
    player: subprocess.Popen[Any] | None = None
    play_exit_code: int | None = None
    frontend_exit_code: int | None = None
    drain_wait_s = 0.0
    try:
        console(f"Waiting for FAST-LIVO subscriptions: {bag_path.name}")
        wait_for_frontend(
            prefix,
            frontend,
            [args.lidar_topic, args.imu_topic, args.image_topic],
            args.startup_timeout,
        )
        record_topics = [args.odom_topic]
        if args.record_visual_cloud:
            record_topics.append(args.registered_cloud_topic)
        recorder = start_sourced(
            prefix,
            ["ros2", "bag", "record", *record_topics, "-o", str(odom_dir)],
            logs_dir / "record_odom.log",
        )
        wait_for_recorder(prefix, args.odom_topic, recorder, args.startup_timeout)
        if args.record_visual_cloud:
            wait_for_recorder(
                prefix,
                args.registered_cloud_topic,
                recorder,
                args.startup_timeout,
            )

        player_node = f"fast_livo_replay_player_{os.getpid()}_{int(time.time() * 1000)}"
        player_result = output_dir / "input_delivery.json"
        play_args = [
            sys.executable,
            str(Path(__file__).resolve()),
            "__play_deterministic",
            "--bag", str(bag_path),
            "--node-name", player_node,
            "--lidar-topic", args.lidar_topic,
            "--imu-topic", args.imu_topic,
            "--image-topic", args.image_topic,
            "--replay-rate", str(args.replay_rate),
            "--match-timeout", str(args.startup_timeout),
            "--audit-timeout", str(args.audit_timeout),
            "--result", str(player_result),
        ]
        console(f"Starting deterministic replay for {bag_path.name} at {args.replay_rate:g}x")
        player = start_sourced(prefix, play_args, logs_dir / "play.log")
        resume_service = f"/{player_node}/resume"
        wait_for_service(prefix, resume_service, player, args.startup_timeout)
        run_sourced(
            prefix,
            ["ros2", "service", "call", resume_service, "rosbag2_interfaces/srv/Resume"],
            timeout=args.startup_timeout,
        )
        play_exit_code = player.wait()
        if play_exit_code != 0:
            raise RuntimeError(f"deterministic replay player exited with {play_exit_code}")
        if args.settle_time:
            time.sleep(args.settle_time)
        console("Playback complete; waiting for FAST-LIVO output to drain")
        drain_wait_s = wait_for_topic_drain(
            prefix,
            args.odom_topic,
            args.drain_silence,
            args.drain_timeout,
        )
        console(f"Odometry drained after {drain_wait_s:.1f} s")
    finally:
        terminate_process(player)
        terminate_process(recorder)
        frontend_exit_code = terminate_process(frontend)

    metrics = recorded_metrics(
        odom_dir,
        args.odom_topic,
        args.registered_cloud_topic,
    )
    delivery = {}
    delivery_path = output_dir / "input_delivery.json"
    if delivery_path.is_file():
        delivery = json.loads(delivery_path.read_text(encoding="utf-8"))
    input_lidar_count = int(topics[args.lidar_topic]["message_count"])
    metrics.update({
        "input_lidar_message_count": input_lidar_count,
        "input_imu_message_count": int(topics[args.imu_topic]["message_count"]),
        "input_image_message_count": int(topics[args.image_topic]["message_count"]),
        "input_duration_s": round(float(metadata.get("duration", {}).get("nanoseconds", 0)) / 1_000_000_000.0, 6),
        "play_exit_code": play_exit_code,
        "frontend_exit_code": frontend_exit_code,
        "replay_drain_wait_s": round(drain_wait_s, 3),
        "input_delivery_status": delivery.get("status", "MISSING"),
        "input_published_message_counts": delivery.get("published_message_counts", {}),
        "input_delivered_message_counts": delivery.get("delivered_message_counts", {}),
        "input_published_topic_hashes": delivery.get("published_topic_hashes", {}),
        "input_delivered_topic_hashes": delivery.get("delivered_topic_hashes", {}),
        "input_published_order_hash": delivery.get("published_order_hash"),
        "input_delivered_order_hash": delivery.get("delivered_order_hash"),
    })
    metrics["odom_coverage_ratio"] = (
        metrics["odom_message_count"] / input_lidar_count if input_lidar_count else 0.0
    )
    metrics["coverage_passed"] = metrics["odom_coverage_ratio"] >= args.minimum_coverage
    metrics["registered_cloud_matches_odometry"] = (
        metrics["registered_cloud_message_count"] == metrics["odom_message_count"]
        and metrics["odom_message_count"] > 0
        and metrics["registered_cloud_header_stamp_hash"]
        == metrics["odom_header_stamp_hash"]
    )
    metrics["status"] = (
        "PASS"
        if play_exit_code == 0
        and metrics["input_delivery_status"] == "PASS"
        and metrics["odom_message_count"]
        and metrics["coverage_passed"]
        and (
            not args.record_visual_cloud
            or metrics["registered_cloud_matches_odometry"]
        )
        else "CHECK"
    )

    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "bag": str(bag_path),
        "output": str(output_dir),
        "config": str(expand_path(args.config)),
        "camera_config": str(expand_path(args.camera_config)),
        "frontend_launch": args.frontend_launch,
        "lidar_topic": args.lidar_topic,
        "imu_topic": args.imu_topic,
        "image_topic": args.image_topic,
        "odom_topic": args.odom_topic,
        "registered_cloud_topic": args.registered_cloud_topic,
        "record_visual_cloud": args.record_visual_cloud,
        "qos_overrides": str(qos_overrides) if qos_overrides else None,
        "replay_rate": args.replay_rate,
        "read_ahead_queue_size": args.read_ahead_queue_size,
        "player_delay_s": args.player_delay,
        "player": "deterministic_time_ordered",
        "minimum_coverage": args.minimum_coverage,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_report(output_dir, manifest, metrics)
    return metrics


def repeatability_result(run_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    counts = [metrics.get("odom_message_count") for metrics in run_metrics]
    hashes = [metrics.get("odom_sequence_hash") for metrics in run_metrics]
    coverages = [metrics.get("odom_coverage_ratio") for metrics in run_metrics]
    input_delivery_statuses = [metrics.get("input_delivery_status") for metrics in run_metrics]
    input_published_order_hashes = [
        metrics.get("input_published_order_hash") for metrics in run_metrics
    ]
    input_delivered_order_hashes = [
        metrics.get("input_delivered_order_hash") for metrics in run_metrics
    ]
    input_delivered_topic_hashes = [
        metrics.get("input_delivered_topic_hashes") for metrics in run_metrics
    ]
    inputs_identical = (
        bool(input_delivered_order_hashes)
        and input_delivered_order_hashes[0] is not None
        and all(status == "PASS" for status in input_delivery_statuses)
        and len(set(input_published_order_hashes)) == 1
        and all(value == input_delivered_topic_hashes[0] for value in input_delivered_topic_hashes)
    )
    runs_usable = all(metrics.get("status") == "PASS" for metrics in run_metrics)
    identical = (
        bool(hashes)
        and hashes[0] is not None
        and len(set(counts)) == 1
        and len(set(hashes)) == 1
        and len(set(coverages)) == 1
    )
    return {
        "status": "PASS" if identical and inputs_identical and runs_usable else "CHECK",
        "identical": identical,
        "inputs_identical": inputs_identical,
        "runs_usable": runs_usable,
        "odom_message_counts": counts,
        "odom_sequence_hashes": hashes,
        "odom_coverage_ratios": coverages,
        "input_delivery_statuses": input_delivery_statuses,
        "input_published_order_hashes": input_published_order_hashes,
        "input_delivered_order_hashes": input_delivered_order_hashes,
        "input_delivered_topic_hashes": input_delivered_topic_hashes,
    }


def write_repeatability_report(
    output_dir: Path,
    bag_results: list[dict[str, Any]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if all(result["status"] == "PASS" for result in bag_results) else "CHECK",
        "bags": bag_results,
    }
    (output_dir / "repeatability.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# FAST-LIVO2 Replay Repeatability",
        "",
        f"Status: **{summary['status']}**",
        "",
        "Exact equality requires identical odometry message counts, coverage, and SHA-256 hashes.",
        "",
        "| Bag | Status | Input identical | Runs | Odom counts | Sequence hashes |",
        "| --- | --- | --- | ---: | --- | --- |",
    ]
    for result in bag_results:
        short_hashes = [value[:12] if value else "none" for value in result["odom_sequence_hashes"]]
        lines.append(
            f"| {result['bag']} | {result['status']} | {result['inputs_identical']} | {len(result['runs'])} | "
            f"{', '.join(str(value) for value in result['odom_message_counts'])} | "
            f"{', '.join(short_hashes)} |"
        )
    (output_dir / "repeatability.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str]) -> argparse.Namespace:
    if argv and argv[0] == "__play_deterministic":
        parser = argparse.ArgumentParser(description="Publish and audit deterministic replay input")
        parser.add_argument("__command")
        parser.add_argument("--bag", required=True)
        parser.add_argument("--node-name", required=True)
        parser.add_argument("--lidar-topic", required=True)
        parser.add_argument("--imu-topic", required=True)
        parser.add_argument("--image-topic", required=True)
        parser.add_argument("--replay-rate", type=float, required=True)
        parser.add_argument("--match-timeout", type=float, required=True)
        parser.add_argument("--audit-timeout", type=float, required=True)
        parser.add_argument("--result", required=True)
        return parser.parse_args(argv)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="ROS 2 bag directory, or a directory containing bag directories")
    parser.add_argument("--output", required=True, help="Directory for replay reports and recorded odometry")
    parser.add_argument("--config", default="", help="FAST-LIVO2 mapping YAML; defaults to the installed Fairy-Orbbec config")
    parser.add_argument("--camera-config", default="", help="Camera YAML; defaults to the installed Orbbec left-IR config")
    parser.add_argument("--frontend-launch", default=DEFAULT_LAUNCH, help="Arguments passed after ros2 launch")
    parser.add_argument("--lidar-topic", default=DEFAULT_LIDAR_TOPIC)
    parser.add_argument("--imu-topic", default=DEFAULT_IMU_TOPIC)
    parser.add_argument("--image-topic", default=DEFAULT_IMAGE_TOPIC)
    parser.add_argument("--odom-topic", default=DEFAULT_ODOM_TOPIC)
    parser.add_argument(
        "--registered-cloud-topic",
        default=DEFAULT_REGISTERED_CLOUD_TOPIC,
        help="World-frame cloud produced by the frontend",
    )
    parser.add_argument(
        "--record-visual-cloud",
        action="store_true",
        help=(
            "Record the frontend's deskewed world-frame cloud with odometry "
            "for an exact Foxglove export"
        ),
    )
    parser.add_argument("--qos-overrides", help="Override rosbag QoS YAML; defaults to <bag>/rosbag_qos.yaml when present")
    parser.add_argument("--ros-setup", default="/opt/ros/humble/setup.bash")
    parser.add_argument("--workspace-setup", help="Workspace install/setup.bash; auto-detected when omitted")
    parser.add_argument("--read-ahead-queue-size", type=int, default=5000)
    parser.add_argument(
        "--replay-rate",
        type=float,
        default=0.5,
        help="Playback rate; 0.5x keeps the Fairy-Orbbec frontend below its measured processing limit",
    )
    parser.add_argument(
        "--player-delay",
        type=float,
        default=2.0,
        help="Seconds rosbag waits after creating publishers before playback",
    )
    parser.add_argument("--repeat", type=int, default=1, help="Replay each input bag this many times")
    parser.add_argument("--minimum-coverage", type=float, default=0.8)
    parser.add_argument("--startup-timeout", type=float, default=30.0)
    parser.add_argument("--settle-time", type=float, default=0.0)
    parser.add_argument("--drain-silence", type=float, default=4.0)
    parser.add_argument("--drain-timeout", type=float, default=300.0)
    parser.add_argument("--audit-timeout", type=float, default=60.0)
    parser.add_argument("--no-cleanup", action="store_true", help="Do not stop old FAST-LIVO, bag player, or recorder processes")
    args = parser.parse_args(argv)
    if args.replay_rate <= 0.0:
        parser.error("--replay-rate must be positive")
    if args.read_ahead_queue_size <= 0:
        parser.error("--read-ahead-queue-size must be positive")
    if args.player_delay < 0.0:
        parser.error("--player-delay cannot be negative")
    if args.repeat <= 0:
        parser.error("--repeat must be positive")
    if not 0.0 <= args.minimum_coverage <= 1.0:
        parser.error("--minimum-coverage must be between 0 and 1")
    if args.startup_timeout <= 0.0 or args.settle_time < 0.0:
        parser.error("--startup-timeout must be positive and --settle-time cannot be negative")
    if args.drain_silence <= 0.0 or args.drain_timeout <= 0.0 or args.audit_timeout <= 0.0:
        parser.error("--drain-silence, --drain-timeout, and --audit-timeout must be positive")
    return args


def resolve_config_paths(args: argparse.Namespace, prefix: str) -> None:
    if not args.config:
        args.config = run_sourced(prefix, ["ros2", "pkg", "prefix", "fast_livo"]).strip() + "/share/fast_livo/config/fairy_orbbec_left_ir_livo_test.yaml"
    if not args.camera_config:
        args.camera_config = run_sourced(prefix, ["ros2", "pkg", "prefix", "fast_livo"]).strip() + "/share/fast_livo/config/camera_orbbec_gemini336_left_ir.yaml"
    for label, value in (("config", args.config), ("camera config", args.camera_config)):
        if not expand_path(value).is_file():
            raise FileNotFoundError(f"{label.capitalize()} file not found: {expand_path(value)}")


def main() -> int:
    args = parse_args(sys.argv[1:])
    if getattr(args, "__command", None) == "__play_deterministic":
        return play_deterministic_bag(args)
    input_path = expand_path(args.input)
    output_path = expand_path(args.output)
    ros_setup = expand_path(args.ros_setup)
    workspace_setup = expand_path(args.workspace_setup) if args.workspace_setup else find_workspace_setup()
    prefix = source_prefix(ros_setup, workspace_setup)
    resolve_config_paths(args, prefix)
    bags = discover_bags(input_path)
    console(f"Acquiring replay lock for {len(bags)} bag(s)")
    _lock = acquire_lock()
    bag_results: list[dict[str, Any]] = []
    for bag in bags:
        bag_output = output_path if len(bags) == 1 else output_path / bag.name
        run_metrics: list[dict[str, Any]] = []
        run_paths: list[str] = []
        for run_index in range(1, args.repeat + 1):
            result_dir = bag_output if args.repeat == 1 else bag_output / f"run-{run_index:02d}"
            if not args.no_cleanup:
                console("Stopping old FAST-LIVO and rosbag replay processes")
                cleanup_old_processes()
                time.sleep(1.0)
            console(
                f"Replay requested: bag={bag.name}, run={run_index}/{args.repeat}, "
                f"output={result_dir}"
            )
            try:
                metrics = replay_bag(args, prefix, bag, result_dir)
            except Exception as error:
                metrics = {
                    "status": "FAILED",
                    "error": str(error),
                    "odom_message_count": 0,
                    "odom_sequence_hash": None,
                    "odom_serialized_hash": None,
                    "odom_coverage_ratio": 0.0,
                }
                result_dir.mkdir(parents=True, exist_ok=True)
                (result_dir / "metrics.json").write_text(
                    json.dumps(metrics, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                console(f"Replay failed: bag={bag.name}, run={run_index}, error={error}")
            run_metrics.append(metrics)
            run_paths.append(str(result_dir))
            console(
                f"Replay complete: status={metrics['status']}, "
                f"odom={metrics['odom_message_count']}, output={result_dir}"
            )

        result = repeatability_result(run_metrics)
        result.update({"bag": bag.name, "input": str(bag), "runs": run_paths})
        bag_results.append(result)
        console(f"Repeatability {result['status']}: bag={bag.name}, identical={result['identical']}")

    write_repeatability_report(output_path, bag_results)
    return 0 if all(result["status"] == "PASS" for result in bag_results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
