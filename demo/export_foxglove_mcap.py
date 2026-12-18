#!/usr/bin/env python3
"""Build a sensor-time MCAP for Foxglove from a validated replay result.

The deterministic replay result stores messages at replay wall-clock time.  A
Foxglove demo must instead use each message's acquisition/header timestamp so
that seeking, pausing, and changing playback speed cannot alter sensor pairing.
This exporter copies the frontend's registered world-frame cloud and odometry,
adds the original camera stream, and derives TF and a growing path from the
recorded odometry.
"""

from __future__ import annotations

import argparse
import bisect
import heapq
import json
import os
import shutil
import struct
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import yaml


DEFAULT_ODOM_TOPIC = "/aft_mapped_to_init"
DEFAULT_CLOUD_TOPIC = "/cloud_registered"
DEFAULT_IMAGE_TOPIC = "/orbbec/left_ir/image_raw"
DEFAULT_CAMERA_INFO_TOPIC = "/orbbec/left_ir/camera_info"
DEFAULT_PATH_TOPIC = "/fast_livo/path"
DEFAULT_TF_TOPIC = "/tf"


def expand_path(value: str | Path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(value)))).resolve()


def resolve_bag(path: Path) -> Path:
    """Resolve a rosbag directory, accepting a replay-result root as input."""
    if (path / "metadata.yaml").is_file():
        return path
    odom = path / "odom"
    if (odom / "metadata.yaml").is_file():
        return odom
    raise FileNotFoundError(f"No ROS 2 bag metadata.yaml under {path}")


def load_bag_info(path: Path) -> dict[str, Any]:
    document = yaml.safe_load((path / "metadata.yaml").read_text(encoding="utf-8"))
    try:
        return document["rosbag2_bagfile_information"]
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid rosbag metadata: {path / 'metadata.yaml'}") from error


def topic_types(info: dict[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for entry in info.get("topics_with_message_count", []):
        metadata = entry.get("topic_metadata", {})
        name = metadata.get("name")
        message_type = metadata.get("type")
        if name and message_type:
            result[str(name)] = str(message_type)
    return result


def serialized_header_nanoseconds(serialized: bytes) -> int:
    """Read the leading std_msgs/Header stamp from a CDR message."""
    if len(serialized) < 12:
        raise ValueError("Serialized ROS message is too short for a Header")
    encapsulation = bytes(serialized[:2])
    if encapsulation == b"\x00\x01":
        byte_order = "<"
    elif encapsulation == b"\x00\x00":
        byte_order = ">"
    else:
        raise ValueError(f"Unsupported CDR encapsulation: {encapsulation.hex()}")
    seconds, nanoseconds = struct.unpack_from(byte_order + "iI", serialized, 4)
    if nanoseconds >= 1_000_000_000:
        raise ValueError(f"Invalid Header nanoseconds field: {nanoseconds}")
    return int(seconds) * 1_000_000_000 + int(nanoseconds)


@dataclass(order=True)
class Event:
    timestamp_ns: int
    priority: int
    sequence: int
    topic: str = field(compare=False)
    serialized: bytes = field(compare=False)


class BagEventStream:
    """Bounded-memory stream ordered by the selected messages' Header stamps."""

    def __init__(
        self,
        bag_path: Path,
        topics: dict[str, int],
    ) -> None:
        import rosbag2_py

        info = load_bag_info(bag_path)
        storage_id = str(info.get("storage_identifier") or "sqlite3")
        self._reader = rosbag2_py.SequentialReader()
        self._reader.open(
            rosbag2_py.StorageOptions(uri=str(bag_path), storage_id=storage_id),
            rosbag2_py.ConverterOptions("cdr", "cdr"),
        )
        self._reader.set_filter(rosbag2_py.StorageFilter(topics=sorted(topics)))
        self._priorities = topics

    def __iter__(self) -> Iterator[Event]:
        previous_timestamp: int | None = None
        sequence = 0
        while self._reader.has_next():
            topic, serialized, _storage_timestamp = self._reader.read_next()
            if topic not in self._priorities:
                continue
            timestamp_ns = serialized_header_nanoseconds(serialized)
            if previous_timestamp is not None and timestamp_ns < previous_timestamp:
                raise ValueError(
                    f"Header timestamps move backwards on {topic}: "
                    f"{timestamp_ns} < {previous_timestamp}"
                )
            previous_timestamp = timestamp_ns
            yield Event(
                timestamp_ns=timestamp_ns,
                priority=self._priorities[topic],
                sequence=sequence,
                topic=topic,
                serialized=serialized,
            )
            sequence += 1


def merged_events(streams: list[Iterator[Event]]) -> Iterator[Event]:
    heap: list[tuple[Event, int]] = []
    for index, stream in enumerate(streams):
        try:
            heapq.heappush(heap, (next(stream), index))
        except StopIteration:
            pass

    while heap:
        event, stream_index = heapq.heappop(heap)
        yield event
        try:
            heapq.heappush(heap, (next(streams[stream_index]), stream_index))
        except StopIteration:
            pass


def ros_topic_metadata(name: str, message_type: str) -> Any:
    import rosbag2_py

    kwargs: dict[str, Any] = {
        "name": name,
        "type": message_type,
        "serialization_format": "cdr",
        "offered_qos_profiles": "",
    }
    # ROS 2 Jazzy and later expose an id field; Humble does not.
    if hasattr(rosbag2_py.TopicMetadata, "id"):
        kwargs["id"] = 0
    return rosbag2_py.TopicMetadata(**kwargs)


def nearest_deltas(reference: list[int], samples: list[int]) -> list[int]:
    if not reference or not samples:
        return []
    result: list[int] = []
    for timestamp in samples:
        index = bisect.bisect_left(reference, timestamp)
        candidates = (
            abs(timestamp - reference[candidate])
            for candidate in (index - 1, index)
            if 0 <= candidate < len(reference)
        )
        result.append(min(candidates))
    return result


def percentile(values: list[int], quantile: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(quantile * len(ordered)))
    return ordered[index]


def create_tf(odometry: Any) -> Any:
    from geometry_msgs.msg import TransformStamped
    from tf2_msgs.msg import TFMessage

    transform = TransformStamped()
    transform.header.stamp = odometry.header.stamp
    transform.header.frame_id = odometry.header.frame_id
    transform.child_frame_id = odometry.child_frame_id or "aft_mapped"
    transform.transform.translation.x = odometry.pose.pose.position.x
    transform.transform.translation.y = odometry.pose.pose.position.y
    transform.transform.translation.z = odometry.pose.pose.position.z
    transform.transform.rotation = odometry.pose.pose.orientation
    return TFMessage(transforms=[transform])


def append_path_pose(path_message: Any, odometry: Any) -> None:
    from geometry_msgs.msg import PoseStamped

    pose = PoseStamped()
    pose.header.stamp = odometry.header.stamp
    pose.header.frame_id = odometry.header.frame_id
    pose.pose = odometry.pose.pose
    path_message.header.stamp = odometry.header.stamp
    path_message.header.frame_id = odometry.header.frame_id
    path_message.poses.append(pose)


def export(args: argparse.Namespace) -> dict[str, Any]:
    import rosbag2_py
    from nav_msgs.msg import Odometry, Path as PathMessage
    from rclpy.serialization import deserialize_message, serialize_message

    source_bag = resolve_bag(expand_path(args.source_bag))
    result_bag = resolve_bag(expand_path(args.result))
    output = expand_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(f".{output.name}.rosbag2-writing")

    if output.exists():
        if not args.force:
            raise FileExistsError(f"Output already exists: {output}; pass --force to replace it")
        if output.is_dir():
            # Older versions of this exporter passed the final filename to
            # rosbag2 directly, which creates a bag directory at that path.
            if not (output / "metadata.yaml").is_file() or not any(
                output.glob("*.mcap")
            ):
                raise IsADirectoryError(
                    f"Refusing to replace non-rosbag directory: {output}"
                )
            shutil.rmtree(output)
        else:
            output.unlink()
    if staging.exists():
        if not args.force:
            raise FileExistsError(
                f"Incomplete staging output exists: {staging}; pass --force to replace it"
            )
        if staging.is_dir():
            shutil.rmtree(staging)
        else:
            staging.unlink()

    source_types = topic_types(load_bag_info(source_bag))
    result_types = topic_types(load_bag_info(result_bag))
    required_source = {
        args.image_topic: "sensor_msgs/msg/Image",
        args.camera_info_topic: "sensor_msgs/msg/CameraInfo",
    }
    required_result = {
        args.odom_topic: "nav_msgs/msg/Odometry",
        args.cloud_topic: "sensor_msgs/msg/PointCloud2",
    }
    for topic, expected in required_source.items():
        if source_types.get(topic) != expected:
            raise ValueError(
                f"Source bag topic {topic} must be {expected}; found {source_types.get(topic)!r}"
            )
    for topic, expected in required_result.items():
        if result_types.get(topic) != expected:
            raise ValueError(
                f"Replay result topic {topic} must be {expected}; found {result_types.get(topic)!r}"
            )

    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(
            uri=str(staging),
            storage_id="mcap",
            storage_preset_profile=args.storage_preset,
        ),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )

    output_types = {
        **required_source,
        **required_result,
        args.tf_topic: "tf2_msgs/msg/TFMessage",
        args.path_topic: "nav_msgs/msg/Path",
    }
    for topic, message_type in output_types.items():
        writer.create_topic(ros_topic_metadata(topic, message_type))

    # A rosbag's storage timestamps can interleave two topics differently from
    # their Header stamps (camera_info for frame N+1 may be stored before the
    # image for frame N).  Give every topic its own monotonic stream, then merge
    # those streams by acquisition time.  This avoids using recorder scheduling
    # as a synchronization signal.
    event_streams = [
        iter(BagEventStream(source_bag, {args.camera_info_topic: 10})),
        iter(BagEventStream(source_bag, {args.image_topic: 20})),
        iter(BagEventStream(result_bag, {args.odom_topic: 30})),
        iter(BagEventStream(result_bag, {args.cloud_topic: 40})),
    ]

    counts: Counter[str] = Counter()
    stamps: dict[str, list[int]] = {topic: [] for topic in output_types}
    path_message = PathMessage()
    odom_index = 0
    last_path_write_index = 0
    last_odom_timestamp_ns: int | None = None
    moving_frame: str | None = None

    for event in merged_events(event_streams):
        writer.write(event.topic, event.serialized, event.timestamp_ns)
        counts[event.topic] += 1
        stamps[event.topic].append(event.timestamp_ns)

        if event.topic != args.odom_topic:
            continue

        odometry = deserialize_message(event.serialized, Odometry)
        odom_index += 1
        last_odom_timestamp_ns = event.timestamp_ns

        tf_message = create_tf(odometry)
        moving_frame = tf_message.transforms[0].child_frame_id
        writer.write(args.tf_topic, serialize_message(tf_message), event.timestamp_ns)
        counts[args.tf_topic] += 1
        stamps[args.tf_topic].append(event.timestamp_ns)

        append_path_pose(path_message, odometry)
        if odom_index == 1 or odom_index % args.path_stride == 0:
            writer.write(args.path_topic, serialize_message(path_message), event.timestamp_ns)
            counts[args.path_topic] += 1
            stamps[args.path_topic].append(event.timestamp_ns)
            last_path_write_index = odom_index

    if odom_index and last_path_write_index != odom_index:
        assert last_odom_timestamp_ns is not None
        writer.write(
            args.path_topic,
            serialize_message(path_message),
            last_odom_timestamp_ns,
        )
        counts[args.path_topic] += 1
        stamps[args.path_topic].append(last_odom_timestamp_ns)

    # Closing the rosbag2 writer finalizes the MCAP summary and indexes.
    del writer

    mcap_parts = sorted(staging.glob("*.mcap"))
    if len(mcap_parts) != 1:
        raise RuntimeError(
            f"Expected one MCAP data file in {staging}, found {len(mcap_parts)}"
        )
    mcap_parts[0].replace(output)
    shutil.rmtree(staging)

    cloud_stamps = stamps[args.cloud_topic]
    odom_stamps = stamps[args.odom_topic]
    image_stamps = stamps[args.image_topic]
    image_cloud_deltas = nearest_deltas(image_stamps, cloud_stamps)
    exact_odom_cloud = odom_stamps == cloud_stamps
    status = "PASS" if exact_odom_cloud and image_cloud_deltas else "FAIL"
    if image_cloud_deltas and max(image_cloud_deltas) > args.max_image_cloud_delta_ns:
        status = "FAIL"

    all_input_stamps = [
        timestamp
        for topic in required_source.keys() | required_result.keys()
        for timestamp in stamps[topic]
    ]
    report: dict[str, Any] = {
        "status": status,
        "format": "ROS 2 MCAP",
        "timestamp_policy": "message_header_stamp",
        "source_bag": str(source_bag),
        "result_bag": str(result_bag),
        "output": str(output),
        "storage_preset": args.storage_preset,
        "output_size_bytes": output.stat().st_size,
        "duration_s": (
            round((max(all_input_stamps) - min(all_input_stamps)) / 1_000_000_000.0, 9)
            if all_input_stamps
            else 0.0
        ),
        "message_counts": dict(sorted(counts.items())),
        "odom_cloud_timestamp_sequences_equal": exact_odom_cloud,
        "image_cloud_nearest_delta_ns": {
            "min": min(image_cloud_deltas) if image_cloud_deltas else None,
            "median": percentile(image_cloud_deltas, 0.5),
            "p95": percentile(image_cloud_deltas, 0.95),
            "max": max(image_cloud_deltas) if image_cloud_deltas else None,
            "limit": args.max_image_cloud_delta_ns,
        },
        "frames": {
            "fixed": path_message.header.frame_id,
            "moving": moving_frame,
        },
    }

    report_path = output.with_suffix(output.suffix + ".json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if status != "PASS":
        raise RuntimeError(
            f"Export validation failed; inspect {report_path}: "
            f"odom/cloud exact={exact_odom_cloud}, "
            f"image/cloud max delta={max(image_cloud_deltas) if image_cloud_deltas else None} ns"
        )
    return report


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-bag", required=True, help="Original sensor rosbag directory")
    parser.add_argument(
        "--result",
        required=True,
        help="Validated replay result root or its odom rosbag directory",
    )
    parser.add_argument("--output", required=True, help="Destination .mcap file")
    parser.add_argument("--odom-topic", default=DEFAULT_ODOM_TOPIC)
    parser.add_argument("--cloud-topic", default=DEFAULT_CLOUD_TOPIC)
    parser.add_argument("--image-topic", default=DEFAULT_IMAGE_TOPIC)
    parser.add_argument("--camera-info-topic", default=DEFAULT_CAMERA_INFO_TOPIC)
    parser.add_argument("--path-topic", default=DEFAULT_PATH_TOPIC)
    parser.add_argument("--tf-topic", default=DEFAULT_TF_TOPIC)
    parser.add_argument(
        "--path-stride",
        type=int,
        default=5,
        help="Publish the growing path every N odometry frames (default: 5)",
    )
    parser.add_argument(
        "--storage-preset",
        choices=("none", "fastwrite", "zstd_fast", "zstd_small"),
        default="zstd_fast",
        help="rosbag2 MCAP storage profile (default: zstd_fast)",
    )
    parser.add_argument(
        "--max-image-cloud-delta-ns",
        type=int,
        default=1_000,
        help="Maximum nearest camera/cloud Header delta accepted (default: 1000 ns)",
    )
    parser.add_argument("--force", action="store_true", help="Replace an existing output file")
    args = parser.parse_args(argv)
    if args.path_stride <= 0:
        parser.error("--path-stride must be positive")
    if args.max_image_cloud_delta_ns < 0:
        parser.error("--max-image-cloud-delta-ns cannot be negative")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        report = export(args)
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
