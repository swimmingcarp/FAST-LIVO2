# FAST-LIVO2 Foxglove Visualization

Foxglove is the supported interactive visualization path. The exporter combines
the original camera stream with a validated deterministic replay result and
writes a sensor-time ROS 2 MCAP containing:

- `/cloud_registered`, the frontend's IMU-deskewed world-frame cloud;
- `/aft_mapped_to_init`, with the same Header timestamp sequence as the cloud;
- `/orbbec/left_ir/image_raw` and its camera calibration;
- generated `/tf` and `/fast_livo/path` topics.

## 1. Record a visualization result

Install the ROS 2 MCAP storage plugin, build the workspace, and source it:

```bash
sudo apt install ros-humble-rosbag2-storage-mcap python3-pyqt5
cd ~/fast-livo-workspace
colcon build --packages-select fast_livo
source install/setup.bash
```

Replay the bag once while recording the registered cloud alongside odometry:

```bash
ros2 run fast_livo fast_livo_replay \
  --input ~/fast-livo-workspace/c60-20261122/02-loop \
  --output ~/fast-livo-workspace/replay-results/02-foxglove \
  --record-visual-cloud
```

The replay report passes the visualization check only when odometry and the
registered cloud have identical non-empty Header timestamp sequences.

## 2. Export MCAP

```bash
ros2 run fast_livo fast_livo_export_foxglove_mcap \
  --source-bag ~/fast-livo-workspace/c60-20261122/02-loop \
  --result ~/fast-livo-workspace/replay-results/02-foxglove \
  --output ~/fast-livo-workspace/replay-results/02-foxglove/02-loop-foxglove.mcap
```

The exporter orders records by each message's sensor `header.stamp`, not by the
replay recorder's wall clock. It rejects output unless the cloud and odometry
timestamp sequences are identical and every cloud has a camera frame within
the configured tolerance. The audit is written next to the MCAP as
`<name>.mcap.json`.

## 3. Open in Foxglove

```bash
foxglove-studio \
  ~/fast-livo-workspace/replay-results/02-foxglove/02-loop-foxglove.mcap
```

In the 3D panel, select `camera_init` as the fixed frame and enable
`/cloud_registered`, `/fast_livo/path`, and `/aft_mapped_to_init`. A one-pixel
point size gives the sharpest cloud. Set decay to zero for the current scan or
use a short decay to accumulate local context. Add an Image panel for
`/orbbec/left_ir/image_raw`.

The C60 left-IR stream is native `mono8` at 848 x 480. Its dense bright-dot
texture is the active infrared projection recorded by the camera, not video
compression noise.

## Cursor in remote desktop viewers

Some remote viewers omit the X11 hardware-cursor plane. Start the optional
click-through software cursor after Foxglove is open:

```bash
ros2 run fast_livo fast_livo_desktop_cursor
```

The helper attaches one X11-shaped child to Foxglove. Its bounding region
contains only the painted arrow and its input region is empty, so it cannot
cover the application with a transparent black surface or intercept clicking,
scrolling, resizing, and window dragging. The cursor disappears outside the
Foxglove window.
