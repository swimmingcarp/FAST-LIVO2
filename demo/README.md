# FAST-LIVO2 Interactive Replay and Demo Dashboard

## Native interactive replay (recommended)

`fast_livo_replay_viewer` is the presentation tool. It starts the deterministic
replay runner and consumes the live FAST-LIVO2 ROS outputs directly:

```bash
ros2 run fast_livo fast_livo_replay_viewer \
  ~/fast-livo-workspace/c60-20261122/02-loop
```

The large map panel is rendered by VTK/OpenGL, not OpenCV and not an MP4. It
keeps one-pixel map points, a highlighted live scan, the world-frame trajectory
and the estimated pose. The side rail shows the synchronized camera stream,
top-view trajectory and live odometry metrics. Mouse drag/orbit and wheel zoom
operate on the real 3D scene; the window and panel splitter are resizable.

Pause/Resume and Speed control the deterministic bag player's simulation clock.
Restart tears down and resets FAST-LIVO2 before replaying from the beginning,
which is required because seeking backward without resetting estimator state is
not a valid SLAM replay. The default `0.5x` is the measured safe processing rate
for these Fairy-Orbbec bags. Replay evidence is still written under
`~/fast-livo-workspace/replay-results/interactive/<bag>`.

The supplied bags contain a monochrome left-IR stream. The camera panel labels
that signal explicitly; it does not invent RGB colour that was never recorded.

### Accelerated presentation of a validated result

The SLAM frontend takes about 0.26 seconds per LiDAR frame on this workstation,
so increasing deterministic input replay beyond its compute rate only creates a
backlog. For a live demo, pair the original bag with an already validated replay
result instead:

```bash
ros2 run fast_livo fast_livo_replay_viewer \
  ~/fast-livo-workspace/c60-20261122/02-loop \
  --fast-result ~/fast-livo-workspace/replay-results/02-native-full-v2 \
  --replay-rate 4 \
  --start-paused
```

This remains a native VTK/OpenGL scene, not a rendered video. It reads every
saved odometry state from the deterministic result and transforms selected raw
LiDAR frames for display. Consequently the final pose, travelled distance and
return-to-start distance are exactly those of the validated run, while the
presentation timeline can run at `0.25x` through `8x`. Pause, Resume, Restart,
mouse orbit and wheel zoom remain interactive.

## Recorded dashboard

This is a presentation view for FAST-LIVO2, not an RViz configuration. It
combines the actual camera, LiDAR and odometry streams into one 1280 x 720
dashboard:

- Gemini 336 left-IR image with contrast-enhanced false colour and live
  optical-flow tracks; a true RGB/BGR topic is preserved as true colour;
- perspective 3D LiDAR view with a dark metric grid, sharp grey accumulated
  map, orange live scan, magenta trajectory and estimated pose;
- top-down trajectory and the current displacement from the start;
- total travelled distance, speed, elapsed time and sensor rates;
- distance-to-start history for loop runs.

The default `--layout map-focus` gives the 3D point cloud a 926 x 603 pixel
plot area, close to a dedicated full-frame cloud viewer while retaining the
camera, trajectory and run metrics in a narrow side rail. Use
`--layout dashboard` for the original equal-weight multi-panel layout.
The grey accumulated layer is rebuilt once per sensor-time second and cached;
the orange live scan remains full-rate. This keeps the visualizer from taking
CPU time away from the SLAM frontend without making the moving scan stale.

No GNSS accuracy or other synthetic metric is shown. The values on screen are
computed from the subscribed ROS 2 messages.

The supplied C60 bags contain only `/orbbec/left_ir/image_raw`, so their camera
panel cannot contain real RGB colour. The default `--ir-style false-color`
makes that mono IR signal easier to present while labelling it explicitly as
false colour. Use `--ir-style gray` for the raw monochrome look. When a real
RGB/BGR image topic is passed via `--image-topic`, it is displayed as true
colour without the IR colour map.

## Build

```bash
cd ~/fast-livo-workspace
source /opt/ros/humble/setup.bash
colcon build --base-paths FAST-LIVO2 --packages-select fast_livo --symlink-install
source install/setup.bash
```

## Live full-screen demo

Start the sensors and FAST-LIVO2 first, then run:

```bash
ros2 run fast_livo fast_livo_demo --fullscreen
```

Press `q` or `Esc` to close the dashboard.

## Interactive recording player

Use the desktop player when presenting a recorded run and you need normal
playback controls instead of the dashboard's minimal display window:

```bash
ros2 run fast_livo fast_livo_player /path/to/demo.mp4
```

The player window is freely resizable and provides clickable play/pause,
five-second skip buttons, a seek bar, `0.25x` through `4x` playback speeds and
full-screen mode. Click the video or press `Space` to pause, use the arrow keys
to jump five seconds, and press `F` to toggle full-screen mode.

## Record a replay as MP4

Start the dashboard before starting replay. For a replay running at `0.5x`,
`--record-speed 2` avoids redundant redraws while the saved video's 30 fps
timeline is derived directly from the synchronized sensor acquisition stamps:

```bash
ros2 run fast_livo fast_livo_demo \
  --headless \
  --scene "02 LOOP / FAST-LIVO2" \
  --output ~/fast-livo-workspace/c60-20261122/02-loop-demo.mp4 \
  --record-speed 2 \
  --idle-exit-seconds 8
```

In another terminal, run the normal deterministic replay command. The recorder
starts with the first `/aft_mapped_to_init` message and closes the MP4 after the
odometry stream has been idle for the requested number of seconds.

The relevant defaults are:

| Input | Topic |
| --- | --- |
| Camera | `/rgb_img` (FAST-LIVO synchronized output) |
| Registered LiDAR | `/cloud_registered` |
| IMU | `/rslidar_imu_data` |
| FAST-LIVO2 odometry | `/aft_mapped_to_init` |

The raw `/rslidar_points` stream is intentionally not subscribed by default:
receiving it in addition to the large registered cloud wastes CPU and DDS
bandwidth. `--raw-cloud-fallback` enables it for bring-up when
`/cloud_registered` is unavailable. All topics can be overridden with the
matching `--*-topic` argument. Run `ros2 run fast_livo fast_livo_demo --help`
for all options.

The dashboard intentionally pairs `/rgb_img` with `/cloud_registered`, because
both are delayed by the same FAST-LIVO processing pipeline and retain their
sensor acquisition stamps. Pairing the raw camera input with a registered cloud
can look out of sync whenever the frontend has a processing backlog even though
the original bag timestamps are correct. For raw-camera bring-up, pass
`--image-topic /orbbec/left_ir/image_raw` explicitly.
