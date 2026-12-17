# FAST-LIVO2 replay

`fast_livo_replay` runs FAST-LIVO2 against a recorded ROS 2 bag, records the
mapped odometry, and writes reproducible run evidence.  It is the FAST-LIVO2
counterpart to the `s_slam_replay` workflow.

The supplied Fairy-Orbbec launch starts `parameter_blackboard` before
`fastlivo_mapping`; this is required because FAST-LIVO2 obtains the camera
calibration from that node.  It records `/aft_mapped_to_init`, which is the
odometry topic published by this repository.

## Build

From the workspace root:

```bash
source /opt/ros/humble/setup.bash
colcon build --base-paths FAST-LIVO2 --packages-select fast_livo --symlink-install
source install/setup.bash
```

## Replay one bag

```bash
ros2 run fast_livo fast_livo_replay \
  --input ~/fast-livo-workspace/c60-20261122/02-loop \
  --output ~/fast-livo-workspace/replay-results/02-loop
```

The runner validates the required PointCloud2, IMU, and left-IR image topics
before it starts.  It uses a deterministic in-process bag reader rather than
delegating delivery to `ros2 bag play`: all three topics are published in one
storage-time order, playback starts only after every frontend subscription is
matched, and the player waits for reliable DDS acknowledgements at the end.
A built-in subscriber audits the actually delivered message counts, per-topic
semantic payload hashes, and cross-topic callback order in
`input_delivery.json`.  The callback-order hash is diagnostic: DDS preserves
order within a topic but does not promise one global order across topics, so
the frontend must produce the same result for equivalent per-topic streams.
The default 0.5x rate keeps the measured Fairy-Orbbec frontend throughput
ahead of playback; 1x can build a DDS backlog and lose old queued IMU samples.

## Interactive replay

For a direct, resizable OpenGL view instead of a rendered MP4, run:

```bash
ros2 run fast_livo fast_livo_replay_viewer \
  ~/fast-livo-workspace/c60-20261122/02-loop
```

This starts the same audited deterministic runner, then subscribes to the live
registered cloud, synchronized image and odometry outputs. Its Pause/Resume and
Speed controls call the player's ROS services and advance one continuous
simulation clock, so changing rate does not jump message timestamps. Restart
resets FAST-LIVO2 and replays from the beginning; backward seek is deliberately
not exposed because estimator state cannot be rewound independently of input.

## Replay the C60 suite

Pass the parent directory to replay every immediate child that has a
`metadata.yaml`.  Each bag gets its own output directory.

```bash
ros2 run fast_livo fast_livo_replay \
  --input ~/fast-livo-workspace/c60-20261122 \
  --output ~/fast-livo-workspace/replay-results/c60-20261122 \
  --repeat 5
```

With `--repeat 5`, each bag is written to `run-01` through `run-05`.  The
top-level `repeatability.json` and `repeatability.md` compare the ordered,
semantic odometry states with SHA-256.  Wall-clock header stamps are excluded;
pose, twist, and covariance values are compared exactly.  A bag passes only
when all five runs first have identical audited input counts and semantic
payload hashes, then identical odometry counts, coverage, and state-sequence
hashes.  Each run must also cover at least 80% of the input LiDAR frames.

## Outputs

Each replay output includes:

- `odom/`: recorded `/aft_mapped_to_init` rosbag;
- `logs/`: frontend, player, and recorder logs;
- `input_info.txt`: `ros2 bag info` capture;
- `input_delivery.json`: published/delivered input counts and SHA-256 hashes;
- `replay_qos.yaml`: generated reliable QoS fallback, when the bag has none;
- `manifest.json`: exact input, configuration, topics, and QoS profile;
- `metrics.json` and `report.md`: message counts, coverage, and status.

Suite runs additionally create `repeatability.json` and `repeatability.md` in
the requested top-level output directory.

By default, the runner stops any existing `fastlivo_mapping`, `ros2 bag play`,
or `ros2 bag record` processes before starting.  Use `--no-cleanup` only when
the ROS graph is already known to be isolated.  Custom mapping or camera
configuration files can be supplied with `--config` and `--camera-config`.
