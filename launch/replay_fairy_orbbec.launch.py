"""Launch FAST-LIVO2 for deterministic offline Fairy-Orbbec bag replay."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config_dir = os.path.join(get_package_share_directory("fast_livo"), "config")
    params_file = LaunchConfiguration("params_file")
    camera_params_file = LaunchConfiguration("camera_params_file")

    camera_parameters = Node(
        package="demo_nodes_cpp",
        executable="parameter_blackboard",
        name="parameter_blackboard",
        parameters=[camera_params_file],
        output="screen",
    )
    mapping = Node(
        package="fast_livo",
        executable="fastlivo_mapping",
        name="laserMapping",
        parameters=[params_file, camera_params_file],
        output="screen",
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            "params_file",
            default_value=os.path.join(config_dir, "fairy_orbbec_left_ir_livo_test.yaml"),
            description="Full path to the FAST-LIVO2 Fairy-Orbbec parameter file.",
        ),
        DeclareLaunchArgument(
            "camera_params_file",
            default_value=os.path.join(config_dir, "camera_orbbec_gemini336_left_ir.yaml"),
            description="Full path to the Orbbec left-IR camera parameter file.",
        ),
        camera_parameters,
        # FAST-LIVO2 reads camera intrinsics from parameter_blackboard during
        # construction.  Give that node time to expose its parameter service.
        TimerAction(period=1.0, actions=[mapping]),
    ])
