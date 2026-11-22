import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config_dir = os.path.join(get_package_share_directory("fast_livo"), "config")
    params_file = LaunchConfiguration("params_file")
    camera_params_file = LaunchConfiguration("camera_params_file")

    return LaunchDescription([
        DeclareLaunchArgument(
            "params_file",
            default_value=os.path.join(config_dir, "fairy_orbbec_left_ir_livo_test.yaml"),
            description="Full path to the Fairy and Orbbec FAST-LIVO2 test parameters.",
        ),
        DeclareLaunchArgument(
            "camera_params_file",
            default_value=os.path.join(config_dir, "camera_orbbec_gemini336_left_ir.yaml"),
            description="Full path to the Orbbec left IR camera parameters.",
        ),
        Node(
            package="fast_livo",
            executable="fastlivo_mapping",
            name="laserMapping",
            parameters=[params_file, camera_params_file],
            output="screen",
        ),
    ])
