import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    bringup_share = get_package_share_directory("lka_bringup")
    bridge_share = get_package_share_directory("carla_ros_bridge")
    spawn_share = get_package_share_directory("carla_spawn_objects")

    objects_file = os.path.join(bringup_share, "config", "objects.json")

    ticker_node = Node(
        package="lka_bringup",
        executable="sim_ticker",
        name="sim_ticker",
        output="screen",
        parameters=[{"fixed_delta_seconds": 0.05, "town": "Town10HD"}],
    )

    bridge_launch = TimerAction(
        period=4.0,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(bridge_share, "carla_ros_bridge.launch.py")
                ),
                launch_arguments={
                    "synchronous_mode": "True",
                    "passive": "True",
                    "fixed_delta_seconds": "0.05",
                    "town": "Town10HD",
                }.items(),
            )
        ],
    )

    spawn_launch = TimerAction(
        period=7.0,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(spawn_share, "carla_spawn_objects.launch.py")
                ),
                launch_arguments={
                    "objects_definition_file": objects_file,
                }.items(),
            )
        ],
    )

    return LaunchDescription(
        [
            ticker_node,
            bridge_launch,
            spawn_launch,
        ]
    )
