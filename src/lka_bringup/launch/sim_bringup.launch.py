"""CARLA simulation bringup with automatic RPC port detection."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from lka_bringup.carla_port import detect_carla_port


def _launch_setup(context, *args, **kwargs):
    bringup_share = get_package_share_directory("lka_bringup")
    bridge_share = get_package_share_directory("carla_ros_bridge")
    spawn_share = get_package_share_directory("carla_spawn_objects")
    objects_file = os.path.join(bringup_share, "config", "objects.json")

    host = LaunchConfiguration("host").perform(context)
    req_port = int(LaunchConfiguration("port").perform(context))
    port = detect_carla_port(host=host, preferred_port=req_port)
    fixed_dt = LaunchConfiguration("fixed_delta_seconds").perform(context)
    town = LaunchConfiguration("town").perform(context)
    mode_label = "auto-detected" if req_port <= 0 else "explicit"

    ticker_node = Node(
        package="lka_bringup",
        executable="sim_ticker",
        name="sim_ticker",
        output="screen",
        parameters=[
            {
                "host": host,
                "port": port,
                "fixed_delta_seconds": float(fixed_dt),
                "town": town,
            }
        ],
    )

    bridge_launch = TimerAction(
        period=4.0,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(bridge_share, "carla_ros_bridge.launch.py")
                ),
                launch_arguments={
                    "host": host,
                    "port": str(port),
                    "synchronous_mode": "True",
                    "passive": "True",
                    "fixed_delta_seconds": fixed_dt,
                    "town": town,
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

    return [
        LogInfo(msg=f"[sim_bringup] Using CARLA {host}:{port} ({mode_label}), town={town}"),
        ticker_node,
        bridge_launch,
        spawn_launch,
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("host", default_value="localhost"),
            DeclareLaunchArgument("port", default_value="0", description="0 = auto-detect"),
            DeclareLaunchArgument("fixed_delta_seconds", default_value="0.05"),
            DeclareLaunchArgument("town", default_value="Town10HD"),
            OpaqueFunction(function=_launch_setup),
        ]
    )
