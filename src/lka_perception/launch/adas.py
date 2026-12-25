"""Urban ADAS stack + overlay window + benchmark logger (auto-detects CARLA/TM ports).

Runs unified_perception_node (1 process, 1 CUDA/TRT context) + control_suite_node (1 process
for Stanley, AEB, Lane Change, Arbiter) to minimize VRAM, SHM copies, and Python overhead.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from lka_bringup.carla_port import detect_carla_port, detect_tm_port


def _launch_setup(context, *args, **kwargs):
    host = LaunchConfiguration("host").perform(context)
    port = detect_carla_port(host=host, preferred_port=int(LaunchConfiguration("port").perform(context)))
    tm_port = detect_tm_port(preferred_port=int(LaunchConfiguration("tm_port").perform(context)))
    scenario = LaunchConfiguration("scenario").perform(context)
    run_tag = LaunchConfiguration("run_tag").perform(context)

    return [
        LogInfo(msg=f"[adas] CARLA {host}:{port}, TM port={tm_port}, scenario={scenario}"),
        Node(
            package="lka_perception",
            executable="unified_perception_node",
            name="unified_perception_node",
            output="screen",
            parameters=[
                {"ema_alpha": 0.45},
                {"half_lane_width_m": 1.75},
                {"corridor_half_width_m": 1.00},
                {"base_thresh": 0.45},
            ],
        ),
        Node(
            package="lka_control",
            executable="control_suite_node",
            output="screen",
            parameters=[
                {"host": host},
                {"port": port},
            ],
        ),
        Node(
            package="lka_bringup",
            executable="urban_traffic_spawner",
            name="urban_traffic_spawner",
            output="screen",
            parameters=[
                {"host": host},
                {"port": port},
                {"tm_port": tm_port},
                {"scenario": scenario},
            ],
        ),
        Node(
            package="lka_bringup",
            executable="camera_viewer",
            name="lane_overlay_viewer",
            output="screen",
            condition=IfCondition(LaunchConfiguration("enable_viewer")),
            parameters=[
                {"image_topic": "/lka/debug_lane_image"},
                {"window_width": 960},
                {"window_height": 540},
            ],
        ),
        Node(
            package="lka_bringup",
            executable="benchmark_logger",
            name="benchmark_logger_node",
            output="screen",
            sigterm_timeout="10",
            condition=IfCondition(LaunchConfiguration("enable_logger")),
            parameters=[{"run_tag": run_tag}],
        ),
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("host", default_value="localhost"),
            DeclareLaunchArgument("port", default_value="0", description="0 = auto-detect"),
            DeclareLaunchArgument("tm_port", default_value="0", description="0 = auto-detect"),
            DeclareLaunchArgument("scenario", default_value="normal_city"),
            DeclareLaunchArgument("enable_viewer", default_value="true"),
            DeclareLaunchArgument("enable_logger", default_value="true"),
            DeclareLaunchArgument("run_tag", default_value="adas"),
            OpaqueFunction(function=_launch_setup),
        ]
    )
