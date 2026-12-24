"""Urban ADAS stack + overlay window + benchmark logger (auto-detects CARLA/TM ports)."""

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
            executable="lane_perception_node",
            name="lane_perception_node",
            output="screen",
            parameters=[
                {"ema_alpha": 0.45},
                {"half_lane_width_m": 1.75},
                {"corridor_half_width_m": 1.00},
            ],
        ),
        Node(
            package="lka_perception",
            executable="rtdetr_detector_node",
            name="rtdetr_detector_node",
            output="screen",
            parameters=[
                {"model_id": "PekingU/rtdetr_r18vd"},
                {"base_thresh": 0.52},
            ],
        ),
        Node(
            package="lka_control",
            executable="stanley_controller",
            name="stanley_controller",
            output="screen",
            parameters=[
                {"k_gain": 1.05},
                {"k_soft": 2.5},
                {"k_heading": 0.75},
                {"k_yaw_damp": 0.22},
                {"use_feedforward": False},
            ],
        ),
        Node(
            package="lka_control",
            executable="radar_aeb_node",
            name="radar_aeb_node",
            output="screen",
            parameters=[
                {"corridor_half_width_m": 1.00},
                {"max_range_m": 35.0},
            ],
        ),
        Node(
            package="lka_control",
            executable="lane_change_manager",
            name="lane_change_manager",
            output="screen",
            parameters=[
                {"host": host},
                {"port": port},
                {"trigger_distance_m": 28.0},
                {"lane_width_m": 3.50},
                {"maneuver_length_m": 18.0},
                {"maneuver_speed_kmh": 22.0},
            ],
        ),
        Node(
            package="lka_control",
            executable="longitudinal_arbiter",
            name="longitudinal_arbiter",
            output="screen",
            parameters=[{"target_speed_kmh": 28.0}],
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
