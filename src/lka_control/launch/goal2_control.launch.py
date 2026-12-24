from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            Node(
                package="lka_control",
                executable="gt_lane_publisher",
                name="gt_lane_publisher",
                output="screen",
                parameters=[{"wheelbase": 2.875, "lookahead_m": 28.0}],
            ),
            Node(
                package="lka_control",
                executable="stanley_controller",
                name="stanley_controller",
                output="screen",
                parameters=[{"k_gain": 2.0, "k_soft": 1.0, "use_feedforward": True}],
            ),
            Node(
                package="lka_control",
                executable="longitudinal_arbiter",
                name="longitudinal_arbiter",
                output="screen",
                parameters=[{"target_speed_kmh": 35.0}],
            ),
        ]
    )
