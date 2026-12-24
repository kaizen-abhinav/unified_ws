from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            Node(
                package="lka_perception",
                executable="lane_perception_node",
                name="lane_perception_node",
                output="screen",
                parameters=[{"ema_alpha": 0.45}, {"half_lane_width_m": 1.75}],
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
                executable="longitudinal_arbiter",
                name="longitudinal_arbiter",
                output="screen",
                parameters=[{"target_speed_kmh": 35.0}],
            ),
            Node(
                package="lka_bringup",
                executable="camera_viewer",
                name="lane_overlay_viewer",
                output="screen",
                parameters=[
                    {"image_topic": "/lka/debug_lane_image"},
                    {"window_width": 960},
                    {"window_height": 540},
                ],
            ),
        ]
    )
