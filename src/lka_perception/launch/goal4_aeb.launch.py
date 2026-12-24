import os
from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node


def generate_launch_description():
    traffic_script = os.path.expanduser("~/CARLA_0.9.16/PythonAPI/examples/generate_traffic.py")

    return LaunchDescription(
        [
            Node(
                package="lka_perception",
                executable="lane_perception_node",
                name="lane_perception_node",
                output="screen",
                parameters=[
                    {"ema_alpha": 0.45},
                    {"half_lane_width_m": 1.75},
                    {"corridor_half_width_m": 1.10},
                ],
            ),
            Node(
                package="lka_perception",
                executable="rtdetr_detector_node",
                name="rtdetr_detector_node",
                output="screen",
                parameters=[
                    {"model_id": "PekingU/rtdetr_r18vd"},
                    {"score_thresh": 0.45},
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
                    {"corridor_half_width_m": 1.10},
                    {"max_range_m": 38.0},
                ],
            ),
            Node(
                package="lka_control",
                executable="lane_change_manager",
                name="lane_change_manager",
                output="screen",
                parameters=[
                    {"trigger_distance_m": 34.0},
                    {"lane_width_m": 3.50},
                    {"maneuver_length_m": 22.0},
                    {"maneuver_speed_kmh": 25.0},
                ],
            ),
            Node(
                package="lka_control",
                executable="longitudinal_arbiter",
                name="longitudinal_arbiter",
                output="screen",
                parameters=[{"target_speed_kmh": 35.0}],
            ),
            ExecuteProcess(
                cmd=[
                    "python3",
                    traffic_script,
                    "-n",
                    "80",
                    "-w",
                    "0",
                    "--safe",
                    "--asynch",
                ],
                output="screen",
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
