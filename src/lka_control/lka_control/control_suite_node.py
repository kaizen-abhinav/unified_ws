"""Single-process control suite running Stanley, Radar AEB, Lane Change, and Arbiter together.

Eliminates 3 Python interpreter heaps and 3 Zenoh sessions while keeping standalone executables
and exact ROS topic contracts intact. Per-node default MutuallyExclusiveCallbackGroup prevents
concurrent state access inside any node, while MultiThreadedExecutor keeps CARLA RPC inside
lane_change_manager from blocking steering/AEB/arbiter callbacks.
"""

from __future__ import annotations

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter

from lka_control.lane_change_manager import LaneChangeManagerNode
from lka_control.longitudinal_arbiter import LongitudinalArbiterNode
from lka_control.radar_aeb_node import RadarAebNode
from lka_control.stanley_controller import StanleyControllerNode


def main(args=None):
    rclpy.init(args=args)
    # Match adas.py tuned parameters cleanly inside each node's own namespace
    stanley_overrides = [
        Parameter("k_gain", value=1.05),
        Parameter("k_soft", value=2.5),
        Parameter("k_heading", value=0.75),
        Parameter("k_yaw_damp", value=0.22),
        Parameter("use_feedforward", value=False),
    ]
    aeb_overrides = [
        Parameter("corridor_half_width_m", value=1.00),
        Parameter("max_range_m", value=35.0),
    ]
    lc_overrides = [
        Parameter("trigger_distance_m", value=28.0),
        Parameter("lane_width_m", value=3.50),
        Parameter("maneuver_length_m", value=18.0),
        Parameter("maneuver_speed_kmh", value=22.0),
    ]
    arb_overrides = [
        Parameter("target_speed_kmh", value=28.0),
    ]

    nodes = [
        StanleyControllerNode(parameter_overrides=stanley_overrides),
        RadarAebNode(parameter_overrides=aeb_overrides),
        LaneChangeManagerNode(parameter_overrides=lc_overrides),
        LongitudinalArbiterNode(parameter_overrides=arb_overrides),
    ]
    executor = MultiThreadedExecutor(num_threads=2)
    for n in nodes:
        executor.add_node(n)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        for n in nodes:
            executor.remove_node(n)
            n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
