import math
import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32
from nav_msgs.msg import Odometry
from lka_msgs.msg import LaneState


class StanleyControllerNode(Node):
    def __init__(self, parameter_overrides=None):
        super().__init__("stanley_controller", parameter_overrides=parameter_overrides)
        self.declare_parameter("k_gain", 1.05)
        self.declare_parameter("k_soft", 2.5)
        self.declare_parameter("k_heading", 0.75)
        self.declare_parameter("k_yaw_damp", 0.22)
        self.declare_parameter("wheelbase_m", 2.875)
        self.declare_parameter("max_steer_angle_rad", 1.2217)
        self.declare_parameter("max_steer_rate", 0.90)
        self.declare_parameter("use_feedforward", True)

        self.k_gain = self.get_parameter("k_gain").get_parameter_value().double_value
        self.k_soft = self.get_parameter("k_soft").get_parameter_value().double_value
        self.k_heading = self.get_parameter("k_heading").get_parameter_value().double_value
        self.k_yaw_damp = self.get_parameter("k_yaw_damp").get_parameter_value().double_value
        self.wheelbase = self.get_parameter("wheelbase_m").get_parameter_value().double_value
        self.max_steer_rad = (
            self.get_parameter("max_steer_angle_rad").get_parameter_value().double_value
        )
        self.max_steer_rate = (
            self.get_parameter("max_steer_rate").get_parameter_value().double_value
        )
        self.use_ff = self.get_parameter("use_feedforward").get_parameter_value().bool_value

        self.speed = 0.0
        self.yaw_rate = 0.0
        self.prev_steer = 0.0
        self.last_t = time.monotonic()

        self.create_subscription(Odometry, "/carla/hero/odometry", self._odom_cb, 10)
        self.create_subscription(LaneState, "/lka/lane_state", self._lane_cb, 10)
        self.steer_pub = self.create_publisher(Float32, "/lka/steer_cmd", 10)
        self.get_logger().info(
            f"Stanley controller active (k={self.k_gain}, k_soft={self.k_soft}, "
            f"k_yaw={self.k_yaw_damp}, ff={self.use_ff}, max_rate={self.max_steer_rate}/s)"
        )

    def _odom_cb(self, msg: Odometry):
        self.speed = math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y)
        raw_yr = float(msg.twist.twist.angular.z)
        self.yaw_rate = 0.75 * self.yaw_rate + 0.25 * raw_yr

    def _lane_cb(self, msg: LaneState):
        now = time.monotonic()
        dt = max(1e-3, min(0.2, now - self.last_t))
        self.last_t = now

        out = Float32()
        if self.speed < 0.05:
            out.data = float(self.prev_steer)
            self.steer_pub.publish(out)
            return

        if not msg.valid:
            target_steer = 0.0
        else:
            e_fa = float(msg.cross_track_error)
            psi_e = float(msg.heading_error)
            kappa = float(msg.curvature)

            # Tiny deadband damps straight-road perception micro-jitter without hurting tracking
            if abs(e_fa) < 0.02:
                e_fa = 0.0
            if abs(psi_e) < 0.005:
                psi_e = 0.0

            cte_term = math.atan2(self.k_gain * e_fa, self.speed + self.k_soft)
            # Smoothly blend curvature feedforward above |kappa| > 0.004 (no step jerk at 0.025)
            ff_blend = max(0.0, min(1.0, (abs(kappa) - 0.004) / 0.008)) if self.use_ff else 0.0
            ff_term = ff_blend * math.atan(self.wheelbase * kappa)

            delta_rad = (
                -(self.k_heading * psi_e + cte_term + ff_term) + self.k_yaw_damp * self.yaw_rate
            )
            target_steer = float(max(-1.0, min(1.0, delta_rad / self.max_steer_rad)))

        # Slightly tighter steer-rate limit at higher speed for stability
        eff_rate = self.max_steer_rate * max(0.65, min(1.0, 1.15 - 0.04 * self.speed))
        max_delta = eff_rate * dt
        steer_cmd = self.prev_steer + max(
            -max_delta, min(max_delta, target_steer - self.prev_steer)
        )
        self.prev_steer = steer_cmd

        out.data = float(steer_cmd)
        self.steer_pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = StanleyControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
