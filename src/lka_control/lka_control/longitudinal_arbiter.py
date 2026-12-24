import math
import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Float32MultiArray, Int32
from nav_msgs.msg import Odometry
from carla_msgs.msg import CarlaEgoVehicleControl
from lka_msgs.msg import AebCommand


class LongitudinalArbiterNode(Node):
    def __init__(self):
        super().__init__("longitudinal_arbiter")
        self.declare_parameter("target_speed_kmh", 28.0)
        self.declare_parameter("kp", 0.35)
        self.declare_parameter("ki", 0.06)
        self.declare_parameter("kd", 0.02)
        self.declare_parameter("max_throttle", 0.55)

        target_kmh = self.get_parameter("target_speed_kmh").get_parameter_value().double_value
        self.target_speed = target_kmh / 3.6
        self.kp = self.get_parameter("kp").get_parameter_value().double_value
        self.ki = self.get_parameter("ki").get_parameter_value().double_value
        self.kd = self.get_parameter("kd").get_parameter_value().double_value
        self.max_throttle = self.get_parameter("max_throttle").get_parameter_value().double_value

        self.current_speed = 0.0
        self.latest_steer = 0.0
        self.aeb_active = False
        self.aeb_brake = 0.0

        self.lc_reverse = False
        self.lc_speed_cap = 0.0
        self.junc_brake = 0.0
        self.junc_speed_cap = 0.0
        self.vision_tl_state = 0
        self.vision_tl_hold_until = 0.0

        self.integral = 0.0
        self.prev_error = 0.0
        self.last_time = time.monotonic()

        self.create_subscription(Odometry, "/carla/hero/odometry", self._odom_cb, 10)
        self.create_subscription(Float32, "/lka/steer_cmd", self._steer_cb, 10)
        self.create_subscription(AebCommand, "/lka/aeb_cmd", self._aeb_cb, 10)
        self.create_subscription(Float32MultiArray, "/lka/lane_change_cmd", self._lc_cb, 10)
        self.create_subscription(Float32, "/lka/junction_brake", self._jb_cb, 10)
        self.create_subscription(Float32MultiArray, "/lka/junction_guidance", self._jg_cb, 10)
        self.create_subscription(Int32, "/lka/vision_tl_state", self._vtl_cb, 10)

        self.ctrl_pub = self.create_publisher(
            CarlaEgoVehicleControl, "/carla/hero/vehicle_control_cmd", 10
        )
        self.timer = self.create_timer(0.05, self._control_loop)
        self.get_logger().info(
            f"Cruise PID + Arbiter targeting {target_kmh:.1f} km/h ({self.target_speed:.2f} m/s)"
        )

    def _odom_cb(self, msg: Odometry):
        self.current_speed = math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y)

    def _steer_cb(self, msg: Float32):
        self.latest_steer = float(msg.data)

    def _aeb_cb(self, msg: AebCommand):
        self.aeb_active = bool(msg.active and msg.brake > 0.05)
        self.aeb_brake = float(max(0.0, min(1.0, msg.brake)))

    def _vtl_cb(self, msg: Int32):
        self.vision_tl_state = int(msg.data)
        if self.vision_tl_state == 3:
            self.vision_tl_hold_until = time.monotonic() + 0.6

    def _jb_cb(self, msg: Float32):
        self.junc_brake = float(msg.data)

    def _jg_cb(self, msg: Float32MultiArray):
        if len(msg.data) >= 8 and msg.data[0] > 0.5:
            self.junc_speed_cap = float(msg.data[7])
        else:
            self.junc_speed_cap = 0.0
        self.vision_tl_state = 0
        self.vision_tl_hold_until = 0.0

    def _lc_cb(self, msg: Float32MultiArray):
        if len(msg.data) >= 6:
            self.lc_reverse = msg.data[4] > 0.5
            self.lc_speed_cap = float(msg.data[5])

    def _control_loop(self):
        now = time.monotonic()
        dt = max(1e-3, min(0.2, now - self.last_time))
        self.last_time = now

        cmd = CarlaEgoVehicleControl()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.steer = float(max(-1.0, min(1.0, self.latest_steer)))
        cmd.hand_brake = False
        cmd.reverse = False
        cmd.manual_gear_shift = False

        if self.lc_reverse:
            self.integral = 0.0
            self.prev_error = 0.0
            cmd.steer = 0.0
            cmd.reverse = True
            cmd.throttle = 0.28 if self.current_speed < 1.8 else 0.0
            cmd.brake = 0.0
        elif (
            self.junc_brake > 0.1
            or self.aeb_active
            or (time.monotonic() < self.vision_tl_hold_until)
        ):
            self.integral = 0.0
            self.prev_error = 0.0
            cmd.throttle = 0.0
            vis_brk = 0.65 if (time.monotonic() < self.vision_tl_hold_until) else 0.0
            cmd.brake = max(self.aeb_brake, self.junc_brake, vis_brk)
        else:
            eff_target = self.target_speed
            if self.lc_speed_cap > 0.5:
                eff_target = min(eff_target, self.lc_speed_cap / 3.6)
            if self.junc_speed_cap > 0.5:
                eff_target = min(eff_target, self.junc_speed_cap / 3.6)

            error = eff_target - self.current_speed
            self.integral = max(-4.0, min(4.0, self.integral + error * dt))
            derivative = (error - self.prev_error) / dt
            self.prev_error = error

            raw_u = self.kp * error + self.ki * self.integral + self.kd * derivative
            if raw_u >= 0.0:
                cmd.throttle = float(min(self.max_throttle, raw_u))
                cmd.brake = 0.0
            else:
                cmd.throttle = 0.0
                cmd.brake = float(min(0.4, -0.5 * raw_u)) if error < -0.3 else 0.0

        self.ctrl_pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = LongitudinalArbiterNode()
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
