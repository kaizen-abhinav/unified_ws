import math
import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Float32MultiArray, Int32
from nav_msgs.msg import Odometry
from carla_msgs.msg import CarlaEgoVehicleControl
from lka_msgs.msg import AebCommand, LaneState


class LongitudinalArbiterNode(Node):
    """PID cruise + closed-loop AEB stopping envelope + curvature cap + stream watchdogs."""

    def __init__(self, parameter_overrides=None):
        super().__init__("longitudinal_arbiter", parameter_overrides=parameter_overrides)
        self.declare_parameter("target_speed_kmh", 28.0)
        self.declare_parameter("kp", 0.35)
        self.declare_parameter("ki", 0.06)
        self.declare_parameter("kd", 0.02)
        self.declare_parameter("max_throttle", 0.55)
        self.declare_parameter("target_stop_gap_m", 6.0)
        self.declare_parameter("tl_stop_line_offset_m", 4.0)
        self.declare_parameter("comfort_decel_mps2", 2.4)
        self.declare_parameter("max_lat_accel_mps2", 2.2)

        target_kmh = self.get_parameter("target_speed_kmh").get_parameter_value().double_value
        self.target_speed = target_kmh / 3.6
        self.kp = self.get_parameter("kp").get_parameter_value().double_value
        self.ki = self.get_parameter("ki").get_parameter_value().double_value
        self.kd = self.get_parameter("kd").get_parameter_value().double_value
        self.max_throttle = self.get_parameter("max_throttle").get_parameter_value().double_value
        self.target_stop_gap = self.get_parameter("target_stop_gap_m").get_parameter_value().double_value
        self.tl_stop_offset = (
            self.get_parameter("tl_stop_line_offset_m").get_parameter_value().double_value
        )
        self.comfort_decel = self.get_parameter("comfort_decel_mps2").get_parameter_value().double_value
        self.max_lat_accel = self.get_parameter("max_lat_accel_mps2").get_parameter_value().double_value
        self.min_curve_speed = 12.0 / 3.6

        self.current_speed = 0.0
        self.latest_steer = 0.0
        self.curvature = 0.0
        self.aeb_active = False
        self.aeb_brake = 0.0
        self.aeb_dist = 99.0
        self.aeb_state = 0
        self.standstill_latched = False

        self.lc_reverse = False
        self.lc_speed_cap = 0.0
        self.junc_brake = 0.0
        self.junc_speed_cap = 0.0
        self.vision_tl_state = 0
        self.vision_tl_dist = 99.0
        self.vision_tl_hold_until = 0.0
        self.tl_stop_latched = False

        # Freshness watchdogs (only enforce lane/aeb timeouts once stream has appeared)
        self.odom_stamp = None
        self.lane_stamp = None
        self.aeb_stamp = None

        self.integral = 0.0
        self.prev_error = 0.0
        self.last_time = time.monotonic()

        self.create_subscription(Odometry, "/carla/hero/odometry", self._odom_cb, 10)
        self.create_subscription(LaneState, "/lka/lane_state", self._lane_cb, 10)
        self.create_subscription(Float32, "/lka/steer_cmd", self._steer_cb, 10)
        self.create_subscription(AebCommand, "/lka/aeb_cmd", self._aeb_cb, 10)
        self.create_subscription(Float32MultiArray, "/lka/lane_change_cmd", self._lc_cb, 10)
        self.create_subscription(Float32, "/lka/junction_brake", self._jb_cb, 10)
        self.create_subscription(Float32MultiArray, "/lka/junction_guidance", self._jg_cb, 10)
        self.create_subscription(Int32, "/lka/vision_tl_state", self._vtl_cb, 10)
        self.create_subscription(Float32, "/lka/vision_tl_dist", self._vtld_cb, 10)

        self.ctrl_pub = self.create_publisher(
            CarlaEgoVehicleControl, "/carla/hero/vehicle_control_cmd", 10
        )
        self.timer = self.create_timer(0.05, self._control_loop)
        self.get_logger().info(
            f"Cruise PID + Arbiter targeting {target_kmh:.1f} km/h ({self.target_speed:.2f} m/s) "
            f"[stop_gap={self.target_stop_gap:.1f}m, watchdogs ON]"
        )

    def _odom_cb(self, msg: Odometry):
        self.current_speed = math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y)
        self.odom_stamp = time.monotonic()

    def _lane_cb(self, msg: LaneState):
        self.lane_stamp = time.monotonic()
        self.curvature = float(msg.curvature) if msg.valid else 0.0

    def _steer_cb(self, msg: Float32):
        self.latest_steer = float(msg.data)

    def _aeb_cb(self, msg: AebCommand):
        self.aeb_stamp = time.monotonic()
        self.aeb_active = bool(msg.active and msg.brake > 0.05)
        self.aeb_brake = float(max(0.0, min(1.0, msg.brake)))
        self.aeb_dist = float(msg.obstacle_distance)
        self.aeb_state = int(msg.state)
        if not self.aeb_active and self.aeb_dist > (self.target_stop_gap + 3.0):
            self.standstill_latched = False

    def _vtl_cb(self, msg: Int32):
        self.vision_tl_state = int(msg.data)
        now = time.monotonic()
        if self.vision_tl_state == 3:
            self.vision_tl_hold_until = now + 0.6
        elif self.vision_tl_state == 2:
            # Stop on yellow only when safe stopping distance fits before the stop line
            d_stop = (self.current_speed * 0.4) + (self.current_speed**2) / (2.0 * 3.0) + self.tl_stop_offset
            if self.vision_tl_dist > d_stop:
                self.vision_tl_hold_until = now + 0.4
        elif self.vision_tl_state == 1:
            self.vision_tl_hold_until = 0.0
            self.tl_stop_latched = False

    def _vtld_cb(self, msg: Float32):
        self.vision_tl_dist = float(msg.data)
        if self.vision_tl_dist > 45.0:
            self.tl_stop_latched = False

    def _tl_envelope_cmd(self):
        """Stop-line-aware closed-loop deceleration instead of slamming 0.65 brake at 42m."""
        v = self.current_speed
        gap = self.vision_tl_dist
        if gap >= 90.0:
            return 0.0, 0.65, (v < 0.05)
        if self.tl_stop_latched or (v < 0.05 and gap <= self.tl_stop_offset + 8.0):
            self.tl_stop_latched = True
            return 0.0, 0.85, True
        dist_rem = max(0.0, gap - self.tl_stop_offset)
        if dist_rem <= 0.5:
            return 0.0, 0.75, False
        v_approach = min(self.target_speed, math.sqrt(2.0 * self.comfort_decel * dist_rem))
        if v > max(v_approach, 0.05):
            a_req = (v * v) / (2.0 * max(dist_rem, 0.1))
            brk = float(max(0.12, min(1.0, a_req * 0.12)))
            return 0.0, brk, False
        if dist_rem > 2.5 and v < 0.70 * v_approach:
            thr = float(max(0.22 if v < 0.2 else 0.0, min(0.32, 0.25 * (v_approach - v))))
            return thr, 0.0, False
        return 0.0, 0.22, False

    def _jb_cb(self, msg: Float32):
        self.junc_brake = float(msg.data)

    def _jg_cb(self, msg: Float32MultiArray):
        if len(msg.data) >= 8 and msg.data[0] > 0.5:
            self.junc_speed_cap = float(msg.data[7])
        else:
            self.junc_speed_cap = 0.0

    def _lc_cb(self, msg: Float32MultiArray):
        if len(msg.data) >= 6:
            self.lc_reverse = msg.data[4] > 0.5
            self.lc_speed_cap = float(msg.data[5])

    def _stale_streams(self, now: float) -> list[str]:
        stale = []
        if self.odom_stamp is not None and (now - self.odom_stamp) > 0.5:
            stale.append("odom")
        if self.lane_stamp is not None and (now - self.lane_stamp) > 0.75:
            stale.append("lane")
        if self.aeb_stamp is not None and (now - self.aeb_stamp) > 0.75:
            stale.append("aeb")
        return stale

    def _curvature_speed_cap(self) -> float:
        abs_k = abs(self.curvature)
        if abs_k < 1e-4:
            return self.target_speed
        return float(max(self.min_curve_speed, min(self.target_speed, math.sqrt(self.max_lat_accel / abs_k))))

    def _aeb_envelope_cmd(self):
        """Closed-loop stopping speed envelope prevents early dead-zone stalls."""
        v = self.current_speed
        gap = self.aeb_dist
        if self.standstill_latched or (v < 0.05 and gap <= self.target_stop_gap + 1.2):
            self.standstill_latched = True
            return 0.0, 0.90, True

        if gap <= self.target_stop_gap:
            return 0.0, max(0.85, self.aeb_brake), False

        dist_rem = max(0.0, gap - self.target_stop_gap)
        v_approach = min(self.target_speed, math.sqrt(2.0 * self.comfort_decel * dist_rem))
        # Urgent AEB state or moving faster than approach parabola -> modulate brake
        if self.aeb_state >= 2 or v > max(v_approach, 0.05):
            a_req = (v * v) / (2.0 * max(dist_rem, 0.1))
            brk = float(max(self.aeb_brake * 0.5, min(1.0, max(0.08, a_req * 0.10))))
            return 0.0, brk, False

        # Stopped or crawling far short of target gap -> release brake & creep smoothly
        if dist_rem > 1.2 and v < 0.70 * v_approach:
            thr = float(max(0.24 if v < 0.2 else 0.0, min(0.36, 0.28 * (v_approach - v))))
            return thr, 0.0, False

        return 0.0, max(0.18, self.aeb_brake), False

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

        stale = self._stale_streams(now)
        if stale:
            self.integral = 0.0
            self.prev_error = 0.0
            cmd.throttle = 0.0
            cmd.brake = 0.65
            cmd.hand_brake = self.current_speed < 0.05
            self.get_logger().warn(
                f"Watchdog controlled stop (stale: {','.join(stale)})", throttle_duration_sec=2.0
            )
            self.ctrl_pub.publish(cmd)
            return

        if self.lc_reverse:
            self.integral = 0.0
            self.prev_error = 0.0
            self.standstill_latched = False
            cmd.steer = 0.0
            cmd.reverse = True
            cmd.throttle = 0.28 if self.current_speed < 1.8 else 0.0
            cmd.brake = 0.0
        elif self.junc_brake > 0.1 or (now < self.vision_tl_hold_until):
            self.integral = 0.0
            self.prev_error = 0.0
            if now < self.vision_tl_hold_until and self.junc_brake <= 0.1:
                thr, brk, hb = self._tl_envelope_cmd()
                cmd.throttle = thr
                cmd.brake = max(self.aeb_brake if self.aeb_active else 0.0, brk)
                cmd.hand_brake = hb
            else:
                cmd.throttle = 0.0
                cmd.brake = max(self.aeb_brake if self.aeb_active else 0.0, self.junc_brake)
                cmd.hand_brake = self.current_speed < 0.05
        elif self.aeb_active or self.standstill_latched:
            self.integral = 0.0
            self.prev_error = 0.0
            thr, brk, hb = self._aeb_envelope_cmd()
            cmd.throttle = thr
            cmd.brake = brk
            cmd.hand_brake = hb
        else:
            eff_target = min(self.target_speed, self._curvature_speed_cap())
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
