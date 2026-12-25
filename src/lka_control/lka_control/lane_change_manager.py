import math
import time
import carla
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32MultiArray, String
from lka_msgs.msg import LaneState, AebCommand


def _dot2d(a, b) -> float:
    return float(a.x * b.x + a.y * b.y)


def _wrap_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def _quat_to_yaw(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class LaneChangeManagerNode(Node):
    """Executes smooth minimum-jerk quintic lane shifts when an obstacle is detected ahead."""

    def __init__(self, parameter_overrides=None):
        super().__init__("lane_change_manager", parameter_overrides=parameter_overrides)
        self.declare_parameter("trigger_distance_m", 34.0)
        self.declare_parameter("lane_width_m", 3.50)
        self.declare_parameter("maneuver_length_m", 22.0)
        self.declare_parameter("maneuver_speed_kmh", 25.0)

        self.trigger_dist_m = (
            self.get_parameter("trigger_distance_m").get_parameter_value().double_value
        )
        self.default_lane_w = self.get_parameter("lane_width_m").get_parameter_value().double_value
        self.default_len_m = (
            self.get_parameter("maneuver_length_m").get_parameter_value().double_value
        )
        self.maneuver_speed_kmh = (
            self.get_parameter("maneuver_speed_kmh").get_parameter_value().double_value
        )

        self.ego_speed = 0.0
        self.ego_yaw = 0.0
        self.aeb_state = 0
        self.aeb_dist = 99.0
        self.poly_coeffs = [0.0, 0.0, 0.0]
        self.lane_curvature = 0.0
        self.lane_valid = False

        self.vis_adj = [0.0, 3.50, 0.0, -3.50]
        self.radar_pts = np.empty((0, 4), dtype=np.float32)

        self.state = "IDLE"
        self.direction = 0.0
        self.target_width = self.default_lane_w
        self.eff_len_m = self.default_len_m
        self.crossed_divider = False
        self.handoff_residual = 0.0
        self.prev_c0 = 0.0
        self.switch_seq = 0
        self.cooldown_until = 0.0
        self.status_str = "LKA CRUISE"

        self.s_dist = 0.0
        self.lat_progress_m = 0.0
        self.road_yaw = 0.0
        self.last_step_t = time.monotonic()

        self.world = None
        self.carla_map = None
        self.hero = None
        try:
            from lka_bringup.carla_port import detect_carla_port

            host = self.declare_parameter("host", "localhost").get_parameter_value().string_value
            req_port = self.declare_parameter("port", 0).get_parameter_value().integer_value
            port = detect_carla_port(host=host, preferred_port=req_port)
            client = carla.Client(host, port)
            client.set_timeout(2.0)
            self.world = client.get_world()
            self.carla_map = self.world.get_map()
        except Exception as exc:
            self.get_logger().warn(
                f"CARLA blind-spot helper unavailable ({exc}); using vision+radar only"
            )

        self.create_subscription(Odometry, "/carla/hero/odometry", self._odom_cb, 1)
        self.create_subscription(AebCommand, "/lka/aeb_cmd", self._aeb_cb, 1)
        self.create_subscription(LaneState, "/lka/lane_state", self._lane_cb, 1)
        self.create_subscription(Float32MultiArray, "/lka/adjacent_lanes", self._adj_cb, 1)
        self.create_subscription(Float32MultiArray, "/lka/radar_debug_points", self._radar_cb, 1)

        self.cmd_pub = self.create_publisher(Float32MultiArray, "/lka/lane_change_cmd", 10)
        self.status_pub = self.create_publisher(String, "/lka/lane_change_status", 10)
        self.timer = self.create_timer(0.05, self._step)
        self.get_logger().info(
            f"Minimum-Jerk Quintic Lane Shift Manager active "
            f"(trigger <= {self.trigger_dist_m:.1f}m, len={self.default_len_m:.1f}m)"
        )

    def _find_hero(self):
        if self.world is None:
            return None
        if self.hero is not None and self.hero.is_alive:
            return self.hero
        for actor in self.world.get_actors().filter("vehicle.*"):
            if actor.attributes.get("role_name") == "hero":
                self.hero = actor
                return actor
        return None

    def _odom_cb(self, msg: Odometry):
        self.ego_speed = math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y)
        self.ego_yaw = _quat_to_yaw(msg.pose.pose.orientation)

    def _aeb_cb(self, msg: AebCommand):
        self.aeb_state = int(msg.state)
        self.aeb_dist = float(msg.obstacle_distance)

    def _lane_cb(self, msg: LaneState):
        self.lane_valid = bool(msg.valid)
        if msg.valid and len(msg.poly_coeffs) >= 3:
            self.poly_coeffs = [
                float(msg.poly_coeffs[0]),
                float(msg.poly_coeffs[1]),
                float(msg.poly_coeffs[2]),
            ]
            self.lane_curvature = float(msg.curvature)

    def _adj_cb(self, msg: Float32MultiArray):
        if len(msg.data) >= 4:
            self.vis_adj = [float(v) for v in msg.data[:4]]

    def _radar_cb(self, msg: Float32MultiArray):
        if len(msg.data) >= 4:
            self.radar_pts = np.array(msg.data, dtype=np.float32).reshape((-1, 4))
        else:
            self.radar_pts = np.empty((0, 4), dtype=np.float32)

    def _check_map_lanes(self):
        hero = self._find_hero()
        if hero is None or self.carla_map is None:
            return False, False
        tf = hero.get_transform()
        fwd = tf.get_forward_vector()
        wp = self.carla_map.get_waypoint(
            tf.location, project_to_road=True, lane_type=carla.LaneType.Driving
        )
        if wp is None:
            return False, False
        if _dot2d(wp.transform.get_forward_vector(), fwd) < 0.3:
            for c in (wp.get_left_lane(), wp.get_right_lane()):
                if (
                    c is not None
                    and c.lane_type == carla.LaneType.Driving
                    and _dot2d(c.transform.get_forward_vector(), fwd) > 0.5
                ):
                    wp = c
                    break
        l_wp = wp.get_left_lane()
        r_wp = wp.get_right_lane()
        l_ok = (
            l_wp is not None
            and l_wp.lane_type == carla.LaneType.Driving
            and _dot2d(l_wp.transform.get_forward_vector(), fwd) > 0.5
        )
        r_ok = (
            r_wp is not None
            and r_wp.lane_type == carla.LaneType.Driving
            and _dot2d(r_wp.transform.get_forward_vector(), fwd) > 0.5
        )
        return l_ok, r_ok

    def _is_side_clear(self, lane_offset_y: float) -> bool:
        c0, c1, c2 = self.poly_coeffs if self.lane_valid else (0.0, 0.0, 0.0)

        # Forward radar check in target lane (0.5m to 38m ahead)
        if len(self.radar_pts) > 0:
            xb = self.radar_pts[:, 0]
            yb = self.radar_pts[:, 1]
            in_range = (xb >= 0.5) & (xb <= 38.0)
            y_target = (c0 + lane_offset_y) + c1 * xb + c2 * (xb**2)
            if np.sum(in_range & (np.abs(yb - y_target) <= 1.35)) >= 1:
                return False

        # Extended adjacent-lane envelope (-16m behind to +42m ahead) to avoid slow traffic
        hero = self._find_hero()
        if hero is not None and self.world is not None:
            h_tf = hero.get_transform()
            h_loc = h_tf.location
            fwd = h_tf.get_forward_vector()
            left_x, left_y = -fwd.y, fwd.x

            for actor in self.world.get_actors().filter("vehicle.*"):
                if actor.id == hero.id or not actor.is_alive:
                    continue
                loc = actor.get_location()
                dx = loc.x - h_loc.x
                dy = loc.y - h_loc.y
                if abs(dx) > 50.0 or abs(dy) > 50.0 or abs(loc.z - h_loc.z) > 2.5:
                    continue
                long_m = dx * fwd.x + dy * fwd.y
                lat_left_m = dx * left_x + dy * left_y
                if -16.0 <= long_m <= 42.0 and abs(lat_left_m - lane_offset_y) <= 1.65:
                    return False

        return True

    def _select_best_lane(self):
        vis_l_ok = self.vis_adj[0] > 0.5
        vis_r_ok = self.vis_adj[2] > 0.5
        map_l_ok, map_r_ok = self._check_map_lanes()

        left_exists = vis_l_ok or map_l_ok
        right_exists = vis_r_ok or map_r_ok

        left_w = abs(self.vis_adj[1]) if vis_l_ok else self.default_lane_w
        right_w = abs(self.vis_adj[3]) if vis_r_ok else self.default_lane_w

        if left_exists and self._is_side_clear(+left_w):
            return +1.0, left_w
        if right_exists and self._is_side_clear(-right_w):
            return -1.0, right_w
        return 0.0, self.default_lane_w

    def _begin_changing(self, direction: float, lane_w: float):
        self.direction = direction
        self.target_width = lane_w
        self.eff_len_m = float(np.clip(self.aeb_dist - 3.0, 14.0, self.default_len_m))
        self.s_dist = 0.0
        self.lat_progress_m = 0.0
        self.road_yaw = self.ego_yaw + (math.atan(self.poly_coeffs[1]) if self.lane_valid else 0.0)
        self.prev_c0 = self.poly_coeffs[0]
        self.crossed_divider = False
        self.handoff_residual = 0.0
        self.state = "CHANGING"
        side_name = "LEFT" if direction > 0 else "RIGHT"
        self.get_logger().info(
            f"Obstacle ahead at {self.aeb_dist:.1f}m -> "
            f"quintic shift {side_name} over {self.eff_len_m:.1f}m"
        )

    def _step(self):
        now = time.monotonic()
        dt = max(1e-3, min(0.2, now - self.last_step_t))
        self.last_step_t = now

        active = 0.0
        lat_offset = 0.0
        head_offset = 0.0
        reverse_req = 0.0
        speed_cap = 0.0
        fallback_cte = 0.0
        fallback_psi = 0.0
        tau = 0.0

        if self.state == "IDLE":
            obstacle_ahead = (self.aeb_state >= 1) and (2.0 < self.aeb_dist <= self.trigger_dist_m)
            # Only initiate moving lane shift when car is settled near center of current lane
            centered_in_lane = (not self.lane_valid) or (abs(self.poly_coeffs[0]) < 0.75)
            if obstacle_ahead and centered_in_lane and now >= self.cooldown_until:
                chosen_dir, chosen_w = self._select_best_lane()
                if chosen_dir != 0.0:
                    self._begin_changing(chosen_dir, chosen_w)
                else:
                    self.status_str = f"OBSTACLE ({self.aeb_dist:.1f}m) - ADJACENT BUSY"
            else:
                self.status_str = "LKA CRUISE"

        if self.state == "CHANGING":
            active = 1.0
            speed_cap = self.maneuver_speed_kmh

            ds = self.ego_speed * dt
            self.s_dist += ds
            self.road_yaw = _wrap_angle(self.road_yaw + self.lane_curvature * ds)
            rel_yaw = _wrap_angle(self.ego_yaw - self.road_yaw)
            self.lat_progress_m += math.sin(rel_yaw) * ds

            tau = min(1.0, max(0.0, self.s_dist / self.eff_len_m))
            # Minimum-jerk quintic polynomial: zero initial/final lateral velocity & acceleration
            s = (tau**3) * (10.0 - 15.0 * tau + 6.0 * (tau**2))
            ds_dtau = 30.0 * (tau**2) * ((1.0 - tau) ** 2)

            y_des = self.direction * self.target_width * s
            dy_ds = self.direction * self.target_width * (ds_dtau / self.eff_len_m)
            head_offset = float(np.clip(math.atan(dy_ds), -0.26, 0.26))

            c0 = self.poly_coeffs[0]
            if self.lane_valid and not self.crossed_divider and tau >= 0.45:
                jumped_to_new = (self.direction * (c0 - self.prev_c0)) > 2.0
                crossed_odom = (self.direction * self.lat_progress_m) >= (0.50 * self.target_width)
                if jumped_to_new or crossed_odom:
                    self.crossed_divider = True
                    if not jumped_to_new:
                        self.switch_seq += 1
                    # Decay only the unmatched residual if lane jump != full target_width
                    actual_shift = (c0 - self.prev_c0) if jumped_to_new else (self.direction * self.target_width)
                    self.handoff_residual = float(
                        np.clip((self.direction * self.target_width) - actual_shift, -1.5, 1.5)
                    )
            if self.lane_valid:
                self.prev_c0 = c0

            if not self.crossed_divider:
                lat_offset = y_des
            else:
                self.handoff_residual *= math.exp(-dt / 0.25)
                lat_offset = (y_des - (self.direction * self.target_width)) + self.handoff_residual

            fallback_cte = float(y_des - self.lat_progress_m)
            fallback_psi = float(head_offset - rel_yaw)

            side_name = "LEFT" if self.direction > 0 else "RIGHT"
            self.status_str = f"LANE SHIFT {side_name} ({int(tau * 100)}%)"

            settled_vis = self.lane_valid and self.crossed_divider and abs(c0 + lat_offset) < 0.35
            settled_odom = abs(self.lat_progress_m - self.direction * self.target_width) < 0.35
            if tau >= 1.0 and (settled_vis or settled_odom):
                self.state = "IDLE"
                self.direction = 0.0
                self.crossed_divider = False
                self.cooldown_until = now + 3.5
                self.switch_seq += 1
                self.status_str = "LKA CRUISE"
                self.get_logger().info(f"Completed {side_name} lane shift; resuming 35 km/h cruise")

        cmd = Float32MultiArray()
        cmd.data = [
            float(active),
            float(self.direction),
            float(lat_offset),
            float(head_offset),
            float(reverse_req),
            float(speed_cap),
            float(self.switch_seq),
            float(fallback_cte),
            float(fallback_psi),
            float(1.0 if self.crossed_divider else 0.0),
            float(tau),
        ]
        self.cmd_pub.publish(cmd)

        st = String()
        st.data = self.status_str
        self.status_pub.publish(st)


def main(args=None):
    rclpy.init(args=args)
    node = LaneChangeManagerNode()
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
