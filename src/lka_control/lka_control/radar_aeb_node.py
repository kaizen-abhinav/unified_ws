import math
import time
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32MultiArray
from lka_msgs.msg import LaneState, AebCommand

VEHICLE_CLASSES = {1, 2, 3, 4, 5, 6}  # person, bicycle, car, motorcycle, bus, truck


def trapmf(x: float, a: float, b: float, c: float, d: float) -> float:
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if a < x < b:
        return (x - a) / max(1e-6, b - a)
    return (d - x) / max(1e-6, d - c)


def trimf(x: float, a: float, b: float, c: float) -> float:
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if a < x < b:
        return (x - a) / max(1e-6, b - a)
    return (c - x) / max(1e-6, c - b)


class RadarAebNode(Node):
    """Curved-corridor camera-radar fused fuzzy AEB with multi-frame ghost filtering."""

    def __init__(self, parameter_overrides=None):
        super().__init__("radar_aeb_node", parameter_overrides=parameter_overrides)
        self.declare_parameter("radar_x_offset", 2.2)
        self.declare_parameter("radar_z_offset", 0.8)
        self.declare_parameter("cam_x_offset", 1.6)
        self.declare_parameter("img_w", 1280.0)
        self.declare_parameter("fov_deg", 90.0)
        self.declare_parameter("corridor_half_width_m", 1.10)
        self.declare_parameter("max_range_m", 40.0)
        self.declare_parameter("radar_min_persist_frames", 3)

        self.radar_x = self.get_parameter("radar_x_offset").get_parameter_value().double_value
        self.radar_z = self.get_parameter("radar_z_offset").get_parameter_value().double_value
        self.cam_x = self.get_parameter("cam_x_offset").get_parameter_value().double_value
        self.img_w = self.get_parameter("img_w").get_parameter_value().double_value
        fov_deg = self.get_parameter("fov_deg").get_parameter_value().double_value
        self.fx = self.img_w / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
        self.cx = self.img_w * 0.5
        self.corridor_hw = (
            self.get_parameter("corridor_half_width_m").get_parameter_value().double_value
        )
        self.max_range = self.get_parameter("max_range_m").get_parameter_value().double_value
        self.min_persist = self.get_parameter("radar_min_persist_frames").get_parameter_value().integer_value

        self.ego_speed = 0.0
        self.lane_valid = False
        self.poly_coeffs = [0.0, 0.0, 0.0]
        self.lane_stamp = 0.0

        # Latest vision detections: list of (x_base, y_base, est_dist, az_rad, track_id)
        self.vis_objs = []
        self.vis_stamp = 0.0
        self.prev_vis_dist = {}
        self.prev_vis_t = {}

        self.lc_active = False
        self.lc_dir = 0.0
        self.lc_reverse = False
        self.lc_crossed = False

        self.standstill_hold = False
        self.clear_frames = 0
        self.radar_persist_frames = 0

        self.create_subscription(Odometry, "/carla/hero/odometry", self._odom_cb, 1)
        self.create_subscription(LaneState, "/lka/lane_state", self._lane_cb, 1)
        self.create_subscription(Float32MultiArray, "/lka/detected_objects", self._det_cb, 1)
        self.create_subscription(Float32MultiArray, "/lka/lane_change_cmd", self._lc_cb, 10)
        self.create_subscription(PointCloud2, "/carla/hero/radar_front", self._radar_cb, 1)

        self.aeb_pub = self.create_publisher(AebCommand, "/lka/aeb_cmd", 10)
        self.dbg_pub = self.create_publisher(Float32MultiArray, "/lka/radar_debug_points", 1)
        self.get_logger().info(
            f"Fused Camera-Radar Fuzzy AEB active (corridor=±{self.corridor_hw:.2f}m, "
            f"ghost_persist={self.min_persist})"
        )

    def _odom_cb(self, msg: Odometry):
        self.ego_speed = math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y)

    def _lane_cb(self, msg: LaneState):
        self.lane_valid = bool(msg.valid)
        if msg.valid and len(msg.poly_coeffs) >= 3:
            self.poly_coeffs = [
                float(msg.poly_coeffs[0]),
                float(msg.poly_coeffs[1]),
                float(msg.poly_coeffs[2]),
            ]
            self.lane_stamp = time.monotonic()

    def _det_cb(self, msg: Float32MultiArray):
        now = time.monotonic()
        self.vis_stamp = now
        objs = []
        if len(msg.data) >= 9:
            arr = np.asarray(msg.data, dtype=np.float32).reshape((-1, 9))
            for x1, _y1, x2, _y2, cls_id, _score, est_dist, trk_id, _tl in arr:
                if int(round(cls_id)) not in VEHICLE_CLASSES:
                    continue
                u_c = 0.5 * float(x1 + x2)
                az = math.atan2(-(u_c - self.cx), self.fx)
                d = float(est_dist)
                x_base = self.cam_x + d * math.cos(az)
                y_base = d * math.sin(az)
                tid = int(round(trk_id))
                v_rel = 0.0
                if tid in self.prev_vis_dist and tid in self.prev_vis_t:
                    dt = max(1e-2, now - self.prev_vis_t[tid])
                    if dt < 1.0:
                        v_rel = float(np.clip((self.prev_vis_dist[tid] - d) / dt, 0.0, 30.0))
                self.prev_vis_dist[tid] = d
                self.prev_vis_t[tid] = now
                objs.append((x_base, y_base, d, az, v_rel))
        # Prune stale track histories
        stale = [k for k, t in self.prev_vis_t.items() if (now - t) > 2.0]
        for k in stale:
            self.prev_vis_t.pop(k, None)
            self.prev_vis_dist.pop(k, None)
        self.vis_objs = objs

    def _lc_cb(self, msg: Float32MultiArray):
        if len(msg.data) >= 5:
            self.lc_active = msg.data[0] > 0.5
            self.lc_dir = float(msg.data[1])
            self.lc_reverse = msg.data[4] > 0.5
            self.lc_crossed = len(msg.data) >= 10 and msg.data[9] > 0.5
            if self.lc_active:
                self.standstill_hold = False

    def _compute_fuzzy_brake(self, ttc: float, dist: float) -> float:
        ttc_imm = trapmf(ttc, -1.0, 0.0, 1.3, 2.2)
        ttc_urg = trimf(ttc, 1.5, 2.4, 3.4)
        ttc_cau = trimf(ttc, 2.7, 3.8, 5.0)
        ttc_saf = trapmf(ttc, 4.2, 5.4, 200.0, 201.0)

        d_vcl = trapmf(dist, -1.0, 0.0, 5.2, 7.2)
        d_cls = trimf(dist, 6.0, 8.5, 11.5)
        d_med = trimf(dist, 10.5, 15.5, 22.0)
        d_far = trapmf(dist, 22.0, 29.0, 200.0, 201.0)

        w_full = max(ttc_imm, d_vcl)
        w_hard = min(ttc_urg, d_cls)
        w_mod = max(min(ttc_urg, d_med), min(ttc_cau, d_cls), min(ttc_saf, d_cls))
        w_light = min(ttc_cau, d_med)
        w_none = max(min(ttc_saf, d_med), min(ttc_saf, d_far), min(ttc_cau, d_far))

        weights = [w_none, w_light, w_mod, w_hard, w_full]
        centers = [0.0, 0.28, 0.58, 0.85, 1.0]
        denom = sum(weights)
        if denom <= 1e-6:
            return 0.0
        return float(sum(w * c for w, c in zip(weights, centers)) / denom)

    def _radar_cb(self, msg: PointCloud2):
        now = time.monotonic()
        pts = point_cloud2.read_points_numpy(
            msg, field_names=("x", "y", "z", "Velocity"), skip_nans=True
        )

        use_poly = self.lane_valid and ((now - self.lane_stamp) < 0.5)
        c0, c1, c2 = self.poly_coeffs if use_poly else (0.0, 0.0, 0.0)
        dest_shift = (self.lc_dir * 3.50) if (self.lc_active and not self.lc_crossed) else 0.0

        in_corridor = []
        dbg_flat = []

        if pts is not None and len(pts) > 0:
            x_s = pts[:, 0]
            y_s = pts[:, 1]
            z_s = pts[:, 2]
            vel = pts[:, 3]

            x_base = x_s + self.radar_x
            y_base = y_s
            z_base = z_s + self.radar_z

            valid_mask = (x_s >= 0.3) & (x_s <= self.max_range) & (z_base >= 0.25) & (z_base <= 2.2)
            x_s = x_s[valid_mask]
            x_base = x_base[valid_mask]
            y_base = y_base[valid_mask]
            z_base = z_base[valid_mask]
            vel = vel[valid_mask]

            if len(x_s) > 0:
                y_lane = (c0 + dest_shift) + c1 * x_base + c2 * (x_base**2)
                lat_err = np.abs(y_base - y_lane)
                corridor_mask = lat_err <= self.corridor_hw

                for i in range(len(x_s)):
                    inside = 1.0 if corridor_mask[i] else 0.0
                    dbg_flat.extend([float(x_base[i]), float(y_base[i]), float(z_base[i]), inside])
                    if corridor_mask[i]:
                        in_corridor.append((float(x_s[i]), float(y_base[i]), float(vel[i])))

        dbg_msg = Float32MultiArray()
        dbg_msg.data = dbg_flat
        self.dbg_pub.publish(dbg_msg)

        # Find fresh visual objects inside the active corridor
        fresh_vis = self.vis_objs if (now - self.vis_stamp) < 0.6 else []
        vis_corridor = []
        for vx, vy, vd, vaz, vv in fresh_vis:
            if 0.5 <= vx <= 50.0:
                y_lane = (c0 + dest_shift) + c1 * vx + c2 * (vx**2)
                if abs(vy - y_lane) <= self.corridor_hw:
                    vis_corridor.append((vx, vy, vd, vaz, vv))

        radar_candidate = False
        rad_dist = 99.0
        rad_closing = 0.0
        rad_az = 0.0

        if in_corridor:
            in_corridor.sort(key=lambda item: item[0])
            nearest_d = in_corridor[0][0]
            cluster = [item for item in in_corridor if (item[0] - nearest_d) <= 1.8]
            if len(cluster) >= 2 or nearest_d <= 8.5:
                radar_candidate = True
                rad_dist = nearest_d
                rad_y = float(np.median([c[1] for c in cluster]))
                rad_az = math.atan2(rad_y, max(0.5, rad_dist))
                rad_closing = max(0.0, -float(np.median([c[2] for c in cluster])))

        if radar_candidate:
            self.radar_persist_frames += 1
        else:
            self.radar_persist_frames = 0

        # Check camera-radar association inside radar FOV
        fused_match = False
        if radar_candidate and vis_corridor:
            az_tol = math.radians(5.0)
            for vx, _vy, _vd, vaz, _vv in vis_corridor:
                if abs(vaz - rad_az) <= az_tol and abs(vx - (rad_dist + self.radar_x)) <= 5.0:
                    fused_match = True
                    break

        obstacle_detected = False
        min_dist = 99.0
        closing_speed = 0.0

        if fused_match:
            # Camera confirms radar cluster -> exact Doppler range & v_rel immediately
            obstacle_detected = True
            min_dist = rad_dist
            closing_speed = rad_closing
        elif radar_candidate and (self.radar_persist_frames >= self.min_persist or rad_dist <= 7.0):
            # Radar-only confirmed by multi-frame persistence (or emergency close)
            obstacle_detected = True
            min_dist = rad_dist
            closing_speed = rad_closing
        elif vis_corridor:
            # Vision-only fallback (e.g. beyond radar range or slight off-axis)
            nearest_v = min(vis_corridor, key=lambda o: o[0])
            if nearest_v[0] <= 38.0:
                obstacle_detected = True
                min_dist = max(0.5, nearest_v[0] - self.radar_x)
                closing_speed = nearest_v[4]

        cmd = AebCommand()
        cmd.header = msg.header
        cmd.header.frame_id = "base_link"

        if obstacle_detected:
            self.clear_frames = 0
            if (
                not self.lc_active
                and not self.lc_reverse
                and self.ego_speed < 0.35
                and min_dist < 9.0
            ):
                self.standstill_hold = True
            elif min_dist > 10.5:
                self.standstill_hold = False
        else:
            self.clear_frames += 1
            if self.clear_frames >= 8:
                self.standstill_hold = False

        if self.standstill_hold:
            cmd.active = True
            cmd.brake = 0.85
            cmd.obstacle_distance = float(min_dist)
            cmd.relative_speed = float(closing_speed)
            cmd.state = 3
        elif obstacle_detected:
            ttc = (
                (min_dist / max(closing_speed, 0.05))
                if closing_speed > 0.25
                else (1.5 if min_dist < 8.5 else 99.0)
            )
            brake = self._compute_fuzzy_brake(ttc, min_dist)
            cmd.obstacle_distance = float(min_dist)
            cmd.relative_speed = float(closing_speed)
            if brake > 0.05:
                cmd.active = True
                cmd.brake = float(min(1.0, brake))
                cmd.state = 2 if brake >= 0.65 else 1
            else:
                cmd.active = False
                cmd.brake = 0.0
                cmd.state = 0
        else:
            cmd.active = False
            cmd.brake = 0.0
            cmd.obstacle_distance = 99.0
            cmd.relative_speed = 0.0
            cmd.state = 0

        self.aeb_pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = RadarAebNode()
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
