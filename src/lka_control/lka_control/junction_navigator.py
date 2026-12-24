import math
import random
import carla
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Float32MultiArray, String


def _dot2d(a, b) -> float:
    return float(a.x * b.x + a.y * b.y)


class JunctionNavigatorNode(Node):
    """Provides virtual centerline guidance & traffic-light stopping through urban intersections."""

    def __init__(self):
        super().__init__("junction_navigator")
        self.declare_parameter("lookahead_detect_m", 24.0)
        self.declare_parameter("wheelbase_m", 2.875)

        self.detect_m = self.get_parameter("lookahead_detect_m").get_parameter_value().double_value
        self.wheelbase = self.get_parameter("wheelbase_m").get_parameter_value().double_value

        self.client = carla.Client("localhost", 2000)
        self.client.set_timeout(5.0)
        self.world = self.client.get_world()
        self.carla_map = self.world.get_map()
        self.hero = None

        self.committed_path = []
        self.turn_label = "STRAIGHT"

        # [in_or_approaching_junction, c0, c1, c2, e_fa, psi_e, kappa, junction_speed_cap_kmh]
        self.junc_lane_pub = self.create_publisher(Float32MultiArray, "/lka/junction_guidance", 10)
        self.junc_brake_pub = self.create_publisher(Float32, "/lka/junction_brake", 10)
        self.junc_status_pub = self.create_publisher(String, "/lka/junction_status", 10)

        self.timer = self.create_timer(0.05, self._step)
        self.get_logger().info("Urban Junction Navigator & Traffic-Light Guard active")

    def _find_hero(self):
        if self.hero is not None and self.hero.is_alive:
            return self.hero
        for actor in self.world.get_actors().filter("vehicle.*"):
            if actor.attributes.get("role_name") == "hero":
                self.hero = actor
                return actor
        return None

    def _choose_next_wp(self, wp: carla.Waypoint, ref_fwd: carla.Vector3D):
        next_wps = wp.next(2.0)
        if not next_wps:
            return None
        if len(next_wps) == 1:
            return next_wps[0]

        # Score branches: prefer straight continuation when available, otherwise pick a valid turn
        best_wp = next_wps[0]
        best_score = -999.0
        for cand in next_wps:
            align = _dot2d(cand.transform.get_forward_vector(), ref_fwd)
            # Small jitter breaks ties cleanly at symmetric T-junctions
            score = align + random.uniform(-0.05, 0.05)
            if score > best_score:
                best_score = score
                best_wp = cand
        return best_wp

    def _build_route_waypoints(
        self, start_wp: carla.Waypoint, ref_fwd: carla.Vector3D, steps: int = 16
    ):
        pts = [start_wp]
        cur = start_wp
        cur_fwd = ref_fwd
        for _ in range(steps):
            nxt = self._choose_next_wp(cur, cur_fwd)
            if nxt is None:
                break
            pts.append(nxt)
            cur = nxt
            cur_fwd = nxt.transform.get_forward_vector()
        return pts

    def _step(self):
        hero = self._find_hero()
        if hero is None:
            return

        tf = hero.get_transform()
        loc = tf.location
        fwd = tf.get_forward_vector()
        left_x, left_y = -fwd.y, fwd.x

        cur_wp = self.carla_map.get_waypoint(
            loc, project_to_road=True, lane_type=carla.LaneType.Driving
        )
        if cur_wp is None:
            return

        # 1. Check if a junction is currently active or within lookahead_detect_m
        dist_to_junc = None
        probe = cur_wp
        for d in range(0, int(self.detect_m), 2):
            if probe.is_junction:
                dist_to_junc = float(d)
                break
            nxts = probe.next(2.0)
            if not nxts:
                break
            probe = nxts[0]

        active_junc = (
            1.0
            if (cur_wp.is_junction or (dist_to_junc is not None and dist_to_junc <= 14.0))
            else 0.0
        )

        # 2. Traffic Light Compliance at Intersections
        tl_brake = 0.0
        tl_state_str = ""
        if hero.is_at_traffic_light():
            tl = hero.get_traffic_light()
            if tl is not None:
                st = tl.get_state()
                if st in (carla.TrafficLightState.Red, carla.TrafficLightState.Yellow):
                    tl_brake = 0.85
                    tl_state_str = "RED LIGHT HOLD"

        # 3. Build / maintain smooth route waypoints across the junction
        if active_junc > 0.5:
            # Prune waypoints already behind ego vehicle
            remaining = []
            for wp in self.committed_path:
                dx = wp.transform.location.x - loc.x
                dy = wp.transform.location.y - loc.y
                long_m = dx * fwd.x + dy * fwd.y
                if long_m > -1.0:
                    remaining.append(wp)
            self.committed_path = remaining

            if len(self.committed_path) < 10:
                seed_wp = self.committed_path[-1] if self.committed_path else cur_wp
                seed_fwd = seed_wp.transform.get_forward_vector() if self.committed_path else fwd
                self.committed_path.extend(self._build_route_waypoints(seed_wp, seed_fwd, steps=14))

            # Classify turn direction from end waypoint heading
            if len(self.committed_path) >= 4:
                end_fwd = self.committed_path[-1].transform.get_forward_vector()
                cross_z = fwd.x * end_fwd.y - fwd.y * end_fwd.x
                if cross_z < -0.35:
                    self.turn_label = "JUNCTION LEFT"
                elif cross_z > 0.35:
                    self.turn_label = "JUNCTION RIGHT"
                else:
                    self.turn_label = "JUNCTION STRAIGHT"
        else:
            self.committed_path = []
            self.turn_label = ""

        c0, c1, c2 = 0.0, 0.0, 0.0
        e_fa, psi_e, kappa = 0.0, 0.0, 0.0
        speed_cap = 0.0

        if active_junc > 0.5 and len(self.committed_path) >= 4:
            xs, ys = [], []
            for wp in self.committed_path:
                dx = wp.transform.location.x - loc.x
                dy = wp.transform.location.y - loc.y
                xb = dx * fwd.x + dy * fwd.y
                yb = dx * left_x + dy * left_y
                if -0.5 <= xb <= 22.0:
                    xs.append(xb)
                    ys.append(yb)

            if len(xs) >= 4:
                xs_np = np.array(xs, dtype=np.float64)
                ys_np = np.array(ys, dtype=np.float64)
                c2, c1, c0 = np.polyfit(xs_np, ys_np, 2)
                c2 = float(np.clip(c2, -0.06, 0.06))
                x_fa = 0.5 * self.wheelbase
                e_fa = float(c0 + c1 * x_fa + c2 * (x_fa**2))
                psi_e = float(math.atan(c1 + 2.0 * c2 * x_fa))
                kappa = float(2.0 * c2)
                speed_cap = (
                    16.0 if "LEFT" in self.turn_label or "RIGHT" in self.turn_label else 22.0
                )

        g_msg = Float32MultiArray()
        g_msg.data = [
            float(active_junc),
            float(c0),
            float(c1),
            float(c2),
            float(e_fa),
            float(psi_e),
            float(kappa),
            float(speed_cap),
        ]
        self.junc_lane_pub.publish(g_msg)

        b_msg = Float32()
        b_msg.data = float(tl_brake)
        self.junc_brake_pub.publish(b_msg)

        s_msg = String()
        s_msg.data = tl_state_str if tl_state_str else self.turn_label
        self.junc_status_pub.publish(s_msg)


def main(args=None):
    rclpy.init(args=args)
    node = JunctionNavigatorNode()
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
