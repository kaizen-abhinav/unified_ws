import math
import numpy as np
import carla
import rclpy
from rclpy.node import Node
from lka_bringup.carla_port import detect_carla_port
from lka_msgs.msg import LaneState


class GtLanePublisher(Node):
    def __init__(self):
        super().__init__("gt_lane_publisher")
        self.declare_parameter("host", "localhost")
        self.declare_parameter("port", 0)
        self.declare_parameter("wheelbase", 2.875)
        self.declare_parameter("lookahead_m", 16.0)

        host = self.get_parameter("host").get_parameter_value().string_value
        req_port = self.get_parameter("port").get_parameter_value().integer_value
        port = detect_carla_port(host=host, preferred_port=req_port)
        self.wheelbase = self.get_parameter("wheelbase").get_parameter_value().double_value
        self.lookahead_m = self.get_parameter("lookahead_m").get_parameter_value().double_value

        self.client = carla.Client(host, port)
        self.client.set_timeout(10.0)
        self.world = self.client.get_world()
        self.carla_map = self.world.get_map()
        self.hero = None

        self.pub = self.create_publisher(LaneState, "/lka/lane_state", 10)
        self.timer = self.create_timer(0.05, self._timer_cb)
        self.get_logger().info("Ground-Truth HD Map Lane Publisher started on /lka/lane_state")

    def _find_hero(self):
        if self.hero is not None and self.hero.is_alive:
            return self.hero
        self.world = self.client.get_world()
        self.carla_map = self.world.get_map()
        self.hero = next(
            (
                a
                for a in self.world.get_actors().filter("vehicle.*")
                if a.attributes.get("role_name") == "hero"
            ),
            None,
        )
        return self.hero

    def _timer_cb(self):
        msg = LaneState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"

        hero = self._find_hero()
        if hero is None:
            msg.valid = False
            self.pub.publish(msg)
            return

        tf = hero.get_transform()
        yaw = math.radians(tf.rotation.yaw)
        cos_y = math.cos(yaw)
        sin_y = math.sin(yaw)

        wp = self.carla_map.get_waypoint(
            tf.location, project_to_road=True, lane_type=carla.LaneType.Driving
        )
        if wp is None:
            msg.valid = False
            self.pub.publish(msg)
            return

        xs, ys = [], []
        curr = wp
        dist = 0.0
        step = 1.0
        while dist <= self.lookahead_m:
            dx = curr.transform.location.x - tf.location.x
            dy = curr.transform.location.y - tf.location.y
            x_ros = dx * cos_y + dy * sin_y
            y_ros = -(-dx * sin_y + dy * cos_y)
            xs.append(x_ros)
            ys.append(y_ros)

            nxt = curr.next(step)
            if not nxt:
                break
            if len(nxt) > 1:
                curr_fwd = curr.transform.get_forward_vector()
                curr = max(
                    nxt,
                    key=lambda w: (
                        curr_fwd.x * w.transform.get_forward_vector().x
                        + curr_fwd.y * w.transform.get_forward_vector().y
                    ),
                )
            else:
                curr = nxt[0]
            dist += step

        if len(xs) < 4:
            msg.valid = False
            self.pub.publish(msg)
            return

        c2, c1, c0 = np.polyfit(np.array(xs), np.array(ys), 2)

        x_fa = 0.5 * self.wheelbase
        e_fa = float(c0 + c1 * x_fa + c2 * (x_fa**2))
        psi_e = float(math.atan(c1 + 2.0 * c2 * x_fa))
        kappa = float(2.0 * c2)

        msg.valid = True
        msg.cross_track_error = e_fa
        msg.heading_error = psi_e
        msg.curvature = kappa
        msg.poly_coeffs = [float(c0), float(c1), float(c2)]
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = GtLanePublisher()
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
