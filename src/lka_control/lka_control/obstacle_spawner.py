import sys
import select
import threading
import carla
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from lka_bringup.carla_port import detect_carla_port


def _dot2d(vec_a, vec_b) -> float:
    return float(vec_a.x * vec_b.x + vec_a.y * vec_b.y)


class ObstacleSpawnerNode(Node):
    def __init__(self):
        super().__init__("obstacle_spawner")
        self.declare_parameter("host", "localhost")
        self.declare_parameter("port", 0)
        self.declare_parameter("distance_m", 150.0)
        self.declare_parameter("blueprint", "vehicle.audi.a2")

        host = self.get_parameter("host").get_parameter_value().string_value
        port = detect_carla_port(
            host=host,
            preferred_port=self.get_parameter("port").get_parameter_value().integer_value,
        )
        self.distance_m = self.get_parameter("distance_m").get_parameter_value().double_value
        self.bp_name = self.get_parameter("blueprint").get_parameter_value().string_value

        self.actor = None
        self.client = carla.Client(host, port)
        self.client.set_timeout(5.0)
        self.world = self.client.get_world()
        self.carla_map = self.world.get_map()

        self.create_subscription(String, "/lka/test_obstacle_cmd", self._cmd_cb, 10)
        self.timer = self.create_timer(0.05, self._hold_loop)

        if sys.stdin.isatty():
            t = threading.Thread(target=self._tty_key_loop, daemon=True)
            t.start()

        self.get_logger().info(
            f"Interactive Obstacle Spawner ready ({self.distance_m:.0f}m ahead). "
            "Press [1] Lead Vehicle, [2] Adjacent Decoy, [C] Clear."
        )

    def _tty_key_loop(self):
        import termios
        import tty

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while rclpy.ok():
                if select.select([sys.stdin], [], [], 0.1)[0]:
                    ch = sys.stdin.read(1).lower()
                    if ch == "1":
                        self._spawn_target(adjacent_decoy=False)
                    elif ch == "2":
                        self._spawn_target(adjacent_decoy=True)
                    elif ch in ("c", " "):
                        self.cleanup()
        except Exception:
            pass
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)

    def _cmd_cb(self, msg: String):
        cmd = msg.data.strip().lower()
        if cmd == "lead":
            self._spawn_target(adjacent_decoy=False)
        elif cmd == "decoy":
            self._spawn_target(adjacent_decoy=True)
        elif cmd == "clear":
            self.cleanup()

    def _find_hero(self):
        for actor in self.world.get_actors().filter("vehicle.*"):
            if actor.attributes.get("role_name") == "hero":
                return actor
        return None

    def _spawn_target(self, adjacent_decoy: bool):
        self.cleanup()

        hero = self._find_hero()
        if hero is None:
            self.get_logger().error("Hero vehicle not found in CARLA world!")
            return

        hero_tf = hero.get_transform()
        hero_loc = hero_tf.location
        hero_fwd = hero_tf.get_forward_vector()

        wp = self.carla_map.get_waypoint(
            hero_loc, project_to_road=True, lane_type=carla.LaneType.Driving
        )
        if wp is None:
            self.get_logger().error("Could not project hero onto a driving lane!")
            return

        # Ensure starting waypoint faces the same direction as hero (not across center line)
        if _dot2d(wp.transform.get_forward_vector(), hero_fwd) < 0.3:
            for cand in (wp.get_left_lane(), wp.get_right_lane()):
                if cand is not None and cand.lane_type == carla.LaneType.Driving:
                    if _dot2d(cand.transform.get_forward_vector(), hero_fwd) > 0.5:
                        wp = cand
                        break

        traveled = 0.0
        step = 2.0
        while traveled < self.distance_m:
            nxt_list = wp.next(step)
            if not nxt_list:
                break
            cur_fwd = wp.transform.get_forward_vector()
            # Follow the straightest continuation so highway exit forks are not taken
            wp = max(nxt_list, key=lambda w: _dot2d(w.transform.get_forward_vector(), cur_fwd))
            traveled += step

        if adjacent_decoy:
            cur_fwd = wp.transform.get_forward_vector()
            same_dir_adj = [
                c
                for c in (wp.get_left_lane(), wp.get_right_lane())
                if c is not None
                and c.lane_type == carla.LaneType.Driving
                and _dot2d(c.transform.get_forward_vector(), cur_fwd) > 0.5
            ]
            if same_dir_adj:
                wp = same_dir_adj[0]
            else:
                self.get_logger().warn("No same-direction adjacent lane found at target distance!")

        tf = wp.transform
        tf.location.z += 0.5

        bp_lib = self.world.get_blueprint_library()
        matches = bp_lib.filter(self.bp_name)
        bp = matches[0] if matches else bp_lib.filter("vehicle.*")[0]
        bp.set_attribute("role_name", "aeb_test_target")

        self.actor = self.world.try_spawn_actor(bp, tf)
        if self.actor is not None:
            dx = tf.location.x - hero_loc.x
            dy = tf.location.y - hero_loc.y
            ahead_m = dx * hero_fwd.x + dy * hero_fwd.y
            right_m = -dx * hero_fwd.y + dy * hero_fwd.x
            mode = "ADJACENT DECOY" if adjacent_decoy else "STOPPED LEAD VEHICLE"
            self.get_logger().info(
                f"Spawned {mode} ({self.actor.type_id}) {traveled:.0f}m down-road "
                f"(body offset: ahead={ahead_m:.1f}m, right={right_m:+.1f}m, "
                f"z={tf.location.z:.2f}m)"
            )
        else:
            self.get_logger().error(
                "Failed to spawn test vehicle (location occupied). Try again in 1s."
            )

    def _hold_loop(self):
        if self.actor is not None and self.actor.is_alive:
            self.actor.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))

    def cleanup(self):
        if self.actor is not None:
            if self.actor.is_alive:
                self.actor.destroy()
                self.get_logger().info("Cleared test vehicle — lane open!")
            self.actor = None
        for actor in self.world.get_actors().filter("vehicle.*"):
            if actor.attributes.get("role_name") == "aeb_test_target" and actor.is_alive:
                actor.destroy()


def main(args=None):
    rclpy.init(args=args)
    node = ObstacleSpawnerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cleanup()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
