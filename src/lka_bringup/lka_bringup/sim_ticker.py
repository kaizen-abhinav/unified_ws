import time
import carla
import rclpy
from rclpy.node import Node

from lka_bringup.carla_port import detect_carla_port


class SimTickerNode(Node):
    def __init__(self):
        super().__init__("sim_ticker")
        self.declare_parameter("host", "localhost")
        self.declare_parameter("port", 0)
        self.declare_parameter("fixed_delta_seconds", 0.05)
        self.declare_parameter("town", "Town04")

        host = self.get_parameter("host").get_parameter_value().string_value
        req_port = self.get_parameter("port").get_parameter_value().integer_value
        port = detect_carla_port(host=host, preferred_port=req_port)
        self.dt = self.get_parameter("fixed_delta_seconds").get_parameter_value().double_value
        target_town = self.get_parameter("town").get_parameter_value().string_value

        self.get_logger().info(
            f"Connecting to CARLA at {host}:{port} "
            f"({'auto-detected' if req_port <= 0 else 'explicit'})"
        )
        self.client = carla.Client(host, port)
        self.client.set_timeout(20.0)
        self.world = self.client.get_world()

        if target_town and target_town not in self.world.get_map().name:
            self.get_logger().info(
                f"Loading {target_town} (current: {self.world.get_map().name})..."
            )
            self.world = self.client.load_world(target_town)

        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = self.dt
        self.world.apply_settings(settings)

        self.spectator = self.world.get_spectator()
        self.hero = None
        self.get_logger().info(
            f"CARLA ready on {self.world.get_map().name}; pacing at {1.0/self.dt:.0f} Hz"
        )

    def step(self):
        try:
            self.world.tick()
            if self.hero is None or not self.hero.is_alive:
                self.hero = next(
                    (
                        a
                        for a in self.world.get_actors().filter("vehicle.*")
                        if a.attributes.get("role_name") == "hero"
                    ),
                    None,
                )
            if self.hero is not None:
                t = self.hero.get_transform()
                fwd = t.get_forward_vector()
                self.spectator.set_transform(
                    carla.Transform(
                        t.location - fwd * 8.0 + carla.Location(z=3.5),
                        carla.Rotation(pitch=-15.0, yaw=t.rotation.yaw),
                    )
                )
        except RuntimeError as e:
            self.hero = None
            self.world = self.client.get_world()
            self.spectator = self.world.get_spectator()
            self.get_logger().warn(
                f"Tick skipped while world reloads: {e}", throttle_duration_sec=2.0
            )


def main(args=None):
    rclpy.init(args=args)
    node = SimTickerNode()
    try:
        while rclpy.ok():
            t0 = time.monotonic()
            node.step()
            rclpy.spin_once(node, timeout_sec=0.0)
            elapsed = time.monotonic() - t0
            sleep_time = node.dt - elapsed
            if sleep_time > 0.0:
                time.sleep(sleep_time)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
