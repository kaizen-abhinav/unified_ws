import random
import time
import carla
import rclpy
from rclpy.node import Node


class UrbanTrafficSpawnerNode(Node):
    """Deterministic CARLA Traffic Manager vehicle, cyclist, and pedestrian spawner."""

    def __init__(self):
        super().__init__("urban_traffic_spawner")
        self.declare_parameter("num_vehicles", 35)
        self.declare_parameter("num_cyclists", 8)
        self.declare_parameter("num_walkers", 25)
        self.declare_parameter("tm_port", 8000)
        self.declare_parameter("seed", 42)
        self.declare_parameter("ego_spawn_idx", 12)
        self.declare_parameter(
            "scenario", "normal_city"
        )  # normal_city | aeb_lead_stop | overtake_static

        self.num_vehicles = self.get_parameter("num_vehicles").get_parameter_value().integer_value
        self.num_cyclists = self.get_parameter("num_cyclists").get_parameter_value().integer_value
        self.num_walkers = self.get_parameter("num_walkers").get_parameter_value().integer_value
        self.tm_port = self.get_parameter("tm_port").get_parameter_value().integer_value
        self.seed = self.get_parameter("seed").get_parameter_value().integer_value
        self.ego_spawn_idx = self.get_parameter("ego_spawn_idx").get_parameter_value().integer_value
        self.scenario = self.get_parameter("scenario").get_parameter_value().string_value

        random.seed(self.seed)

        self.client = carla.Client("localhost", 2000)
        self.client.set_timeout(15.0)
        self.world = self.client.get_world()
        self.carla_map = self.world.get_map()
        self.tm = self.client.get_trafficmanager(self.tm_port)

        # Lock deterministic, law-abiding Traffic Manager behavior
        self.tm.set_synchronous_mode(True)
        self.tm.set_random_device_seed(self.seed)
        self.tm.set_global_distance_to_leading_vehicle(4.0)
        self.tm.set_respawn_dormant_vehicles(True)
        self.tm.set_boundaries_respawn_dormant_vehicles(30.0, 220.0)
        self.tm.set_hybrid_physics_mode(True)
        self.tm.set_hybrid_physics_radius(70.0)

        self.vehicle_ids = []
        self.walker_ids = []
        self.controller_ids = []

        self._spawn_urban_actors()

    def _get_hero_actor(self, timeout_s=8.0):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            for actor in self.world.get_actors().filter("vehicle.*"):
                if actor.attributes.get("role_name") == "hero":
                    return actor
            time.sleep(0.2)
        return None

    def _place_hero_deterministically(self, spawn_points):
        hero = self._get_hero_actor()
        if hero is None:
            self.get_logger().warn("Hero actor not found; spawning traffic without relocating ego.")
            return None

        if 0 <= self.ego_spawn_idx < len(spawn_points):
            target_tf = spawn_points[self.ego_spawn_idx]
            hero.set_transform(target_tf)
            hero.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
            hero.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
            self.world.tick()
            self.get_logger().info(
                f"Hero locked to spawn_points[{self.ego_spawn_idx}] "
                f"(x={target_tf.location.x:.1f}, y={target_tf.location.y:.1f}, "
                f"yaw={target_tf.rotation.yaw:.1f}°)"
            )
        return hero.get_location()

    def _spawn_scenario_target(self, bp_lib, hero_loc):
        if hero_loc is None or self.scenario == "normal_city":
            return
        ego_wp = self.carla_map.get_waypoint(hero_loc, project_to_road=True)
        if ego_wp is None:
            return

        dist = 32.0 if self.scenario == "aeb_lead_stop" else 26.0
        ahead_wps = ego_wp.next(dist)
        if not ahead_wps:
            return

        tf = ahead_wps[0].transform
        tf.location.z += 0.3
        bp_name = "vehicle.tesla.model3" if self.scenario == "aeb_lead_stop" else "vehicle.audi.a2"
        target = self.world.try_spawn_actor(bp_lib.find(bp_name), tf)
        if target is not None:
            target.set_autopilot(False)
            target.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
            self.vehicle_ids.append(target.id)
            self.get_logger().info(
                f'Scenario "{self.scenario}": spawned static target {dist:.0f}m ahead in ego lane.'
            )

    def _spawn_urban_actors(self):
        bp_lib = self.world.get_blueprint_library()
        spawn_points = self.carla_map.get_spawn_points()

        hero_loc = self._place_hero_deterministically(spawn_points)
        self._spawn_scenario_target(bp_lib, hero_loc)

        # Deterministic ordering of remaining spawn points
        indexed_spawns = [sp for i, sp in enumerate(spawn_points) if i != self.ego_spawn_idx]
        random.shuffle(indexed_spawns)

        # Filter out oversized emergency/box trucks that block multi-lane turns
        excluded_ids = ("carlacola", "firetruck", "ambulance")
        all_veh_bps = [
            bp
            for bp in bp_lib.filter("vehicle.*")
            if not any(ex in bp.id.lower() for ex in excluded_ids)
        ]
        bike_bps = [
            bp
            for bp in all_veh_bps
            if int(bp.get_attribute("number_of_wheels")) == 2
            and ("bh" in bp.id or "diamondback" in bp.id or "gazelle" in bp.id)
        ]
        motor_bps = [
            bp
            for bp in all_veh_bps
            if int(bp.get_attribute("number_of_wheels")) >= 4
            or ("harley" in bp.id or "kawasaki" in bp.id or "vespa" in bp.id or "yamaha" in bp.id)
        ]

        # Keep a 28m clear safety bubble around the ego vehicle at t=0
        filtered_spawns = [
            sp
            for sp in indexed_spawns
            if hero_loc is None or sp.location.distance(hero_loc) >= 28.0
        ]

        spawn_idx = 0

        # 1. Spawn law-abiding 4-wheelers and motorcycles
        for _ in range(self.num_vehicles):
            if spawn_idx >= len(filtered_spawns) or not motor_bps:
                break
            bp = random.choice(motor_bps)
            if bp.has_attribute("color"):
                bp.set_attribute(
                    "color", random.choice(bp.get_attribute("color").recommended_values)
                )
            bp.set_attribute("role_name", "autopilot")

            actor = self.world.try_spawn_actor(bp, filtered_spawns[spawn_idx])
            spawn_idx += 1
            if actor is not None:
                actor.set_autopilot(True, self.tm_port)
                self.tm.ignore_lights_percentage(actor, 0.0)
                self.tm.ignore_signs_percentage(actor, 0.0)
                self.tm.ignore_vehicles_percentage(actor, 0.0)
                self.tm.auto_lane_change(actor, False)
                # Positive percentage = drive 5% to 20% BELOW posted limit (strictly law-abiding)
                self.tm.vehicle_percentage_speed_difference(actor, random.uniform(5.0, 20.0))
                self.vehicle_ids.append(actor.id)

        # 2. Spawn cyclists
        for _ in range(self.num_cyclists):
            if spawn_idx >= len(filtered_spawns) or not bike_bps:
                break
            bp = random.choice(bike_bps)
            bp.set_attribute("role_name", "autopilot")
            actor = self.world.try_spawn_actor(bp, filtered_spawns[spawn_idx])
            spawn_idx += 1
            if actor is not None:
                actor.set_autopilot(True, self.tm_port)
                self.tm.ignore_lights_percentage(actor, 0.0)
                self.tm.ignore_signs_percentage(actor, 0.0)
                self.tm.ignore_vehicles_percentage(actor, 0.0)
                self.tm.auto_lane_change(actor, False)
                self.tm.vehicle_percentage_speed_difference(actor, random.uniform(30.0, 45.0))
                self.vehicle_ids.append(actor.id)

        # 3. Spawn seeded sidewalk pedestrians
        walker_bps = bp_lib.filter("walker.pedestrian.*")
        walker_ctrl_bp = bp_lib.find("controller.ai.walker")
        self.world.set_pedestrians_seed(self.seed)
        self.world.set_pedestrians_cross_factor(0.10)

        spawned_walkers = []
        for _ in range(self.num_walkers * 2):
            if len(spawned_walkers) >= self.num_walkers:
                break
            nav_loc = self.world.get_random_location_from_navigation()
            if nav_loc is None:
                continue
            if hero_loc is not None and nav_loc.distance(hero_loc) < 16.0:
                continue

            w_bp = random.choice(walker_bps)
            if w_bp.has_attribute("is_invincible"):
                w_bp.set_attribute("is_invincible", "false")

            walker = self.world.try_spawn_actor(w_bp, carla.Transform(nav_loc))
            if walker is not None:
                spawned_walkers.append(walker)
                self.walker_ids.append(walker.id)

        self.world.tick()

        for walker in spawned_walkers:
            ctrl = self.world.try_spawn_actor(walker_ctrl_bp, carla.Transform(), attach_to=walker)
            if ctrl is not None:
                ctrl.start()
                dest = self.world.get_random_location_from_navigation()
                if dest is not None:
                    ctrl.go_to_location(dest)
                ctrl.set_max_speed(random.uniform(1.1, 1.45))
                self.controller_ids.append(ctrl.id)

        self.get_logger().info(
            f'Deterministic scenario="{self.scenario}" '
            f"(seed={self.seed}, ego_idx={self.ego_spawn_idx}) | "
            f"{len(self.vehicle_ids)} vehicles/cyclists + {len(self.controller_ids)} walkers"
        )

    def cleanup(self):
        self.get_logger().info("Cleaning up urban NPCs...")
        for cid in self.controller_ids:
            actor = self.world.get_actor(cid)
            if actor is not None:
                actor.stop()
                actor.destroy()
        batch = [carla.command.DestroyActor(aid) for aid in (self.walker_ids + self.vehicle_ids)]
        if batch:
            self.client.apply_batch(batch)


def main(args=None):
    rclpy.init(args=args)
    node = UrbanTrafficSpawnerNode()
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
