import random
import carla
import rclpy
from rclpy.node import Node


class UrbanTrafficSpawnerNode(Node):
    """Spawns rule-abiding CARLA Traffic Manager vehicles, cyclists, and AI pedestrians."""

    def __init__(self):
        super().__init__('urban_traffic_spawner')
        self.declare_parameter('num_vehicles', 45)
        self.declare_parameter('num_cyclists', 10)
        self.declare_parameter('num_walkers', 35)
        self.declare_parameter('tm_port', 8000)

        self.num_vehicles = self.get_parameter('num_vehicles').get_parameter_value().integer_value
        self.num_cyclists = self.get_parameter('num_cyclists').get_parameter_value().integer_value
        self.num_walkers = self.get_parameter('num_walkers').get_parameter_value().integer_value
        self.tm_port = self.get_parameter('tm_port').get_parameter_value().integer_value

        self.client = carla.Client('localhost', 2000)
        self.client.set_timeout(10.0)
        self.world = self.client.get_world()
        self.tm = self.client.get_trafficmanager(self.tm_port)

        # Configure Traffic Manager for realistic, disciplined urban driving
        self.tm.set_global_distance_to_leading_vehicle(3.2)
        self.tm.set_respawn_dormant_vehicles(True)
        self.tm.set_boundaries_respawn_dormant_vehicles(25.0, 250.0)
        self.tm.set_hybrid_physics_mode(True)
        self.tm.set_hybrid_physics_radius(70.0)

        self.vehicle_ids = []
        self.walker_ids = []
        self.controller_ids = []

        self._spawn_urban_actors()

    def _get_hero_location(self):
        for actor in self.world.get_actors().filter('vehicle.*'):
            if actor.attributes.get('role_name') == 'hero':
                return actor.get_location()
        return None

    def _spawn_urban_actors(self):
        bp_lib = self.world.get_blueprint_library()
        hero_loc = self._get_hero_location()

        # Separate 4-wheel vehicles/motorcycles from bicycles so we get a guaranteed urban mix
        all_veh_bps = bp_lib.filter('vehicle.*')
        bike_bps = [bp for bp in all_veh_bps if int(bp.get_attribute('number_of_wheels')) == 2 and (
            'bh' in bp.id or 'diamondback' in bp.id or 'gazelle' in bp.id
        )]
        motor_bps = [bp for bp in all_veh_bps if int(bp.get_attribute('number_of_wheels')) >= 4 or (
            'harley' in bp.id or 'kawasaki' in bp.id or 'vespa' in bp.id or 'yamaha' in bp.id
        )]

        spawn_points = self.world.get_map().get_spawn_points()
        random.shuffle(spawn_points)

        # Filter out spawn points right on top of the ego vehicle
        filtered_spawns = []
        for sp in spawn_points:
            if hero_loc is not None and sp.location.distance(hero_loc) < 14.0:
                continue
            filtered_spawns.append(sp)

        spawn_idx = 0

        # 1. Spawn Cars, Vans, Trucks, Buses, Motorcycles
        for _ in range(self.num_vehicles):
            if spawn_idx >= len(filtered_spawns):
                break
            bp = random.choice(motor_bps)
            if bp.has_attribute('color'):
                bp.set_attribute('color', random.choice(bp.get_attribute('color').recommended_values))
            bp.set_attribute('role_name', 'autopilot')

            actor = self.world.try_spawn_actor(bp, filtered_spawns[spawn_idx])
            spawn_idx += 1
            if actor is not None:
                actor.set_autopilot(True, self.tm_port)
                # Realistic urban behavior: obey lights, keep lane discipline, slight natural speed variation
                self.tm.ignore_lights_percentage(actor, 0.0)
                self.tm.ignore_signs_percentage(actor, 0.0)
                self.tm.auto_lane_change(actor, False)
                self.tm.vehicle_percentage_speed_difference(actor, random.uniform(-5.0, 15.0))
                self.vehicle_ids.append(actor.id)

        # 2. Spawn Cyclists on urban roads
        for _ in range(self.num_cyclists):
            if spawn_idx >= len(filtered_spawns) or not bike_bps:
                break
            bp = random.choice(bike_bps)
            bp.set_attribute('role_name', 'autopilot')
            actor = self.world.try_spawn_actor(bp, filtered_spawns[spawn_idx])
            spawn_idx += 1
            if actor is not None:
                actor.set_autopilot(True, self.tm_port)
                self.tm.ignore_lights_percentage(actor, 0.0)
                self.tm.auto_lane_change(actor, False)
                self.tm.vehicle_percentage_speed_difference(actor, random.uniform(25.0, 45.0))
                self.vehicle_ids.append(actor.id)

        # 3. Spawn AI Pedestrians on sidewalk navigation mesh
        walker_bps = bp_lib.filter('walker.pedestrian.*')
        walker_ctrl_bp = bp_lib.find('controller.ai.walker')

        # 15% of walkers will use crosswalks naturally; 85% stay on sidewalks
        self.world.set_pedestrians_cross_factor(0.15)

        spawned_walkers = []
        for _ in range(self.num_walkers * 2):
            if len(spawned_walkers) >= self.num_walkers:
                break
            nav_loc = self.world.get_random_location_from_navigation()
            if nav_loc is None:
                continue
            if hero_loc is not None and nav_loc.distance(hero_loc) < 10.0:
                continue

            w_bp = random.choice(walker_bps)
            if w_bp.has_attribute('is_invincible'):
                w_bp.set_attribute('is_invincible', 'false')

            walker = self.world.try_spawn_actor(w_bp, carla.Transform(nav_loc))
            if walker is not None:
                spawned_walkers.append(walker)
                self.walker_ids.append(walker.id)

        # Tick once so spawned walkers register on the navmesh before starting AI controllers
        self.world.tick()

        for walker in spawned_walkers:
            ctrl = self.world.try_spawn_actor(walker_ctrl_bp, carla.Transform(), attach_to=walker)
            if ctrl is not None:
                ctrl.start()
                dest = self.world.get_random_location_from_navigation()
                if dest is not None:
                    ctrl.go_to_location(dest)
                ctrl.set_max_speed(random.uniform(1.15, 1.55))
                self.controller_ids.append(ctrl.id)

        self.get_logger().info(
            f'Spawned urban traffic: {len(self.vehicle_ids)} vehicles/cyclists + '
            f'{len(self.controller_ids)} AI walkers on {self.world.get_map().name}'
        )

    def cleanup(self):
        self.get_logger().info('Cleaning up urban NPCs...')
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


if __name__ == '__main__':
    main()
