"""Structured, deterministic CARLA 0.9.16 Traffic Manager & pedestrian spawner.

Uses CARLA's Traffic Manager properly out of the box (no profile bloat):
- Junction-free, pairwise-spaced spawns with a clear ego bubble & forward launch corridor
- Per-class TM policies: `set_desired_speed` (km/h), headways, slow-lane discipline,
  curbside cyclists in outer-right lanes, `ignore_*=0%`, `update_vehicle_lights(True)`,
  and balanced `set_route` plans
- Sidewalk-only spaced pedestrians with low cross_factor (3%)
- Tuned traffic-light cycles (12s G / 3s Y / 9s R), restored on shutdown
- Stuck-vehicle deadlock watchdog (ignores hero, static targets, and red/yellow waits)
- Waits on `sim_ticker` frames instead of calling `world.tick()`
"""

from __future__ import annotations

import math
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import carla
import rclpy
from rclpy.node import Node

from lka_bringup.carla_port import detect_carla_port, detect_tm_port

ROUTE_TEMPLATES: Tuple[Tuple[str, ...], ...] = (
    ("Straight", "Straight", "Right", "Straight", "Right", "Straight"),
    ("Straight", "Left", "Straight", "Straight", "Left", "Straight"),
    ("Straight", "Right", "Straight", "Left", "Straight", "Straight"),
    ("Straight", "Straight", "Left", "Straight", "Right", "Straight"),
)

EXCLUDED_BLUEPRINTS = ("carlacola", "firetruck", "ambulance", "t2")
BICYCLE_KEYWORDS = ("bh", "diamondback", "gazelle")
MOTO_KEYWORDS = ("harley", "kawasaki", "vespa", "yamaha")

MIN_VEHICLE_SPACING_M = 14.0
EGO_BUBBLE_M = 32.0
EGO_FORWARD_CLEAR_M = 55.0
WALKER_EGO_BUBBLE_M = 20.0
MIN_WALKER_SPACING_M = 4.0
WALKER_CROSS_FACTOR = 0.03
TL_GREEN_S, TL_YELLOW_S, TL_RED_S = 12.0, 3.0, 9.0
DEADLOCK_TIMEOUT_S = 25.0


def is_in_ego_forward_cone(
    cand_xy: Tuple[float, float],
    ego_xy: Tuple[float, float],
    ego_yaw_deg: float,
    forward_clear_m: float = EGO_FORWARD_CLEAR_M,
    half_width_m: float = 4.2,
) -> bool:
    yaw = math.radians(ego_yaw_deg)
    dx = cand_xy[0] - ego_xy[0]
    dy = cand_xy[1] - ego_xy[1]
    fwd = dx * math.cos(yaw) + dy * math.sin(yaw)
    lat = abs(-dx * math.sin(yaw) + dy * math.cos(yaw))
    return -4.0 <= fwd <= forward_clear_m and lat <= half_width_m


def has_min_spacing(
    cand_xy: Tuple[float, float],
    occupied_xy: Sequence[Tuple[float, float]],
    min_dist_m: float,
) -> bool:
    min_sq = min_dist_m * min_dist_m
    cx, cy = cand_xy
    for ox, oy in occupied_xy:
        if (cx - ox) ** 2 + (cy - oy) ** 2 < min_sq:
            return False
    return True


def build_route_plan(index: int, rng: random.Random) -> List[str]:
    base = list(ROUTE_TEMPLATES[index % len(ROUTE_TEMPLATES)])
    rot = rng.randrange(len(base))
    return base[rot:] + base[:rot]


def classify_blueprint_id(bp_id: str, num_wheels: int) -> str:
    low = bp_id.lower()
    if any(ex in low for ex in EXCLUDED_BLUEPRINTS):
        return "excluded"
    if num_wheels == 2 and any(k in low for k in BICYCLE_KEYWORDS):
        return "cyclist"
    if num_wheels == 2 or any(k in low for k in MOTO_KEYWORDS):
        return "motorcycle"
    if "bus" in low or "truck" in low or "sprinter" in low or "fusorosa" in low:
        return "heavy"
    return "car"


class UrbanTrafficSpawnerNode(Node):
    """Structured CARLA 0.9.16 Traffic Manager vehicle, cyclist, and walker spawner."""

    def __init__(self):
        super().__init__("urban_traffic_spawner")
        self.declare_parameter("host", "localhost")
        self.declare_parameter("port", 0)
        self.declare_parameter("tm_port", 0)
        self.declare_parameter("num_vehicles", 24)
        self.declare_parameter("num_cyclists", 4)
        self.declare_parameter("num_walkers", 14)
        self.declare_parameter("seed", 42)
        self.declare_parameter("ego_spawn_idx", 10)  # Verified 80m clear straight on Town10HD
        self.declare_parameter("scenario", "normal_city")  # normal_city | aeb_lead_stop | overtake_static

        host = self.get_parameter("host").get_parameter_value().string_value
        port = detect_carla_port(
            host=host,
            preferred_port=self.get_parameter("port").get_parameter_value().integer_value,
        )
        self.tm_port = detect_tm_port(
            preferred_port=self.get_parameter("tm_port").get_parameter_value().integer_value
        )
        self.num_vehicles = self.get_parameter("num_vehicles").get_parameter_value().integer_value
        self.num_cyclists = self.get_parameter("num_cyclists").get_parameter_value().integer_value
        self.num_walkers = self.get_parameter("num_walkers").get_parameter_value().integer_value
        self.seed = self.get_parameter("seed").get_parameter_value().integer_value
        self.ego_spawn_idx = self.get_parameter("ego_spawn_idx").get_parameter_value().integer_value
        self.scenario = self.get_parameter("scenario").get_parameter_value().string_value

        self.rng = random.Random(self.seed)

        self.client = carla.Client(host, port)
        self.client.set_timeout(15.0)
        self.world = self.client.get_world()
        self.carla_map = self.world.get_map()
        self.tm = self.client.get_trafficmanager(self.tm_port)

        self.tm.set_synchronous_mode(True)
        self.tm.set_random_device_seed(self.seed)
        self.tm.set_global_distance_to_leading_vehicle(5.0)
        self.tm.global_percentage_speed_difference(0.0)
        self.tm.global_lane_offset(0.0)
        self.tm.set_respawn_dormant_vehicles(True)
        self.tm.set_boundaries_respawn_dormant_vehicles(35.0, 220.0)
        self.tm.set_hybrid_physics_mode(True)
        self.tm.set_hybrid_physics_radius(70.0)

        self.hero = None
        self.vehicle_ids: List[int] = []
        self.static_target_ids: set[int] = set()
        self.walker_ids: List[int] = []
        self.controller_ids: List[int] = []
        self.stuck_since: Dict[int, float] = {}
        self.lights_tuned = False

        self.get_logger().info(
            f"TrafficManager connected {host}:{port} (TM port={self.tm_port}, seed={self.seed})"
        )
        self._tune_traffic_lights()
        self._spawn_all()
        self.monitor_timer = self.create_timer(2.0, self._rescue_deadlocks)

    def _wait_frames(self, count: int = 1, timeout_s: float = 2.5) -> None:
        start_frame = self.world.get_snapshot().frame
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.world.get_snapshot().frame >= start_frame + count:
                return
            time.sleep(0.02)

    def _tune_traffic_lights(self) -> None:
        seen: set[int] = set()
        for tl in self.world.get_actors().filter("traffic.traffic_light"):
            if tl.id in seen:
                continue
            for member in tl.get_group_traffic_lights() or [tl]:
                seen.add(member.id)
                member.set_green_time(TL_GREEN_S)
                member.set_yellow_time(TL_YELLOW_S)
                member.set_red_time(TL_RED_S)
        self.lights_tuned = len(seen) > 0

    def _get_hero_actor(self, timeout_s: float = 8.0):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            for actor in self.world.get_actors().filter("vehicle.*"):
                if actor.attributes.get("role_name") == "hero":
                    return actor
            time.sleep(0.2)
        return None

    def _place_hero(self, spawn_points) -> Optional[carla.Transform]:
        self.hero = self._get_hero_actor()
        if self.hero is None:
            self.get_logger().warn("Hero actor not found; spawning traffic without relocating ego.")
            return None
        if 0 <= self.ego_spawn_idx < len(spawn_points):
            tf = spawn_points[self.ego_spawn_idx]
            tf.location.z += 0.1
            self.hero.set_transform(tf)
            self.hero.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
            self.hero.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
            self._wait_frames(1)
            self.get_logger().info(
                f"Hero locked to spawn_points[{self.ego_spawn_idx}] "
                f"(x={tf.location.x:.1f}, y={tf.location.y:.1f}, yaw={tf.rotation.yaw:.1f} deg)"
            )
        return self.hero.get_transform()

    def _spawn_scenario_target(self, bp_lib, hero_tf: Optional[carla.Transform]) -> Optional[Tuple[float, float]]:
        if hero_tf is None or self.scenario == "normal_city":
            return None
        ego_wp = self.carla_map.get_waypoint(hero_tf.location, project_to_road=True)
        if ego_wp is None:
            return None
        dist = 45.0 if self.scenario == "aeb_lead_stop" else 26.0
        ahead_wps = ego_wp.next(dist)
        if not ahead_wps:
            return None

        tf = ahead_wps[0].transform
        tf.location.z += 0.3
        bp_name = "vehicle.tesla.model3" if self.scenario == "aeb_lead_stop" else "vehicle.audi.a2"
        bp = bp_lib.find(bp_name)
        bp.set_attribute("role_name", "static_target")
        target = self.world.try_spawn_actor(bp, tf)
        if target is None:
            return None
        target.set_autopilot(False)
        target.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
        self.vehicle_ids.append(target.id)
        self.static_target_ids.add(target.id)
        self.get_logger().info(f'Scenario "{self.scenario}": static target {dist:.0f}m ahead.')
        return (tf.location.x, tf.location.y)

    def _build_spawn_pools(
        self, spawn_points, hero_tf: Optional[carla.Transform]
    ) -> Tuple[List[carla.Transform], List[carla.Transform]]:
        outer_pool: List[carla.Transform] = []
        general_pool: List[carla.Transform] = []
        hero_xy = (hero_tf.location.x, hero_tf.location.y) if hero_tf is not None else None
        hero_yaw = hero_tf.rotation.yaw if hero_tf is not None else 0.0

        for i, tf in enumerate(spawn_points):
            if i == self.ego_spawn_idx:
                continue
            wp = self.carla_map.get_waypoint(
                tf.location, project_to_road=True, lane_type=carla.LaneType.Driving
            )
            if wp is None or wp.is_junction:
                continue
            nxt = wp.next(6.0)
            if nxt and nxt[0].is_junction:
                continue

            xy = (tf.location.x, tf.location.y)
            if hero_xy is not None:
                if math.hypot(xy[0] - hero_xy[0], xy[1] - hero_xy[1]) < EGO_BUBBLE_M:
                    continue
                if is_in_ego_forward_cone(xy, hero_xy, hero_yaw):
                    continue

            right_lane = wp.get_right_lane()
            if right_lane is None or right_lane.lane_type != carla.LaneType.Driving:
                outer_pool.append(tf)
            general_pool.append(tf)

        self.rng.shuffle(outer_pool)
        self.rng.shuffle(general_pool)
        return outer_pool, general_pool

    def _pick_spaced(
        self, pool: List[carla.Transform], occupied_xy: List[Tuple[float, float]]
    ) -> Optional[carla.Transform]:
        while pool:
            tf = pool.pop(0)
            xy = (tf.location.x, tf.location.y)
            if has_min_spacing(xy, occupied_xy, MIN_VEHICLE_SPACING_M):
                occupied_xy.append(xy)
                return tf
        return None

    def _configure_actor_tm(self, actor, vclass: str, idx: int) -> None:
        self.tm.ignore_lights_percentage(actor, 0.0)
        self.tm.ignore_signs_percentage(actor, 0.0)
        self.tm.ignore_vehicles_percentage(actor, 0.0)
        self.tm.ignore_walkers_percentage(actor, 0.0)
        self.tm.update_vehicle_lights(actor, True)

        if vclass == "cyclist":
            self.tm.auto_lane_change(actor, False)
            self.tm.keep_slow_lane_rule_percentage(actor, 100.0)
            self.tm.random_left_lanechange_percentage(actor, 0.0)
            self.tm.random_right_lanechange_percentage(actor, 0.0)
            self.tm.vehicle_lane_offset(actor, 0.75)
            self.tm.distance_to_leading_vehicle(actor, 5.5)
            self.tm.set_desired_speed(actor, self.rng.uniform(11.0, 15.0))
        elif vclass == "heavy":
            self.tm.auto_lane_change(actor, False)
            self.tm.keep_slow_lane_rule_percentage(actor, 90.0)
            self.tm.random_left_lanechange_percentage(actor, 0.0)
            self.tm.random_right_lanechange_percentage(actor, 10.0)
            self.tm.vehicle_lane_offset(actor, 0.0)
            self.tm.distance_to_leading_vehicle(actor, 7.5)
            self.tm.set_desired_speed(actor, self.rng.uniform(18.0, 24.0))
        elif vclass == "motorcycle":
            self.tm.auto_lane_change(actor, True)
            self.tm.keep_slow_lane_rule_percentage(actor, 40.0)
            self.tm.random_left_lanechange_percentage(actor, 6.0)
            self.tm.random_right_lanechange_percentage(actor, 6.0)
            self.tm.vehicle_lane_offset(actor, self.rng.uniform(-0.25, 0.25))
            self.tm.distance_to_leading_vehicle(actor, 4.0)
            self.tm.set_desired_speed(actor, self.rng.uniform(24.0, 32.0))
        else:
            self.tm.auto_lane_change(actor, True)
            self.tm.keep_slow_lane_rule_percentage(actor, self.rng.uniform(60.0, 90.0))
            self.tm.random_left_lanechange_percentage(actor, 6.0)
            self.tm.random_right_lanechange_percentage(actor, 6.0)
            self.tm.vehicle_lane_offset(actor, self.rng.uniform(-0.10, 0.10))
            self.tm.distance_to_leading_vehicle(actor, self.rng.uniform(4.5, 6.5))
            self.tm.set_desired_speed(actor, self.rng.uniform(22.0, 32.0))

        self.tm.set_route(actor, build_route_plan(idx, self.rng))

    def _spawn_group(
        self,
        bps: List[carla.ActorBlueprint],
        count: int,
        vclass: str,
        primary_pool: List[carla.Transform],
        fallback_pool: List[carla.Transform],
        occupied_xy: List[Tuple[float, float]],
        route_start: int,
    ) -> int:
        if count <= 0 or not bps:
            return 0
        cmds = []
        for _ in range(count):
            tf = self._pick_spaced(primary_pool, occupied_xy) or self._pick_spaced(
                fallback_pool, occupied_xy
            )
            if tf is None:
                break
            bp = self.rng.choice(bps)
            if bp.has_attribute("color"):
                bp.set_attribute(
                    "color", self.rng.choice(bp.get_attribute("color").recommended_values)
                )
            bp.set_attribute("role_name", f"npc_{vclass}")
            cmds.append(
                carla.command.SpawnActor(bp, tf).then(
                    carla.command.SetAutopilot(carla.command.FutureActor, True, self.tm_port)
                )
            )
        if not cmds:
            return 0
        responses = self.client.apply_batch_sync(cmds, False)
        spawned_ids = [r.actor_id for r in responses if not r.error]
        for i, aid in enumerate(spawned_ids):
            actor = self.world.get_actor(aid)
            if actor is not None:
                self._configure_actor_tm(actor, vclass, route_start + i)
            self.vehicle_ids.append(aid)
        return len(spawned_ids)

    def _spawn_walkers(self, bp_lib, hero_tf: Optional[carla.Transform]) -> None:
        if self.num_walkers <= 0:
            return
        walker_bps = list(bp_lib.filter("walker.pedestrian.*"))
        walker_ctrl_bp = bp_lib.find("controller.ai.walker")
        self.world.set_pedestrians_seed(self.seed)
        self.world.set_pedestrians_cross_factor(WALKER_CROSS_FACTOR)

        hero_xy = (hero_tf.location.x, hero_tf.location.y) if hero_tf is not None else None
        occupied_xy: List[Tuple[float, float]] = []
        walker_cmds = []

        for _ in range(self.num_walkers * 6):
            if len(walker_cmds) >= self.num_walkers:
                break
            nav_loc = self.world.get_random_location_from_navigation()
            if nav_loc is None:
                continue
            xy = (nav_loc.x, nav_loc.y)
            if hero_xy is not None and math.hypot(xy[0] - hero_xy[0], xy[1] - hero_xy[1]) < WALKER_EGO_BUBBLE_M:
                continue
            if not has_min_spacing(xy, occupied_xy, MIN_WALKER_SPACING_M):
                continue
            if self.carla_map.get_waypoint(nav_loc, project_to_road=False, lane_type=carla.LaneType.Driving) is not None:
                continue

            w_bp = self.rng.choice(walker_bps)
            if w_bp.has_attribute("is_invincible"):
                w_bp.set_attribute("is_invincible", "false")
            occupied_xy.append(xy)
            walker_cmds.append(carla.command.SpawnActor(w_bp, carla.Transform(nav_loc)))

        if not walker_cmds:
            return
        w_responses = self.client.apply_batch_sync(walker_cmds, False)
        self.walker_ids.extend([r.actor_id for r in w_responses if not r.error])
        ctrl_cmds = [
            carla.command.SpawnActor(walker_ctrl_bp, carla.Transform(), r.actor_id)
            for r in w_responses
            if not r.error
        ]
        if not ctrl_cmds:
            return
        self._wait_frames(1)
        c_responses = self.client.apply_batch_sync(ctrl_cmds, False)
        for wr, cr in zip([r for r in w_responses if not r.error], c_responses):
            if cr.error:
                continue
            ctrl = self.world.get_actor(cr.actor_id)
            walker = self.world.get_actor(wr.actor_id)
            if ctrl is None or walker is None:
                continue
            ctrl.start()
            w_loc = walker.get_location()
            for _ in range(5):
                dest = self.world.get_random_location_from_navigation()
                if dest is not None and dest.distance(w_loc) >= 15.0:
                    ctrl.go_to_location(dest)
                    break
            ctrl.set_max_speed(self.rng.uniform(1.0, 1.4))
            self.controller_ids.append(cr.actor_id)

    def _spawn_all(self) -> None:
        bp_lib = self.world.get_blueprint_library()
        spawn_points = self.carla_map.get_spawn_points()

        hero_tf = self._place_hero(spawn_points)
        occupied_xy: List[Tuple[float, float]] = []
        target_xy = self._spawn_scenario_target(bp_lib, hero_tf)
        if target_xy is not None:
            occupied_xy.append(target_xy)

        if self.scenario == "aeb_lead_stop":
            self.get_logger().info('Scenario "aeb_lead_stop": skipping ambient traffic.')
            return

        pools: Dict[str, List[carla.ActorBlueprint]] = {
            "car": [],
            "motorcycle": [],
            "cyclist": [],
            "heavy": [],
        }
        for bp in bp_lib.filter("vehicle.*"):
            wheels = int(bp.get_attribute("number_of_wheels")) if bp.has_attribute("number_of_wheels") else 4
            cls = classify_blueprint_id(bp.id, wheels)
            if cls in pools:
                pools[cls].append(bp)

        n_heavy = min(2, self.num_vehicles // 8)
        n_motos = min(4, self.num_vehicles // 6)
        n_cars = max(0, self.num_vehicles - n_heavy - n_motos)

        outer_pool, general_pool = self._build_spawn_pools(spawn_points, hero_tf)
        n_cyc = self._spawn_group(pools["cyclist"], self.num_cyclists, "cyclist", outer_pool, general_pool, occupied_xy, 0)
        n_hvy = self._spawn_group(pools["heavy"], n_heavy, "heavy", outer_pool, general_pool, occupied_xy, 10)
        n_car = self._spawn_group(pools["car"], n_cars, "car", general_pool, outer_pool, occupied_xy, 20)
        n_moto = self._spawn_group(pools["motorcycle"], n_motos, "motorcycle", general_pool, outer_pool, occupied_xy, 60)
        self._spawn_walkers(bp_lib, hero_tf)

        self.get_logger().info(
            f'Spawned "{self.scenario}" (seed={self.seed}, ego_idx={self.ego_spawn_idx}) | '
            f"{n_car} cars, {n_moto} motos, {n_hvy} heavy, {n_cyc} cyclists, "
            f"{len(self.controller_ids)} walkers"
        )

    def _rescue_deadlocks(self) -> None:
        now = time.monotonic()
        hero_loc = self.hero.get_location() if (self.hero is not None and self.hero.is_alive) else None

        for vid in list(self.vehicle_ids):
            if vid in self.static_target_ids:
                continue
            actor = self.world.get_actor(vid)
            if actor is None or not actor.is_alive:
                self.stuck_since.pop(vid, None)
                continue

            vel = actor.get_velocity()
            speed_kmh = 3.6 * math.hypot(vel.x, vel.y)
            stopped_at_light = False
            if actor.is_at_traffic_light():
                tl = actor.get_traffic_light()
                if tl is not None and tl.get_state() in (
                    carla.TrafficLightState.Red,
                    carla.TrafficLightState.Yellow,
                ):
                    stopped_at_light = True

            if stopped_at_light or speed_kmh >= 0.9:
                self.stuck_since.pop(vid, None)
                continue

            since = self.stuck_since.setdefault(vid, now)
            age = now - since
            if age < DEADLOCK_TIMEOUT_S:
                continue
            if hero_loc is not None and actor.get_location().distance(hero_loc) <= 20.0:
                continue

            if age < DEADLOCK_TIMEOUT_S + 8.0:
                try:
                    self.tm.force_lane_change(actor, True)
                except Exception:
                    pass
            else:
                try:
                    actor.destroy()
                    self.vehicle_ids.remove(vid)
                    self.stuck_since.pop(vid, None)
                except Exception:
                    pass

    def cleanup(self) -> None:
        self.get_logger().info("Cleaning up traffic & restoring lights/TM...")
        for cid in self.controller_ids:
            actor = self.world.get_actor(cid)
            if actor is not None:
                try:
                    actor.stop()
                    actor.destroy()
                except Exception:
                    pass
        batch = [carla.command.DestroyActor(aid) for aid in (self.walker_ids + self.vehicle_ids)]
        if batch:
            try:
                self.client.apply_batch(batch)
            except Exception:
                pass
        if self.lights_tuned:
            try:
                self.world.reset_all_traffic_lights()
            except Exception:
                pass
        try:
            self.tm.set_synchronous_mode(False)
        except Exception:
            pass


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
