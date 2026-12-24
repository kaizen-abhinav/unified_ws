# unified_ws — Autonomous Driving Stack (CARLA + ROS 2 Jazzy)

Autonomous driving workspace on **ROS 2 Jazzy** & **CARLA 0.9.16** (`Town04` & `Town10HD`).

## Architecture
- **lka_bringup**: `sim_ticker` (20 Hz), `urban_traffic_spawner` (Traffic Manager + AI walkers), `camera_viewer`, `benchmark_logger`, `carla_port`
- **lka_perception**: `lane_perception_node` (ResNet-34 UFLDv2 FP16 + IPM bridge), `rtdetr_detector_node` (RT-DETR + IoU tracker + CIE-LAB traffic light classifier)
- **lka_control**: `stanley_controller`, `radar_aeb_node`, `lane_change_manager` (quintic polynomial), `longitudinal_arbiter`

## Build & Launch
```bash
cd ~/lka_ws && colcon build --symlink-install && source install/setup.bash
ros2 launch lka_bringup sim_bringup.launch.py
ros2 launch lka_perception adas.py
```
