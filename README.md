# unified_ws — Autonomous Driving Stack (CARLA + ROS 2 Humble)

Modular autonomous driving workspace on **ROS 2 Humble** & **CARLA 0.9.16** (`Town04` & `Town10HD`).

## Architecture
- **lka_bringup**: `sim_ticker` (20 Hz), `urban_traffic_spawner` (Traffic Manager + AI walkers), `camera_viewer`
- **lka_perception**: `lane_perception_node` (ResNet-34 UFLDv2 + IPM bridge), `rtdetr_detector_node` (RT-DETR + IoU tracker + CIE-LAB traffic light classifier)
- **lka_control**: `stanley_controller`, `radar_aeb_node`, `lane_change_manager` (quintic polynomial), `junction_navigator`, `longitudinal_arbiter`

## Build & Launch
```bash
cd ~/lka_ws && colcon build --symlink-install && source install/setup.bash
ros2 launch lka_bringup sim_bringup.launch.py
ros2 launch lka_perception urban_city.launch.py
```
