# Self-Driving Ackermann Car (ROS 2 Jazzy + Gazebo Harmonic)

Autonomous urban Ackermann-steered EV simulation in ROS 2 Jazzy + Gazebo Harmonic featuring OpenCV + RGB-D lane keeping, live traffic-light recognition, STOP-sign detection, 360° LiDAR pedestrian Autonomous Emergency Braking (AEB), curbside slot scanning, and closed-loop reverse S-curve parallel parking.

## Capabilities

1. **Ackermann-Steered EV (`sdc_description`)**:
   - Wheelbase `1.60 m`, track `1.10 m`, length `2.20 m`, steering limit `±0.52 rad` (`±30°`), powered by Gazebo Harmonic `gz::sim::systems::AckermannSteering`.
   - Sensors: Front roof **RGB-D camera** (`640×480 @ 15 Hz`, `70°` FOV), **360° 2D GPU LiDAR** (`360` beams, `25 m` range), and **IMU**.
2. **RGB-D Computer Vision + LiDAR Perception (`sdc_autonomy/perception_node`)**:
   - **3D Ground-Projected Lane Keeping**: Extracts yellow centerline + white right curb line with a lane-width consistency guard (immune to zebra crosswalks and stop bars).
   - **Traffic Light Recognition**: 3D height-filtered (`z ∈ [1.88, 2.92 m]`) HSV classifier distinguishing `RED`, `YELLOW`, and `GREEN` + metric distance.
   - **STOP Sign Detection**: 3D roadside ROI red-sign contour detector + metric distance.
   - **LiDAR AEB**: Monitors forward driving corridor (`±0.80 m`) and triggers immediate braking on obstacles/pedestrians within `3.6 m`.
   - **Curbside Parking Slot Scanner**: Measures parked-car transitions along the right curb via perpendicular LiDAR beams to detect open gaps `≥ 3.4 m`.
   - **Live Driving HUD**: Publishes annotated overlays on `/sdc/debug_image`.
3. **Autonomous Driving & Parallel Parking (`sdc_autonomy/driving_controller_node`)**:
   - Full state machine: `LANE_KEEPING` → `RED_LIGHT_WAIT` → `STOP_SIGN_HOLD` (3.0 s full stop) → `AEB_STOP` → `SEARCHING_PARKING` → 4-phase reverse Ackermann S-curve `PARALLEL_PARKING` → `PARKED`.

## Workspace Packages

| Package | Description |
| :--- | :--- |
| `sdc_interfaces` | `PerceptionState.msg`, `VehicleStatus.msg`, `SetDriveMode.srv`, `SetTrafficLight.srv` |
| `sdc_description` | Ackermann EV Xacro URDF, sensor mounts, Gazebo Harmonic plugins, RViz2 config |
| `sdc_gazebo` | Urban road world (`city_road.sdf`) with actuated traffic light, STOP sign, crossing pedestrian, and parallel parking bay + `ros_gz_bridge.yaml` |
| `sdc_autonomy` | OpenCV/RGB-D + LiDAR perception, dynamic world traffic controller, Ackermann driving & parallel-parking controller, launch file, and unit tests |

## Build

```bash
cd ~/ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --packages-select \
  sdc_interfaces sdc_description sdc_gazebo sdc_autonomy
source install/setup.bash
```

## Run the Full Autonomous Urban Demo

Make sure no other Gazebo simulation is running on the same ROS domain (or set `export ROS_DOMAIN_ID=10 GZ_PARTITION=sdc`), then run:

```bash
source ~/ros2_ws/install/setup.bash
ros2 launch sdc_autonomy sdc_system.launch.py use_rviz:=true
```

The car automatically starts driving from `(0, -1.50)` and executes the full urban sequence:
1. **Lane keeping** along the right lane
2. **Stops on RED** at the intersection (`x ≈ 8.8 m`), resumes automatically when the light turns **GREEN**
3. **Detects STOP sign** and holds a full **3.0 s** legal stop (`x ≈ 19.4 m`)
4. **AEB Emergency Stop** when the pedestrian steps onto the crosswalk (`x ≈ 32 m`), resumes once clear
5. **Scans the right curb with 360° LiDAR**, detects the 5.0 m gap between the two parked cars, and executes a **reverse Ackermann parallel park** cleanly into `(42.4, -3.45)`

## Live Interactive Controls & Monitoring

Open a second terminal (`source ~/ros2_ws/install/setup.bash`):

- **Watch live CV Driving HUD:**
  ```bash
  ros2 run rqt_image_view rqt_image_view /sdc/debug_image
  ```
- **Live vehicle telemetry:**
  ```bash
  ros2 topic echo /sdc/vehicle_status
  ```
- **Manually override traffic light (`red`, `yellow`, `green`, or `auto`):**
  ```bash
  ros2 service call /sdc/set_traffic_light sdc_interfaces/srv/SetTrafficLight "{state: 'red'}"
  ```
- **Switch drive mode (`autonomous_drive`, `lane_keep_only`, `park_now`, `stop`):**
  ```bash
  ros2 service call /sdc/set_drive_mode sdc_interfaces/srv/SetDriveMode "{mode: 'stop'}"
  ```

## Unit Tests

```bash
source ~/ros2_ws/install/setup.bash
pytest -v ~/ros2_ws/src/self-driving-car-ros2/sdc_autonomy/test/test_perception_core.py
```
