# Combined CV + RGB-D + LiDAR perception output for the Self-Driving Ackermann Car.
std_msgs/Header header

# Lane keeping
bool lane_detected
float32 lateral_error_m        # +left of lane center, -right of lane center (meters)
float32 heading_error_rad      # Vehicle heading error relative to lane (radians)
float32 lane_confidence        # [0.0, 1.0]

# Traffic light detection
string traffic_light_state     # "none", "red", "yellow", "green"
float32 traffic_light_dist_m   # Estimated 3D distance to traffic light (meters)

# STOP sign detection
bool stop_sign_detected
float32 stop_sign_dist_m       # Estimated 3D distance to STOP sign (meters)

# LiDAR Autonomous Emergency Braking (AEB)
bool obstacle_detected
float32 front_min_dist_m       # Nearest obstacle in forward driving corridor (meters)
bool aeb_triggered             # True if obstacle is inside emergency braking threshold

# LiDAR curbside parallel parking slot scanner
bool parking_slot_detected
float32 parking_slot_start_x   # World X of rear edge of open slot
float32 parking_slot_end_x     # World X of front edge of open slot
float32 parking_slot_center_y  # World Y center of curbside parking lane
float32 parking_slot_length_m  # Measured open slot length (meters)
