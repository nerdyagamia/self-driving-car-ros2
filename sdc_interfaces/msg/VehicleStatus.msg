# Live autonomous driving state telemetry.
std_msgs/Header header
string mode                    # IDLE, LANE_KEEPING, RED_LIGHT_WAIT, STOP_SIGN_HOLD, AEB_STOP, SEARCHING_PARKING, PARALLEL_PARKING, PARKED
float32 speed_mps              # Commanded longitudinal velocity (m/s)
float32 steering_angle_rad     # Estimated equivalent front Ackermann steering angle (rad)
float32 yaw_rate_rps           # Commanded yaw rate (rad/s)
float32 x_m                    # Current world X (m)
float32 y_m                    # Current world Y (m)
float32 yaw_rad                # Current world yaw (rad)
string status_text             # Human-readable telemetry summary
