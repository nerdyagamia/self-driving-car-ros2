"""Autonomous Self-Driving Ackermann Controller Node.

State Machine:
  - LANE_KEEPING: Camera-guided Stanley/PD lane keeping along right lane
  - RED_LIGHT_WAIT: Decelerate & hold before stop line on RED/YELLOW until GREEN
  - STOP_SIGN_HOLD: Full 3.0-second legal stop at detected STOP sign
  - AEB_STOP: Instant LiDAR emergency braking for crosswalk pedestrian / obstacles
  - SEARCHING_PARKING: Slow lane-keeping past parked cars while LiDAR measures gap
  - PARALLEL_PARKING: Closed-loop 4-phase Ackermann reverse S-curve parallel park
  - PARKED: Cleanly parked between rear & front cars
"""

import math
from typing import Optional

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from sdc_interfaces.msg import PerceptionState, VehicleStatus
from sdc_interfaces.srv import SetDriveMode


def _quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def _norm_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class DrivingControllerNode(Node):
    def __init__(self) -> None:
        super().__init__('driving_controller_node')

        self._auto_start = bool(self._param('auto_start', True))
        self._cruise_v = float(self._param('cruise_speed_mps', 2.2))
        self._approach_v = float(self._param('approach_speed_mps', 1.1))
        self._search_v = float(self._param('parking_search_speed_mps', 1.25))
        self._park_rev_v = float(self._param('park_reverse_speed_mps', 0.90))
        self._wheelbase = float(self._param('wheelbase_m', 1.60))
        self._max_steer = float(self._param('max_steer_rad', 0.46))
        self._kp_lat = float(self._param('lane_kp_lat', 0.65))
        self._kp_head = float(self._param('lane_kp_head', 1.35))
        self._tl_stop_dist = float(self._param('tl_stop_dist_m', 4.8))
        self._stop_sign_dist = float(self._param('stop_sign_stop_dist_m', 4.3))
        self._stop_hold_s = float(self._param('stop_sign_hold_s', 3.0))
        self._aeb_resume_dist = float(self._param('aeb_resume_dist_m', 4.5))
        self._park_target_y = float(self._param('parking_target_y', -3.65))
        self._park_start_offset = float(self._param('parking_start_offset_m', 4.85))

        self._cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self._status_pub = self.create_publisher(VehicleStatus, '/sdc/vehicle_status', 10)

        self.create_subscription(Odometry, '/odom', self._odom_cb, 20)
        self.create_subscription(PerceptionState, '/sdc/perception', self._perc_cb, 10)
        self.create_service(SetDriveMode, '/sdc/set_drive_mode', self._handle_mode_srv)

        self._odom_ready = False
        self._x = 0.0
        self._y = -1.50
        self._yaw = 0.0
        self._perc: Optional[PerceptionState] = None

        # High-level drive policy
        self._policy = 'autonomous_drive' if self._auto_start else 'stop'
        self._mode = 'LANE_KEEPING' if self._auto_start else 'IDLE'
        self._status_text = 'Waiting for sensors...'

        # Milestone latches
        self._tl_cleared = False
        self._stop_sign_cleared = False
        self._stop_hold_start = -1.0
        self._aeb_active = False

        # Parallel parking state
        self._park_phase = 'NONE'
        self._slot_center_x = 42.60
        self._slot_target_y = self._park_target_y
        self._park_start_x = 47.45
        self._park_y_start = -1.50
        self._park_y_mid = -2.575

        self._last_logged_mode = ''
        self.create_timer(0.05, self._control_loop)
        self.get_logger().info(
            f'DrivingControllerNode ready (policy={self._policy}, cruise={self._cruise_v:.1f} m/s).'
        )

    def _param(self, name: str, default):
        self.declare_parameter(name, default)
        return self.get_parameter(name).value

    def _sim_now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _odom_cb(self, msg: Odometry) -> None:
        self._x = float(msg.pose.pose.position.x)
        self._y = float(msg.pose.pose.position.y)
        q = msg.pose.pose.orientation
        self._yaw = _quat_to_yaw(q.x, q.y, q.z, q.w)
        self._odom_ready = True

    def _perc_cb(self, msg: PerceptionState) -> None:
        self._perc = msg

    def _handle_mode_srv(
        self, req: SetDriveMode.Request, resp: SetDriveMode.Response
    ) -> SetDriveMode.Response:
        m = req.mode.strip().lower()
        if m not in ('autonomous_drive', 'lane_keep_only', 'park_now', 'stop'):
            resp.success = False
            resp.message = f'Unknown mode "{m}". Use autonomous_drive, lane_keep_only, park_now, or stop.'
            return resp
        self._policy = m
        if m == 'stop':
            self._mode = 'IDLE'
        elif m == 'park_now':
            self._enter_parallel_parking(self._slot_center_x, self._park_target_y)
        elif m in ('autonomous_drive', 'lane_keep_only'):
            self._mode = 'LANE_KEEPING'
            self._park_phase = 'NONE'
        resp.success = True
        resp.message = f'Drive policy set to {m}.'
        self.get_logger().info(resp.message)
        return resp

    def _enter_parallel_parking(self, slot_center_x: float, slot_y: float) -> None:
        self._slot_center_x = slot_center_x
        self._slot_target_y = slot_y
        self._park_start_x = slot_center_x + self._park_start_offset
        self._mode = 'PARALLEL_PARKING'
        self._park_phase = 'ALIGN_START'
        self.get_logger().info(
            f'Initiating Ackermann reverse parallel park into slot center '
            f'({slot_center_x:.2f}, {slot_y:.2f}); pulling forward to x={self._park_start_x:.2f} m.'
        )

    def _compute_lane_steering(self, speed: float) -> float:
        """Compute Ackermann yaw-rate command from camera CV lane error (fallback: road centerline)."""
        if self._perc is not None and self._perc.lane_detected:
            lat_err = float(self._perc.lateral_error_m)
            head_err = float(self._perc.heading_error_rad)
        else:
            # Fallback when crossing white stop-bar/crosswalk or brief occlusion
            lat_err = self._y - (-1.50)
            head_err = _norm_angle(self._yaw)

        steer_rad = -(self._kp_lat * lat_err + self._kp_head * head_err)
        steer_rad = max(-self._max_steer, min(self._max_steer, steer_rad))
        return (speed / self._wheelbase) * math.tan(steer_rad)

    def _run_parallel_parking(self) -> tuple:
        """Closed-loop 5-phase Ackermann reverse parallel parking maneuver (arc -> diagonal -> counter-steer -> center)."""
        turn_w = (self._park_rev_v / self._wheelbase) * math.tan(self._max_steer)

        if self._park_phase == 'ALIGN_START':
            if self._x < self._park_start_x - 0.08:
                v = 1.0
                lat_err = self._y - (-1.50)
                head_err = _norm_angle(self._yaw)
                steer = max(-0.28, min(0.28, -(0.8 * lat_err + 1.5 * head_err)))
                w = (v / self._wheelbase) * math.tan(steer)
                self._status_text = f'Parallel Park [1/5]: Aligning beside front car (x={self._x:.2f}/{self._park_start_x:.2f}m)'
                return v, w

            self._park_phase = 'REVERSE_ARC_IN'
            self.get_logger().info(
                f'Parallel Park [2/5]: Reversing full-right to 35 deg entry angle (x={self._x:.2f}, y={self._y:.2f})'
            )
            return 0.0, 0.0

        if self._park_phase == 'REVERSE_ARC_IN':
            # Reversing (v < 0) with right steer (delta < 0) produces POSITIVE yaw rate (rear swings right into curb)
            if self._yaw < 0.61 and self._y > (self._slot_target_y + 0.85):
                self._status_text = f'Parallel Park [2/5]: Reverse right-arc (y={self._y:.2f}m, yaw={math.degrees(self._yaw):.1f}deg)'
                return -self._park_rev_v, +turn_w

            self._park_phase = 'REVERSE_DIAGONAL'
            self.get_logger().info(
                f'Parallel Park [3/5]: Straight diagonal reverse into bay (y={self._y:.2f}, yaw={math.degrees(self._yaw):.1f}deg)'
            )
            return -self._park_rev_v, 0.0

        if self._park_phase == 'REVERSE_DIAGONAL':
            # Back straight diagonally until y is 0.78 m from target curb centerline (exact sweep of full counter-steer)
            if self._y > (self._slot_target_y + 0.78):
                self._status_text = f'Parallel Park [3/5]: Diagonal reverse (y={self._y:.2f}m -> {self._slot_target_y+0.78:.2f}m)'
                return -self._park_rev_v, 0.0

            self._park_phase = 'REVERSE_COUNTER_STEER'
            self.get_logger().info(
                f'Parallel Park [4/5]: Full-left counter-steer to straighten parallel (y={self._y:.2f}, yaw={math.degrees(self._yaw):.1f}deg)'
            )
            return -self._park_rev_v, -turn_w

        if self._park_phase == 'REVERSE_COUNTER_STEER':
            # Full constant counter-steer left until vehicle yaw reaches parallel (<= 0.03 rad)
            if self._yaw > 0.03:
                self._status_text = f'Parallel Park [4/5]: Counter-steer left (y={self._y:.2f}m, yaw={math.degrees(self._yaw):.1f}deg)'
                return -self._park_rev_v, -turn_w

            self._park_phase = 'CENTER_IN_SLOT'
            self.get_logger().info(
                f'Parallel Park [5/5]: Centering in slot (x={self._x:.2f} -> {self._slot_center_x:.2f}, y={self._y:.2f}, yaw={math.degrees(self._yaw):.1f}deg)'
            )
            return 0.0, 0.0

        if self._park_phase == 'CENTER_IN_SLOT':
            dx = self._slot_center_x - self._x
            if abs(dx) > 0.14 or abs(self._yaw) > 0.06:
                if abs(dx) > 0.14:
                    v = math.copysign(min(0.45, max(0.25, 0.8 * abs(dx))), dx)
                else:
                    v = 0.25
                y_err = self._y - self._slot_target_y
                if v > 0.0:
                    steer = max(-0.22, min(0.22, -(0.5 * y_err + 1.8 * self._yaw)))
                else:
                    steer = max(-0.22, min(0.22, +(0.5 * y_err - 1.8 * self._yaw)))
                w = (v / self._wheelbase) * math.tan(steer)
                self._status_text = f'Parallel Park [5/5]: Centering (x={self._x:.2f}m, y={self._y:.2f}m, yaw={math.degrees(self._yaw):+.1f}deg)'
                return v, w

            self._mode = 'PARKED'
            self._park_phase = 'DONE'
            self._status_text = (
                f'PARKED cleanly at ({self._x:.2f}, {self._y:.2f}), '
                f'yaw={math.degrees(self._yaw):+.1f} deg!'
            )
            self.get_logger().info(self._status_text)
            return 0.0, 0.0

        return 0.0, 0.0

    def _control_loop(self) -> None:
        if not self._odom_ready:
            return

        now = self._sim_now()
        v_cmd = 0.0
        w_cmd = 0.0

        if self._policy == 'stop' or self._mode == 'IDLE':
            self._mode = 'IDLE'
            self._status_text = 'Stopped (IDLE).'
        elif self._mode == 'PARKED':
            v_cmd, w_cmd = 0.0, 0.0
        elif self._mode == 'PARALLEL_PARKING':
            v_cmd, w_cmd = self._run_parallel_parking()
        else:
            p = self._perc

            # 1. LiDAR Autonomous Emergency Braking (highest safety priority!)
            if p is not None and (p.aeb_triggered or (self._aeb_active and p.front_min_dist_m < self._aeb_resume_dist)):
                self._aeb_active = True
                self._mode = 'AEB_STOP'
                self._status_text = f'AEB EMERGENCY STOP! Obstacle at {p.front_min_dist_m:.2f} m'
                v_cmd, w_cmd = 0.0, 0.0
            else:
                if self._aeb_active:
                    self.get_logger().info('Forward corridor clear — releasing AEB and resuming drive.')
                    self._aeb_active = False

                # 2. Check Traffic Light Intersection (only in full autonomous_drive mode before clearing x=14.5)
                if (
                    self._policy == 'autonomous_drive'
                    and not self._tl_cleared
                    and p is not None
                    and p.traffic_light_state in ('red', 'yellow')
                    and 2.5 <= p.traffic_light_dist_m <= self._tl_stop_dist
                ):
                    self._mode = 'RED_LIGHT_WAIT'
                    self._status_text = (
                        f'Waiting for GREEN light ({p.traffic_light_state.upper()} @ {p.traffic_light_dist_m:.1f} m)'
                    )
                    v_cmd, w_cmd = 0.0, 0.0

                # 3. Check Roadside STOP Sign (full 3.0-second legal hold)
                elif (
                    self._policy == 'autonomous_drive'
                    and not self._stop_sign_cleared
                    and (
                        self._mode == 'STOP_SIGN_HOLD'
                        or (p is not None and p.stop_sign_detected and 2.2 <= p.stop_sign_dist_m <= self._stop_sign_dist)
                    )
                ):
                    if self._mode != 'STOP_SIGN_HOLD':
                        self._mode = 'STOP_SIGN_HOLD'
                        self._stop_hold_start = now
                        self.get_logger().info(
                            f'STOP sign detected at {p.stop_sign_dist_m:.1f} m — holding full stop for {self._stop_hold_s:.1f}s.'
                        )
                    elapsed = now - self._stop_hold_start
                    if elapsed < self._stop_hold_s:
                        self._status_text = f'STOP sign full stop ({elapsed:.1f}/{self._stop_hold_s:.1f} s)'
                        v_cmd, w_cmd = 0.0, 0.0
                    else:
                        self._stop_sign_cleared = True
                        self._mode = 'LANE_KEEPING'
                        self.get_logger().info('STOP sign hold complete — proceeding.')

                # 4. LiDAR Curbside Parking Slot Found -> Trigger Ackermann Parallel Parking!
                elif (
                    self._policy == 'autonomous_drive'
                    and p is not None
                    and p.parking_slot_detected
                ):
                    slot_cx = 0.5 * (p.parking_slot_start_x + p.parking_slot_end_x)
                    self._enter_parallel_parking(slot_cx, p.parking_slot_center_y)
                    v_cmd, w_cmd = 0.0, 0.0

                # 5. Normal Camera-Guided Lane Keeping (with smooth speed adaptation)
                else:
                    if self._x > 14.5:
                        self._tl_cleared = True

                    # Choose speed smoothly depending on upcoming traffic controls or parking search
                    v_target = self._cruise_v
                    if self._policy == 'autonomous_drive' and self._x >= 34.5:
                        self._mode = 'SEARCHING_PARKING'
                        v_target = self._search_v
                        self._status_text = f'Scanning right curb with LiDAR for open parallel parking slot (x={self._x:.1f}m)'
                    else:
                        self._mode = 'LANE_KEEPING'
                        if (
                            self._policy == 'autonomous_drive'
                            and p is not None
                            and (
                                (not self._tl_cleared and p.traffic_light_state in ('red', 'yellow') and p.traffic_light_dist_m < 9.5)
                                or (not self._stop_sign_cleared and p.stop_sign_detected and p.stop_sign_dist_m < 8.5)
                                or (p.obstacle_detected and p.front_min_dist_m < 7.0)
                            )
                        ):
                            v_target = self._approach_v
                        self._status_text = f'Lane Keeping @ {v_target:.1f} m/s (x={self._x:.1f} m)'

                    v_cmd = v_target
                    w_cmd = self._compute_lane_steering(v_cmd)

        if self._mode != self._last_logged_mode:
            self.get_logger().info(f'Mode transition -> {self._mode}: {self._status_text}')
            self._last_logged_mode = self._mode

        twist = Twist()
        twist.linear.x = float(v_cmd)
        twist.angular.z = float(w_cmd)
        self._cmd_pub.publish(twist)

        st = VehicleStatus()
        st.header.stamp = self.get_clock().now().to_msg()
        st.mode = self._mode
        st.speed_mps = float(v_cmd)
        st.yaw_rate_rps = float(w_cmd)
        st.steering_angle_rad = (
            float(math.atan((w_cmd * self._wheelbase) / v_cmd)) if abs(v_cmd) > 0.05 else 0.0
        )
        st.x_m = float(self._x)
        st.y_m = float(self._y)
        st.yaw_rad = float(self._yaw)
        st.status_text = self._status_text
        self._status_pub.publish(st)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DrivingControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._cmd_pub.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
