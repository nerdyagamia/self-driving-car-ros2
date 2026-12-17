"""ROS 2 Self-Driving Perception Node (RGB-D CV + 360 LiDAR AEB & Parking Scanner)."""

import math
from typing import Optional

from cv_bridge import CvBridge
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sdc_interfaces.msg import PerceptionState
from sensor_msgs.msg import CameraInfo, Image, LaserScan

from sdc_autonomy.perception_core import (
    PerceptionConfig,
    PerceptionResult,
    SelfDrivingPerception,
    analyze_lidar_aeb,
)


def _quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


class PerceptionNode(Node):
    def __init__(self) -> None:
        super().__init__('perception_node')

        cfg = PerceptionConfig(
            camera_height_m=float(self._param('camera_height_m', 1.05)),
            camera_pitch_down_rad=float(self._param('camera_pitch_down_rad', 0.08)),
            lane_half_width_m=float(self._param('lane_half_width_m', 1.50)),
            aeb_corridor_half_width_m=float(self._param('aeb_corridor_half_width_m', 0.80)),
            aeb_stop_dist_m=float(self._param('aeb_stop_dist_m', 3.60)),
            parking_scan_start_x=float(self._param('parking_scan_start_x', 35.0)),
            min_parking_slot_length_m=float(self._param('min_parking_slot_length_m', 3.40)),
            parking_lane_center_y=float(self._param('parking_lane_center_y', -3.65)),
        )
        self._cfg = cfg
        self._pipeline = SelfDrivingPerception(cfg)
        self._bridge = CvBridge()

        self._fx: Optional[float] = None
        self._fy: Optional[float] = None
        self._cx: Optional[float] = None
        self._cy: Optional[float] = None
        self._latest_depth: Optional[np.ndarray] = None

        self._car_x = 0.0
        self._car_y = -1.50
        self._car_yaw = 0.0

        # Latest LiDAR state shared into RGB-D perception output
        self._obs_det = False
        self._front_min_dist = 25.0
        self._aeb = False
        self._park_found = False
        self._park_start_x = 0.0
        self._park_end_x = 0.0
        self._park_y = cfg.parking_lane_center_y
        self._park_len = 0.0

        self._pub = self.create_publisher(PerceptionState, '/sdc/perception', 10)
        self._hud_pub = self.create_publisher(Image, '/sdc/debug_image', 5)

        self.create_subscription(Odometry, '/odom', self._odom_cb, 20)
        self.create_subscription(LaserScan, '/scan', self._scan_cb, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, '/camera/camera_info', self._info_cb, qos_profile_sensor_data)
        self.create_subscription(Image, '/camera/depth/image_raw', self._depth_cb, qos_profile_sensor_data)
        self.create_subscription(Image, '/camera/image_raw', self._rgb_cb, qos_profile_sensor_data)

        self.get_logger().info('Self-Driving PerceptionNode ready (RGB-D CV + 360 LiDAR).')

    def _param(self, name: str, default):
        self.declare_parameter(name, default)
        return self.get_parameter(name).value

    def _odom_cb(self, msg: Odometry) -> None:
        self._car_x = float(msg.pose.pose.position.x)
        self._car_y = float(msg.pose.pose.position.y)
        q = msg.pose.pose.orientation
        self._car_yaw = _quat_to_yaw(q.x, q.y, q.z, q.w)

    def _scan_cb(self, msg: LaserScan) -> None:
        ranges = np.asarray(msg.ranges, dtype=np.float32)
        self._obs_det, self._front_min_dist, self._aeb = analyze_lidar_aeb(
            ranges,
            msg.angle_min,
            msg.angle_increment,
            corridor_half_width_m=self._cfg.aeb_corridor_half_width_m,
            aeb_stop_dist_m=self._cfg.aeb_stop_dist_m,
        )

        prev_found = self._park_found
        (
            self._park_found,
            self._park_start_x,
            self._park_end_x,
            self._park_y,
            self._park_len,
        ) = self._pipeline.parking_scanner.update(
            self._car_x,
            self._car_y,
            self._car_yaw,
            ranges,
            msg.angle_min,
            msg.angle_increment,
        )
        if self._park_found and not prev_found:
            self.get_logger().info(
                f'LiDAR detected parallel parking slot! x=[{self._park_start_x:.2f}, '
                f'{self._park_end_x:.2f}] (length={self._park_len:.2f} m)'
            )

    def _info_cb(self, msg: CameraInfo) -> None:
        if len(msg.k) >= 9 and msg.k[0] > 0.0:
            self._fx = float(msg.k[0])
            self._fy = float(msg.k[4])
            self._cx = float(msg.k[2])
            self._cy = float(msg.k[5])

    def _depth_cb(self, msg: Image) -> None:
        try:
            if msg.encoding in ('32FC1', 'passthrough'):
                self._latest_depth = np.asarray(
                    self._bridge.imgmsg_to_cv2(msg, desired_encoding='32FC1'), dtype=np.float32
                )
            elif msg.encoding == '16UC1':
                self._latest_depth = (
                    self._bridge.imgmsg_to_cv2(msg, desired_encoding='16UC1').astype(np.float32) * 0.001
                )
        except Exception as exc:
            self.get_logger().warn(f'Depth decode error: {exc}', throttle_duration_sec=5.0)

    def _rgb_cb(self, msg: Image) -> None:
        if self._latest_depth is None or self._fx is None:
            return
        try:
            bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:
            self.get_logger().warn(f'RGB decode error: {exc}', throttle_duration_sec=5.0)
            return

        if bgr.shape[:2] != self._latest_depth.shape[:2]:
            return

        res = PerceptionResult(
            obstacle_detected=self._obs_det,
            front_min_dist_m=self._front_min_dist,
            aeb_triggered=self._aeb,
            parking_slot_detected=self._park_found,
            parking_slot_start_x=self._park_start_x,
            parking_slot_end_x=self._park_end_x,
            parking_slot_center_y=self._park_y,
            parking_slot_length_m=self._park_len,
        )
        res, hud = self._pipeline.process_rgbd(
            bgr, self._latest_depth, self._fx, self._fy, self._cx, self._cy, result=res
        )

        out = PerceptionState()
        out.header = msg.header
        out.lane_detected = res.lane_detected
        out.lateral_error_m = float(res.lateral_error_m)
        out.heading_error_rad = float(res.heading_error_rad)
        out.lane_confidence = float(res.lane_confidence)
        out.traffic_light_state = res.traffic_light_state
        out.traffic_light_dist_m = float(res.traffic_light_dist_m)
        out.stop_sign_detected = res.stop_sign_detected
        out.stop_sign_dist_m = float(res.stop_sign_dist_m)
        out.obstacle_detected = res.obstacle_detected
        out.front_min_dist_m = float(res.front_min_dist_m)
        out.aeb_triggered = res.aeb_triggered
        out.parking_slot_detected = res.parking_slot_detected
        out.parking_slot_start_x = float(res.parking_slot_start_x)
        out.parking_slot_end_x = float(res.parking_slot_end_x)
        out.parking_slot_center_y = float(res.parking_slot_center_y)
        out.parking_slot_length_m = float(res.parking_slot_length_m)
        self._pub.publish(out)

        if self._hud_pub.get_subscription_count() > 0:
            hud_msg = self._bridge.cv2_to_imgmsg(hud, encoding='bgr8')
            hud_msg.header = msg.header
            self._hud_pub.publish(hud_msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
