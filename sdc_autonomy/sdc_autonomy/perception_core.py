"""Pure Computer Vision (OpenCV + RGB-D) and 2D LiDAR perception algorithms.

Contains:
  - Calibrated 3D ground-projected lane keeping (yellow centerline + white right curb line)
  - 3D height-filtered overhead traffic light classifier (red / yellow / green + distance)
  - 3D roadside STOP sign detector (+ distance)
  - Forward-corridor LiDAR Autonomous Emergency Braking (AEB)
  - Right-curbside LiDAR parallel parking slot scanner
  - Annotated real-time driving HUD renderer
"""

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class PerceptionConfig:
    camera_height_m: float = 1.05
    camera_pitch_down_rad: float = 0.08
    lane_half_width_m: float = 1.50
    aeb_corridor_half_width_m: float = 0.80
    aeb_stop_dist_m: float = 3.60
    parking_scan_start_x: float = 35.0
    min_parking_slot_length_m: float = 3.40
    parking_lane_center_y: float = -3.65


@dataclass
class PerceptionResult:
    lane_detected: bool = False
    lateral_error_m: float = 0.0
    heading_error_rad: float = 0.0
    lane_confidence: float = 0.0
    traffic_light_state: str = 'none'
    traffic_light_dist_m: float = 0.0
    stop_sign_detected: bool = False
    stop_sign_dist_m: float = 0.0
    obstacle_detected: bool = False
    front_min_dist_m: float = 25.0
    aeb_triggered: bool = False
    parking_slot_detected: bool = False
    parking_slot_start_x: float = 0.0
    parking_slot_end_x: float = 0.0
    parking_slot_center_y: float = -3.65
    parking_slot_length_m: float = 0.0
    # Visual overlay hints
    tl_bbox: Optional[Tuple[int, int, int, int]] = None
    stop_bbox: Optional[Tuple[int, int, int, int]] = None


def analyze_lidar_aeb(
    ranges: np.ndarray,
    angle_min: float,
    angle_increment: float,
    corridor_half_width_m: float = 0.80,
    aeb_stop_dist_m: float = 3.60,
    lidar_to_front_bumper_m: float = 1.18,
) -> Tuple[bool, float, bool]:
    """Compute nearest obstacle distance inside the vehicle's forward driving corridor."""
    n = len(ranges)
    if n == 0:
        return False, 25.0, False

    angles = angle_min + np.arange(n, dtype=np.float32) * angle_increment
    valid = np.isfinite(ranges) & (ranges > 0.65) & (ranges < 24.0)
    if not np.any(valid):
        return False, 25.0, False

    r_v = ranges[valid]
    a_v = angles[valid]
    x_rel = r_v * np.cos(a_v) - lidar_to_front_bumper_m
    y_rel = r_v * np.sin(a_v)

    in_corridor = (x_rel > 0.05) & (x_rel < 9.0) & (np.abs(y_rel) <= corridor_half_width_m)
    if not np.any(in_corridor):
        return False, 25.0, False

    min_dist = float(np.min(x_rel[in_corridor]))
    return True, min_dist, (min_dist <= aeb_stop_dist_m)


class CurbsideParkingScanner:
    """Scans right-curbside LiDAR rays while driving forward to find an open parallel parking slot."""

    def __init__(
        self,
        scan_start_x: float = 35.0,
        min_slot_length_m: float = 3.40,
        parking_lane_y: float = -3.65,
    ) -> None:
        self._scan_start_x = scan_start_x
        self._min_slot_len = min_slot_length_m
        self._parking_lane_y = parking_lane_y

        self._state = 'WAIT_REAR_CAR'
        self._rear_car_seen_start_x: Optional[float] = None
        self._gap_start_x: Optional[float] = None
        self._slot_found = False
        self._slot_start_x = 0.0
        self._slot_end_x = 0.0

    def reset(self) -> None:
        self._state = 'WAIT_REAR_CAR'
        self._rear_car_seen_start_x = None
        self._gap_start_x = None
        self._slot_found = False
        self._slot_start_x = 0.0
        self._slot_end_x = 0.0

    def update(
        self,
        car_x: float,
        car_y: float,
        car_yaw: float,
        ranges: np.ndarray,
        angle_min: float,
        angle_increment: float,
    ) -> Tuple[bool, float, float, float, float]:
        """Update curbside occupancy state; returns (found, start_x, end_x, center_y, length_m)."""
        if self._slot_found:
            return (
                True,
                self._slot_start_x,
                self._slot_end_x,
                self._parking_lane_y,
                self._slot_end_x - self._slot_start_x,
            )

        if car_x < self._scan_start_x or abs(car_yaw) > 0.35 or len(ranges) == 0:
            return False, 0.0, 0.0, self._parking_lane_y, 0.0

        # Check perpendicular right-side beam fan (-98 deg to -82 deg in lidar_link)
        angles = angle_min + np.arange(len(ranges), dtype=np.float32) * angle_increment
        right_mask = (angles >= -1.72) & (angles <= -1.42)
        r_right = ranges[right_mask]
        finite_r = r_right[np.isfinite(r_right) & (r_right > 0.70)]

        # Parked cars at y = -3.65 (+/-0.61) are ~1.55 to 2.75 m to the right of car at y = -1.50
        car_present_on_right = bool(np.any((finite_r >= 1.15) & (finite_r <= 2.90)))
        lidar_world_x = car_x - 0.08 * math.cos(car_yaw)

        if self._state == 'WAIT_REAR_CAR':
            if car_present_on_right:
                if self._rear_car_seen_start_x is None:
                    self._rear_car_seen_start_x = lidar_world_x
                elif (lidar_world_x - self._rear_car_seen_start_x) >= 0.80:
                    self._state = 'PASSING_REAR_CAR'
            else:
                self._rear_car_seen_start_x = None

        elif self._state == 'PASSING_REAR_CAR':
            if not car_present_on_right:
                self._gap_start_x = lidar_world_x
                self._state = 'MEASURING_GAP'

        elif self._state == 'MEASURING_GAP':
            if car_present_on_right:
                gap_end_x = lidar_world_x
                gap_len = gap_end_x - float(self._gap_start_x)
                if gap_len >= self._min_slot_len:
                    self._slot_found = True
                    self._slot_start_x = float(self._gap_start_x)
                    self._slot_end_x = gap_end_x
                    return (
                        True,
                        self._slot_start_x,
                        self._slot_end_x,
                        self._parking_lane_y,
                        gap_len,
                    )
                # Gap too small; treat this obstacle as the new rear parked car
                self._rear_car_seen_start_x = lidar_world_x
                self._state = 'PASSING_REAR_CAR'

        return False, 0.0, 0.0, self._parking_lane_y, 0.0


class SelfDrivingPerception:
    """Combines RGB-D computer vision with 2D LiDAR geometry for autonomous urban driving."""

    def __init__(self, config: Optional[PerceptionConfig] = None) -> None:
        self.cfg = config or PerceptionConfig()
        self.parking_scanner = CurbsideParkingScanner(
            scan_start_x=self.cfg.parking_scan_start_x,
            min_slot_length_m=self.cfg.min_parking_slot_length_m,
            parking_lane_y=self.cfg.parking_lane_center_y,
        )
        self._kernel = np.ones((3, 3), np.uint8)

    def process_rgbd(
        self,
        bgr: np.ndarray,
        depth_m: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        result: Optional[PerceptionResult] = None,
    ) -> Tuple[PerceptionResult, np.ndarray]:
        """Run lane keeping, traffic light detection, and STOP sign detection on RGB-D frame."""
        res = result if result is not None else PerceptionResult()
        h_img, w_img = depth_m.shape[:2]

        u_grid, v_grid = np.meshgrid(
            np.arange(w_img, dtype=np.float32),
            np.arange(h_img, dtype=np.float32),
        )

        valid_depth = np.isfinite(depth_m) & (depth_m >= 0.35) & (depth_m <= 24.0)
        z_safe = np.where(valid_depth, depth_m, 0.0)

        # Camera is pitched DOWN by alpha = camera_pitch_down_rad
        sin_a = math.sin(self.cfg.camera_pitch_down_rad)
        cos_a = math.cos(self.cfg.camera_pitch_down_rad)

        y_c = -(u_grid - cx) * z_safe / fx
        z_c = -(v_grid - cy) * z_safe / fy
        x_horiz = z_safe * cos_a + z_c * sin_a
        z_world = self.cfg.camera_height_m - z_safe * sin_a + z_c * cos_a

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        # 1. Ground-projected Lane Detection
        self._detect_lanes(hsv, valid_depth, x_horiz, y_c, z_world, res)

        # 2. Overhead Traffic Light Classification (z_world in [1.85, 2.95])
        self._detect_traffic_light(hsv, valid_depth, x_horiz, y_c, z_world, res)

        # 3. Roadside STOP Sign Detection (z_world in [1.10, 1.85], right curb y_c in [-2.9, -0.7])
        self._detect_stop_sign(hsv, valid_depth, x_horiz, y_c, z_world, res)

        hud = self.render_hud(bgr, res)
        return res, hud

    def _fit_lane_line(
        self, mask: np.ndarray, x_horiz: np.ndarray, y_c: np.ndarray
    ) -> Optional[Tuple[float, float]]:
        """Fit y(x) = m*x + b to projected 3D ground lane points; returns (y_at_4m, slope)."""
        cnt = int(np.count_nonzero(mask))
        if cnt < 45:
            return None
        xs = x_horiz[mask]
        ys = y_c[mask]
        # Subsample for speed
        if cnt > 600:
            step = cnt // 600
            xs = xs[::step]
            ys = ys[::step]
        if float(np.max(xs) - np.min(xs)) < 0.8:
            return float(np.median(ys)), 0.0
        slope, intercept = np.polyfit(xs, ys, 1)
        y_at_4m = float(slope * 4.0 + intercept)
        return y_at_4m, float(slope)

    def _detect_lanes(
        self,
        hsv: np.ndarray,
        valid_depth: np.ndarray,
        x_horiz: np.ndarray,
        y_c: np.ndarray,
        z_world: np.ndarray,
        res: PerceptionResult,
    ) -> None:
        ground = (
            valid_depth
            & (z_world >= -0.20)
            & (z_world <= 0.22)
            & (x_horiz >= 2.2)
            & (x_horiz <= 8.5)
        )

        # Left yellow centerline (expected around y_c = +1.50 m)
        yellow = cv2.inRange(hsv, np.array([16, 95, 120]), np.array([38, 255, 255])) > 0
        left_mask = ground & yellow & (y_c >= 0.75) & (y_c <= 2.65)

        # Right white solid curb line (expected around y_c = -1.50 m; excludes center zebra stripes)
        white = cv2.inRange(hsv, np.array([0, 0, 185]), np.array([179, 45, 255])) > 0
        right_mask = ground & white & (y_c <= -0.90) & (y_c >= -2.65)

        left_fit = self._fit_lane_line(left_mask, x_horiz, y_c)
        right_fit = self._fit_lane_line(right_mask, x_horiz, y_c)

        half_w = self.cfg.lane_half_width_m
        # Lane-width consistency guard: reject white-line fit corrupted by crosswalks/stop-bars
        if left_fit is not None and right_fit is not None:
            measured_width = left_fit[0] - right_fit[0]
            if 2.40 <= measured_width <= 3.60 and abs(right_fit[1] - left_fit[1]) < 0.25:
                y_center = 0.5 * (left_fit[0] + right_fit[0])
                slope = 0.5 * (left_fit[1] + right_fit[1])
                res.lane_detected = True
                res.lane_confidence = 1.0
            else:
                y_center = left_fit[0] - half_w
                slope = left_fit[1]
                res.lane_detected = True
                res.lane_confidence = 0.85
        elif left_fit is not None:
            y_center = left_fit[0] - half_w
            slope = left_fit[1]
            res.lane_detected = True
            res.lane_confidence = 0.75
        elif right_fit is not None:
            y_center = right_fit[0] + half_w
            slope = right_fit[1]
            res.lane_detected = True
            res.lane_confidence = 0.75
        else:
            res.lane_detected = False
            res.lane_confidence = 0.0
            return

        # lateral_error_m > 0 when car is LEFT of lane center (lane center is to the right, y_center < 0)
        res.lateral_error_m = float(-y_center)
        res.heading_error_rad = float(-math.atan(slope))

    def _detect_traffic_light(
        self,
        hsv: np.ndarray,
        valid_depth: np.ndarray,
        x_horiz: np.ndarray,
        y_c: np.ndarray,
        z_world: np.ndarray,
        res: PerceptionResult,
    ) -> None:
        tl_roi = (
            valid_depth
            & (z_world >= 1.88)
            & (z_world <= 2.92)
            & (x_horiz >= 2.6)
            & (x_horiz <= 13.5)
            & (np.abs(y_c) <= 1.25)
        )
        if int(np.count_nonzero(tl_roi)) < 15:
            res.traffic_light_state = 'none'
            res.traffic_light_dist_m = 0.0
            return

        red1 = cv2.inRange(hsv, np.array([0, 140, 140]), np.array([10, 255, 255])) > 0
        red2 = cv2.inRange(hsv, np.array([170, 140, 140]), np.array([179, 255, 255])) > 0
        red_mask = tl_roi & (red1 | red2)
        yellow_mask = tl_roi & (cv2.inRange(hsv, np.array([18, 140, 150]), np.array([36, 255, 255])) > 0)
        green_mask = tl_roi & (cv2.inRange(hsv, np.array([45, 110, 130]), np.array([92, 255, 255])) > 0)

        counts = {
            'red': int(np.count_nonzero(red_mask)),
            'yellow': int(np.count_nonzero(yellow_mask)),
            'green': int(np.count_nonzero(green_mask)),
        }
        masks = {'red': red_mask, 'yellow': yellow_mask, 'green': green_mask}
        best_color = max(counts, key=counts.get)
        if counts[best_color] < 20:
            res.traffic_light_state = 'none'
            res.traffic_light_dist_m = 0.0
            return

        m = masks[best_color]
        res.traffic_light_state = best_color
        res.traffic_light_dist_m = float(np.median(x_horiz[m]))
        ys, xs = np.where(m)
        res.tl_bbox = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))

    def _detect_stop_sign(
        self,
        hsv: np.ndarray,
        valid_depth: np.ndarray,
        x_horiz: np.ndarray,
        y_c: np.ndarray,
        z_world: np.ndarray,
        res: PerceptionResult,
    ) -> None:
        sign_roi = (
            valid_depth
            & (z_world >= 1.12)
            & (z_world <= 1.84)
            & (y_c >= -2.90)
            & (y_c <= -0.75)
            & (x_horiz >= 2.2)
            & (x_horiz <= 11.5)
        )
        red1 = cv2.inRange(hsv, np.array([0, 130, 110]), np.array([10, 255, 255])) > 0
        red2 = cv2.inRange(hsv, np.array([170, 130, 110]), np.array([179, 255, 255])) > 0
        mask = (sign_roi & (red1 | red2)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            res.stop_sign_detected = False
            res.stop_sign_dist_m = 0.0
            return

        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        x, y, w, h = cv2.boundingRect(largest)
        aspect = w / float(max(1, h))
        if area < 70 or aspect < 0.50 or aspect > 1.90:
            res.stop_sign_detected = False
            res.stop_sign_dist_m = 0.0
            return

        c_mask = np.zeros_like(mask)
        cv2.drawContours(c_mask, [largest], -1, 255, cv2.FILLED)
        pts = (c_mask > 0) & sign_roi
        if int(np.count_nonzero(pts)) < 25:
            return

        res.stop_sign_detected = True
        res.stop_sign_dist_m = float(np.median(x_horiz[pts]))
        res.stop_bbox = (int(x), int(y), int(w), int(h))

    @staticmethod
    def render_hud(bgr: np.ndarray, r: PerceptionResult) -> np.ndarray:
        img = bgr.copy()
        h, w = img.shape[:2]

        # Top HUD bar
        cv2.rectangle(img, (0, 0), (w, 66), (18, 22, 28), -1)

        # Lane status
        lane_col = (60, 230, 110) if r.lane_detected else (90, 90, 220)
        lane_txt = (
            f'LANE: lat={r.lateral_error_m:+.2f}m  hdg={math.degrees(r.heading_error_rad):+.1f}deg'
            if r.lane_detected
            else 'LANE: searching...'
        )
        cv2.putText(img, lane_txt, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.54, lane_col, 2)

        # Traffic light badge
        tl_colors = {
            'red': (40, 40, 250),
            'yellow': (30, 220, 250),
            'green': (60, 240, 90),
            'none': (150, 150, 150),
        }
        tl_c = tl_colors.get(r.traffic_light_state, (150, 150, 150))
        tl_txt = (
            f'TL: {r.traffic_light_state.upper()} ({r.traffic_light_dist_m:.1f}m)'
            if r.traffic_light_state != 'none'
            else 'TL: none'
        )
        cv2.putText(img, tl_txt, (370, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.54, tl_c, 2)

        # Second HUD row: AEB + STOP + Parking
        aeb_c = (40, 40, 255) if r.aeb_triggered else (180, 220, 240)
        aeb_txt = f'AEB: {"BRAKE!" if r.aeb_triggered else "OK"} ({r.front_min_dist_m:.1f}m)'
        cv2.putText(img, aeb_txt, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.52, aeb_c, 2)

        if r.stop_sign_detected:
            cv2.putText(
                img,
                f'STOP SIGN ({r.stop_sign_dist_m:.1f}m)',
                (235, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (50, 70, 255),
                2,
            )
        elif r.parking_slot_detected:
            cv2.putText(
                img,
                f'PARK SLOT: {r.parking_slot_length_m:.1f}m FOUND',
                (235, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (250, 210, 40),
                2,
            )

        # Bounding boxes on detected traffic light and STOP sign
        if r.tl_bbox is not None:
            x, y, bw, bh = r.tl_bbox
            cv2.rectangle(img, (x - 4, y - 4), (x + bw + 4, y + bh + 4), tl_c, 2)
            cv2.putText(
                img,
                f'{r.traffic_light_state.upper()} {r.traffic_light_dist_m:.1f}m',
                (x, max(78, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                tl_c,
                2,
            )

        if r.stop_bbox is not None:
            x, y, bw, bh = r.stop_bbox
            cv2.rectangle(img, (x - 4, y - 4), (x + bw + 4, y + bh + 4), (40, 40, 255), 3)
            cv2.putText(
                img,
                f'STOP {r.stop_sign_dist_m:.1f}m',
                (x, max(78, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (40, 40, 255),
                2,
            )

        return img
