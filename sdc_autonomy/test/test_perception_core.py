"""Unit tests for Self-Driving Ackermann Car perception (CV + LiDAR AEB + Parking Scanner)."""

import math
import numpy as np

from sdc_autonomy.perception_core import (
    CurbsideParkingScanner,
    PerceptionConfig,
    SelfDrivingPerception,
    analyze_lidar_aeb,
)


def _make_synthetic_road(
    cfg: PerceptionConfig,
    car_lat_offset_m: float = 0.0,
    tl_color: str = 'none',
    include_stop_sign: bool = False,
):
    """Generate a calibrated RGB-D road image with yellow centerline, white curb line, TL, and STOP sign."""
    w_img, h_img = 640, 480
    fx = fy = 457.0
    cx, cy = 320.0, 240.0

    bgr = np.full((h_img, w_img, 3), (45, 45, 48), dtype=np.uint8)
    depth = np.full((h_img, w_img), 25.0, dtype=np.float32)

    u, v = np.meshgrid(np.arange(w_img, dtype=np.float32), np.arange(h_img, dtype=np.float32))
    sin_a = math.sin(cfg.camera_pitch_down_rad)
    cos_a = math.cos(cfg.camera_pitch_down_rad)

    ry = -(u - cx) / fx
    rz = -(v - cy) / fy

    # Ground plane z_world = 0 => camera_height - z_opt*sin_a + rz*z_opt*cos_a = 0
    denom = sin_a - rz * cos_a
    ground_valid = denom > 0.02
    z_ground = np.where(ground_valid, cfg.camera_height_m / np.where(ground_valid, denom, 1.0), 30.0)
    x_g = z_ground * (cos_a + rz * sin_a)
    y_g = ry * z_ground

    in_road = ground_valid & (x_g >= 1.5) & (x_g <= 18.0)
    depth[in_road] = z_ground[in_road]

    # Yellow centerline at y = +1.50 - car_lat_offset_m
    y_left = 1.50 - car_lat_offset_m
    y_right = -1.50 - car_lat_offset_m
    bgr[in_road & (np.abs(y_g - y_left) <= 0.10)] = (15, 215, 250)   # Yellow in BGR
    bgr[in_road & (np.abs(y_g - y_right) <= 0.10)] = (245, 245, 245)  # White in BGR

    # Optional overhead traffic light at x = 6.0, y = 0.0, z = 2.35
    if tl_color != 'none':
        rx_w = cos_a + rz * sin_a
        z_tl = 6.0 / np.where(rx_w > 0.1, rx_w, 1.0)
        y_tl = ry * z_tl
        z_tl_w = cfg.camera_height_m + (-sin_a + rz * cos_a) * z_tl
        in_lamp = (np.hypot(y_tl, z_tl_w - 2.35) <= 0.15) & (z_tl > 1.0)
        color_bgr = {'red': (10, 10, 250), 'yellow': (10, 225, 250), 'green': (40, 240, 30)}[tl_color]
        bgr[in_lamp] = color_bgr
        depth[in_lamp] = z_tl[in_lamp]

    # Optional roadside STOP sign at x = 5.5, y = -1.75, z = 1.48
    if include_stop_sign:
        rx_w = cos_a + rz * sin_a
        z_s = 5.5 / np.where(rx_w > 0.1, rx_w, 1.0)
        y_s = ry * z_s
        z_sw = cfg.camera_height_m + (-sin_a + rz * cos_a) * z_s
        in_sign = (np.abs(y_s + 1.75) <= 0.28) & (np.abs(z_sw - 1.48) <= 0.28)
        bgr[in_sign] = (15, 15, 240)
        depth[in_sign] = z_s[in_sign]

    return bgr, depth, fx, fy, cx, cy


def test_lane_keeping_measures_lateral_offset():
    cfg = PerceptionConfig()
    perc = SelfDrivingPerception(cfg)
    bgr, depth, fx, fy, cx, cy = _make_synthetic_road(cfg, car_lat_offset_m=0.25)
    res, _ = perc.process_rgbd(bgr, depth, fx, fy, cx, cy)
    assert res.lane_detected is True
    assert abs(res.lateral_error_m - 0.25) < 0.08
    assert abs(res.heading_error_rad) < 0.05


def test_traffic_light_and_stop_sign_detection():
    cfg = PerceptionConfig()
    perc = SelfDrivingPerception(cfg)
    for color in ('red', 'yellow', 'green'):
        bgr, depth, fx, fy, cx, cy = _make_synthetic_road(cfg, tl_color=color)
        res, _ = perc.process_rgbd(bgr, depth, fx, fy, cx, cy)
        assert res.traffic_light_state == color
        assert abs(res.traffic_light_dist_m - 6.0) < 0.4

    bgr, depth, fx, fy, cx, cy = _make_synthetic_road(cfg, include_stop_sign=True)
    res, _ = perc.process_rgbd(bgr, depth, fx, fy, cx, cy)
    assert res.stop_sign_detected is True
    assert abs(res.stop_sign_dist_m - 5.5) < 0.4


def test_lidar_aeb_triggers_on_pedestrian_in_corridor():
    n = 360
    angle_min = -math.pi
    angle_inc = 2.0 * math.pi / n
    ranges = np.full(n, 20.0, dtype=np.float32)

    # Place pedestrian dead ahead at 3.5 m from LiDAR (2.32 m from front bumper)
    ranges[180] = 3.5
    obs, dist, aeb = analyze_lidar_aeb(ranges, angle_min, angle_inc)
    assert obs is True
    assert abs(dist - 2.32) < 0.1
    assert aeb is True


def test_lidar_parking_slot_scanner_finds_5m_gap():
    scanner = CurbsideParkingScanner(scan_start_x=35.0, min_slot_length_m=3.4)
    n = 360
    angle_min = -math.pi
    angle_inc = 2.0 * math.pi / n
    right_idx = int(round((-math.pi / 2.0 - angle_min) / angle_inc))

    found = False
    for car_x in np.arange(36.0, 47.0, 0.25):
        ranges = np.full(n, 20.0, dtype=np.float32)
        # Rear car at x in [37.9, 40.1], Front car at x in [45.1, 47.3]
        if (37.9 <= car_x <= 40.1) or (45.1 <= car_x <= 47.3):
            ranges[right_idx - 2:right_idx + 3] = 2.0
        found, sx, ex, _, length = scanner.update(float(car_x), -1.50, 0.0, ranges, angle_min, angle_inc)
        if found:
            assert 4.5 <= length <= 5.5
            assert 39.5 <= sx <= 40.8
            assert 44.5 <= ex <= 45.8
            break

    assert found is True
