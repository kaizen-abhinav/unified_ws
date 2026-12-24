import math
import numpy as np


class IpmPolynomialBridge:
    """Projects near-field lane pixels (4.5-18 m) onto base_link with lane-change handover."""

    def __init__(
        self,
        img_w: int = 1280,
        img_h: int = 720,
        fov_deg: float = 90.0,
        cam_x: float = 1.6,
        cam_z: float = 1.5,
        cam_pitch_deg: float = 0.0,
        min_x_m: float = 4.5,
        max_x_m: float = 18.0,
        half_lane_width_m: float = 1.75,
        wheelbase_m: float = 2.875,
        ema_alpha: float = 0.45,
    ):
        self.img_w = img_w
        self.img_h = img_h
        self.cx = img_w / 2.0
        self.cy = img_h / 2.0
        self.fx = img_w / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
        self.fy = self.fx

        self.cam_x = cam_x
        self.cam_z = cam_z
        self.pitch = math.radians(cam_pitch_deg)
        self.min_x = min_x_m
        self.max_x = max_x_m
        self.half_lane_width = half_lane_width_m
        self.wheelbase = wheelbase_m
        self.ema_alpha = ema_alpha

        self.smoothed_coeffs = None
        self.prev_left_y8 = None
        self.prev_right_y8 = None
        self.missed_frames = 0

    def notify_lane_switched(self, direction: float, lane_width: float = 3.50):
        """Shifts internal state when UFLDv2 switches indices to the adjacent lane."""
        self.prev_left_y8 = None
        self.prev_right_y8 = None
        if self.smoothed_coeffs is not None:
            self.smoothed_coeffs[0] += float(direction) * lane_width

    def pixels_to_base_link(self, uv_points: np.ndarray, max_lat_m: float = 6.5) -> np.ndarray:
        if uv_points is None or len(uv_points) == 0:
            return np.empty((0, 2), dtype=np.float64)

        u = uv_points[:, 0].astype(np.float64)
        v = uv_points[:, 1].astype(np.float64)

        x_norm = (u - self.cx) / self.fx
        y_norm = (v - self.cy) / self.fy

        cos_p = math.cos(self.pitch)
        sin_p = math.sin(self.pitch)
        dir_y_down = y_norm * cos_p - sin_p
        dir_z_fwd = y_norm * sin_p + cos_p

        valid_mask = dir_y_down > 1e-3
        if not np.any(valid_mask):
            return np.empty((0, 2), dtype=np.float64)

        scale = self.cam_z / dir_y_down[valid_mask]
        x_base = self.cam_x + dir_z_fwd[valid_mask] * scale
        y_base = -(x_norm[valid_mask] * scale)

        range_mask = (x_base >= self.min_x) & (x_base <= self.max_x) & (np.abs(y_base) <= max_lat_m)
        return np.column_stack((x_base[range_mask], y_base[range_mask]))

    def base_link_to_pixels(self, xy_points: np.ndarray) -> np.ndarray:
        if xy_points is None or len(xy_points) == 0:
            return np.empty((0, 2), dtype=np.int32)

        z_fwd = xy_points[:, 0] - self.cam_x
        x_right = -xy_points[:, 1]
        y_down = np.full_like(z_fwd, self.cam_z)

        valid = z_fwd > 0.5
        u = self.cx + self.fx * (x_right[valid] / z_fwd[valid])
        v = self.cy + self.fy * (y_down[valid] / z_fwd[valid])
        return np.column_stack((u, v)).astype(np.int32)

    def _fit_single_boundary(self, xy: np.ndarray, allow_quad: bool = True) -> np.ndarray:
        xs = xy[:, 0]
        ys = xy[:, 1]
        weights = 1.0 / np.maximum(16.0, xs**2)
        span = float(np.max(xs) - np.min(xs))
        if allow_quad and len(xs) >= 10 and span >= 9.0:
            c2, c1, c0 = np.polyfit(xs, ys, 2, w=weights)
            c2 = float(np.clip(c2, -0.008, 0.008))
            return np.array([c0, c1, c2], dtype=np.float64)
        c1, c0 = np.polyfit(xs, ys, 1, w=weights)
        return np.array([c0, c1, 0.0], dtype=np.float64)

    @staticmethod
    def _eval(coeffs: np.ndarray, x: float) -> float:
        return float(coeffs[0] + coeffs[1] * x + coeffs[2] * (x**2))

    def detect_adjacent_lanes(
        self, far_left_uv: np.ndarray, far_right_uv: np.ndarray, center_coeffs
    ):
        """Checks UFLDv2 outer channels (0 and 3) to see if valid left/right driving lanes exist."""
        y_center_10 = self._eval(center_coeffs, 10.0) if center_coeffs is not None else 0.0

        left_valid = 0.0
        left_offset = 3.50
        fl_xy = self.pixels_to_base_link(far_left_uv, max_lat_m=7.5)
        if len(fl_xy) >= 4:
            fl_c = self._fit_single_boundary(fl_xy, allow_quad=False)
            # Far-left marking is ~1.5 lane widths (+5.25m) from ego; adjacent center is +3.5m
            sep = self._eval(fl_c, 10.0) - y_center_10
            if 3.8 <= sep <= 6.6:
                left_valid = 1.0
                left_offset = float(np.clip(sep - self.half_lane_width, 2.8, 4.2))

        right_valid = 0.0
        right_offset = -3.50
        fr_xy = self.pixels_to_base_link(far_right_uv, max_lat_m=7.5)
        if len(fr_xy) >= 4:
            fr_c = self._fit_single_boundary(fr_xy, allow_quad=False)
            sep = self._eval(fr_c, 10.0) - y_center_10
            if -6.6 <= sep <= -3.8:
                right_valid = 1.0
                right_offset = float(np.clip(sep + self.half_lane_width, -4.2, -2.8))

        return left_valid, left_offset, right_valid, right_offset

    def fit_centerline(
        self, left_uv: np.ndarray, right_uv: np.ndarray, lane_changing: bool = False
    ):
        left_xy = self.pixels_to_base_link(left_uv)
        right_xy = self.pixels_to_base_link(right_uv)

        has_left = len(left_xy) >= 4
        has_right = len(right_xy) >= 4

        l_coeffs = self._fit_single_boundary(left_xy, allow_quad=True) if has_left else None
        r_coeffs = self._fit_single_boundary(right_xy, allow_quad=True) if has_right else None

        jump_thresh = 2.50 if lane_changing else 0.65
        if l_coeffs is not None and self.prev_left_y8 is not None:
            if abs(self._eval(l_coeffs, 8.0) - self.prev_left_y8) > jump_thresh:
                l_coeffs = None
        if r_coeffs is not None and self.prev_right_y8 is not None:
            if abs(self._eval(r_coeffs, 8.0) - self.prev_right_y8) > jump_thresh:
                r_coeffs = None

        if l_coeffs is not None and r_coeffs is not None:
            lane_w = self._eval(l_coeffs, 8.0) - self._eval(r_coeffs, 8.0)
            if 2.8 <= lane_w <= 4.1:
                raw_coeffs = 0.5 * (l_coeffs + r_coeffs)
                self.prev_left_y8 = self._eval(l_coeffs, 8.0)
                self.prev_right_y8 = self._eval(r_coeffs, 8.0)
            else:
                ref_y = (
                    self._eval(self.smoothed_coeffs, 8.0)
                    if self.smoothed_coeffs is not None
                    else 0.0
                )
                left_c = np.array([l_coeffs[0] - self.half_lane_width, l_coeffs[1], l_coeffs[2]])
                right_c = np.array([r_coeffs[0] + self.half_lane_width, r_coeffs[1], r_coeffs[2]])
                if abs(self._eval(left_c, 8.0) - ref_y) <= abs(self._eval(right_c, 8.0) - ref_y):
                    raw_coeffs = left_c
                    self.prev_left_y8 = self._eval(l_coeffs, 8.0)
                else:
                    raw_coeffs = right_c
                    self.prev_right_y8 = self._eval(r_coeffs, 8.0)
        elif l_coeffs is not None:
            raw_coeffs = np.array(
                [l_coeffs[0] - self.half_lane_width, l_coeffs[1], 0.0], dtype=np.float64
            )
            self.prev_left_y8 = self._eval(l_coeffs, 8.0)
        elif r_coeffs is not None:
            raw_coeffs = np.array(
                [r_coeffs[0] + self.half_lane_width, r_coeffs[1], 0.0], dtype=np.float64
            )
            self.prev_right_y8 = self._eval(r_coeffs, 8.0)
        else:
            self.missed_frames += 1
            if self.smoothed_coeffs is not None and self.missed_frames <= 5:
                return True, self.smoothed_coeffs
            return False, None

        self.missed_frames = 0
        alpha = 0.65 if lane_changing else self.ema_alpha
        if self.smoothed_coeffs is None:
            self.smoothed_coeffs = raw_coeffs
        else:
            self.smoothed_coeffs = alpha * raw_coeffs + (1.0 - alpha) * self.smoothed_coeffs

        return True, self.smoothed_coeffs

    def compute_stanley_errors(
        self, coeffs: np.ndarray, lat_offset: float = 0.0, heading_offset: float = 0.0
    ):
        c0, c1, c2 = coeffs
        x_fa = 0.5 * self.wheelbase
        e_fa = float((c0 + lat_offset) + c1 * x_fa + c2 * (x_fa**2))
        psi_e = float(math.atan(c1 + 2.0 * c2 * x_fa) + heading_offset)
        kappa = float(2.0 * c2)
        return e_fa, psi_e, kappa
