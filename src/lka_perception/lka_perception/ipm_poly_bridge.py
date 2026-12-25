import math
import time
import numpy as np


class IpmPolynomialBridge:
    """IPM projection + robust 2-pass polyfit + ego-motion 4-state KF [c0, c1, c2, c2_dot]."""

    def __init__(
        self,
        img_w: int = 1280,
        img_h: int = 720,
        fov_deg: float = 90.0,
        cam_x: float = 1.6,
        cam_z: float = 1.5,
        cam_pitch_deg: float = 0.0,
        min_x_m: float = 4.5,
        max_x_m: float = 26.0,
        half_lane_width_m: float = 1.75,
        wheelbase_m: float = 2.875,
        ema_alpha: float = 0.45,
        max_coast_s: float = 0.50,
    ):
        self.img_w = img_w
        self.img_h = img_h
        self.cx = img_w / 2.0
        self.cy = img_h / 2.0
        self.fx = img_w / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
        self.fy = self.fx

        self.cam_x = cam_x
        self.cam_z = cam_z
        # Positive pitch (REP-103 around +Y left) = nose DOWN
        self.base_pitch = math.radians(cam_pitch_deg)
        self.pitch = self.base_pitch
        self.min_x = min_x_m
        self.max_x = max_x_m
        self.half_lane_width = half_lane_width_m
        self.lane_width_est = 2.0 * half_lane_width_m
        self.wheelbase = wheelbase_m
        self.ema_alpha = ema_alpha
        self.max_coast_s = float(max_coast_s)

        # Live ego-motion estimates for KF prediction during turns & dropouts
        self.ego_speed = 0.0
        self.ego_yaw_rate = 0.0

        # 4-state KF on [c0, c1, c2, c2_dot]
        self._x = None
        self._P = np.eye(4, dtype=np.float64) * 0.5
        self._H = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            dtype=np.float64,
        )
        self._q_diag = np.array([0.02, 0.005, 0.0006, 0.0008], dtype=np.float64)
        self._r_diag = np.array([0.08, 0.03, 0.004], dtype=np.float64)
        self._last_predict_t = None
        self._last_valid_t = None

        self.smoothed_coeffs = None
        self.prev_left_y8 = None
        self.prev_right_y8 = None
        self.missed_frames = 0

    def set_pitch_rad(self, imu_pitch_rad: float, alpha: float = 0.20) -> None:
        """Low-pass update live camera pitch (nose-down positive) clamped to ±6 deg."""
        max_p = math.radians(6.0)
        clamped = float(np.clip(self.base_pitch + imu_pitch_rad, -max_p, max_p))
        self.pitch = (1.0 - alpha) * self.pitch + alpha * clamped

    def set_ego_motion(self, speed_mps: float, yaw_rate_rps: float) -> None:
        self.ego_speed = max(0.0, float(speed_mps))
        self.ego_yaw_rate = float(yaw_rate_rps)

    def notify_lane_switched(self, direction: float, lane_width: float = 3.50):
        """Shifts Kalman state when UFLDv2 switches indices to the adjacent lane."""
        self.prev_left_y8 = None
        self.prev_right_y8 = None
        shift = float(direction) * float(lane_width)
        if self._x is not None:
            self._x[0] += shift
            self.smoothed_coeffs = self._x[:3].copy()
        elif self.smoothed_coeffs is not None:
            self.smoothed_coeffs[0] += shift

    def _kf_predict(self, dt: float):
        if self._x is None:
            return
        dt = float(np.clip(dt, 1e-3, 0.25))
        c0, c1, c2, c2_dot = self._x

        # Ego-motion propagation: advance ds = v*dt along road & rotate by dpsi = yaw_rate*dt
        ds = self.ego_speed * dt
        dpsi = self.ego_yaw_rate * dt
        c0_pred = c0 + c1 * ds + c2 * (ds * ds)
        c1_pred = c1 + 2.0 * c2 * ds - dpsi
        c2_pred = float(np.clip(c2 + c2_dot * dt, -0.025, 0.025))
        c2_dot_pred = 0.90 * c2_dot
        self._x = np.array([c0_pred, c1_pred, c2_pred, c2_dot_pred], dtype=np.float64)

        F = np.array(
            [
                [1.0, ds, ds * ds, 0.0],
                [0.0, 1.0, 2.0 * ds, 0.0],
                [0.0, 0.0, 1.0, dt],
                [0.0, 0.0, 0.0, 0.90],
            ],
            dtype=np.float64,
        )
        Q = np.diag(self._q_diag * dt)
        self._P = F @ self._P @ F.T + Q

    def _kf_update(self, z: np.ndarray, dt: float, single_line: bool, lane_changing: bool):
        if self._x is None or self.smoothed_coeffs is None:
            self._x = np.array([z[0], z[1], z[2], 0.0], dtype=np.float64)
            self._P = np.diag([0.1, 0.05, 0.01, 0.01])
        else:
            self._kf_predict(dt)
            if lane_changing:
                R = np.diag(self._r_diag * 0.45)
            elif single_line:
                R = np.diag([self._r_diag[0] * 2.5, self._r_diag[1] * 2.5, self._r_diag[2] * 5.0])
            else:
                R = np.diag(self._r_diag)
            y = z - (self._H @ self._x)
            S = self._H @ self._P @ self._H.T + R
            K = self._P @ self._H.T @ np.linalg.inv(S)
            self._x = self._x + (K @ y)
            I = np.eye(4, dtype=np.float64)
            self._P = (I - K @ self._H) @ self._P

        self._x[2] = float(np.clip(self._x[2], -0.025, 0.025))
        self.smoothed_coeffs = self._x[:3].copy()

    def pixels_to_base_link(self, uv_points: np.ndarray, max_lat_m: float = 6.5) -> np.ndarray:
        if uv_points is None or len(uv_points) == 0:
            return np.empty((0, 2), dtype=np.float64)

        u = uv_points[:, 0].astype(np.float64)
        v = uv_points[:, 1].astype(np.float64)

        x_norm = (u - self.cx) / self.fx
        y_norm = (v - self.cy) / self.fy

        # REP-103 positive pitch = nose DOWN -> optical axis shifts +down (sin_p)
        cos_p = math.cos(self.pitch)
        sin_p = math.sin(self.pitch)
        dir_y_down = y_norm * cos_p + sin_p
        dir_z_fwd = -y_norm * sin_p + cos_p

        valid_mask = dir_y_down > 1e-3
        if not np.any(valid_mask):
            return np.empty((0, 2), dtype=np.float64)

        scale = self.cam_z / dir_y_down[valid_mask]
        x_base = self.cam_x + dir_z_fwd[valid_mask] * scale
        y_base = -(x_norm[valid_mask] * scale)

        range_mask = (x_base >= self.min_x) & (x_base <= self.max_x) & (np.abs(y_base) <= max_lat_m)
        return np.column_stack((x_base[range_mask], y_base[range_mask]))

    def pixel_to_ground_distance(self, u: float, v: float, max_dist_m: float = 80.0):
        """Project a bottom-center pixel onto the flat ground plane using live pitch."""
        y_norm = (float(v) - self.cy) / self.fy
        cos_p = math.cos(self.pitch)
        sin_p = math.sin(self.pitch)
        dir_y_down = y_norm * cos_p + sin_p
        if dir_y_down <= 0.015:
            return None
        dir_z_fwd = -y_norm * sin_p + cos_p
        if dir_z_fwd <= 0.05:
            return None
        scale = self.cam_z / dir_y_down
        x_norm = (float(u) - self.cx) / self.fx
        x_fwd = dir_z_fwd * scale
        y_lat = -x_norm * scale
        dist = math.hypot(x_fwd, y_lat)
        if not (1.0 <= dist <= max_dist_m):
            return None
        return dist

    def base_link_to_pixels(self, xy_points: np.ndarray) -> np.ndarray:
        if xy_points is None or len(xy_points) == 0:
            return np.empty((0, 2), dtype=np.int32)

        x_fwd = xy_points[:, 0] - self.cam_x
        x_right = -xy_points[:, 1]
        y_down = np.full_like(x_fwd, self.cam_z)

        # Inverse pitch rotation from world-aligned camera frame to tilted optical frame
        cos_p = math.cos(self.pitch)
        sin_p = math.sin(self.pitch)
        z_cam = x_fwd * cos_p + y_down * sin_p
        y_cam = -x_fwd * sin_p + y_down * cos_p

        valid = z_cam > 0.5
        if not np.any(valid):
            return np.empty((0, 2), dtype=np.int32)
        u = self.cx + self.fx * (x_right[valid] / z_cam[valid])
        v = self.cy + self.fy * (y_cam[valid] / z_cam[valid])
        return np.column_stack((u, v)).astype(np.int32)

    def _fit_single_boundary(self, xy: np.ndarray, allow_quad: bool = True) -> np.ndarray:
        """2-pass outlier-rejected weighted polynomial fit (drops |residual| > 0.25m)."""
        xs = xy[:, 0]
        ys = xy[:, 1]
        weights = 1.0 / np.maximum(16.0, xs**2)
        span = float(np.max(xs) - np.min(xs))
        deg = 2 if (allow_quad and len(xs) >= 10 and span >= 9.0) else 1

        raw_p = np.polyfit(xs, ys, deg, w=weights)
        pred = np.polyval(raw_p, xs)
        resid = np.abs(ys - pred)
        inliers = resid <= 0.25
        if np.count_nonzero(inliers) >= (deg + 3):
            xs_in = xs[inliers]
            ys_in = ys[inliers]
            w_in = weights[inliers]
            span_in = float(np.max(xs_in) - np.min(xs_in))
            if deg == 2 and (len(xs_in) < 8 or span_in < 8.0):
                deg = 1
            raw_p = np.polyfit(xs_in, ys_in, deg, w=w_in)

        if deg == 2:
            c2, c1, c0 = raw_p
            c2 = float(np.clip(c2, -0.018, 0.018))
            return np.array([c0, c1, c2], dtype=np.float64)
        c1, c0 = raw_p
        return np.array([c0, c1, 0.0], dtype=np.float64)

    @staticmethod
    def _eval(coeffs: np.ndarray, x: float) -> float:
        return float(coeffs[0] + coeffs[1] * x + coeffs[2] * (x**2))

    def detect_adjacent_lanes(
        self, far_left_uv: np.ndarray, far_right_uv: np.ndarray, center_coeffs
    ):
        """Checks UFLDv2 outer channels (0 and 3) to see if valid left/right driving lanes exist."""
        y_center_10 = self._eval(center_coeffs, 10.0) if center_coeffs is not None else 0.0
        half_w = 0.5 * self.lane_width_est

        left_valid = 0.0
        left_offset = self.lane_width_est
        fl_xy = self.pixels_to_base_link(far_left_uv, max_lat_m=7.5)
        if len(fl_xy) >= 4:
            fl_c = self._fit_single_boundary(fl_xy, allow_quad=False)
            sep = self._eval(fl_c, 10.0) - y_center_10
            if 3.8 <= sep <= 6.6:
                left_valid = 1.0
                left_offset = float(np.clip(sep - half_w, 2.8, 4.2))

        right_valid = 0.0
        right_offset = -self.lane_width_est
        fr_xy = self.pixels_to_base_link(far_right_uv, max_lat_m=7.5)
        if len(fr_xy) >= 4:
            fr_c = self._fit_single_boundary(fr_xy, allow_quad=False)
            sep = self._eval(fr_c, 10.0) - y_center_10
            if -6.6 <= sep <= -3.8:
                right_valid = 1.0
                right_offset = float(np.clip(sep + half_w, -4.2, -2.8))

        return left_valid, left_offset, right_valid, right_offset

    def fit_centerline(
        self,
        left_uv: np.ndarray,
        right_uv: np.ndarray,
        lane_changing: bool = False,
        now_s: float | None = None,
    ):
        t_now = time.monotonic() if now_s is None else float(now_s)
        dt = (
            0.05
            if self._last_predict_t is None
            else float(np.clip(t_now - self._last_predict_t, 1e-3, 0.25))
        )
        self._last_predict_t = t_now

        left_xy = self.pixels_to_base_link(left_uv)
        right_xy = self.pixels_to_base_link(right_uv)

        l_coeffs = self._fit_single_boundary(left_xy, allow_quad=True) if len(left_xy) >= 4 else None
        r_coeffs = self._fit_single_boundary(right_xy, allow_quad=True) if len(right_xy) >= 4 else None

        jump_thresh = 2.50 if lane_changing else 0.65
        if l_coeffs is not None and self.prev_left_y8 is not None:
            if abs(self._eval(l_coeffs, 8.0) - self.prev_left_y8) > jump_thresh:
                l_coeffs = None
        if r_coeffs is not None and self.prev_right_y8 is not None:
            if abs(self._eval(r_coeffs, 8.0) - self.prev_right_y8) > jump_thresh:
                r_coeffs = None

        half_w = 0.5 * self.lane_width_est
        single_line = False

        if l_coeffs is not None and r_coeffs is not None:
            lane_w = self._eval(l_coeffs, 8.0) - self._eval(r_coeffs, 8.0)
            if 2.8 <= lane_w <= 4.1:
                self.lane_width_est = 0.90 * self.lane_width_est + 0.10 * float(lane_w)
                raw_coeffs = 0.5 * (l_coeffs + r_coeffs)
                self.prev_left_y8 = self._eval(l_coeffs, 8.0)
                self.prev_right_y8 = self._eval(r_coeffs, 8.0)
            else:
                ref_y = (
                    self._eval(self.smoothed_coeffs, 8.0)
                    if self.smoothed_coeffs is not None
                    else 0.0
                )
                left_c = np.array([l_coeffs[0] - half_w, l_coeffs[1], l_coeffs[2]])
                right_c = np.array([r_coeffs[0] + half_w, r_coeffs[1], r_coeffs[2]])
                if abs(self._eval(left_c, 8.0) - ref_y) <= abs(self._eval(right_c, 8.0) - ref_y):
                    raw_coeffs = left_c
                    self.prev_left_y8 = self._eval(l_coeffs, 8.0)
                else:
                    raw_coeffs = right_c
                    self.prev_right_y8 = self._eval(r_coeffs, 8.0)
                single_line = True
        elif l_coeffs is not None:
            raw_coeffs = np.array([l_coeffs[0] - half_w, l_coeffs[1], l_coeffs[2]], dtype=np.float64)
            self.prev_left_y8 = self._eval(l_coeffs, 8.0)
            single_line = True
        elif r_coeffs is not None:
            raw_coeffs = np.array([r_coeffs[0] + half_w, r_coeffs[1], r_coeffs[2]], dtype=np.float64)
            self.prev_right_y8 = self._eval(r_coeffs, 8.0)
            single_line = True
        else:
            self.missed_frames += 1
            if self._x is not None and self._last_valid_t is not None:
                if (t_now - self._last_valid_t) <= self.max_coast_s:
                    self._kf_predict(dt)
                    self.smoothed_coeffs = self._x[:3].copy()
                    return True, self.smoothed_coeffs
            self._x = None
            self.smoothed_coeffs = None
            self.prev_left_y8 = None
            self.prev_right_y8 = None
            return False, None

        if not lane_changing and self._x is not None and abs(float(raw_coeffs[0] - self._x[0])) > 1.25:
            self.missed_frames += 1
            if self._last_valid_t is not None and (t_now - self._last_valid_t) <= self.max_coast_s:
                self._kf_predict(dt)
                self.smoothed_coeffs = self._x[:3].copy()
                return True, self.smoothed_coeffs
            return False, None

        self.missed_frames = 0
        self._last_valid_t = t_now
        self._kf_update(raw_coeffs, dt, single_line=single_line, lane_changing=lane_changing)
        return True, self.smoothed_coeffs

    def compute_stanley_errors(
        self, coeffs: np.ndarray, lat_offset: float = 0.0, heading_offset: float = 0.0
    ):
        """Evaluate CTE via linear tangent from min_x (avoids backward c2 blowup) + lookahead heading."""
        c0, c1, c2 = coeffs
        x_fa = 0.5 * self.wheelbase
        x_anchor = self.min_x

        if x_fa < x_anchor:
            # Project backward linearly using the slope at min_x instead of noisy quadratic c2*x^2
            y_anchor = c0 + c1 * x_anchor + c2 * (x_anchor**2)
            slope_anchor = c1 + 2.0 * c2 * x_anchor
            e_fa = float((y_anchor + slope_anchor * (x_fa - x_anchor)) + lat_offset)
        else:
            e_fa = float((c0 + lat_offset) + c1 * x_fa + c2 * (x_fa**2))

        # Lookahead heading preview (3.0m beyond min_x blend) stabilizes curve entry without lag
        x_look = float(np.clip(x_fa + 2.8, x_anchor, 8.0))
        psi_near = math.atan(c1 + 2.0 * c2 * x_anchor)
        psi_look = math.atan(c1 + 2.0 * c2 * x_look)
        psi_e = float(0.65 * psi_near + 0.35 * psi_look + heading_offset)
        kappa = float(2.0 * c2)
        return e_fa, psi_e, kappa
