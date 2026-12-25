import math
import time
from typing import Optional

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Image, Imu
from std_msgs.msg import Float32MultiArray, String

from lka_msgs.msg import AebCommand, LaneState
from lka_perception.ipm_poly_bridge import IpmPolynomialBridge
from lka_perception.ort_runner import create_ort_runner, preprocess_to_nchw

AEB_STATE_NAMES = {0: "NORMAL", 1: "PRE_BRAKE", 2: "FULL_AEB", 3: "HOLD"}

ID_TO_CLASS = {
    1: ("PED", (0, 200, 255)),
    2: ("BIKE", (255, 190, 0)),
    3: ("CAR", (60, 220, 80)),
    4: ("MOTO", (255, 120, 40)),
    5: ("BUS", (220, 70, 220)),
    6: ("TRUCK", (0, 130, 255)),
    7: ("LIGHT", (200, 200, 200)),
    8: ("STOP", (40, 40, 240)),
}

TL_STATE_STYLE = {
    0: ("LIGHT:OFF", (180, 180, 180)),
    1: ("LIGHT:GREEN", (40, 235, 60)),
    2: ("LIGHT:YELLOW", (0, 230, 255)),
    3: ("LIGHT:RED", (30, 30, 255)),
}


def _softmax_axis0(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=0, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.maximum(np.sum(exp, axis=0, keepdims=True), 1e-8)


def _project_3d_points(bridge: IpmPolynomialBridge, xyz: np.ndarray) -> np.ndarray:
    if xyz is None or len(xyz) == 0:
        return np.empty((0, 2), dtype=np.int32)
    z_fwd = xyz[:, 0] - bridge.cam_x
    x_right = -xyz[:, 1]
    y_down = bridge.cam_z - xyz[:, 2]
    valid = z_fwd > 0.5
    if not np.any(valid):
        return np.empty((0, 2), dtype=np.int32)
    u = bridge.cx + bridge.fx * (x_right[valid] / z_fwd[valid])
    v = bridge.cy + bridge.fy * (y_down[valid] / z_fwd[valid])
    return np.column_stack((u, v)).astype(np.int32)


def draw_debug_overlay(
    raw: np.ndarray,
    encoding: str,
    bridge: IpmPolynomialBridge,
    lanes_uv,
    state_msg: LaneState,
    lane_valid: bool,
    in_junction: bool,
    lc_active: bool,
    lc_lat_offset: float,
    corridor_hw: float,
    status_banner: str,
    radar_pts: np.ndarray,
    det_objects: np.ndarray,
    latest_aeb: AebCommand,
    out_size=(960, 540),
) -> np.ndarray:
    """Render annotated debug frame directly at viewer size (960x540 -> 44% less SHM bandwidth)."""
    out_w, out_h = out_size
    src_h, src_w = raw.shape[:2]
    sx = out_w / float(src_w)
    sy = out_h / float(src_h)

    small = (
        raw
        if (src_w == out_w and src_h == out_h)
        else cv2.resize(raw, (out_w, out_h), interpolation=cv2.INTER_AREA)
    )
    if encoding == "bgra8":
        vis = cv2.cvtColor(small, cv2.COLOR_BGRA2BGR)
    elif encoding == "rgb8":
        vis = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    elif encoding == "rgba8":
        vis = cv2.cvtColor(small, cv2.COLOR_RGBA2BGR)
    else:
        vis = small.copy()

    far_left_uv, ego_left_uv, ego_right_uv, far_right_uv = lanes_uv
    for u, v in far_left_uv:
        cv2.circle(vis, (int(u * sx), int(v * sy)), 2, (255, 200, 120), -1)
    for u, v in far_right_uv:
        cv2.circle(vis, (int(u * sx), int(v * sy)), 2, (180, 140, 255), -1)
    for u, v in ego_left_uv:
        cv2.circle(vis, (int(u * sx), int(v * sy)), 4, (255, 120, 0), -1)
    for u, v in ego_right_uv:
        cv2.circle(vis, (int(u * sx), int(v * sy)), 4, (0, 80, 255), -1)

    scale_vec = np.array([sx, sy], dtype=np.float32)

    if state_msg.valid:
        c0, c1, c2 = state_msg.poly_coeffs
        xs = np.linspace(4.5, 28.0, 32)
        blend = (
            np.clip((xs - 3.0) / 14.0, 0.35, 1.0)
            if (lc_active and not in_junction)
            else 1.0
        )
        lat_shift = 0.0 if in_junction else lc_lat_offset * blend
        ys = (c0 + lat_shift) + c1 * xs + c2 * (xs**2)
        center_uv = bridge.base_link_to_pixels(np.column_stack((xs, ys)))
        left_corr_uv = bridge.base_link_to_pixels(np.column_stack((xs, ys + corridor_hw)))
        right_corr_uv = bridge.base_link_to_pixels(np.column_stack((xs, ys - corridor_hw)))

        if len(left_corr_uv) >= 2:
            pts = (left_corr_uv * scale_vec).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts], False, (255, 220, 0), 2)
        if len(right_corr_uv) >= 2:
            pts = (right_corr_uv * scale_vec).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts], False, (255, 220, 0), 2)
        if len(center_uv) >= 2:
            path_color = (
                (255, 140, 255)
                if in_junction
                else ((255, 180, 0) if lc_active else (0, 255, 100))
            )
            pts = (center_uv * scale_vec).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts], False, path_color, 2)
        mode_tag = "JUNC" if in_junction else ("ODOM" if not lane_valid else "KF")
        lka_hud = (
            f"UFLDv2-TRT LKA ({mode_tag}) | "
            f"e_fa={state_msg.cross_track_error:+.2f}m | {status_banner}"
        )
    else:
        lka_hud = f"UFLDv2-TRT LKA | NO LANES | {status_banner}"

    if len(radar_pts) > 0:
        uv_pts = _project_3d_points(bridge, radar_pts[:, :3])
        flags = radar_pts[:, 3]
        for (u, v), flag in zip(uv_pts, flags):
            su, sv = int(u * sx), int(v * sy)
            if 0 <= su < out_w and 0 <= sv < out_h:
                color = (0, 0, 255) if flag > 0.5 else (170, 170, 170)
                cv2.circle(vis, (su, sv), 5 if flag > 0.5 else 3, color, -1)

    if len(det_objects) > 0:
        for x1, y1, x2, y2, cls_id, score, est_dist, trk_id, tl_state in det_objects:
            cid = int(round(cls_id))
            if cid == 7:
                lbl, color = TL_STATE_STYLE.get(
                    int(round(tl_state)), ("LIGHT:OFF", (180, 180, 180))
                )
            else:
                lbl, color = ID_TO_CLASS.get(cid, ("OBJ", (0, 230, 180)))
            p1 = (int(x1 * sx), int(y1 * sy))
            p2 = (int(x2 * sx), int(y2 * sy))
            cv2.rectangle(vis, p1, p2, color, 2)
            tag = f"{lbl} #{int(trk_id)} {score:.2f} {est_dist:.0f}m"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            ty = max(th + 5, p1[1])
            cv2.rectangle(vis, (p1[0], ty - th - 5), (p1[0] + tw + 5, ty), color, -1)
            cv2.putText(
                vis, tag, (p1[0] + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (15, 15, 15), 1
            )

    st_name = AEB_STATE_NAMES.get(int(latest_aeb.state), "NORMAL")
    if latest_aeb.active:
        aeb_color = (0, 0, 255) if latest_aeb.state >= 2 else (0, 165, 255)
        aeb_hud = (
            f"AEB: {st_name} | gap={latest_aeb.obstacle_distance:.1f}m | "
            f"v_rel={latest_aeb.relative_speed:.1f}m/s | brk={latest_aeb.brake * 100:.0f}%"
        )
    else:
        aeb_color = (0, 255, 120)
        aeb_hud = "AEB: NORMAL | CORRIDOR CLEAR"

    cv2.putText(vis, lka_hud, (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 120), 2)
    cv2.putText(vis, aeb_hud, (14, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.58, aeb_color, 2)
    return vis


class LanePipeline:
    """Reusable UFLDv2 ResNet-34 ONNX/TRT lane pipeline (no rclpy dependency)."""

    def __init__(
        self,
        onnx_path: str,
        ema_alpha: float = 0.45,
        half_lane_width_m: float = 1.75,
        trt_cache_dir: str = "~/lka_ws/models/trt_cache",
    ):
        self.input_h = 288
        self.input_w = 800
        self.griding_num = 100
        self.num_rows = 56
        self.row_anchors_720 = np.linspace(160.0, 710.0, self.num_rows)
        self._input_buf = np.empty((1, 3, self.input_h, self.input_w), dtype=np.float32)

        self.runner = create_ort_runner(
            onnx_path=onnx_path,
            gpu_mem_limit_mb=512,
            enable_trt=True,
            trt_cache_dir=trt_cache_dir,
        )
        self.bridge = IpmPolynomialBridge(
            img_w=1280,
            img_h=720,
            fov_deg=90.0,
            cam_x=1.6,
            cam_z=1.5,
            cam_pitch_deg=0.0,
            min_x_m=4.5,
            max_x_m=18.0,
            half_lane_width_m=half_lane_width_m,
            ema_alpha=ema_alpha,
        )
        self.inf_ms = 0.0

    def _decode_lanes(self, out_logits: np.ndarray):
        out = out_logits[0] if out_logits.ndim == 4 else out_logits
        prob = _softmax_axis0(out[:-1, :, :])
        idx = np.arange(self.griding_num, dtype=np.float32)[:, None, None] + 1.0
        loc = np.sum(prob * idx, axis=0)
        argmax = np.argmax(out, axis=0)

        col_sample_w = 800.0 / (self.griding_num - 1)
        scale_x = 1280.0 / 800.0

        lanes_uv = []
        for lane_i in range(4):
            pts = []
            if np.sum(argmax[:, lane_i] != self.griding_num) > 4:
                for row_i in range(self.num_rows):
                    if argmax[row_i, lane_i] != self.griding_num:
                        u = (float(loc[row_i, lane_i]) * col_sample_w - 1.0) * scale_x
                        v = float(self.row_anchors_720[row_i])
                        pts.append((u, v))
            lanes_uv.append(
                np.array(pts, dtype=np.float32) if pts else np.empty((0, 2), dtype=np.float32)
            )
        return lanes_uv

    def infer(
        self,
        raw: np.ndarray,
        encoding: str,
        lane_changing: bool = False,
        now_s: Optional[float] = None,
    ):
        t0 = time.perf_counter()
        preprocess_to_nchw(raw, self._input_buf, encoding=encoding)
        logits = self.runner.run_single(self._input_buf)[0]
        lanes_uv = self._decode_lanes(logits)
        far_left_uv, ego_left_uv, ego_right_uv, far_right_uv = lanes_uv

        t_now = time.monotonic() if now_s is None else now_s
        valid, coeffs = self.bridge.fit_centerline(
            ego_left_uv, ego_right_uv, lane_changing=lane_changing, now_s=t_now
        )
        adj = self.bridge.detect_adjacent_lanes(
            far_left_uv, far_right_uv, coeffs if valid else None
        )
        ms = (time.perf_counter() - t0) * 1000.0
        self.inf_ms = ms if self.inf_ms == 0.0 else (0.85 * self.inf_ms + 0.15 * ms)
        return lanes_uv, valid, coeffs, adj


class LanePerceptionNode(Node):
    """Standalone UFLDv2 ResNet-34 lane detector node (uses reusable LanePipeline)."""

    def __init__(self):
        super().__init__("lane_perception_node")
        default_onnx = "~/lka_ws/models/ufld_r34.onnx"
        self.declare_parameter("onnx_path", default_onnx)
        self.declare_parameter("image_topic", "/carla/hero/rgb_front/image")
        self.declare_parameter("ema_alpha", 0.45)
        self.declare_parameter("half_lane_width_m", 1.75)
        self.declare_parameter("corridor_half_width_m", 1.00)

        onnx_path = self.get_parameter("onnx_path").get_parameter_value().string_value
        image_topic = self.get_parameter("image_topic").get_parameter_value().string_value
        ema_alpha = self.get_parameter("ema_alpha").get_parameter_value().double_value
        half_width = self.get_parameter("half_lane_width_m").get_parameter_value().double_value
        self.corridor_hw = (
            self.get_parameter("corridor_half_width_m").get_parameter_value().double_value
        )

        self.pipe = LanePipeline(
            onnx_path=onnx_path, ema_alpha=ema_alpha, half_lane_width_m=half_width
        )
        self.get_logger().info(
            f"UFLDv2 ONNX loaded ({self.pipe.runner.provider}): {self.pipe.runner.onnx_path}"
        )

        self.latest_aeb = AebCommand()
        self.radar_pts = np.empty((0, 4), dtype=np.float32)
        self.det_objects = np.empty((0, 9), dtype=np.float32)
        self.junc_guidance = [0.0] * 8
        self.junc_status = ""

        self.lc_active = False
        self.lc_dir = 0.0
        self.lc_lat_offset = 0.0
        self.lc_head_offset = 0.0
        self.lc_switch_seq = 0
        self.lc_fallback_cte = 0.0
        self.lc_fallback_psi = 0.0
        self.lc_status_text = "LKA CRUISE"

        self.lane_pub = self.create_publisher(LaneState, "/lka/lane_state", 10)
        self.adj_pub = self.create_publisher(Float32MultiArray, "/lka/adjacent_lanes", 10)
        self.debug_pub = self.create_publisher(Image, "/lka/debug_lane_image", 1)

        self.create_subscription(Image, image_topic, self._image_cb, 1)
        self.create_subscription(Imu, "/carla/hero/imu", self._imu_cb, 10)
        self.create_subscription(Odometry, "/carla/hero/odometry", self._odom_cb, 10)
        self.create_subscription(AebCommand, "/lka/aeb_cmd", self._aeb_cb, 1)
        self.create_subscription(
            Float32MultiArray, "/lka/radar_debug_points", self._radar_dbg_cb, 1
        )
        self.create_subscription(Float32MultiArray, "/lka/lane_change_cmd", self._lc_cmd_cb, 10)
        self.create_subscription(String, "/lka/lane_change_status", self._lc_status_cb, 10)
        self.create_subscription(Float32MultiArray, "/lka/detected_objects", self._det_cb, 1)
        self.create_subscription(Float32MultiArray, "/lka/junction_guidance", self._junc_cb, 10)
        self.create_subscription(String, "/lka/junction_status", self._junc_status_cb, 10)
        self.get_logger().info(f"LanePerceptionNode subscribed to {image_topic}")

    def _imu_cb(self, msg: Imu):
        q = msg.orientation
        sinp = 2.0 * (q.w * q.y - q.z * q.x)
        self.pipe.bridge.set_pitch_rad(math.asin(max(-1.0, min(1.0, sinp))))

    def _odom_cb(self, msg: Odometry):
        spd = math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y)
        self.pipe.bridge.set_ego_motion(spd, float(msg.twist.twist.angular.z))

    def _junc_cb(self, msg: Float32MultiArray):
        if len(msg.data) >= 8:
            self.junc_guidance = [float(x) for x in msg.data[:8]]

    def _junc_status_cb(self, msg: String):
        self.junc_status = msg.data

    def _det_cb(self, msg: Float32MultiArray):
        if len(msg.data) >= 9:
            self.det_objects = np.array(msg.data, dtype=np.float32).reshape((-1, 9))
        else:
            self.det_objects = np.empty((0, 9), dtype=np.float32)

    def _aeb_cb(self, msg: AebCommand):
        self.latest_aeb = msg

    def _radar_dbg_cb(self, msg: Float32MultiArray):
        if len(msg.data) >= 4:
            self.radar_pts = np.array(msg.data, dtype=np.float32).reshape((-1, 4))
        else:
            self.radar_pts = np.empty((0, 4), dtype=np.float32)

    def _lc_cmd_cb(self, msg: Float32MultiArray):
        if len(msg.data) >= 9:
            self.lc_active = msg.data[0] > 0.5
            self.lc_dir = float(msg.data[1])
            self.lc_lat_offset = float(msg.data[2])
            self.lc_head_offset = float(msg.data[3])
            seq = int(round(msg.data[6]))
            if seq != self.lc_switch_seq:
                self.lc_switch_seq = seq
                self.pipe.bridge.notify_lane_switched(self.lc_dir, self.pipe.bridge.lane_width_est)
            self.lc_fallback_cte = float(msg.data[7])
            self.lc_fallback_psi = float(msg.data[8])

    def _lc_status_cb(self, msg: String):
        self.lc_status_text = msg.data

    def _image_cb(self, msg: Image):
        channels = 4 if msg.encoding in ("bgra8", "rgba8") else 3
        raw = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, channels))

        lanes_uv, valid, coeffs, (l_val, l_off, r_val, r_off) = self.pipe.infer(
            raw, msg.encoding, lane_changing=self.lc_active, now_s=time.monotonic()
        )
        adj_msg = Float32MultiArray()
        adj_msg.data = [l_val, l_off, r_val, r_off]
        self.adj_pub.publish(adj_msg)

        state_msg = LaneState()
        state_msg.header = msg.header
        state_msg.header.frame_id = "base_link"

        in_junction = self.junc_guidance[0] > 0.5
        if in_junction:
            state_msg.valid = True
            state_msg.poly_coeffs = [
                self.junc_guidance[1],
                self.junc_guidance[2],
                self.junc_guidance[3],
            ]
            state_msg.cross_track_error = float(self.junc_guidance[4])
            state_msg.heading_error = float(self.junc_guidance[5])
            state_msg.curvature = float(self.junc_guidance[6])
        elif valid and coeffs is not None:
            state_msg.valid = True
            e_fa, psi_e, kappa = self.pipe.bridge.compute_stanley_errors(
                coeffs, lat_offset=self.lc_lat_offset, heading_offset=self.lc_head_offset
            )
            state_msg.cross_track_error = float(e_fa)
            state_msg.heading_error = float(psi_e)
            state_msg.curvature = kappa
            state_msg.poly_coeffs = [float(coeffs[0]), float(coeffs[1]), float(coeffs[2])]
        elif self.lc_active:
            state_msg.valid = True
            state_msg.cross_track_error = float(self.lc_fallback_cte)
            state_msg.heading_error = float(self.lc_fallback_psi)
            state_msg.curvature = 0.0
            state_msg.poly_coeffs = [float(self.lc_fallback_cte - self.lc_lat_offset), 0.0, 0.0]
        else:
            state_msg.valid = False

        self.lane_pub.publish(state_msg)

        if self.debug_pub.get_subscription_count() > 0:
            vis = draw_debug_overlay(
                raw=raw,
                encoding=msg.encoding,
                bridge=self.pipe.bridge,
                lanes_uv=lanes_uv,
                state_msg=state_msg,
                lane_valid=valid,
                in_junction=in_junction,
                lc_active=self.lc_active,
                lc_lat_offset=self.lc_lat_offset,
                corridor_hw=self.corridor_hw,
                status_banner=self.junc_status if self.junc_status else self.lc_status_text,
                radar_pts=self.radar_pts,
                det_objects=self.det_objects,
                latest_aeb=self.latest_aeb,
            )
            dbg = Image()
            dbg.header = msg.header
            dbg.height = vis.shape[0]
            dbg.width = vis.shape[1]
            dbg.encoding = "bgr8"
            dbg.is_bigendian = 0
            dbg.step = vis.strides[0]
            dbg._data = memoryview(vis.ravel())
            self.debug_pub.publish(dbg)


def main(args=None):
    rclpy.init(args=args)
    node = LanePerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
