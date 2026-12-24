import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, String
from lka_msgs.msg import LaneState, AebCommand
from lka_perception.ufld_resnet34 import UFLDResNet34
from lka_perception.ipm_poly_bridge import IpmPolynomialBridge

AEB_STATE_NAMES = {0: "NORMAL", 1: "PRE_BRAKE", 2: "FULL_AEB", 3: "HOLD"}

# Distinct BGR color palette per semantic class
ID_TO_CLASS = {
    1: ("PED", (0, 200, 255)),  # Amber-Gold
    2: ("BIKE", (255, 190, 0)),  # Sky Cyan
    3: ("CAR", (60, 220, 80)),  # Emerald Green
    4: ("MOTO", (255, 120, 40)),  # Cobalt Blue
    5: ("BUS", (220, 70, 220)),  # Magenta
    6: ("TRUCK", (0, 130, 255)),  # Deep Orange
    7: ("LIGHT", (200, 200, 200)),  # Overridden dynamically by HSV state below
    8: ("STOP", (40, 40, 240)),  # Crimson Red
}

TL_STATE_STYLE = {
    0: ("LIGHT:OFF", (180, 180, 180)),
    1: ("LIGHT:GREEN", (40, 235, 60)),
    2: ("LIGHT:YELLOW", (0, 230, 255)),
    3: ("LIGHT:RED", (30, 30, 255)),
}


class LanePerceptionNode(Node):
    def __init__(self):
        super().__init__("lane_perception_node")
        default_weights = os.path.expanduser("~/lka_ws/models/UFLD-SO_ResNet34.pth")
        self.declare_parameter("weights_path", default_weights)
        self.declare_parameter("image_topic", "/carla/hero/rgb_front/image")
        self.declare_parameter("ema_alpha", 0.45)
        self.declare_parameter("half_lane_width_m", 1.75)
        self.declare_parameter("corridor_half_width_m", 1.00)

        weights_path = self.get_parameter("weights_path").get_parameter_value().string_value
        image_topic = self.get_parameter("image_topic").get_parameter_value().string_value
        ema_alpha = self.get_parameter("ema_alpha").get_parameter_value().double_value
        half_width = self.get_parameter("half_lane_width_m").get_parameter_value().double_value
        self.corridor_hw = (
            self.get_parameter("corridor_half_width_m").get_parameter_value().double_value
        )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.input_h = 288
        self.input_w = 800
        self.griding_num = 100
        self.num_rows = 56
        self.row_anchors_720 = np.linspace(160.0, 710.0, self.num_rows)

        self.net = UFLDResNet34(
            griding_num=self.griding_num,
            num_rows=self.num_rows,
            num_lanes=4,
            input_h=self.input_h,
            input_w=self.input_w,
        ).to(self.device)

        if os.path.isfile(weights_path):
            missing, unexpected = self.net.load_carlane_weights(weights_path, self.device)
            self.get_logger().info(
                f"Loaded CARLANE ResNet-34 weights on {self.device} "
                f"(missing={len(missing)}, unexpected={len(unexpected)})"
            )
        else:
            self.get_logger().error(f"Weights file not found at {weights_path}!")

        self.net.eval()
        self.use_fp16 = self.device.type == "cuda"
        if self.use_fp16:
            self.net.half()

        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        self.bridge = IpmPolynomialBridge(
            img_w=1280,
            img_h=720,
            fov_deg=90.0,
            cam_x=1.6,
            cam_z=1.5,
            cam_pitch_deg=0.0,
            min_x_m=4.5,
            max_x_m=18.0,
            half_lane_width_m=half_width,
            ema_alpha=ema_alpha,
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
        self.create_subscription(AebCommand, "/lka/aeb_cmd", self._aeb_cb, 1)
        self.create_subscription(
            Float32MultiArray, "/lka/radar_debug_points", self._radar_dbg_cb, 1
        )
        self.create_subscription(Float32MultiArray, "/lka/lane_change_cmd", self._lc_cmd_cb, 10)
        self.create_subscription(String, "/lka/lane_change_status", self._lc_status_cb, 10)
        self.create_subscription(Float32MultiArray, "/lka/detected_objects", self._det_cb, 1)
        self.create_subscription(Float32MultiArray, "/lka/junction_guidance", self._junc_cb, 10)
        self.create_subscription(String, "/lka/junction_status", self._junc_st_cb, 10)
        self.get_logger().info(f"LanePerceptionNode subscribed to {image_topic}")

    def _junc_cb(self, msg: Float32MultiArray):
        if len(msg.data) >= 8:
            self.junc_guidance = [float(v) for v in msg.data[:8]]

    def _junc_st_cb(self, msg: String):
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
                self.bridge.smoothed_coeffs = None
                self.bridge.prev_left_y8 = None
                self.bridge.prev_right_y8 = None
            self.lc_fallback_cte = float(msg.data[7])
            self.lc_fallback_psi = float(msg.data[8])

    def _lc_status_cb(self, msg: String):
        self.lc_status_text = msg.data

    def _preprocess(self, bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_w, self.input_h), interpolation=cv2.INTER_LINEAR)
        norm = (resized.astype(np.float32) / 255.0 - self.mean) / self.std
        return torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

    def _decode_lanes(self, logits: torch.Tensor):
        out = logits[0].cpu().numpy().copy()
        prob = F.softmax(torch.from_numpy(out[:-1, :, :]), dim=0).numpy()
        idx = np.arange(self.griding_num)[:, None, None] + 1.0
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
                        u = (loc[row_i, lane_i] * col_sample_w - 1.0) * scale_x
                        v = self.row_anchors_720[row_i]
                        pts.append((u, v))
            lanes_uv.append(
                np.array(pts, dtype=np.float32) if pts else np.empty((0, 2), dtype=np.float32)
            )
        return lanes_uv

    def _project_3d_points(self, xyz: np.ndarray) -> np.ndarray:
        if xyz is None or len(xyz) == 0:
            return np.empty((0, 2), dtype=np.int32)
        z_fwd = xyz[:, 0] - self.bridge.cam_x
        x_right = -xyz[:, 1]
        y_down = self.bridge.cam_z - xyz[:, 2]
        valid = z_fwd > 0.5
        u = self.bridge.cx + self.bridge.fx * (x_right[valid] / z_fwd[valid])
        v = self.bridge.cy + self.bridge.fy * (y_down[valid] / z_fwd[valid])
        return np.column_stack((u, v)).astype(np.int32)

    def _image_cb(self, msg: Image):
        channels = 4 if msg.encoding == "bgra8" else 3
        raw = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, channels))
        bgr = np.ascontiguousarray(raw[:, :, :3])

        with torch.no_grad():
            inp = self._preprocess(bgr)
            if self.use_fp16:
                inp = inp.half()
            logits = self.net(inp).float()

        lanes_uv = self._decode_lanes(logits)
        far_left_uv = lanes_uv[0]
        ego_left_uv = lanes_uv[1]
        ego_right_uv = lanes_uv[2]
        far_right_uv = lanes_uv[3]

        valid, coeffs = self.bridge.fit_centerline(
            ego_left_uv, ego_right_uv, lane_changing=self.lc_active
        )

        l_val, l_off, r_val, r_off = self.bridge.detect_adjacent_lanes(
            far_left_uv, far_right_uv, coeffs if valid else None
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
            e_fa, psi_e, kappa = self.bridge.compute_stanley_errors(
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
            vis = bgr.copy()
            for u, v in far_left_uv:
                cv2.circle(vis, (int(u), int(v)), 3, (255, 200, 120), -1)
            for u, v in far_right_uv:
                cv2.circle(vis, (int(u), int(v)), 3, (180, 140, 255), -1)
            for u, v in ego_left_uv:
                cv2.circle(vis, (int(u), int(v)), 5, (255, 120, 0), -1)
            for u, v in ego_right_uv:
                cv2.circle(vis, (int(u), int(v)), 5, (0, 80, 255), -1)

            status_banner = self.junc_status if self.junc_status else self.lc_status_text
            if state_msg.valid:
                c0, c1, c2 = state_msg.poly_coeffs
                xs = np.linspace(4.5, 28.0, 32)
                blend = (
                    np.clip((xs - 3.0) / 14.0, 0.35, 1.0)
                    if (self.lc_active and not in_junction)
                    else 1.0
                )
                lat_shift = 0.0 if in_junction else self.lc_lat_offset * blend
                ys = (c0 + lat_shift) + c1 * xs + c2 * (xs**2)
                center_uv = self.bridge.base_link_to_pixels(np.column_stack((xs, ys)))
                left_corr_uv = self.bridge.base_link_to_pixels(
                    np.column_stack((xs, ys + self.corridor_hw))
                )
                right_corr_uv = self.bridge.base_link_to_pixels(
                    np.column_stack((xs, ys - self.corridor_hw))
                )

                if len(left_corr_uv) >= 2:
                    cv2.polylines(vis, [left_corr_uv.reshape(-1, 1, 2)], False, (255, 220, 0), 2)
                if len(right_corr_uv) >= 2:
                    cv2.polylines(vis, [right_corr_uv.reshape(-1, 1, 2)], False, (255, 220, 0), 2)
                if len(center_uv) >= 2:
                    path_color = (
                        (255, 140, 255)
                        if in_junction
                        else ((255, 180, 0) if self.lc_active else (0, 255, 100))
                    )
                    cv2.polylines(vis, [center_uv.reshape(-1, 1, 2)], False, path_color, 3)
                mode_tag = "JUNC" if in_junction else ("ODOM" if not valid else "VIS")
                lka_hud = (
                    f"ResNet34 LKA ({mode_tag}) | "
                    f"e_fa={state_msg.cross_track_error:+.2f}m | {status_banner}"
                )
            else:
                lka_hud = f"ResNet34 LKA | NO LANES | {status_banner}"

            if len(self.radar_pts) > 0:
                uv_pts = self._project_3d_points(self.radar_pts[:, :3])
                flags = self.radar_pts[:, 3]
                for (u, v), flag in zip(uv_pts, flags):
                    if 0 <= u < 1280 and 0 <= v < 720:
                        if flag > 0.5:
                            cv2.circle(vis, (int(u), int(v)), 7, (0, 0, 255), -1)
                        else:
                            cv2.circle(vis, (int(u), int(v)), 4, (170, 170, 170), -1)

            if len(self.det_objects) > 0:
                for x1, y1, x2, y2, cls_id, score, est_dist, trk_id, tl_state in self.det_objects:
                    cid = int(round(cls_id))
                    if cid == 7:
                        lbl, color = TL_STATE_STYLE.get(
                            int(round(tl_state)), ("LIGHT:OFF", (180, 180, 180))
                        )
                    else:
                        lbl, color = ID_TO_CLASS.get(cid, ("OBJ", (0, 230, 180)))
                    p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
                    cv2.rectangle(vis, p1, p2, color, 2)
                    tag = f"{lbl} #{int(trk_id)} {score:.2f} {est_dist:.0f}m"
                    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
                    ty = max(th + 6, p1[1])
                    cv2.rectangle(vis, (p1[0], ty - th - 6), (p1[0] + tw + 6, ty), color, -1)
                    cv2.putText(
                        vis,
                        tag,
                        (p1[0] + 3, ty - 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.50,
                        (15, 15, 15),
                        2,
                    )

            aeb = self.latest_aeb
            st_name = AEB_STATE_NAMES.get(int(aeb.state), "NORMAL")
            if aeb.active:
                aeb_color = (0, 0, 255) if aeb.state >= 2 else (0, 165, 255)
                aeb_hud = (
                    f"AEB: {st_name} | gap={aeb.obstacle_distance:.1f}m | "
                    f"v_rel={aeb.relative_speed:.1f}m/s | brk={aeb.brake * 100:.0f}%"
                )
            else:
                aeb_color = (0, 255, 120)
                aeb_hud = "AEB: NORMAL | CORRIDOR CLEAR"

            cv2.putText(vis, lka_hud, (18, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (0, 255, 120), 2)
            cv2.putText(vis, aeb_hud, (18, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.78, aeb_color, 2)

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
