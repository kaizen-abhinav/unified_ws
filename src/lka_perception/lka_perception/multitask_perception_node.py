import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray
from lka_msgs.msg import LaneState, AebCommand
from lka_perception.multitask_resnet34 import MultiTaskResNet34
from lka_perception.ipm_poly_bridge import IpmPolynomialBridge

AEB_STATE_NAMES = {0: "NORMAL", 1: "PRE_BRAKE", 2: "FULL_AEB", 3: "HOLD"}


class MultiTaskPerceptionNode(Node):
    def __init__(self):
        super().__init__("multitask_perception_node")
        default_mt_weights = os.path.expanduser("~/lka_ws/models/MultiTask_ResNet34.pth")
        fallback_weights = os.path.expanduser("~/lka_ws/models/UFLD-SO_ResNet34.pth")

        self.declare_parameter("weights_path", default_mt_weights)
        self.declare_parameter("fallback_weights_path", fallback_weights)
        self.declare_parameter("image_topic", "/carla/hero/rgb_front/image")
        self.declare_parameter("ema_alpha", 0.45)
        self.declare_parameter("half_lane_width_m", 1.75)
        self.declare_parameter("corridor_half_width_m", 1.10)
        self.declare_parameter("det_score_thresh", 0.45)

        weights_path = self.get_parameter("weights_path").get_parameter_value().string_value
        fallback_path = (
            self.get_parameter("fallback_weights_path").get_parameter_value().string_value
        )
        image_topic = self.get_parameter("image_topic").get_parameter_value().string_value
        ema_alpha = self.get_parameter("ema_alpha").get_parameter_value().double_value
        half_width = self.get_parameter("half_lane_width_m").get_parameter_value().double_value
        self.corridor_hw = (
            self.get_parameter("corridor_half_width_m").get_parameter_value().double_value
        )
        self.det_thresh = self.get_parameter("det_score_thresh").get_parameter_value().double_value

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.input_h = 288
        self.input_w = 800
        self.griding_num = 100
        self.num_rows = 56
        self.row_anchors_720 = np.linspace(160.0, 710.0, self.num_rows)

        self.net = MultiTaskResNet34(
            griding_num=self.griding_num,
            num_rows=self.num_rows,
            num_lanes=4,
            input_h=self.input_h,
            input_w=self.input_w,
        ).to(self.device)

        if os.path.isfile(weights_path):
            missing, unexpected = self.net.load_multitask_weights(weights_path, self.device)
            self.get_logger().info(
                f"Loaded UNIFIED MultiTask ResNet-34 weights on {self.device} "
                f"(missing={len(missing)}, unexpected={len(unexpected)})"
            )
        elif os.path.isfile(fallback_path):
            self.net.load_carlane_backbone_and_lanes(fallback_path, self.device)
            self.get_logger().warn(
                f"{weights_path} not found; loaded CARLANE lane weights only. "
                "Run train_multitask_head first!"
            )
        else:
            self.get_logger().error("No model weights found!")

        self.net.eval()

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

        self.lane_pub = self.create_publisher(LaneState, "/lka/lane_state", 10)
        self.det_pub = self.create_publisher(Float32MultiArray, "/lka/detected_vehicles", 10)
        self.debug_pub = self.create_publisher(Image, "/lka/debug_lane_image", 1)

        self.create_subscription(Image, image_topic, self._image_cb, 1)
        self.create_subscription(AebCommand, "/lka/aeb_cmd", self._aeb_cb, 1)
        self.create_subscription(
            Float32MultiArray, "/lka/radar_debug_points", self._radar_dbg_cb, 1
        )
        self.get_logger().info(f"MultiTaskPerceptionNode active on {image_topic}")

    def _aeb_cb(self, msg: AebCommand):
        self.latest_aeb = msg

    def _radar_dbg_cb(self, msg: Float32MultiArray):
        if len(msg.data) >= 4:
            self.radar_pts = np.array(msg.data, dtype=np.float32).reshape((-1, 4))
        else:
            self.radar_pts = np.empty((0, 4), dtype=np.float32)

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

    @staticmethod
    def _mask_vehicle_occluded_lanes(uv_pts: np.ndarray, boxes) -> np.ndarray:
        if len(uv_pts) == 0 or len(boxes) == 0:
            return uv_pts
        keep = np.ones(len(uv_pts), dtype=bool)
        for x1, y1, x2, y2, _ in boxes:
            inside = (
                (uv_pts[:, 0] >= (x1 - 6.0))
                & (uv_pts[:, 0] <= (x2 + 6.0))
                & (uv_pts[:, 1] >= (y1 - 4.0))
                & (uv_pts[:, 1] <= (y2 + 4.0))
            )
            keep &= ~inside
        return uv_pts[keep]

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
            lane_logits, det_outputs = self.net(self._preprocess(bgr))

        boxes = self.net.decode_detections(
            det_outputs, score_thresh=self.det_thresh, orig_w=1280, orig_h=720
        )
        lanes_uv = self._decode_lanes(lane_logits)

        ego_left_uv = self._mask_vehicle_occluded_lanes(lanes_uv[1], boxes)
        ego_right_uv = self._mask_vehicle_occluded_lanes(lanes_uv[2], boxes)

        valid, coeffs = self.bridge.fit_centerline(ego_left_uv, ego_right_uv)

        state_msg = LaneState()
        state_msg.header = msg.header
        state_msg.header.frame_id = "base_link"
        state_msg.valid = bool(valid)

        if valid and coeffs is not None:
            e_fa, psi_e, kappa = self.bridge.compute_stanley_errors(coeffs)
            state_msg.cross_track_error = e_fa
            state_msg.heading_error = psi_e
            state_msg.curvature = kappa
            state_msg.poly_coeffs = [float(coeffs[0]), float(coeffs[1]), float(coeffs[2])]

        self.lane_pub.publish(state_msg)

        # Publish detected vehicles: [x1, y1, x2, y2, score, est_dist_m] per box
        det_msg = Float32MultiArray()
        det_flat = []
        enriched_boxes = []
        for x1, y1, x2, y2, score in boxes:
            bh = max(12.0, y2 - y1)
            est_dist = float(np.clip((self.bridge.fy * 1.50) / bh, 2.0, 75.0))
            det_flat.extend([float(x1), float(y1), float(x2), float(y2), float(score), est_dist])
            enriched_boxes.append((x1, y1, x2, y2, score, est_dist))
        det_msg.data = det_flat
        self.det_pub.publish(det_msg)

        if self.debug_pub.get_subscription_count() > 0:
            vis = bgr.copy()
            for u, v in ego_left_uv:
                cv2.circle(vis, (int(u), int(v)), 5, (255, 120, 0), -1)
            for u, v in ego_right_uv:
                cv2.circle(vis, (int(u), int(v)), 5, (0, 80, 255), -1)

            if valid and coeffs is not None:
                xs = np.linspace(4.5, 28.0, 32)
                ys = coeffs[0] + coeffs[1] * xs + coeffs[2] * (xs**2)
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
                    cv2.polylines(vis, [center_uv.reshape(-1, 1, 2)], False, (0, 255, 100), 3)
                lka_hud = (
                    f"MultiTask ResNet34 | e_fa={state_msg.cross_track_error:+.2f}m "
                    f"| veh={len(enriched_boxes)}"
                )
            else:
                lka_hud = f"MultiTask ResNet34 | NO LANES | veh={len(enriched_boxes)}"

            # Project radar points & match with visual boxes for display
            radar_uv_in = []
            if len(self.radar_pts) > 0:
                uv_pts = self._project_3d_points(self.radar_pts[:, :3])
                flags = self.radar_pts[:, 3]
                for (u, v), flag in zip(uv_pts, flags):
                    if 0 <= u < 1280 and 0 <= v < 720:
                        if flag > 0.5:
                            cv2.circle(vis, (int(u), int(v)), 7, (0, 0, 255), -1)
                            radar_uv_in.append((u, v))
                        else:
                            cv2.circle(vis, (int(u), int(v)), 4, (170, 170, 170), -1)

            for x1, y1, x2, y2, score, est_dist in enriched_boxes:
                fused = any(
                    (x1 - 20 <= ru <= x2 + 20) and (y1 - 20 <= rv <= y2 + 20)
                    for ru, rv in radar_uv_in
                )
                box_color = (0, 60, 255) if fused else (0, 215, 255)
                tag = (
                    f"FUSED {score:.2f} ~{est_dist:.0f}m"
                    if fused
                    else f"VEH {score:.2f} ~{est_dist:.0f}m"
                )
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), box_color, 2)
                cv2.putText(
                    vis,
                    tag,
                    (int(x1), max(22, int(y1) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    box_color,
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
                aeb_hud = "AEB: NORMAL | FUSED CORRIDOR CLEAR"

            cv2.putText(vis, lka_hud, (18, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 120), 2)
            cv2.putText(vis, aeb_hud, (18, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.85, aeb_color, 2)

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
    node = MultiTaskPerceptionNode()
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
