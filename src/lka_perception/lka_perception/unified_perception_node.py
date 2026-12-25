"""Single-process unified perception node: one camera sub, one CUDA/TRT context, two modular engines.

Runs UFLDv2 first so `/lka/lane_state` publishes immediately, passes exact frame-N lane geometry
in memory to RF-DETR Small (with full-res 1280x720 TL crops + ByteTrack KF), and renders
frame-N-aligned overlays directly at 960x540 when a viewer is subscribed.
"""

from __future__ import annotations

import math
import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Image, Imu
from std_msgs.msg import Float32, Float32MultiArray, Int32, String

from lka_msgs.msg import AebCommand, LaneState
from lka_perception.lane_perception_node import LanePipeline, draw_debug_overlay
from lka_perception.rtdetr_detector_node import ObjectDetectorPipeline


class UnifiedPerceptionNode(Node):
    """Unified shared-frame perception node preserving exact topic contracts."""

    def __init__(self):
        super().__init__("unified_perception_node")
        self.declare_parameter("image_topic", "/carla/hero/rgb_front/image")
        self.declare_parameter("lane_onnx_path", "~/lka_ws/models/ufld_r34.onnx")
        self.declare_parameter("det_onnx_path", "~/lka_ws/models/rfdetr_small.onnx")
        self.declare_parameter("ema_alpha", 0.45)
        self.declare_parameter("half_lane_width_m", 1.75)
        self.declare_parameter("corridor_half_width_m", 1.00)
        self.declare_parameter("base_thresh", 0.45)
        self.declare_parameter("low_thresh", 0.20)
        self.declare_parameter("fov_deg", 90.0)
        self.declare_parameter("cam_x_offset", 1.6)
        self.declare_parameter("enable_tl_roi_pass", True)

        image_topic = self.get_parameter("image_topic").get_parameter_value().string_value
        self.corridor_hw = (
            self.get_parameter("corridor_half_width_m").get_parameter_value().double_value
        )

        self.lane_pipe = LanePipeline(
            onnx_path=self.get_parameter("lane_onnx_path").get_parameter_value().string_value,
            ema_alpha=self.get_parameter("ema_alpha").get_parameter_value().double_value,
            half_lane_width_m=self.get_parameter("half_lane_width_m")
            .get_parameter_value()
            .double_value,
        )
        self.det_pipe = ObjectDetectorPipeline(
            onnx_path=self.get_parameter("det_onnx_path").get_parameter_value().string_value,
            base_thresh=self.get_parameter("base_thresh").get_parameter_value().double_value,
            low_thresh=self.get_parameter("low_thresh").get_parameter_value().double_value,
            fov_deg=self.get_parameter("fov_deg").get_parameter_value().double_value,
            cam_x_offset=self.get_parameter("cam_x_offset").get_parameter_value().double_value,
            enable_tl_roi_pass=self.get_parameter("enable_tl_roi_pass")
            .get_parameter_value()
            .bool_value,
        )

        self.latest_aeb = AebCommand()
        self.radar_pts = np.empty((0, 4), dtype=np.float32)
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

        self._last_det_t = time.monotonic()
        self._busy = False

        # Exact same topic contracts as standalone lane_perception_node + rtdetr_detector_node
        self.lane_pub = self.create_publisher(LaneState, "/lka/lane_state", 10)
        self.adj_pub = self.create_publisher(Float32MultiArray, "/lka/adjacent_lanes", 10)
        self.det_pub = self.create_publisher(Float32MultiArray, "/lka/detected_objects", 10)
        self.tl_pub = self.create_publisher(Int32, "/lka/vision_tl_state", 10)
        self.tl_dist_pub = self.create_publisher(Float32, "/lka/vision_tl_dist", 10)
        self.labels_pub = self.create_publisher(String, "/lka/detected_labels", 10)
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
        self.create_subscription(Float32MultiArray, "/lka/junction_guidance", self._junc_cb, 10)
        self.create_subscription(String, "/lka/junction_status", self._junc_status_cb, 10)

        tl_backend = "CNN" if self.det_pipe.tl_cnn is not None else "LAB"
        self.get_logger().info(
            f"UnifiedPerceptionNode active on {image_topic} | "
            f"[lane] {self.lane_pipe.runner.provider} | "
            f"[det] {self.det_pipe.runner.provider} "
            f"({self.det_pipe.input_size}x{self.det_pipe.input_size}, "
            f"ROI={self.det_pipe.enable_tl_roi_pass}, TL={tl_backend})"
        )

    def _imu_cb(self, msg: Imu):
        q = msg.orientation
        sinp = 2.0 * (q.w * q.y - q.z * q.x)
        pitch_rad = math.asin(max(-1.0, min(1.0, sinp)))
        self.lane_pipe.bridge.set_pitch_rad(pitch_rad)

    def _odom_cb(self, msg: Odometry):
        spd = math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y)
        self.lane_pipe.bridge.set_ego_motion(spd, float(msg.twist.twist.angular.z))

    def _junc_cb(self, msg: Float32MultiArray):
        if len(msg.data) >= 8:
            self.junc_guidance = [float(x) for x in msg.data[:8]]

    def _junc_status_cb(self, msg: String):
        self.junc_status = msg.data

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
                self.lane_pipe.bridge.notify_lane_switched(
                    self.lc_dir, self.lane_pipe.bridge.lane_width_est
                )
            self.lc_fallback_cte = float(msg.data[7])
            self.lc_fallback_psi = float(msg.data[8])

    def _lc_status_cb(self, msg: String):
        self.lc_status_text = msg.data

    def _image_cb(self, msg: Image):
        if self._busy:
            return
        self._busy = True
        try:
            now = time.monotonic()
            channels = 4 if msg.encoding in ("bgra8", "rgba8") else 3
            raw = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, channels))

            # Stage 1: Lane perception (publish immediately before running object detector)
            lanes_uv = [np.empty((0, 2), dtype=np.float32) for _ in range(4)]
            lane_valid = False
            in_junction = self.junc_guidance[0] > 0.5
            state_msg = LaneState()
            state_msg.header = msg.header
            state_msg.header.frame_id = "base_link"
            state_msg.valid = False
            det_lane_valid = False
            det_lane_coeffs = (0.0, 0.0, 0.0)

            try:
                lanes_uv, lane_valid, coeffs, (l_val, l_off, r_val, r_off) = self.lane_pipe.infer(
                    raw, msg.encoding, lane_changing=self.lc_active, now_s=now
                )
                adj_msg = Float32MultiArray()
                adj_msg.data = [l_val, l_off, r_val, r_off]
                self.adj_pub.publish(adj_msg)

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
                elif lane_valid and coeffs is not None:
                    state_msg.valid = True
                    e_fa, psi_e, kappa = self.lane_pipe.bridge.compute_stanley_errors(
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
                    state_msg.poly_coeffs = [
                        float(self.lc_fallback_cte - self.lc_lat_offset),
                        0.0,
                        0.0,
                    ]

                if state_msg.valid and len(state_msg.poly_coeffs) >= 3:
                    det_lane_valid = True
                    det_lane_coeffs = (
                        float(state_msg.poly_coeffs[0]),
                        float(state_msg.poly_coeffs[1]),
                        float(state_msg.poly_coeffs[2]),
                    )
                self.lane_pub.publish(state_msg)
            except Exception as exc:
                self.get_logger().error(f"[lane] inference error: {exc}", throttle_duration_sec=2.0)

            # Stage 2: Object detection using exact frame-N lane geometry & full-res TL crops
            det_objects = np.empty((0, 9), dtype=np.float32)
            try:
                dt = max(1e-3, min(0.25, now - self._last_det_t))
                self._last_det_t = now
                flat_data, dominant_tl_state, best_tl_dist, label_tokens = self.det_pipe.infer(
                    raw,
                    msg.encoding,
                    det_lane_valid,
                    det_lane_coeffs,
                    dt,
                    ground_dist_fn=self.lane_pipe.bridge.pixel_to_ground_distance,
                )
                if len(flat_data) >= 9:
                    det_objects = np.asarray(flat_data, dtype=np.float32).reshape((-1, 9))

                out_msg = Float32MultiArray()
                out_msg.data = flat_data
                self.det_pub.publish(out_msg)

                tl_msg = Int32()
                tl_msg.data = int(dominant_tl_state)
                self.tl_pub.publish(tl_msg)

                tld_msg = Float32()
                tld_msg.data = float(best_tl_dist)
                self.tl_dist_pub.publish(tld_msg)

                # Leading det_ms matches benchmark_logger regex; lane_ms appended for profiling
                lbl_msg = String()
                lbl_msg.data = f"{self.det_pipe.inf_ms:.1f}ms (lane {self.lane_pipe.inf_ms:.1f}ms) | " + (
                    ", ".join(label_tokens) if label_tokens else "clear"
                )
                self.labels_pub.publish(lbl_msg)
            except Exception as exc:
                self.get_logger().error(f"[det] inference error: {exc}", throttle_duration_sec=2.0)

            # Stage 3: Frame-N aligned 960x540 debug overlay (only when viewer is subscribed)
            if self.debug_pub.get_subscription_count() > 0:
                vis = draw_debug_overlay(
                    raw=raw,
                    encoding=msg.encoding,
                    bridge=self.lane_pipe.bridge,
                    lanes_uv=lanes_uv,
                    state_msg=state_msg,
                    lane_valid=lane_valid,
                    in_junction=in_junction,
                    lc_active=self.lc_active,
                    lc_lat_offset=self.lc_lat_offset,
                    corridor_hw=self.corridor_hw,
                    status_banner=self.junc_status if self.junc_status else self.lc_status_text,
                    radar_pts=self.radar_pts,
                    det_objects=det_objects,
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
        finally:
            self._busy = False


def main(args=None):
    rclpy.init(args=args)
    node = UnifiedPerceptionNode()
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
