"""RF-DETR Small (512x512) ONNX/TensorRT detector with ByteTrack KF & TL majority voting.

Provides reusable ObjectDetectorPipeline (used by unified_perception_node) and keeps standalone
executable `rtdetr_detector_node` with identical topic contracts.
"""

from __future__ import annotations

import math
import time
from collections import Counter, deque
from typing import Deque, List, Tuple

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from scipy.optimize import linear_sum_assignment
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, Int32, String

from lka_msgs.msg import LaneState
from lka_perception.ort_runner import create_ort_runner, preprocess_to_nchw

# Verified COCO-91 class IDs from rfdetr.assets.coco_classes
COCO91_TO_NAME = {
    1: "person",
    2: "bicycle",
    3: "car",
    4: "motorcycle",
    6: "bus",
    8: "truck",
    10: "traffic light",
    13: "stop sign",
}

_VALID_CLS_LUT = np.zeros(256, dtype=bool)
for _cid in COCO91_TO_NAME:
    _VALID_CLS_LUT[_cid] = True

CLASS_HEIGHT_M = {
    "person": 1.70,
    "bicycle": 1.40,
    "car": 1.50,
    "motorcycle": 1.45,
    "bus": 3.10,
    "truck": 2.80,
    "traffic light": 0.85,
    "stop sign": 0.75,
}

CLASS_ID_MAP = {
    "person": 1.0,
    "bicycle": 2.0,
    "car": 3.0,
    "motorcycle": 4.0,
    "bus": 5.0,
    "truck": 6.0,
    "traffic light": 7.0,
    "stop sign": 8.0,
}

CLASS_MIN_SCORE = {
    "person": 0.55,
    "bicycle": 0.48,
    "car": 0.48,
    "motorcycle": 0.48,
    "bus": 0.55,
    "truck": 0.55,
    "traffic light": 0.42,
    "stop sign": 0.55,
}

# Traffic light state codes: 0=UNKNOWN/OFF, 1=GREEN, 2=YELLOW, 3=RED
TL_STATE_NAMES = {0: "OFF", 1: "GREEN", 2: "YELLOW", 3: "RED"}


def compute_iou(box_a, box_b) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area_a = max(1.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return float(inter / (area_a + area_b - inter))


def classify_traffic_light_hsv(bgr_crop: np.ndarray) -> int:
    """Classifies CARLA traffic light state (1=GREEN, 2=YELLOW, 3=RED, 0=OFF) via CIE-LAB."""
    if bgr_crop is None or bgr_crop.size == 0 or bgr_crop.shape[0] < 8 or bgr_crop.shape[1] < 4:
        return 0

    h, w = bgr_crop.shape[:2]
    pad_x = max(1, int(0.10 * w))
    pad_y = max(1, int(0.06 * h))
    roi = bgr_crop[pad_y : max(pad_y + 3, h - pad_y), pad_x : max(pad_x + 3, w - pad_x)]

    if roi.shape[0] < 36:
        scale = 36.0 / roi.shape[0]
        roi = cv2.resize(
            roi, (max(12, int(roi.shape[1] * scale)), 36), interpolation=cv2.INTER_CUBIC
        )

    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    a = lab[:, :, 1] - 128.0
    b = lab[:, :, 2] - 128.0

    bright_mask = L >= np.percentile(L, 72)
    chroma_mask = (np.abs(a) > 8.0) | (b > 10.0)
    active_mask = bright_mask & chroma_mask
    if np.count_nonzero(active_mask) < 4:
        active_mask = L >= 150.0
    if np.count_nonzero(active_mask) < 3:
        return 0

    rh, rw = roi.shape[:2]
    if rh >= rw:
        axis = np.linspace(0.0, 1.0, rh)[:, None]
    else:
        axis = np.linspace(0.0, 1.0, rw)[None, :]

    w_red_pos = np.where(axis < 0.42, 1.45, 0.55)
    w_yel_pos = np.where((axis >= 0.28) & (axis <= 0.72), 1.45, 0.55)
    w_grn_pos = np.where(axis > 0.55, 1.45, 0.55)

    weight = (L / 255.0) * active_mask.astype(np.float32)
    red_ev = np.maximum(0.0, a - 4.0) * (1.0 + 0.015 * np.maximum(0.0, b))
    yel_ev = np.maximum(0.0, b - 8.0) * np.exp(-((a - 6.0) ** 2) / 320.0)
    grn_ev = np.maximum(0.0, -a - 3.0)

    scores = {
        3: float(np.sum(red_ev * weight * w_red_pos)),
        2: float(np.sum(yel_ev * weight * w_yel_pos)),
        1: float(np.sum(grn_ev * weight * w_grn_pos)),
    }
    best_state = max(scores, key=scores.get)
    return best_state if scores[best_state] >= 2.0 else 0


class KalmanBoxTrack:
    """8-state constant-velocity KF [cx, cy, w, h, vx, vy, vw, vh] with TL vote window."""

    def __init__(
        self,
        track_id: int,
        box: np.ndarray,
        cls_name: str,
        score: float,
        dist: float,
        tl_state: int = 0,
    ):
        self.id = track_id
        self.cls_name = cls_name
        self.score = float(score)
        self.dist = float(dist)
        self.hits = 1
        self.missed = 0
        self.tl_history: Deque[int] = deque(maxlen=5)
        if cls_name == "traffic light":
            self.tl_history.append(int(tl_state))

        cx, cy, w, h = self._xyxy_to_cxcywh(box)
        self.x = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([10.0, 10.0, 10.0, 10.0, 100.0, 100.0, 50.0, 50.0])

    @staticmethod
    def _xyxy_to_cxcywh(b) -> Tuple[float, float, float, float]:
        x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        return 0.5 * (x1 + x2), 0.5 * (y1 + y2), max(2.0, x2 - x1), max(2.0, y2 - y1)

    @property
    def box(self) -> np.ndarray:
        cx, cy, w, h = self.x[:4]
        w = max(2.0, float(w))
        h = max(2.0, float(h))
        return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float32)

    @property
    def tl_state(self) -> int:
        if not self.tl_history:
            return 0
        non_zero = [c for c in self.tl_history if c != 0]
        if not non_zero:
            return 0
        winner, cnt = Counter(non_zero).most_common(1)[0]
        return int(winner) if (cnt / len(self.tl_history)) >= 0.60 else 0

    def predict(self, dt: float = 0.05) -> None:
        dt = float(np.clip(dt, 1e-3, 0.25))
        F = np.eye(8, dtype=np.float64)
        for i in range(4):
            F[i, i + 4] = dt
        Q = np.diag([2.0, 2.0, 2.0, 2.0, 12.0, 12.0, 6.0, 6.0]) * dt
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.missed += 1

    def update(self, new_box: np.ndarray, score: float, dist: float, tl_state: int) -> None:
        z = np.array(self._xyxy_to_cxcywh(new_box), dtype=np.float64)
        H = np.zeros((4, 8), dtype=np.float64)
        H[:4, :4] = np.eye(4, dtype=np.float64)
        R = np.diag([4.0, 4.0, 6.0, 6.0])
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ H) @ self.P

        self.score = 0.7 * float(score) + 0.3 * self.score
        self.dist = 0.65 * float(dist) + 0.35 * self.dist
        if self.cls_name == "traffic light":
            self.tl_history.append(int(tl_state))
        self.hits += 1
        self.missed = 0


def _associate_iou(
    tracks: List[KalmanBoxTrack], detections: list, min_iou: float
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    if not tracks or not detections:
        return [], list(range(len(tracks))), list(range(len(detections)))
    cost = np.ones((len(tracks), len(detections)), dtype=np.float64)
    for ti, tr in enumerate(tracks):
        tbox = tr.box
        for di, det in enumerate(detections):
            if tr.cls_name != det[1]:
                continue
            iou = compute_iou(tbox, det[0])
            if iou >= min_iou:
                cost[ti, di] = 1.0 - iou
    row_ind, col_ind = linear_sum_assignment(cost)
    matches, matched_t, matched_d = [], set(), set()
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] <= (1.0 - min_iou):
            matches.append((int(r), int(c)))
            matched_t.add(int(r))
            matched_d.add(int(c))
    unm_t = [i for i in range(len(tracks)) if i not in matched_t]
    unm_d = [i for i in range(len(detections)) if i not in matched_d]
    return matches, unm_t, unm_d


class ObjectDetectorPipeline:
    """Reusable RF-DETR Small ONNX/TRT detector with ByteTrack KF & TL voting (no rclpy dep)."""

    def __init__(
        self,
        onnx_path: str = "~/lka_ws/models/rfdetr_small.onnx",
        base_thresh: float = 0.45,
        low_thresh: float = 0.20,
        fov_deg: float = 90.0,
        cam_x_offset: float = 1.6,
        trt_cache_dir: str = "~/lka_ws/models/trt_cache",
    ):
        self.base_thresh = float(base_thresh)
        self.low_thresh = float(low_thresh)
        p_clamped = float(np.clip(self.low_thresh, 1e-4, 1.0 - 1e-4))
        self.low_logit_thresh = math.log(p_clamped / (1.0 - p_clamped))
        self.fx = 1280.0 / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
        self.fy = self.fx
        self.cx = 640.0
        self.cam_x = float(cam_x_offset)
        self.input_size = 512

        self.runner = create_ort_runner(
            onnx_path=onnx_path,
            gpu_mem_limit_mb=640,
            enable_trt=True,
            trt_cache_dir=trt_cache_dir,
        )
        if len(self.runner.input_shapes[0]) == 4 and isinstance(self.runner.input_shapes[0][2], int):
            self.input_size = int(self.runner.input_shapes[0][2])
        self._input_buf = np.empty((1, 3, self.input_size, self.input_size), dtype=np.float32)

        self.tracks: List[KalmanBoxTrack] = []
        self.next_track_id = 1
        self.inf_ms = 0.0

    def _update_tracks(self, high_dets: list, low_dets: list, dt: float) -> None:
        for tr in self.tracks:
            tr.predict(dt)

        matches_hi, unm_t, unm_hi = _associate_iou(self.tracks, high_dets, min_iou=0.25)
        for ti, di in matches_hi:
            box, _, score, dist, tl_state = high_dets[di]
            self.tracks[ti].update(box, score, dist, tl_state)

        rem_tracks = [self.tracks[i] for i in unm_t]
        matches_lo, _, _ = _associate_iou(rem_tracks, low_dets, min_iou=0.15)
        for rti, di in matches_lo:
            box, _, score, dist, tl_state = low_dets[di]
            rem_tracks[rti].update(box, score, dist, tl_state)

        for di in unm_hi:
            box, cls_name, score, dist, tl_state = high_dets[di]
            self.tracks.append(
                KalmanBoxTrack(self.next_track_id, box, cls_name, score, dist, tl_state)
            )
            self.next_track_id += 1

        self.tracks = [tr for tr in self.tracks if tr.missed <= 6]

    def _is_relevant_tl(
        self, box: np.ndarray, dist: float, lane_valid: bool, lane_coeffs: Tuple[float, float, float]
    ) -> bool:
        if not (3.0 <= dist <= 45.0):
            return False
        u_c = 0.5 * float(box[0] + box[2])
        az = math.atan2(-(u_c - self.cx), self.fx)
        x_base = self.cam_x + dist * math.cos(az)
        y_base = dist * math.sin(az)
        if lane_valid:
            c0, c1, c2 = lane_coeffs
            y_lane = c0 + c1 * x_base + c2 * (x_base**2)
        else:
            y_lane = 0.0
        return abs(y_base - y_lane) <= 4.5

    def infer(
        self,
        raw: np.ndarray,
        encoding: str,
        lane_valid: bool,
        lane_coeffs: Tuple[float, float, float],
        dt: float,
    ) -> Tuple[List[float], int, List[str]]:
        t0 = time.perf_counter()
        img_h_i, img_w_i = raw.shape[:2]
        img_w, img_h = float(img_w_i), float(img_h_i)

        preprocess_to_nchw(raw, self._input_buf, encoding=encoding)
        outputs = self.runner.run_single(self._input_buf)
        # RF-DETR exports: [dets (1,300,4) cxcywh norm, labels (1,300,91) raw logits]
        dets_norm = outputs[0][0]
        logits = outputs[1][0]

        # Identical argmax across all 91 classes, but skip sigmoid on discarded queries (~20x fewer exp calls)
        cls_ids = np.argmax(logits, axis=-1)
        row_idx = np.arange(logits.shape[0])
        best_logits = logits[row_idx, cls_ids]
        keep = np.nonzero(_VALID_CLS_LUT[cls_ids] & (best_logits >= self.low_logit_thresh))[0]

        high_dets, low_dets = [], []
        is_rgb = encoding in ("rgb8", "rgba8")

        for qi in keep:
            cls_name = COCO91_TO_NAME[int(cls_ids[qi])]
            lg = float(np.clip(best_logits[qi], -20.0, 20.0))
            score = 1.0 / (1.0 + math.exp(-lg))

            cx_n, cy_n, bw_n, bh_n = [float(v) for v in dets_norm[qi]]
            x1 = (cx_n - 0.5 * bw_n) * img_w
            y1 = (cy_n - 0.5 * bh_n) * img_h
            x2 = (cx_n + 0.5 * bw_n) * img_w
            y2 = (cy_n + 0.5 * bh_n) * img_h
            bw, bh = x2 - x1, y2 - y1
            if bw < 7.0 or bh < 12.0:
                continue

            tl_state = 0
            if cls_name == "person" and (bh / max(1.0, bw)) < 1.15:
                continue
            if cls_name == "traffic light":
                if (bw / max(1.0, bh)) > 0.85 or y2 > (0.62 * img_h):
                    continue
                ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                ix2, iy2 = min(img_w_i, int(x2)), min(img_h_i, int(y2))
                crop = raw[iy1:iy2, ix1:ix2, :3]
                if is_rgb:
                    crop = crop[:, :, ::-1]
                tl_state = classify_traffic_light_hsv(crop)
                if tl_state == 0 and score < 0.78:
                    continue

            h_prior = CLASS_HEIGHT_M[cls_name]
            est_dist = float(np.clip((self.fy * h_prior) / bh, 1.5, 90.0))
            det_tuple = (
                np.array([x1, y1, x2, y2], dtype=np.float32),
                cls_name,
                score,
                est_dist,
                tl_state,
            )
            min_hi = max(self.base_thresh, CLASS_MIN_SCORE[cls_name])
            if score >= min_hi:
                high_dets.append(det_tuple)
            else:
                low_dets.append(det_tuple)

        self._update_tracks(high_dets, low_dets, dt)

        flat_data: List[float] = []
        label_tokens: List[str] = []
        dominant_tl_state = 0
        best_tl_dist = 999.0

        for tr in self.tracks:
            if tr.hits < 2 and tr.score < 0.72:
                continue
            x1, y1, x2, y2 = [float(v) for v in tr.box]
            cls_num = CLASS_ID_MAP[tr.cls_name]
            voted_tl = tr.tl_state
            flat_data.extend(
                [x1, y1, x2, y2, cls_num, float(tr.score), float(tr.dist), float(tr.id), float(voted_tl)]
            )
            if tr.cls_name == "traffic light":
                st_name = TL_STATE_NAMES.get(voted_tl, "OFF")
                label_tokens.append(f"LIGHT[{st_name}]#{tr.id}:{tr.score:.2f}@{tr.dist:.1f}m")
                if (
                    voted_tl != 0
                    and self._is_relevant_tl(tr.box, tr.dist, lane_valid, lane_coeffs)
                    and tr.dist < best_tl_dist
                ):
                    best_tl_dist = tr.dist
                    dominant_tl_state = voted_tl
            else:
                label_tokens.append(f"{tr.cls_name}#{tr.id}:{tr.score:.2f}@{tr.dist:.1f}m")

        ms = (time.perf_counter() - t0) * 1000.0
        self.inf_ms = ms if self.inf_ms == 0.0 else (0.85 * self.inf_ms + 0.15 * ms)
        return flat_data, dominant_tl_state, label_tokens


class RTDetrDetectorNode(Node):
    """Standalone RF-DETR Small ONNX/TRT detector node (uses reusable ObjectDetectorPipeline)."""

    def __init__(self):
        super().__init__("rtdetr_detector_node")
        default_onnx = "~/lka_ws/models/rfdetr_small.onnx"
        self.declare_parameter("onnx_path", default_onnx)
        self.declare_parameter("image_topic", "/carla/hero/rgb_front/image")
        self.declare_parameter("base_thresh", 0.42)
        self.declare_parameter("low_thresh", 0.20)
        self.declare_parameter("fov_deg", 90.0)
        self.declare_parameter("cam_x_offset", 1.6)

        self.pipe = ObjectDetectorPipeline(
            onnx_path=self.get_parameter("onnx_path").get_parameter_value().string_value,
            base_thresh=self.get_parameter("base_thresh").get_parameter_value().double_value,
            low_thresh=self.get_parameter("low_thresh").get_parameter_value().double_value,
            fov_deg=self.get_parameter("fov_deg").get_parameter_value().double_value,
            cam_x_offset=self.get_parameter("cam_x_offset").get_parameter_value().double_value,
        )
        image_topic = self.get_parameter("image_topic").get_parameter_value().string_value

        self.lane_valid = False
        self.lane_coeffs = (0.0, 0.0, 0.0)
        self._last_t = time.monotonic()
        self._busy = False

        self.det_pub = self.create_publisher(Float32MultiArray, "/lka/detected_objects", 10)
        self.tl_pub = self.create_publisher(Int32, "/lka/vision_tl_state", 10)
        self.labels_pub = self.create_publisher(String, "/lka/detected_labels", 10)
        self.create_subscription(LaneState, "/lka/lane_state", self._lane_cb, 1)
        self.create_subscription(Image, image_topic, self._image_cb, 1)
        self.get_logger().info(
            f"RF-DETR Small ({self.pipe.input_size}x{self.pipe.input_size}) active on "
            f"{self.pipe.runner.provider}"
        )

    def _lane_cb(self, msg: LaneState):
        self.lane_valid = bool(msg.valid)
        if msg.valid and len(msg.poly_coeffs) >= 3:
            self.lane_coeffs = (
                float(msg.poly_coeffs[0]),
                float(msg.poly_coeffs[1]),
                float(msg.poly_coeffs[2]),
            )

    def _image_cb(self, msg: Image):
        if self._busy:
            return
        self._busy = True
        try:
            now = time.monotonic()
            dt = max(1e-3, min(0.25, now - self._last_t))
            self._last_t = now

            channels = 4 if msg.encoding in ("bgra8", "rgba8") else 3
            raw = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, channels))
            flat_data, dominant_tl_state, label_tokens = self.pipe.infer(
                raw, msg.encoding, self.lane_valid, self.lane_coeffs, dt
            )

            out_msg = Float32MultiArray()
            out_msg.data = flat_data
            self.det_pub.publish(out_msg)

            tl_msg = Int32()
            tl_msg.data = int(dominant_tl_state)
            self.tl_pub.publish(tl_msg)

            lbl_msg = String()
            lbl_msg.data = f"{self.pipe.inf_ms:.1f}ms | " + (
                ", ".join(label_tokens) if label_tokens else "clear"
            )
            self.labels_pub.publish(lbl_msg)
        finally:
            self._busy = False


def main(args=None):
    rclpy.init(args=args)
    node = RTDetrDetectorNode()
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
