"""RF-DETR Small (512x512) ONNX/TRT detector: ROI TL zoom, class-group ByteTrack, IPM dist, TL CNN hook.

Provides reusable ObjectDetectorPipeline (used by unified_perception_node) and keeps standalone
executable `rtdetr_detector_node` with identical topic contracts (+ `/lka/vision_tl_dist`).
"""

from __future__ import annotations

import math
import os
import time
from collections import Counter, deque
from typing import Callable, Deque, List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from scipy.optimize import linear_sum_assignment
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, Float32MultiArray, Int32, String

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

# Class groups let ByteTrack keep IDs & smooth flickering labels (e.g. car<->truck, bike<->moto)
CLASS_GROUP = {
    "person": "person",
    "bicycle": "two_wheel",
    "motorcycle": "two_wheel",
    "car": "vehicle",
    "bus": "vehicle",
    "truck": "vehicle",
    "traffic light": "tl",
    "stop sign": "stop",
}

GROUNDED_CLASSES = {"person", "bicycle", "motorcycle", "car", "bus", "truck"}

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
    "person": 0.52,
    "bicycle": 0.45,
    "car": 0.45,
    "motorcycle": 0.45,
    "bus": 0.52,
    "truck": 0.52,
    "traffic light": 0.36,
    "stop sign": 0.50,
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


def dedup_cross_class(dets: list, iou_thresh: float = 0.65) -> list:
    """Drop lower-scoring overlapping boxes across classes (e.g. duplicate car+truck queries)."""
    if len(dets) <= 1:
        return dets
    ordered = sorted(dets, key=lambda d: d[2], reverse=True)
    kept = []
    for det in ordered:
        b = det[0]
        if any(
            CLASS_GROUP[det[1]] == CLASS_GROUP[k[1]] and compute_iou(b, k[0]) >= iou_thresh
            for k in kept
        ):
            continue
        kept.append(det)
    return kept


def classify_traffic_light_hsv(bgr_crop: np.ndarray) -> int:
    """Classifies CARLA traffic light (1=GREEN, 2=YELLOW, 3=RED, 0=OFF) via dark-housing bulb contrast."""
    if bgr_crop is None or bgr_crop.size == 0 or bgr_crop.shape[0] < 8 or bgr_crop.shape[1] < 4:
        return 0

    h, w = bgr_crop.shape[:2]
    pad_x = max(1, int(0.12 * w))
    pad_y = max(1, int(0.08 * h))
    roi = bgr_crop[pad_y : max(pad_y + 3, h - pad_y), pad_x : max(pad_x + 3, w - pad_x)]
    if roi.size == 0:
        return 0

    if roi.shape[0] < 36:
        scale = 36.0 / roi.shape[0]
        roi = cv2.resize(
            roi, (max(12, int(roi.shape[1] * scale)), 36), interpolation=cv2.INTER_CUBIC
        )

    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    a = lab[:, :, 1] - 128.0
    b = lab[:, :, 2] - 128.0

    # Baseline housing luminance prevents bright sky/backlit poles from triggering false bulbs
    housing_l = float(np.percentile(L, 35))
    l_lift = np.maximum(0.0, L - max(housing_l + 18.0, 95.0))
    chroma_mask = (np.abs(a) > 9.0) | (b > 11.0)
    active = (l_lift > 0.0) & chroma_mask
    if np.count_nonzero(active) < 4:
        active = L >= max(housing_l + 32.0, 155.0)
    if np.count_nonzero(active) < 3:
        return 0

    rh, rw = roi.shape[:2]
    axis = (
        np.linspace(0.0, 1.0, rh)[:, None]
        if rh >= rw
        else np.linspace(0.0, 1.0, rw)[None, :]
    )
    # Per-third bulb regions (R top, Y middle, G bottom)
    m_red = axis < 0.38
    m_yel = (axis >= 0.30) & (axis <= 0.70)
    m_grn = axis > 0.62

    weight = (np.maximum(l_lift, 0.0) / 160.0 + (L / 255.0) * 0.25) * active.astype(np.float32)
    red_ev = np.maximum(0.0, a - 6.0) * (1.0 + 0.015 * np.maximum(0.0, b))
    yel_ev = np.maximum(0.0, b - 10.0) * np.exp(-((a - 5.0) ** 2) / 280.0)
    grn_ev = np.maximum(0.0, -a - 5.0)

    scores = {
        3: float(np.sum(red_ev * weight * np.where(m_red, 1.6, 0.35))),
        2: float(np.sum(yel_ev * weight * np.where(m_yel, 1.6, 0.35))),
        1: float(np.sum(grn_ev * weight * np.where(m_grn, 1.6, 0.35))),
    }
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_state, best_score = ranked[0]
    second_score = ranked[1][1]
    if best_score < 2.2:
        return 0
    if second_score > 0.5 and (best_score / second_score) < 1.25:
        return 0
    return best_state


class KalmanBoxTrack:
    """8-state constant-velocity KF with class smoothing & sticky TL hysteresis voting."""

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
        self.cls_history: Deque[str] = deque([cls_name], maxlen=7)
        self.cls_name = cls_name
        self.cls_group = CLASS_GROUP[cls_name]
        self.score = float(score)
        self.dist = float(dist)
        self.hits = 1
        self.missed = 0
        self.tl_history: Deque[int] = deque(maxlen=7)
        self._last_valid_tl = 0
        if cls_name == "traffic light":
            iv = int(tl_state)
            self.tl_history.append(iv)
            if iv != 0:
                self._last_valid_tl = iv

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
        recent = list(self.tl_history)[-5:]
        if recent.count(0) >= 4:
            self._last_valid_tl = 0
            return 0
        non_zero = [c for c in recent if c != 0]
        if not non_zero:
            return self._last_valid_tl
        counts = Counter(non_zero)
        # Fail-safe tie-break: RED (3) > YELLOW (2) > GREEN (1)
        winner, cnt = max(counts.items(), key=lambda kv: (kv[1], kv[0]))
        if cnt >= 2 or self._last_valid_tl == 0:
            self._last_valid_tl = int(winner)
        return self._last_valid_tl

    def predict(self, dt: float = 0.05) -> None:
        dt = float(np.clip(dt, 1e-3, 0.25))
        F = np.eye(8, dtype=np.float64)
        for i in range(4):
            F[i, i + 4] = dt
        Q = np.diag([2.0, 2.0, 2.0, 2.0, 12.0, 12.0, 6.0, 6.0]) * dt
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.missed += 1

    def update(
        self, new_box: np.ndarray, cls_name: str, score: float, dist: float, tl_state: int
    ) -> None:
        z = np.array(self._xyxy_to_cxcywh(new_box), dtype=np.float64)
        H = np.zeros((4, 8), dtype=np.float64)
        H[:4, :4] = np.eye(4, dtype=np.float64)
        R = np.diag([4.0, 4.0, 6.0, 6.0])
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ H) @ self.P

        self.cls_history.append(cls_name)
        self.cls_name = Counter(self.cls_history).most_common(1)[0][0]
        self.score = 0.7 * float(score) + 0.3 * self.score
        self.dist = 0.65 * float(dist) + 0.35 * self.dist
        if self.cls_group == "tl":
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
        tgrp = tr.cls_group
        for di, det in enumerate(detections):
            if tgrp != CLASS_GROUP[det[1]]:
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
    """Reusable RF-DETR Small ONNX/TRT detector: optional ROI TL zoom + optional TL CNN hook."""

    def __init__(
        self,
        onnx_path: str = "~/lka_ws/models/rfdetr_small.onnx",
        base_thresh: float = 0.45,
        low_thresh: float = 0.20,
        fov_deg: float = 90.0,
        cam_x_offset: float = 1.6,
        trt_cache_dir: str = "~/lka_ws/models/trt_cache",
        enable_tl_roi_pass: bool = True,
        tl_cnn_onnx_path: str = "~/lka_ws/models/tl_state_cnn.onnx",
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
        self.enable_tl_roi_pass = bool(enable_tl_roi_pass)

        self.runner = create_ort_runner(
            onnx_path=onnx_path,
            gpu_mem_limit_mb=640,
            enable_trt=True,
            trt_cache_dir=trt_cache_dir,
        )
        if len(self.runner.input_shapes[0]) == 4 and isinstance(self.runner.input_shapes[0][2], int):
            self.input_size = int(self.runner.input_shapes[0][2])
        self._input_buf = np.empty((1, 3, self.input_size, self.input_size), dtype=np.float32)

        # Auto-enable tiny TRT CNN TL classifier when weights exist (0=OFF,1=GREEN,2=YELLOW,3=RED)
        self.tl_cnn = None
        self._tl_buf = np.empty((1, 3, 64, 32), dtype=np.float32)
        cnn_path = os.path.expanduser(tl_cnn_onnx_path)
        if os.path.isfile(cnn_path):
            try:
                self.tl_cnn = create_ort_runner(
                    onnx_path=cnn_path,
                    gpu_mem_limit_mb=64,
                    enable_trt=True,
                    trt_cache_dir=trt_cache_dir,
                )
            except Exception:
                self.tl_cnn = None

        self.tracks: List[KalmanBoxTrack] = []
        self.next_track_id = 1
        self.inf_ms = 0.0

    def _classify_tl_crop(self, bgr_crop: np.ndarray) -> int:
        if self.tl_cnn is not None and bgr_crop is not None and bgr_crop.size > 0:
            try:
                preprocess_to_nchw(
                    bgr_crop,
                    self._tl_buf,
                    encoding="bgr8",
                    scale=(1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0),
                    bias=(0.0, 0.0, 0.0),
                )
                logits = self.tl_cnn.run_single(self._tl_buf)[0][0]
                exp_l = np.exp(logits - float(np.max(logits)))
                probs = exp_l / max(float(np.sum(exp_l)), 1e-8)
                pred = int(np.argmax(probs))
                # Reject uncertain banners, signs & back-facing housings (real R/Y/G median=1.00)
                if pred != 0 and float(probs[pred]) < 0.85:
                    return 0
                return pred
            except Exception:
                pass
        return classify_traffic_light_hsv(bgr_crop)

    def _run_model(
        self,
        img: np.ndarray,
        encoding: str,
        x0: float,
        y0: float,
        roi_w: float,
        roi_h: float,
        full_raw: np.ndarray,
        full_w_i: int,
        full_h_i: int,
        only_classes: Optional[set] = None,
        ground_dist_fn: Optional[Callable[[float, float], Optional[float]]] = None,
    ) -> Tuple[list, list]:
        preprocess_to_nchw(img, self._input_buf, encoding=encoding)
        outputs = self.runner.run_single(self._input_buf)
        dets_norm = outputs[0][0]
        logits = outputs[1][0]

        cls_ids = np.argmax(logits, axis=-1)
        row_idx = np.arange(logits.shape[0])
        best_logits = logits[row_idx, cls_ids]
        keep = np.nonzero(_VALID_CLS_LUT[cls_ids] & (best_logits >= self.low_logit_thresh))[0]

        high_dets, low_dets = [], []
        is_rgb = encoding in ("rgb8", "rgba8")

        for qi in keep:
            cls_name = COCO91_TO_NAME[int(cls_ids[qi])]
            if only_classes is not None and cls_name not in only_classes:
                continue
            lg = float(np.clip(best_logits[qi], -20.0, 20.0))
            score = 1.0 / (1.0 + math.exp(-lg))

            cx_n, cy_n, bw_n, bh_n = [float(v) for v in dets_norm[qi]]
            x1 = x0 + (cx_n - 0.5 * bw_n) * roi_w
            y1 = y0 + (cy_n - 0.5 * bh_n) * roi_h
            x2 = x0 + (cx_n + 0.5 * bw_n) * roi_w
            y2 = y0 + (cy_n + 0.5 * bh_n) * roi_h
            bw, bh = x2 - x1, y2 - y1
            if bw < 6.0 or bh < 10.0:
                continue

            tl_state = 0
            if cls_name == "person" and (bh / max(1.0, bw)) < 1.10:
                continue
            if cls_name == "traffic light":
                if (bw / max(1.0, bh)) > 0.90 or y2 > (0.62 * float(full_h_i)):
                    continue
                ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                ix2, iy2 = min(full_w_i, int(x2)), min(full_h_i, int(y2))
                crop = full_raw[iy1:iy2, ix1:ix2, :3]
                if is_rgb:
                    crop = crop[:, :, ::-1]
                tl_state = self._classify_tl_crop(crop)
                if tl_state == 0 and score < 0.85:
                    continue

            est_dist = None
            if cls_name in GROUNDED_CLASSES and ground_dist_fn is not None:
                est_dist = ground_dist_fn(0.5 * (x1 + x2), y2)
            if est_dist is None:
                h_prior = CLASS_HEIGHT_M[cls_name]
                est_dist = float(np.clip((self.fy * h_prior) / bh, 1.5, 90.0))

            det_tuple = (
                np.array([x1, y1, x2, y2], dtype=np.float32),
                cls_name,
                score,
                float(est_dist),
                tl_state,
            )
            min_hi = max(self.base_thresh, CLASS_MIN_SCORE[cls_name])
            if score >= min_hi:
                high_dets.append(det_tuple)
            else:
                low_dets.append(det_tuple)

        return high_dets, low_dets

    def _update_tracks(self, high_dets: list, low_dets: list, dt: float) -> None:
        for tr in self.tracks:
            tr.predict(dt)

        matches_hi, unm_t, unm_hi = _associate_iou(self.tracks, high_dets, min_iou=0.25)
        for ti, di in matches_hi:
            box, cls_name, score, dist, tl_state = high_dets[di]
            self.tracks[ti].update(box, cls_name, score, dist, tl_state)

        rem_tracks = [self.tracks[i] for i in unm_t]
        matches_lo, _, _ = _associate_iou(rem_tracks, low_dets, min_iou=0.15)
        for rti, di in matches_lo:
            box, cls_name, score, dist, tl_state = low_dets[di]
            rem_tracks[rti].update(box, cls_name, score, dist, tl_state)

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
        if not (3.0 <= dist <= 50.0):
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
        # Tighter ±3.0m corridor avoids grabbing adjacent-lane / side-street lights
        return abs(y_base - y_lane) <= 3.0

    def infer(
        self,
        raw: np.ndarray,
        encoding: str,
        lane_valid: bool,
        lane_coeffs: Tuple[float, float, float],
        dt: float,
        ground_dist_fn: Optional[Callable[[float, float], Optional[float]]] = None,
    ) -> Tuple[List[float], int, float, List[str]]:
        t0 = time.perf_counter()
        img_h_i, img_w_i = raw.shape[:2]

        high_dets, low_dets = self._run_model(
            raw,
            encoding,
            0.0,
            0.0,
            float(img_w_i),
            float(img_h_i),
            raw,
            img_w_i,
            img_h_i,
            ground_dist_fn=ground_dist_fn,
        )

        # Step 2: Upper-center ROI zoom pass reuses the exact same TRT engine (0 extra VRAM)
        if self.enable_tl_roi_pass and img_w_i >= 640 and img_h_i >= 360:
            rx1 = int(0.20 * img_w_i)
            rx2 = int(0.80 * img_w_i)
            ry1 = 0
            ry2 = int(0.55 * img_h_i)
            roi_view = raw[ry1:ry2, rx1:rx2]
            roi_hi, roi_lo = self._run_model(
                roi_view,
                encoding,
                float(rx1),
                float(ry1),
                float(rx2 - rx1),
                float(ry2 - ry1),
                raw,
                img_w_i,
                img_h_i,
                only_classes={"traffic light", "stop sign"},
                ground_dist_fn=ground_dist_fn,
            )
            high_dets.extend(roi_hi)
            low_dets.extend(roi_lo)

        # Deduplicate overlapping boxes (including ROI vs full-frame TL matches & car/truck conflicts)
        high_dets = dedup_cross_class(high_dets, iou_thresh=0.45)
        low_dets = dedup_cross_class(low_dets, iou_thresh=0.45)

        self._update_tracks(high_dets, low_dets, dt)

        flat_data: List[float] = []
        label_tokens: List[str] = []
        dominant_tl_state = 0
        best_tl_dist = 99.0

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
                    best_tl_dist = float(tr.dist)
                    dominant_tl_state = voted_tl
            else:
                label_tokens.append(f"{tr.cls_name}#{tr.id}:{tr.score:.2f}@{tr.dist:.1f}m")

        ms = (time.perf_counter() - t0) * 1000.0
        self.inf_ms = ms if self.inf_ms == 0.0 else (0.85 * self.inf_ms + 0.15 * ms)
        return flat_data, dominant_tl_state, best_tl_dist, label_tokens


class RTDetrDetectorNode(Node):
    """Standalone RF-DETR Small ONNX/TRT detector node (uses reusable ObjectDetectorPipeline)."""

    def __init__(self):
        super().__init__("rtdetr_detector_node")
        self.declare_parameter("onnx_path", "~/lka_ws/models/rfdetr_small.onnx")
        self.declare_parameter("image_topic", "/carla/hero/rgb_front/image")
        self.declare_parameter("base_thresh", 0.45)
        self.declare_parameter("low_thresh", 0.20)
        self.declare_parameter("fov_deg", 90.0)
        self.declare_parameter("cam_x_offset", 1.6)
        self.declare_parameter("enable_tl_roi_pass", True)

        self.pipe = ObjectDetectorPipeline(
            onnx_path=self.get_parameter("onnx_path").get_parameter_value().string_value,
            base_thresh=self.get_parameter("base_thresh").get_parameter_value().double_value,
            low_thresh=self.get_parameter("low_thresh").get_parameter_value().double_value,
            fov_deg=self.get_parameter("fov_deg").get_parameter_value().double_value,
            cam_x_offset=self.get_parameter("cam_x_offset").get_parameter_value().double_value,
            enable_tl_roi_pass=self.get_parameter("enable_tl_roi_pass")
            .get_parameter_value()
            .bool_value,
        )
        image_topic = self.get_parameter("image_topic").get_parameter_value().string_value

        self.lane_valid = False
        self.lane_coeffs = (0.0, 0.0, 0.0)
        self._last_t = time.monotonic()
        self._busy = False

        self.det_pub = self.create_publisher(Float32MultiArray, "/lka/detected_objects", 10)
        self.tl_pub = self.create_publisher(Int32, "/lka/vision_tl_state", 10)
        self.tl_dist_pub = self.create_publisher(Float32, "/lka/vision_tl_dist", 10)
        self.labels_pub = self.create_publisher(String, "/lka/detected_labels", 10)
        self.create_subscription(LaneState, "/lka/lane_state", self._lane_cb, 1)
        self.create_subscription(Image, image_topic, self._image_cb, 1)
        tl_backend = "CNN" if self.pipe.tl_cnn is not None else "LAB"
        self.get_logger().info(
            f"RF-DETR Small ({self.pipe.input_size}x{self.pipe.input_size}, "
            f"ROI={self.pipe.enable_tl_roi_pass}, TL={tl_backend}) on {self.pipe.runner.provider}"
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
            flat_data, dominant_tl_state, best_tl_dist, label_tokens = self.pipe.infer(
                raw, msg.encoding, self.lane_valid, self.lane_coeffs, dt
            )

            out_msg = Float32MultiArray()
            out_msg.data = flat_data
            self.det_pub.publish(out_msg)

            tl_msg = Int32()
            tl_msg.data = int(dominant_tl_state)
            self.tl_pub.publish(tl_msg)

            tld_msg = Float32()
            tld_msg.data = float(best_tl_dist)
            self.tl_dist_pub.publish(tld_msg)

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
