import os, glob, time, cv2, numpy as np, onnxruntime as ort, rclpy
if hasattr(ort, "preload_dlls"): ort.preload_dlls()
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, Int32, String
from lka_msgs.msg import LaneState, AebCommand
from lka_perception.ipm_poly_bridge import IpmPolynomialBridge

AEB_STATE_NAMES = {0: 'NORMAL', 1: 'PRE_BRAKE', 2: 'FULL_AEB', 3: 'HOLD'}
COCO_ID_TO_NAME = {0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck', 9: 'traffic light', 11: 'stop sign'}
CLASS_HEIGHT_M = {'person': 1.70, 'bicycle': 1.40, 'car': 1.50, 'motorcycle': 1.45, 'bus': 3.10, 'truck': 2.80, 'traffic light': 0.85, 'stop sign': 0.75}
CLASS_ID_MAP = {'person': 1.0, 'bicycle': 2.0, 'car': 3.0, 'motorcycle': 4.0, 'bus': 5.0, 'truck': 6.0, 'traffic light': 7.0, 'stop sign': 8.0}
CLASS_MIN_SCORE = {'person': 0.65, 'bicycle': 0.58, 'car': 0.54, 'motorcycle': 0.58, 'bus': 0.60, 'truck': 0.60, 'traffic light': 0.50, 'stop sign': 0.62}
ID_TO_CLASS = {1: ('PED', (0, 200, 255)), 2: ('BIKE', (255, 190, 0)), 3: ('CAR', (60, 220, 80)), 4: ('MOTO', (255, 120, 40)), 5: ('BUS', (220, 70, 220)), 6: ('TRUCK', (0, 130, 255)), 7: ('LIGHT', (200, 200, 200)), 8: ('STOP', (40, 40, 240))}
TL_STATE_STYLE = {0: ('LIGHT:OFF', (180, 180, 180)), 1: ('LIGHT:GREEN', (40, 235, 60)), 2: ('LIGHT:YELLOW', (0, 230, 255)), 3: ('LIGHT:RED', (30, 30, 255))}
TL_STATE_NAMES = {0: 'OFF', 1: 'GREEN', 2: 'YELLOW', 3: 'RED'}

def compute_iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    return inter / (max(1.0, (a[2] - a[0]) * (a[3] - a[1])) + max(1.0, (b[2] - b[0]) * (b[3] - b[1])) - inter)

def classify_traffic_light_lab(bgr_crop: np.ndarray) -> int:
    if bgr_crop is None or bgr_crop.size == 0 or bgr_crop.shape[0] < 8 or bgr_crop.shape[1] < 4:
        return 0
    h, w = bgr_crop.shape[:2]
    px, py = max(1, int(0.10 * w)), max(1, int(0.06 * h))
    roi = bgr_crop[py:max(py + 3, h - py), px:max(px + 3, w - px)]
    if roi.shape[0] < 36:
        roi = cv2.resize(roi, (max(12, int(roi.shape[1] * 36.0 / roi.shape[0])), 36), interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[:, :, 0], lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0
    active = (L >= np.percentile(L, 72)) & ((np.abs(a) > 8.0) | (b > 10.0))
    if np.count_nonzero(active) < 4:
        active = L >= 150.0
    if np.count_nonzero(active) < 3:
        return 0
    rh, rw = roi.shape[:2]
    axis = np.linspace(0.0, 1.0, rh)[:, None] if rh >= rw else np.linspace(0.0, 1.0, rw)[None, :]
    wt = (L / 255.0) * active.astype(np.float32)
    red_s = float(np.sum(np.maximum(0.0, a - 4.0) * (1.0 + 0.015 * np.maximum(0.0, b)) * wt * np.where(axis < 0.42, 1.45, 0.55)))
    yel_s = float(np.sum(np.maximum(0.0, b - 8.0) * np.exp(-((a - 6.0) ** 2) / 320.0) * wt * np.where((axis >= 0.28) & (axis <= 0.72), 1.45, 0.55)))
    grn_s = float(np.sum(np.maximum(0.0, -a - 3.0) * wt * np.where(axis > 0.55, 1.45, 0.55)))
    scores = {3: red_s, 2: yel_s, 1: grn_s}
    best = max(scores, key=scores.get)
    return best if scores[best] >= 2.0 else 0

class TrackedObject:
    def __init__(self, tid: int, box: np.ndarray, cls_name: str, score: float, dist: float, tl_state: int = 0):
        self.id, self.box, self.vel = tid, box.astype(np.float32), np.zeros(4, dtype=np.float32)
        self.cls_name, self.score, self.dist, self.tl_state, self.hits, self.missed = cls_name, score, dist, tl_state, 1, 0

    def predict(self):
        self.box += self.vel
        self.missed += 1

    def update(self, new_box: np.ndarray, score: float, dist: float, tl_state: int):
        self.vel = 0.5 * self.vel + 0.5 * (new_box - self.box)
        self.box = 0.65 * new_box + 0.35 * self.box
        self.score, self.dist = 0.7 * score + 0.3 * self.score, 0.7 * dist + 0.3 * self.dist
        if tl_state != 0:
            self.tl_state = tl_state
        self.hits += 1
        self.missed = 0

class UnifiedPerceptionNode(Node):
    def __init__(self):
        super().__init__('unified_perception_node')
        self.declare_parameter('ufld_onnx', os.path.expanduser('~/lka_ws/models/ufld_r34.onnx'))
        self.declare_parameter('det_onnx', os.path.expanduser('~/lka_ws/models/rtdetr_r50.onnx'))
        self.declare_parameter('image_topic', '/carla/hero/rgb_front/image')
        self.declare_parameter('ema_alpha', 0.45)
        self.declare_parameter('half_lane_width_m', 1.75)
        self.declare_parameter('corridor_half_width_m', 1.00)
        self.declare_parameter('use_tensorrt', False)
        ufld_path = self.get_parameter('ufld_onnx').get_parameter_value().string_value
        det_path = self.get_parameter('det_onnx').get_parameter_value().string_value
        image_topic = self.get_parameter('image_topic').get_parameter_value().string_value
        ema_alpha = self.get_parameter('ema_alpha').get_parameter_value().double_value
        half_width = self.get_parameter('half_lane_width_m').get_parameter_value().double_value
        self.corridor_hw = self.get_parameter('corridor_half_width_m').get_parameter_value().double_value
        use_trt = self.get_parameter('use_tensorrt').get_parameter_value().bool_value

        cache_dir = os.path.expanduser('~/lka_ws/models/trt_cache')
        os.makedirs(cache_dir, exist_ok=True)
        avail = ort.get_available_providers()
        providers = []
        if use_trt and 'TensorrtExecutionProvider' in avail:
            providers.append(('TensorrtExecutionProvider', {'trt_fp16_enable': True, 'trt_engine_cache_enable': True, 'trt_engine_cache_path': cache_dir, 'trt_max_workspace_size': 1073741824}))
        if 'CUDAExecutionProvider' in avail:
            providers.append(('CUDAExecutionProvider', {'gpu_mem_limit': 2147483648}))
        providers.append('CPUExecutionProvider')

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.ufld_sess = ort.InferenceSession(ufld_path, sess_options=opts, providers=providers)
        self.det_sess = ort.InferenceSession(det_path, sess_options=opts, providers=providers)
        self.ufld_in, self.det_in = self.ufld_sess.get_inputs()[0].name, self.det_sess.get_inputs()[0].name
        self.get_logger().info(f'ORT ready | UFLD={self.ufld_sess.get_providers()[0]} | DETR={self.det_sess.get_providers()[0]}')
        self.griding_num, self.num_rows = 100, 56
        self.row_anchors_720 = np.linspace(160.0, 710.0, self.num_rows)
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.fy = 1280.0 / (2.0 * np.tan(np.radians(90.0) / 2.0))
        self.bridge = IpmPolynomialBridge(img_w=1280, img_h=720, fov_deg=90.0, cam_x=1.6, cam_z=1.5, cam_pitch_deg=0.0, min_x_m=4.5, max_x_m=18.0, half_lane_width_m=half_width, ema_alpha=ema_alpha)

        self.latest_aeb, self.radar_pts = AebCommand(), np.empty((0, 4), dtype=np.float32)
        self.junc_guidance, self.junc_status = [0.0] * 8, ''
        self.lc_active, self.lc_dir, self.lc_lat_offset, self.lc_head_offset = False, 0.0, 0.0, 0.0
        self.lc_switch_seq, self.lc_fallback_cte, self.lc_fallback_psi, self.lc_status_text = 0, 0.0, 0.0, 'LKA CRUISE'
        self.tracks, self.next_track_id, self._inf_ms = [], 1, 0.0

        self.lane_pub = self.create_publisher(LaneState, '/lka/lane_state', 10)
        self.adj_pub = self.create_publisher(Float32MultiArray, '/lka/adjacent_lanes', 10)
        self.det_pub = self.create_publisher(Float32MultiArray, '/lka/detected_objects', 10)
        self.tl_pub = self.create_publisher(Int32, '/lka/vision_tl_state', 10)
        self.labels_pub = self.create_publisher(String, '/lka/detected_labels', 10)
        self.debug_pub = self.create_publisher(Image, '/lka/debug_lane_image', 1)

        self.create_subscription(Image, image_topic, self._image_cb, 1)
        self.create_subscription(AebCommand, '/lka/aeb_cmd', self._aeb_cb, 1)
        self.create_subscription(Float32MultiArray, '/lka/radar_debug_points', self._radar_dbg_cb, 1)
        self.create_subscription(Float32MultiArray, '/lka/lane_change_cmd', self._lc_cmd_cb, 10)
        self.create_subscription(String, '/lka/lane_change_status', self._lc_status_cb, 10)
        self.create_subscription(Float32MultiArray, '/lka/junction_guidance', self._junc_cb, 10)
        self.create_subscription(String, '/lka/junction_status', self._junc_st_cb, 10)

    def _junc_cb(self, msg: Float32MultiArray):
        if len(msg.data) >= 8: self.junc_guidance = [float(v) for v in msg.data[:8]]
    def _junc_st_cb(self, msg: String): self.junc_status = msg.data
    def _aeb_cb(self, msg: AebCommand): self.latest_aeb = msg
    def _radar_dbg_cb(self, msg: Float32MultiArray):
        self.radar_pts = np.array(msg.data, dtype=np.float32).reshape((-1, 4)) if len(msg.data) >= 4 else np.empty((0, 4), dtype=np.float32)
    def _lc_status_cb(self, msg: String): self.lc_status_text = msg.data
    def _lc_cmd_cb(self, msg: Float32MultiArray):
        if len(msg.data) >= 9:
            self.lc_active, self.lc_dir, self.lc_lat_offset, self.lc_head_offset = msg.data[0] > 0.5, float(msg.data[1]), float(msg.data[2]), float(msg.data[3])
            seq = int(round(msg.data[6]))
            if seq != self.lc_switch_seq:
                self.lc_switch_seq = seq
                self.bridge.smoothed_coeffs = self.bridge.prev_left_y8 = self.bridge.prev_right_y8 = None
            self.lc_fallback_cte, self.lc_fallback_psi = float(msg.data[7]), float(msg.data[8])

    def _decode_lanes(self, out: np.ndarray):
        logits = out[:-1, :, :] - np.max(out[:-1, :, :], axis=0, keepdims=True)
        exp_l = np.exp(logits)
        prob = exp_l / np.sum(exp_l, axis=0, keepdims=True)
        loc = np.sum(prob * (np.arange(self.griding_num, dtype=np.float32)[:, None, None] + 1.0), axis=0)
        argmax = np.argmax(out, axis=0)
        col_w, scale_x, lanes_uv = 800.0 / (self.griding_num - 1), 1280.0 / 800.0, []
        for li in range(4):
            pts = [((loc[ri, li] * col_w - 1.0) * scale_x, self.row_anchors_720[ri]) for ri in range(self.num_rows) if argmax[ri, li] != self.griding_num] if np.sum(argmax[:, li] != self.griding_num) > 4 else []
            lanes_uv.append(np.array(pts, dtype=np.float32) if pts else np.empty((0, 2), dtype=np.float32))
        return lanes_uv

    def _decode_rtdetr(self, logits: np.ndarray, boxes: np.ndarray, bgr: np.ndarray):
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        cls_ids = np.argmax(probs, axis=-1)
        scores = probs[np.arange(len(probs)), cls_ids]
        img_h, img_w = bgr.shape[:2]
        dets = []
        for (cx, cy, w, h), score, cid in zip(boxes, scores, cls_ids):
            cls_name = COCO_ID_TO_NAME.get(int(cid))
            if cls_name is None or float(score) < CLASS_MIN_SCORE[cls_name]: continue
            x1, y1, x2, y2 = float((cx - 0.5 * w) * img_w), float((cy - 0.5 * h) * img_h), float((cx + 0.5 * w) * img_w), float((cy + 0.5 * h) * img_h)
            bw, bh = x2 - x1, y2 - y1
            if bw < 7.0 or bh < 12.0: continue
            tl_state = 0
            if cls_name == 'person' and (bh / max(1.0, bw)) < 1.15: continue
            elif cls_name == 'traffic light':
                if (bw / max(1.0, bh)) > 0.85 or y2 > (0.62 * img_h): continue
                tl_state = classify_traffic_light_lab(bgr[max(0, int(y1)):min(img_h, int(y2)), max(0, int(x1)):min(img_w, int(x2))])
                if tl_state == 0 and float(score) < 0.80: continue
            est_dist = float(np.clip((self.fy * CLASS_HEIGHT_M[cls_name]) / bh, 1.5, 90.0))
            dets.append((np.array([x1, y1, x2, y2], dtype=np.float32), cls_name, float(score), est_dist, tl_state))

        for tr in self.tracks: tr.predict()
        matched_t, matched_d, pairs = set(), set(), []
        for ti, tr in enumerate(self.tracks):
            for di, det in enumerate(dets):
                if tr.cls_name == det[1] and compute_iou(tr.box, det[0]) >= 0.28:
                    pairs.append((compute_iou(tr.box, det[0]), ti, di))
        pairs.sort(key=lambda x: x[0], reverse=True)
        for _, ti, di in pairs:
            if ti not in matched_t and di not in matched_d:
                matched_t.add(ti); matched_d.add(di)
                self.tracks[ti].update(dets[di][0], dets[di][2], dets[di][3], dets[di][4])
        for di, d in enumerate(dets):
            if di not in matched_d:
                self.tracks.append(TrackedObject(self.next_track_id, d[0], d[1], d[2], d[3], d[4]))
                self.next_track_id += 1
        self.tracks = [tr for tr in self.tracks if tr.missed <= 4]

        flat, tokens, dom_tl, best_tl_s = [], [], 0, 0.0
        for tr in self.tracks:
            if tr.hits < 2 and tr.score < 0.72 and not (tr.cls_name == 'traffic light' and tr.tl_state != 0): continue
            x1, y1, x2, y2 = [float(v) for v in tr.box]
            flat.extend([x1, y1, x2, y2, CLASS_ID_MAP[tr.cls_name], float(tr.score), float(tr.dist), float(tr.id), float(tr.tl_state)])
            if tr.cls_name == 'traffic light':
                tokens.append(f'LIGHT[{TL_STATE_NAMES[tr.tl_state]}]#{tr.id}:{tr.score:.2f}@{tr.dist:.1f}m')
                if tr.tl_state != 0 and tr.score > best_tl_s: best_tl_s, dom_tl = tr.score, tr.tl_state
            else:
                tokens.append(f'{tr.cls_name}#{tr.id}:{tr.score:.2f}@{tr.dist:.1f}m')
        return flat, tokens, dom_tl

    def _project_3d_points(self, xyz: np.ndarray) -> np.ndarray:
        if xyz is None or len(xyz) == 0: return np.empty((0, 2), dtype=np.int32)
        z_fwd = xyz[:, 0] - self.bridge.cam_x
        valid = z_fwd > 0.5
        return np.column_stack((self.bridge.cx + self.bridge.fx * (-xyz[valid, 1] / z_fwd[valid]), self.bridge.cy + self.bridge.fy * ((self.bridge.cam_z - xyz[valid, 2]) / z_fwd[valid]))).astype(np.int32)

    def _image_cb(self, msg: Image):
        t0 = time.perf_counter()
        ch = 4 if msg.encoding == 'bgra8' else 3
        bgr = np.ascontiguousarray(np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, ch))[:, :, :3])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        ufld_in = ((cv2.resize(rgb, (800, 288)).astype(np.float32) / 255.0 - self.mean) / self.std).transpose(2, 0, 1)[None]
        ufld_logits = self.ufld_sess.run(None, {self.ufld_in: np.ascontiguousarray(ufld_in)})[0][0]
        det_in = (cv2.resize(rgb, (640, 640)).astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        det_outs = self.det_sess.run(None, {self.det_in: np.ascontiguousarray(det_in)})
        det_logits, det_boxes = det_outs[0], det_outs[1]
        self._inf_ms = 0.85 * self._inf_ms + 0.15 * ((time.perf_counter() - t0) * 1000.0)

        lanes_uv = self._decode_lanes(ufld_logits)
        valid, coeffs = self.bridge.fit_centerline(lanes_uv[1], lanes_uv[2], lane_changing=self.lc_active)
        l_val, l_off, r_val, r_off = self.bridge.detect_adjacent_lanes(lanes_uv[0], lanes_uv[3], coeffs if valid else None)
        self.adj_pub.publish(Float32MultiArray(data=[l_val, l_off, r_val, r_off]))

        state_msg = LaneState(header=msg.header)
        state_msg.header.frame_id = 'base_link'
        in_junc = self.junc_guidance[0] > 0.5
        if in_junc:
            state_msg.valid, state_msg.poly_coeffs = True, [self.junc_guidance[1], self.junc_guidance[2], self.junc_guidance[3]]
            state_msg.cross_track_error, state_msg.heading_error, state_msg.curvature = float(self.junc_guidance[4]), float(self.junc_guidance[5]), float(self.junc_guidance[6])
        elif valid and coeffs is not None:
            state_msg.valid = True
            e_fa, psi_e, kappa = self.bridge.compute_stanley_errors(coeffs, lat_offset=self.lc_lat_offset, heading_offset=self.lc_head_offset)
            state_msg.cross_track_error, state_msg.heading_error, state_msg.curvature = float(e_fa), float(psi_e), kappa
            state_msg.poly_coeffs = [float(coeffs[0]), float(coeffs[1]), float(coeffs[2])]
        elif self.lc_active:
            state_msg.valid, state_msg.cross_track_error, state_msg.heading_error, state_msg.curvature = True, float(self.lc_fallback_cte), float(self.lc_fallback_psi), 0.0
            state_msg.poly_coeffs = [float(self.lc_fallback_cte - self.lc_lat_offset), 0.0, 0.0]
        else:
            state_msg.valid = False
        self.lane_pub.publish(state_msg)

        flat_dets, label_tokens, dom_tl = self._decode_rtdetr(det_logits[0], det_boxes[0], bgr)
        self.det_pub.publish(Float32MultiArray(data=flat_dets))
        self.tl_pub.publish(Int32(data=int(dom_tl)))
        self.labels_pub.publish(String(data=f'ORT {self._inf_ms:.1f}ms | ' + (', '.join(label_tokens) if label_tokens else 'clear')))

        if self.debug_pub.get_subscription_count() > 0:
            vis = bgr.copy()
            for u, v in lanes_uv[0]: cv2.circle(vis, (int(u), int(v)), 3, (255, 200, 120), -1)
            for u, v in lanes_uv[3]: cv2.circle(vis, (int(u), int(v)), 3, (180, 140, 255), -1)
            for u, v in lanes_uv[1]: cv2.circle(vis, (int(u), int(v)), 5, (255, 120, 0), -1)
            for u, v in lanes_uv[2]: cv2.circle(vis, (int(u), int(v)), 5, (0, 80, 255), -1)
            banner = self.junc_status if self.junc_status else self.lc_status_text
            if state_msg.valid:
                c0, c1, c2 = state_msg.poly_coeffs
                xs = np.linspace(4.5, 28.0, 32)
                blend = np.clip((xs - 3.0) / 14.0, 0.35, 1.0) if (self.lc_active and not in_junc) else 1.0
                ys = (c0 + (0.0 if in_junc else self.lc_lat_offset * blend)) + c1 * xs + c2 * (xs ** 2)
                c_uv = self.bridge.base_link_to_pixels(np.column_stack((xs, ys)))
                l_uv = self.bridge.base_link_to_pixels(np.column_stack((xs, ys + self.corridor_hw)))
                r_uv = self.bridge.base_link_to_pixels(np.column_stack((xs, ys - self.corridor_hw)))
                if len(l_uv) >= 2: cv2.polylines(vis, [l_uv.reshape(-1, 1, 2)], False, (255, 220, 0), 2)
                if len(r_uv) >= 2: cv2.polylines(vis, [r_uv.reshape(-1, 1, 2)], False, (255, 220, 0), 2)
                if len(c_uv) >= 2:
                    cv2.polylines(vis, [c_uv.reshape(-1, 1, 2)], False, (255, 140, 255) if in_junc else ((255, 180, 0) if self.lc_active else (0, 255, 100)), 3)
                lka_hud = f'ORT-TRT ({self._inf_ms:.1f}ms | {"JUNC" if in_junc else ("ODOM" if not valid else "VIS")}) | e_fa={state_msg.cross_track_error:+.2f}m | {banner}'
            else:
                lka_hud = f'ORT-TRT ({self._inf_ms:.1f}ms) | NO LANES | {banner}'

            if len(self.radar_pts) > 0:
                for (u, v), flag in zip(self._project_3d_points(self.radar_pts[:, :3]), self.radar_pts[:, 3]):
                    if 0 <= u < 1280 and 0 <= v < 720:
                        cv2.circle(vis, (int(u), int(v)), 7 if flag > 0.5 else 4, (0, 0, 255) if flag > 0.5 else (170, 170, 170), -1)

            if len(flat_dets) >= 9:
                for x1, y1, x2, y2, cls_id, score, est_dist, trk_id, tl_state in np.array(flat_dets, dtype=np.float32).reshape((-1, 9)):
                    cid = int(round(cls_id))
                    lbl, color = TL_STATE_STYLE.get(int(round(tl_state)), ('LIGHT:OFF', (180, 180, 180))) if cid == 7 else ID_TO_CLASS.get(cid, ('OBJ', (0, 230, 180)))
                    p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
                    cv2.rectangle(vis, p1, p2, color, 2)
                    tag = f'{lbl} #{int(trk_id)} {score:.2f} {est_dist:.0f}m'
                    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
                    ty = max(th + 6, p1[1])
                    cv2.rectangle(vis, (p1[0], ty - th - 6), (p1[0] + tw + 6, ty), color, -1)
                    cv2.putText(vis, tag, (p1[0] + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (15, 15, 15), 2)

            aeb = self.latest_aeb
            aeb_color = (0, 0, 255) if (aeb.active and aeb.state >= 2) else ((0, 165, 255) if aeb.active else (0, 255, 120))
            aeb_hud = f'AEB: {AEB_STATE_NAMES.get(int(aeb.state), "NORMAL")} | gap={aeb.obstacle_distance:.1f}m | v_rel={aeb.relative_speed:.1f}m/s | brk={aeb.brake*100:.0f}%' if aeb.active else 'AEB: NORMAL | CORRIDOR CLEAR'
            cv2.putText(vis, lka_hud, (18, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (0, 255, 120), 2)
            cv2.putText(vis, aeb_hud, (18, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.78, aeb_color, 2)
            dbg = Image(header=msg.header, height=vis.shape[0], width=vis.shape[1], encoding='bgr8', is_bigendian=0, step=vis.strides[0])
            dbg._data = memoryview(vis.ravel())
            self.debug_pub.publish(dbg)

def main(args=None):
    rclpy.init(args=args)
    node = UnifiedPerceptionNode()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__ == '__main__': main()
