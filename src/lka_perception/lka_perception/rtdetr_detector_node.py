import time
import cv2
import numpy as np
import torch
from PIL import Image as PilImage
from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, Int32, String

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
    "person": 0.68,
    "bicycle": 0.60,
    "car": 0.56,
    "motorcycle": 0.60,
    "bus": 0.64,
    "truck": 0.64,
    "traffic light": 0.48,
    "stop sign": 0.65,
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
    return inter / (area_a + area_b - inter)


def classify_traffic_light_hsv(bgr_crop: np.ndarray) -> int:
    """Classifies CARLA traffic light state (1=GREEN, 2=YELLOW, 3=RED, 0=OFF) via CIE-LAB."""
    if bgr_crop is None or bgr_crop.size == 0 or bgr_crop.shape[0] < 8 or bgr_crop.shape[1] < 4:
        return 0

    h, w = bgr_crop.shape[:2]
    pad_x = max(1, int(0.10 * w))
    pad_y = max(1, int(0.06 * h))
    roi = bgr_crop[pad_y : max(pad_y + 3, h - pad_y), pad_x : max(pad_x + 3, w - pad_x)]

    # Upscale tiny distant crops so the bloom ring around the bulb center has enough pixels
    if roi.shape[0] < 36:
        scale = 36.0 / roi.shape[0]
        roi = cv2.resize(
            roi, (max(12, int(roi.shape[1] * scale)), 36), interpolation=cv2.INTER_CUBIC
        )

    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]  # Lightness [0..255]
    a = lab[:, :, 1] - 128.0  # Green (-128) <---> Red (+127)
    b = lab[:, :, 2] - 128.0  # Blue  (-128) <---> Yellow (+127)

    # Emissive CARLA bulbs clip to white at center (high L) with colored bloom (high |a|/+b)
    bright_mask = L >= np.percentile(L, 72)
    chroma_mask = (np.abs(a) > 8.0) | (b > 10.0)
    active_mask = bright_mask & chroma_mask
    if np.count_nonzero(active_mask) < 4:
        active_mask = L >= 150.0
    if np.count_nonzero(active_mask) < 3:
        return 0

    rh, rw = roi.shape[:2]
    if rh >= rw:
        # Vertical housing: Top = Red, Middle = Yellow, Bottom = Green
        y_norm = np.linspace(0.0, 1.0, rh)[:, None]
        w_red_pos = np.where(y_norm < 0.42, 1.45, 0.55)
        w_yel_pos = np.where((y_norm >= 0.28) & (y_norm <= 0.72), 1.45, 0.55)
        w_grn_pos = np.where(y_norm > 0.55, 1.45, 0.55)
    else:
        # Horizontal housing: Left = Red, Middle = Yellow, Right = Green
        x_norm = np.linspace(0.0, 1.0, rw)[None, :]
        w_red_pos = np.where(x_norm < 0.42, 1.45, 0.55)
        w_yel_pos = np.where((x_norm >= 0.28) & (x_norm <= 0.72), 1.45, 0.55)
        w_grn_pos = np.where(x_norm > 0.55, 1.45, 0.55)

    weight = (L / 255.0) * active_mask.astype(np.float32)

    # CIE-LAB opponent color evidence:
    # Red: strong +a* with moderate +b*
    red_ev = np.maximum(0.0, a - 4.0) * (1.0 + 0.015 * np.maximum(0.0, b))
    # Yellow/Amber: high +b* with balanced/mild +a*
    yel_ev = np.maximum(0.0, b - 8.0) * np.exp(-((a - 6.0) ** 2) / 320.0)
    # Green/Cyan-Green: negative a* (CARLA green LEDs lean slightly cyan-green in LAB)
    grn_ev = np.maximum(0.0, -a - 3.0)

    red_score = float(np.sum(red_ev * weight * w_red_pos))
    yel_score = float(np.sum(yel_ev * weight * w_yel_pos))
    grn_score = float(np.sum(grn_ev * weight * w_grn_pos))

    scores = {3: red_score, 2: yel_score, 1: grn_score}
    best_state = max(scores, key=scores.get)
    if scores[best_state] < 2.0:
        return 0
    return best_state


class TrackedObject:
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
        self.box = box.astype(np.float32)
        self.vel = np.zeros(4, dtype=np.float32)
        self.cls_name = cls_name
        self.score = score
        self.dist = dist
        self.tl_state = tl_state
        self.hits = 1
        self.missed = 0

    def predict(self):
        self.box = self.box + self.vel
        self.missed += 1

    def update(
        self, new_box: np.ndarray, score: float, dist: float, tl_state: int, alpha: float = 0.65
    ):
        new_vel = new_box - self.box
        self.vel = 0.5 * self.vel + 0.5 * new_vel
        self.box = alpha * new_box + (1.0 - alpha) * self.box
        self.score = 0.7 * score + 0.3 * self.score
        self.dist = 0.7 * dist + 0.3 * self.dist
        if tl_state != 0:
            self.tl_state = tl_state
        self.hits += 1
        self.missed = 0


class RTDetrDetectorNode(Node):
    """RT-DETR-R101 detector with signboard filter, IoU tracker, and HSV traffic-light logic."""

    def __init__(self):
        super().__init__("rtdetr_detector_node")
        self.declare_parameter("model_id", "PekingU/rtdetr_r101vd")
        self.declare_parameter("image_topic", "/carla/hero/rgb_front/image")
        self.declare_parameter("base_thresh", 0.52)
        self.declare_parameter("fov_deg", 90.0)

        model_id = self.get_parameter("model_id").get_parameter_value().string_value
        image_topic = self.get_parameter("image_topic").get_parameter_value().string_value
        self.base_thresh = self.get_parameter("base_thresh").get_parameter_value().double_value
        fov_deg = self.get_parameter("fov_deg").get_parameter_value().double_value

        self.fy = 1280.0 / (2.0 * np.tan(np.radians(fov_deg) / 2.0))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = self.device.type == "cuda"
        if self.device.type == "cuda":
            try:
                torch.cuda.set_per_process_memory_fraction(0.36, self.device)
            except Exception:
                pass

        self.get_logger().info(f"Loading RT-DETR Transformer ({model_id}) on {self.device}...")
        self.processor = RTDetrImageProcessor.from_pretrained(
            model_id, size={"height": 480, "width": 480}
        )
        try:
            if self.use_fp16:
                self.model = RTDetrForObjectDetection.from_pretrained(
                    model_id, torch_dtype=torch.float16
                ).to(self.device)
            else:
                self.model = RTDetrForObjectDetection.from_pretrained(model_id).to(self.device)
        except RuntimeError as exc:
            self.get_logger().warn(f"CUDA VRAM tight ({exc}); falling back to CPU for RT-DETR")
            torch.cuda.empty_cache()
            self.device = torch.device("cpu")
            self.use_fp16 = False
            self.model = RTDetrForObjectDetection.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self.id2label = self.model.config.id2label

        self.tracks = []
        self.next_track_id = 1
        self._busy = False
        self._inf_ms = 0.0

        # Flat array: [x1, y1, x2, y2, class_id, score, est_dist_m, track_id, tl_state] * N
        self.det_pub = self.create_publisher(Float32MultiArray, "/lka/detected_objects", 10)
        self.tl_pub = self.create_publisher(Int32, "/lka/vision_tl_state", 10)
        self.labels_pub = self.create_publisher(String, "/lka/detected_labels", 10)
        self.create_subscription(Image, image_topic, self._image_cb, 1)
        self.get_logger().info(
            f"RT-DETR-R101 + HSV Traffic Light Classifier active on {image_topic}"
        )

    def _update_tracks(self, detections):
        for tr in self.tracks:
            tr.predict()

        matched_tracks = set()
        matched_dets = set()

        pairs = []
        for t_idx, tr in enumerate(self.tracks):
            for d_idx, det in enumerate(detections):
                if tr.cls_name != det[1]:
                    continue
                iou = compute_iou(tr.box, det[0])
                if iou >= 0.28:
                    pairs.append((iou, t_idx, d_idx))

        pairs.sort(key=lambda x: x[0], reverse=True)
        for _, t_idx, d_idx in pairs:
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)
            box, _, score, dist, tl_state = detections[d_idx]
            self.tracks[t_idx].update(box, score, dist, tl_state)

        for d_idx, (box, cls_name, score, dist, tl_state) in enumerate(detections):
            if d_idx not in matched_dets:
                self.tracks.append(
                    TrackedObject(self.next_track_id, box, cls_name, score, dist, tl_state)
                )
                self.next_track_id += 1

        self.tracks = [tr for tr in self.tracks if tr.missed <= 4]

    def _image_cb(self, msg: Image):
        if self._busy:
            return
        self._busy = True
        try:
            t0 = time.perf_counter()
            channels = 4 if msg.encoding == "bgra8" else 3
            raw = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, channels))
            bgr = np.ascontiguousarray(raw[:, :, :3])
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil_img = PilImage.fromarray(rgb)

            inputs = self.processor(images=pil_img, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(self.device)
            if self.use_fp16:
                pixel_values = pixel_values.half()

            try:
                with torch.no_grad():
                    outputs = self.model(pixel_values=pixel_values)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and self.device.type == "cuda":
                    self.get_logger().warn(
                        "CUDA activation OOM during forward pass -> migrating RT-DETR to CPU"
                    )
                    del pixel_values
                    torch.cuda.empty_cache()
                    self.device = torch.device("cpu")
                    self.use_fp16 = False
                    self.model = self.model.float().to(self.device)
                    pixel_values = inputs["pixel_values"].to(self.device)
                    with torch.no_grad():
                        outputs = self.model(pixel_values=pixel_values)
                else:
                    raise

            target_sizes = torch.tensor([(msg.height, msg.width)], device=self.device)
            results = self.processor.post_process_object_detection(
                outputs, target_sizes=target_sizes, threshold=self.base_thresh
            )[0]

            detections = []
            for box, score, cls_idx in zip(
                results["boxes"].cpu().numpy(),
                results["scores"].cpu().numpy(),
                results["labels"].cpu().numpy(),
            ):
                cls_name = self.id2label.get(int(cls_idx), "").lower()
                if cls_name not in CLASS_MIN_SCORE:
                    continue
                if float(score) < CLASS_MIN_SCORE[cls_name]:
                    continue

                x1, y1, x2, y2 = [float(v) for v in box]
                bw, bh = x2 - x1, y2 - y1
                if bw < 7.0 or bh < 12.0:
                    continue

                tl_state = 0
                if cls_name == "person" and (bh / max(1.0, bw)) < 1.15:
                    continue
                elif cls_name == "traffic light":
                    # Reject wide horizontal signboards (bw/bh > 0.85) & ground-level props
                    aspect = bw / max(1.0, bh)
                    if aspect > 0.85 or y2 > (0.62 * msg.height):
                        continue
                    ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                    ix2, iy2 = min(msg.width, int(x2)), min(msg.height, int(y2))
                    tl_state = classify_traffic_light_hsv(bgr[iy1:iy2, ix1:ix2])
                    # Reject unlit street signs that have zero emissive red/yellow/green bulb glow
                    if tl_state == 0 and float(score) < 0.82:
                        continue

                h_prior = CLASS_HEIGHT_M[cls_name]
                est_dist = float(np.clip((self.fy * h_prior) / bh, 1.5, 90.0))
                detections.append(
                    (
                        np.array([x1, y1, x2, y2], dtype=np.float32),
                        cls_name,
                        float(score),
                        est_dist,
                        tl_state,
                    )
                )

            self._update_tracks(detections)

            flat_data = []
            label_tokens = []
            dominant_tl_state = 0
            best_tl_score = 0.0

            for tr in self.tracks:
                if (
                    tr.hits < 2
                    and tr.score < 0.72
                    and not (tr.cls_name == "traffic light" and tr.tl_state != 0)
                ):
                    continue
                x1, y1, x2, y2 = [float(v) for v in tr.box]
                cls_num = CLASS_ID_MAP[tr.cls_name]
                flat_data.extend(
                    [
                        x1,
                        y1,
                        x2,
                        y2,
                        cls_num,
                        float(tr.score),
                        float(tr.dist),
                        float(tr.id),
                        float(tr.tl_state),
                    ]
                )
                if tr.cls_name == "traffic light":
                    st_name = TL_STATE_NAMES.get(tr.tl_state, "OFF")
                    label_tokens.append(f"LIGHT[{st_name}]#{tr.id}:{tr.score:.2f}@{tr.dist:.1f}m")
                    if tr.tl_state != 0 and tr.score > best_tl_score:
                        best_tl_score = tr.score
                        dominant_tl_state = tr.tl_state
                else:
                    label_tokens.append(f"{tr.cls_name}#{tr.id}:{tr.score:.2f}@{tr.dist:.1f}m")

            self._inf_ms = 0.85 * self._inf_ms + 0.15 * ((time.perf_counter() - t0) * 1000.0)

            out_msg = Float32MultiArray()
            out_msg.data = flat_data
            self.det_pub.publish(out_msg)

            tl_msg = Int32()
            tl_msg.data = int(dominant_tl_state)
            self.tl_pub.publish(tl_msg)

            lbl_msg = String()
            lbl_msg.data = f"{self._inf_ms:.1f}ms | " + (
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
