import os
import cv2
import carla
import numpy as np
import torch
import torch.nn.functional as F
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from lka_perception.multitask_resnet34 import MultiTaskResNet34


def gaussian_radius(det_size, min_overlap: float = 0.7):
    height, width = det_size
    a1 = 1.0
    b1 = height + width
    c1 = width * height * (1.0 - min_overlap) / (1.0 + min_overlap)
    r1 = (b1 + np.sqrt(max(0.0, b1**2 - 4.0 * a1 * c1))) / 2.0

    a2 = 4.0
    b2 = 2.0 * (height + width)
    c2 = (1.0 - min_overlap) * width * height
    r2 = (b2 + np.sqrt(max(0.0, b2**2 - 4.0 * a2 * c2))) / 2.0

    a3 = 4.0 * min_overlap
    b3 = -2.0 * min_overlap * (height + width)
    c3 = (min_overlap - 1.0) * width * height
    r3 = (b3 + np.sqrt(max(0.0, b3**2 - 4.0 * a3 * c3))) / 2.0
    return max(1, int(min(r1, r2, r3)))


def draw_gaussian(heatmap: np.ndarray, center, radius: int):
    diameter = 2 * radius + 1
    sigma = diameter / 6.0
    x = np.arange(0, diameter, dtype=np.float32) - radius
    y = x[:, None]
    g = np.exp(-(x**2 + y**2) / (2.0 * sigma**2))

    cx, cy = center
    h, w = heatmap.shape
    left, right = min(cx, radius), min(w - cx, radius + 1)
    top, bottom = min(cy, radius), min(h - cy, radius + 1)

    if left + right > 0 and top + bottom > 0:
        masked_hm = heatmap[cy - top : cy + bottom, cx - left : cx + right]
        masked_g = g[radius - top : radius + bottom, radius - left : radius + right]
        np.maximum(masked_hm, masked_g, out=masked_hm)


def focal_loss(pred_logits: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    pred = torch.clamp(torch.sigmoid(pred_logits), min=1e-4, max=1.0 - 1e-4)
    pos_inds = gt.eq(1.0).float()
    neg_inds = gt.lt(1.0).float()
    neg_weights = torch.pow(1.0 - gt, 4)

    pos_loss = torch.log(pred) * torch.pow(1.0 - pred, 2) * pos_inds
    neg_loss = torch.log(1.0 - pred) * torch.pow(pred, 2) * neg_weights * neg_inds

    num_pos = pos_inds.float().sum()
    if num_pos == 0:
        return -neg_loss.sum()
    return -(pos_loss.sum() + neg_loss.sum()) / num_pos


class MultiTaskTrainerNode(Node):
    def __init__(self):
        super().__init__("multitask_head_trainer")
        self.declare_parameter("target_samples", 240)
        self.declare_parameter("epochs", 25)
        self.target_samples = (
            self.get_parameter("target_samples").get_parameter_value().integer_value
        )
        self.epochs = self.get_parameter("epochs").get_parameter_value().integer_value

        self.client = carla.Client("localhost", 2000)
        self.client.set_timeout(5.0)
        self.world = self.client.get_world()

        self.hero = None
        for actor in self.world.get_actors().filter("vehicle.*"):
            if actor.attributes.get("role_name") == "hero":
                self.hero = actor
                break

        if self.hero is not None:
            self.hero.set_autopilot(True)
            self.get_logger().info("Enabled hero autopilot to collect Town04 traffic views...")
        else:
            self.get_logger().error("Hero vehicle not found!")

        self.cx = 640.0
        self.cy = 360.0
        self.fx = 640.0
        self.fy = 640.0

        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        self.samples = []
        self._rx_count = 0
        self.done_collecting = False
        self.sub = self.create_subscription(Image, "/carla/hero/rgb_front/image", self._img_cb, 1)

    def _extract_gt_boxes(self):
        if self.hero is None or not self.hero.is_alive:
            return []

        hero_tf = self.hero.get_transform()
        cam_loc = hero_tf.transform(carla.Location(x=1.6, y=0.0, z=1.5))
        cam_tf = carla.Transform(cam_loc, hero_tf.rotation)
        w2c = np.array(cam_tf.get_inverse_matrix(), dtype=np.float64)

        raw_boxes = []
        for actor in self.world.get_actors().filter("vehicle.*"):
            if actor.id == self.hero.id or not actor.is_alive:
                continue
            dist = cam_loc.distance(actor.get_location())
            if dist < 1.5 or dist > 62.0:
                continue

            verts = actor.bounding_box.get_world_vertices(actor.get_transform())
            pts_w = np.array([[v.x, v.y, v.z, 1.0] for v in verts], dtype=np.float64).T
            pts_c = w2c @ pts_w
            z_opt = pts_c[0, :]
            if np.min(z_opt) <= 1.2:
                continue
            x_opt = pts_c[1, :]
            y_opt = -pts_c[2, :]

            u = self.cx + self.fx * (x_opt / z_opt)
            v = self.cy + self.fy * (y_opt / z_opt)

            x1 = float(np.clip(np.min(u), 0.0, 1279.0))
            y1 = float(np.clip(np.min(v), 0.0, 719.0))
            x2 = float(np.clip(np.max(u), 0.0, 1279.0))
            y2 = float(np.clip(np.max(v), 0.0, 719.0))

            if (x2 - x1) >= 14.0 and (y2 - y1) >= 14.0:
                raw_boxes.append((float(np.mean(z_opt)), x1, y1, x2, y2))

        raw_boxes.sort(key=lambda b: b[0])
        kept = []
        for depth, x1, y1, x2, y2 in raw_boxes:
            area = (x2 - x1) * (y2 - y1)
            occluded = False
            for _, kx1, ky1, kx2, ky2 in kept:
                ix1 = max(x1, kx1)
                iy1 = max(y1, ky1)
                ix2 = min(x2, kx2)
                iy2 = min(y2, ky2)
                if ix2 > ix1 and iy2 > iy1:
                    if ((ix2 - ix1) * (iy2 - iy1)) / max(1.0, area) > 0.65:
                        occluded = True
                        break
            if not occluded:
                kept.append((depth, x1, y1, x2, y2))

        return [(x1, y1, x2, y2) for _, x1, y1, x2, y2 in kept]

    def _encode_targets(self, boxes):
        feat_h, feat_w = 36, 100
        hm = np.zeros((1, feat_h, feat_w), dtype=np.float32)
        wh = np.zeros((2, feat_h, feat_w), dtype=np.float32)
        reg = np.zeros((2, feat_h, feat_w), dtype=np.float32)
        mask = np.zeros((1, feat_h, feat_w), dtype=np.float32)

        sx = 800.0 / 1280.0
        sy = 288.0 / 720.0
        stride = 8.0

        for x1, y1, x2, y2 in boxes:
            bx1, by1, bx2, by2 = x1 * sx, y1 * sy, x2 * sx, y2 * sy
            bw, bh = bx2 - bx1, by2 - by1
            if bw < 2.0 or bh < 2.0:
                continue
            cx = 0.5 * (bx1 + bx2) / stride
            cy = 0.5 * (by1 + by2) / stride
            gx = int(np.clip(cx, 0, feat_w - 1))
            gy = int(np.clip(cy, 0, feat_h - 1))

            radius = gaussian_radius((bh / stride, bw / stride))
            draw_gaussian(hm[0], (gx, gy), radius)
            wh[0, gy, gx] = bw / 800.0
            wh[1, gy, gx] = bh / 288.0
            reg[0, gy, gx] = cx - gx
            reg[1, gy, gx] = cy - gy
            mask[0, gy, gx] = 1.0

        return hm, wh, reg, mask

    def _img_cb(self, msg: Image):
        if self.done_collecting:
            return
        self._rx_count += 1
        boxes = self._extract_gt_boxes()

        # Keep every frame with visible vehicles, and every 4th frame when road is empty
        if len(boxes) == 0 and (self._rx_count % 4 != 0):
            return

        channels = 4 if msg.encoding == "bgra8" else 3
        raw = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, channels))
        rgb = cv2.cvtColor(np.ascontiguousarray(raw[:, :, :3]), cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (800, 288), interpolation=cv2.INTER_LINEAR)
        norm = ((resized.astype(np.float32) / 255.0 - self.mean) / self.std).transpose(2, 0, 1)

        hm, wh, reg, mask = self._encode_targets(boxes)
        self.samples.append((norm, hm, wh, reg, mask))

        if len(self.samples) == 1 or len(self.samples) % 30 == 0:
            self.get_logger().info(
                f"Collected {len(self.samples)}/{self.target_samples} frames "
                f"(boxes in current frame={len(boxes)})"
            )

        if len(self.samples) >= self.target_samples:
            self.done_collecting = True
            if self.hero is not None and self.hero.is_alive:
                self.hero.set_autopilot(False)
                self.hero.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))

    def train_and_save(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        base_ckpt = os.path.expanduser("~/lka_ws/models/UFLD-SO_ResNet34.pth")
        out_ckpt = os.path.expanduser("~/lka_ws/models/MultiTask_ResNet34.pth")

        model = MultiTaskResNet34().to(device)
        missing, _ = model.load_carlane_backbone_and_lanes(base_ckpt, device)
        self.get_logger().info(
            f"Initialized MultiTaskResNet34 (new FPN head tensors={len(missing)})"
        )

        for param in model.model.parameters():
            param.requires_grad = False
        for param in model.pool.parameters():
            param.requires_grad = False
        for param in model.cls.parameters():
            param.requires_grad = False
        model.model.eval()

        optimizer = torch.optim.AdamW(model.det_head.parameters(), lr=1.5e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        imgs = torch.from_numpy(np.stack([s[0] for s in self.samples]))
        hms = torch.from_numpy(np.stack([s[1] for s in self.samples]))
        whs = torch.from_numpy(np.stack([s[2] for s in self.samples]))
        regs = torch.from_numpy(np.stack([s[3] for s in self.samples]))
        masks = torch.from_numpy(np.stack([s[4] for s in self.samples]))

        batch_size = 16
        n = len(self.samples)
        self.get_logger().info(f"Training FPNVehicleHead for {self.epochs} epochs on {device}...")

        for epoch in range(1, self.epochs + 1):
            model.det_head.train()
            perm = torch.randperm(n)
            total_loss = 0.0
            steps = 0

            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                bx = imgs[idx].to(device)
                b_hm = hms[idx].to(device)
                b_wh = whs[idx].to(device)
                b_reg = regs[idx].to(device)
                b_mask = masks[idx].to(device)

                with torch.no_grad():
                    _, c3, c4, c5 = model.model.forward_features(bx)

                p_hm, p_wh, p_reg = model.det_head(c3, c4, c5)

                l_hm = focal_loss(p_hm, b_hm)
                num_obj = torch.clamp(b_mask.sum(), min=1.0)
                l_wh = (F.l1_loss(p_wh, b_wh, reduction="none") * b_mask).sum() / num_obj
                l_reg = (F.l1_loss(p_reg, b_reg, reduction="none") * b_mask).sum() / num_obj

                loss = l_hm + 12.0 * l_wh + 1.0 * l_reg

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += float(loss.item())
                steps += 1

            scheduler.step()
            if epoch % 5 == 0 or epoch == 1:
                self.get_logger().info(
                    f"Epoch {epoch:02d}/{self.epochs} | loss={total_loss / max(1, steps):.4f}"
                )

        torch.save({"model": model.state_dict()}, out_ckpt)
        self.get_logger().info(f"Saved unified multi-task checkpoint to {out_ckpt}!")


def main(args=None):
    rclpy.init(args=args)
    node = MultiTaskTrainerNode()
    try:
        while rclpy.ok() and not node.done_collecting:
            rclpy.spin_once(node, timeout_sec=0.05)
        if node.done_collecting:
            node.train_and_save()
    except KeyboardInterrupt:
        pass
    finally:
        if node.hero is not None and node.hero.is_alive:
            node.hero.set_autopilot(False)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
