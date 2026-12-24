import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from lka_perception.ufld_resnet34 import ResNet34Backbone


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, p: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FPNVehicleHead(nn.Module):
    """Lightweight stride-8 CenterNet-style FPN head attached to shared ResNet-34 C3/C4/C5."""

    def __init__(self, fpn_ch: int = 128):
        super().__init__()
        self.lat5 = nn.Conv2d(512, fpn_ch, kernel_size=1)
        self.lat4 = nn.Conv2d(256, fpn_ch, kernel_size=1)
        self.lat3 = nn.Conv2d(128, fpn_ch, kernel_size=1)

        self.smooth4 = ConvBNReLU(fpn_ch, fpn_ch, 3, 1)
        self.smooth3 = ConvBNReLU(fpn_ch, fpn_ch, 3, 1)

        self.hm_head = nn.Sequential(
            ConvBNReLU(fpn_ch, 64, 3, 1),
            nn.Conv2d(64, 1, kernel_size=1),
        )
        self.wh_head = nn.Sequential(
            ConvBNReLU(fpn_ch, 64, 3, 1),
            nn.Conv2d(64, 2, kernel_size=1),
        )
        self.reg_head = nn.Sequential(
            ConvBNReLU(fpn_ch, 64, 3, 1),
            nn.Conv2d(64, 2, kernel_size=1),
        )
        # Initialize center heatmap bias for focal-loss stability
        nn.init.constant_(self.hm_head[-1].bias, -2.19)

    def forward(self, c3: torch.Tensor, c4: torch.Tensor, c5: torch.Tensor):
        p5 = self.lat5(c5)
        p4 = self.smooth4(
            self.lat4(c4)
            + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False)
        )
        p3 = self.smooth3(
            self.lat3(c3)
            + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        )

        hm = self.hm_head(p3)
        wh = F.relu(self.wh_head(p3))
        reg = self.reg_head(p3)
        return hm, wh, reg


class MultiTaskResNet34(nn.Module):
    """Unified multi-task model: shared ResNet-34 backbone + UFLDv2 lanes + FPN vehicles."""

    def __init__(
        self,
        griding_num: int = 100,
        num_rows: int = 56,
        num_lanes: int = 4,
        input_h: int = 288,
        input_w: int = 800,
    ):
        super().__init__()
        self.griding_num = griding_num
        self.num_rows = num_rows
        self.num_lanes = num_lanes
        self.input_h = input_h
        self.input_w = input_w
        self.cls_dim = (griding_num + 1, num_rows, num_lanes)
        total_dim = int(np.prod(self.cls_dim))

        # Keep 'model', 'pool', 'cls' names identical to UFLDResNet34 for weight compatibility
        self.model = ResNet34Backbone(pretrained=False)
        self.pool = nn.Conv2d(512, 8, kernel_size=1)

        feat_h = input_h // 32
        feat_w = input_w // 32
        in_features = 8 * feat_h * feat_w

        self.cls = nn.Sequential(
            nn.Linear(in_features, 2048),
            nn.ReLU(inplace=True),
            nn.Linear(2048, total_dim),
        )

        self.det_head = FPNVehicleHead(fpn_ch=128)

    def forward(self, x: torch.Tensor):
        _, c3, c4, c5 = self.model.forward_features(x)
        fea = self.pool(c5).flatten(1)
        lane_logits = self.cls(fea).view(-1, *self.cls_dim)
        det_outputs = self.det_head(c3, c4, c5)
        return lane_logits, det_outputs

    def load_carlane_backbone_and_lanes(self, ckpt_path: str, device: torch.device):
        raw = torch.load(ckpt_path, map_location=device)
        state = raw.get("model", raw.get("state_dict", raw))
        cleaned = {}
        for k, v in state.items():
            key = k[7:] if k.startswith("module.") else k
            if not key.startswith("aux_header"):
                cleaned[key] = v
        return self.load_state_dict(cleaned, strict=False)

    def load_multitask_weights(self, ckpt_path: str, device: torch.device):
        raw = torch.load(ckpt_path, map_location=device)
        state = raw.get("model", raw.get("state_dict", raw))
        return self.load_state_dict(state, strict=False)

    @torch.no_grad()
    def decode_detections(
        self,
        det_outputs,
        score_thresh: float = 0.45,
        top_k: int = 12,
        orig_w: int = 1280,
        orig_h: int = 720,
    ):
        hm_logits, wh, reg = det_outputs
        hm = torch.sigmoid(hm_logits)
        pad = 1
        hmax = F.max_pool2d(hm, kernel_size=3, stride=1, padding=pad)
        keep = (hmax == hm).float()
        hm = hm * keep

        _, _, feat_h, feat_w = hm.shape
        scores, inds = torch.topk(hm.view(-1), k=min(top_k, feat_h * feat_w))

        boxes = []
        scale_x = orig_w / float(self.input_w)
        scale_y = orig_h / float(self.input_h)
        stride_x = self.input_w / float(feat_w)
        stride_y = self.input_h / float(feat_h)

        for score, ind in zip(scores.cpu().numpy(), inds.cpu().numpy()):
            if score < score_thresh:
                continue
            gy = int(ind // feat_w)
            gx = int(ind % feat_w)

            ox = float(reg[0, 0, gy, gx].cpu().item())
            oy = float(reg[0, 1, gy, gx].cpu().item())
            bw = float(wh[0, 0, gy, gx].cpu().item()) * self.input_w
            bh = float(wh[0, 1, gy, gx].cpu().item()) * self.input_h

            cx_800 = (gx + ox) * stride_x
            cy_288 = (gy + oy) * stride_y

            x1 = max(0.0, (cx_800 - 0.5 * bw) * scale_x)
            y1 = max(0.0, (cy_288 - 0.5 * bh) * scale_y)
            x2 = min(float(orig_w - 1), (cx_800 + 0.5 * bw) * scale_x)
            y2 = min(float(orig_h - 1), (cy_288 + 0.5 * bh) * scale_y)

            if (x2 - x1) >= 12.0 and (y2 - y1) >= 12.0:
                boxes.append((x1, y1, x2, y2, float(score)))
        return boxes
