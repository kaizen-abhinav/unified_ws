import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models


class ResNet34Backbone(nn.Module):
    def __init__(self, pretrained: bool = False):
        super().__init__()
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        net = models.resnet34(weights=weights)
        self.conv1 = net.conv1
        self.bn1 = net.bn1
        self.relu = net.relu
        self.maxpool = net.maxpool
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.layer4 = net.layer4

    def forward_features(self, x: torch.Tensor):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c2, c3, c4, c5

    def forward(self, x: torch.Tensor):
        return self.forward_features(x)


class UFLDResNet34(nn.Module):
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
        self.cls_dim = (griding_num + 1, num_rows, num_lanes)
        total_dim = int(np.prod(self.cls_dim))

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

    def forward(self, x: torch.Tensor):
        _, _, _, c5 = self.model.forward_features(x)
        fea = self.pool(c5).flatten(1)
        out = self.cls(fea).view(-1, *self.cls_dim)
        return out

    def load_carlane_weights(self, ckpt_path: str, device: torch.device):
        raw = torch.load(ckpt_path, map_location=device)
        state = raw.get("model", raw.get("state_dict", raw))
        cleaned = {}
        for k, v in state.items():
            key = k[7:] if k.startswith("module.") else k
            if not key.startswith("aux_header"):
                cleaned[key] = v
        missing, unexpected = self.load_state_dict(cleaned, strict=False)
        return missing, unexpected
