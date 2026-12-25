#!/usr/bin/env python3
"""Train tiny 64x32 TLStateCNN (~35k params) and export to ~/lka_ws/models/tl_state_cnn.onnx.

Class order matches rtdetr_detector_node.py: 0=off, 1=green, 2=yellow, 3=red.
Once exported to ~/lka_ws/models/tl_state_cnn.onnx, ObjectDetectorPipeline auto-loads it on TRT.
"""

from __future__ import annotations

import argparse
import glob
import os
import random

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

CLASSES = ("off", "green", "yellow", "red")


class TLStateCNN(nn.Module):
    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32x16
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x8
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 1)),
            nn.Flatten(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class TLCropDataset(Dataset):
    def __init__(self, samples, augment: bool = False):
        self.samples = samples
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        bgr = cv2.imread(path)
        bgr = cv2.resize(bgr, (32, 64), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if self.augment:
            if random.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            rgb = np.clip(rgb * random.uniform(0.8, 1.2) + random.uniform(-0.05, 0.05), 0.0, 1.0)
        return torch.from_numpy(rgb.transpose(2, 0, 1)), label


def export_onnx(model: nn.Module, out_path: str) -> None:
    model.eval().cpu()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    dummy = torch.zeros(1, 3, 64, 32, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        out_path,
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"[train_tl_cnn] Exported ONNX -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="~/lka_ws/datasets/tl_crops")
    parser.add_argument("--out-onnx", default="~/lka_ws/models/tl_state_cnn.onnx")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--smoke-test", action="store_true", help="Export untrained sanity ONNX.")
    args = parser.parse_args()

    out_onnx = os.path.expanduser(args.out_onnx)
    model = TLStateCNN(num_classes=len(CLASSES))

    if args.smoke_test:
        export_onnx(model, out_onnx)
        return

    data_dir = os.path.expanduser(args.data_dir)
    samples = []
    for label, name in enumerate(CLASSES):
        for p in glob.glob(os.path.join(data_dir, name, "*.jpg")):
            samples.append((p, label))
    if len(samples) < 20:
        raise RuntimeError(f"Need >= 20 crops in {data_dir}/{{off,green,yellow,red}}, found {len(samples)}")

    random.Random(42).shuffle(samples)
    cut = max(1, int(0.85 * len(samples)))
    train_ds = TLCropDataset(samples[:cut], augment=True)
    val_ds = TLCropDataset(samples[cut:], augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    best_acc = -1.0
    best_state = None
    for ep in range(1, args.epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb).argmax(dim=1)
                correct += int((pred == yb).sum().item())
                total += int(yb.numel())
        acc = correct / max(1, total)
        print(f"[epoch {ep:02d}/{args.epochs}] val_acc={acc:.3f} ({correct}/{total})")
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    export_onnx(model, out_onnx)


if __name__ == "__main__":
    main()
