#!/usr/bin/env python3
"""Fine-tune RF-DETR Small on auto-labeled CARLA COCO dataset and export ONNX.

Usage:
  python3 src/lka_perception/tools/finetune_rfdetr.py \
    --dataset-dir ~/lka_ws/datasets/carla_coco --epochs 12 --batch-size 4 --img-size 512
"""

from __future__ import annotations

import argparse
import os

from rfdetr import RFDETRSmall


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="~/lka_ws/datasets/carla_coco")
    parser.add_argument("--output-dir", default="~/lka_ws/models/rfdetr_carla")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--img-size", type=int, default=512)
    args = parser.parse_args()

    dataset_dir = os.path.expanduser(args.dataset_dir)
    out_dir = os.path.expanduser(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    model = RFDETRSmall(resolution=args.img_size)
    model.train(
        dataset_dir=dataset_dir,
        output_dir=out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        lr=1e-4,
    )
    onnx_path = model.export(
        output_dir=out_dir,
        format="onnx",
        shape=(args.img_size, args.img_size),
        opset_version=17,
    )
    print(f"[finetune_rfdetr] Exported -> {onnx_path}")
    print(
        "[finetune_rfdetr] To deploy, back up ~/lka_ws/models/rfdetr_small.onnx, "
        "copy the new .onnx over it, and clear ~/lka_ws/models/trt_cache/ once."
    )


if __name__ == "__main__":
    main()
