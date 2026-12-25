#!/usr/bin/env python3
"""Collect auto-labeled CARLA frames (COCO 2D boxes + 64x32 TL state crops) while driving.

Usage (when CARLA is already running):
  python3 src/lka_perception/tools/collect_carla_dataset.py --max-frames 1200 --every-n 5

Saves:
  ~/lka_ws/datasets/tl_crops/{off,green,yellow,red}/*.jpg
  ~/lka_ws/datasets/carla_coco/{train,valid}/_annotations.coco.json + *.jpg
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import sys

import carla
import cv2
import numpy as np

sys.path.insert(0, os.path.expanduser("~/lka_ws/src/lka_bringup"))
from lka_bringup.carla_port import detect_carla_port  # noqa: E402

CATEGORIES = [
    {"id": 1, "name": "person"},
    {"id": 2, "name": "bicycle"},
    {"id": 3, "name": "car"},
    {"id": 4, "name": "motorcycle"},
    {"id": 6, "name": "bus"},
    {"id": 8, "name": "truck"},
    {"id": 10, "name": "traffic light"},
]

TL_STATE_DIR = {
    carla.TrafficLightState.Off: "off",
    carla.TrafficLightState.Unknown: "off",
    carla.TrafficLightState.Green: "green",
    carla.TrafficLightState.Yellow: "yellow",
    carla.TrafficLightState.Red: "red",
}


def actor_category_id(actor) -> int | None:
    tid = actor.type_id
    if tid.startswith("walker.pedestrian"):
        return 1
    if tid.startswith("vehicle."):
        bt = actor.attributes.get("base_type", "").lower()
        if bt == "bicycle":
            return 2
        if bt == "motorcycle":
            return 4
        if bt == "bus":
            return 6
        if bt == "truck":
            return 8
        return 3
    if tid.startswith("traffic.traffic_light"):
        return 10
    return None


def project_world_bbox_2d(bb: carla.BoundingBox, world_to_cam: np.ndarray, K: np.ndarray, img_w: int, img_h: int):
    ext = bb.extent
    if ext.x < 0.05 and ext.y < 0.05 and ext.z < 0.05:
        return None
    verts = bb.get_world_vertices(carla.Transform())
    pts_w = np.array([[v.x, v.y, v.z, 1.0] for v in verts], dtype=np.float64)
    pts_c = (world_to_cam @ pts_w.T).T
    if np.any(pts_c[:, 0] <= 1.0):
        return None
    z_fwd = pts_c[:, 0]
    x_right = pts_c[:, 1]
    y_down = -pts_c[:, 2]
    proj = K @ np.vstack((x_right, y_down, z_fwd))
    u = proj[0] / proj[2]
    v = proj[1] / proj[2]
    x1, x2 = float(np.min(u)), float(np.max(u))
    y1, y2 = float(np.min(v)), float(np.max(v))
    if x2 <= 0 or x1 >= img_w or y2 <= 0 or y1 >= img_h:
        return None
    x1 = max(0.0, min(img_w - 1.0, x1))
    x2 = max(0.0, min(img_w - 1.0, x2))
    y1 = max(0.0, min(img_h - 1.0, y1))
    y2 = max(0.0, min(img_h - 1.0, y2))
    if (x2 - x1) < 8.0 or (y2 - y1) < 10.0:
        return None
    return [x1, y1, x2 - x1, y2 - y1], float(np.min(z_fwd))


def project_bbox_2d(actor, world_to_cam: np.ndarray, K: np.ndarray, img_w: int, img_h: int):
    bb = actor.bounding_box
    tf = actor.get_transform()
    if bb.extent.x < 0.05 and bb.extent.y < 0.05 and bb.extent.z < 0.05:
        return None
    verts = bb.get_world_vertices(tf)
    pts_w = np.array([[v.x, v.y, v.z, 1.0] for v in verts], dtype=np.float64)
    pts_c = (world_to_cam @ pts_w.T).T
    if np.any(pts_c[:, 0] <= 1.0):
        return None
    z_fwd = pts_c[:, 0]
    x_right = pts_c[:, 1]
    y_down = -pts_c[:, 2]
    proj = K @ np.vstack((x_right, y_down, z_fwd))
    u = proj[0] / proj[2]
    v = proj[1] / proj[2]
    x1, x2 = float(np.min(u)), float(np.max(u))
    y1, y2 = float(np.min(v)), float(np.max(v))
    if x2 <= 0 or x1 >= img_w or y2 <= 0 or y1 >= img_h:
        return None
    x1 = max(0.0, min(img_w - 1.0, x1))
    x2 = max(0.0, min(img_w - 1.0, x2))
    y1 = max(0.0, min(img_h - 1.0, y1))
    y2 = max(0.0, min(img_h - 1.0, y2))
    if (x2 - x1) < 8.0 or (y2 - y1) < 10.0:
        return None
    return [x1, y1, x2 - x1, y2 - y1], float(np.min(z_fwd))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=1200)
    parser.add_argument("--every-n", type=int, default=5)
    parser.add_argument("--out-dir", default="~/lka_ws/datasets")
    args = parser.parse_args()

    out_root = os.path.expanduser(args.out_dir)
    tl_root = os.path.join(out_root, "tl_crops")
    coco_root = os.path.join(out_root, "carla_coco")
    for sub in ("off", "green", "yellow", "red"):
        os.makedirs(os.path.join(tl_root, sub), exist_ok=True)
    for split in ("train", "valid"):
        os.makedirs(os.path.join(coco_root, split), exist_ok=True)

    port = detect_carla_port(args.host, args.port)
    client = carla.Client(args.host, port)
    client.set_timeout(10.0)
    world = client.get_world()

    actors = world.get_actors()
    hero = next((a for a in actors.filter("vehicle.*") if a.attributes.get("role_name") == "hero"), None)
    cam = next(
        (
            a
            for a in actors.filter("sensor.camera.rgb")
            if a.parent is not None and hero is not None and a.parent.id == hero.id
        ),
        None,
    )
    if hero is None or cam is None:
        raise RuntimeError("Hero vehicle or front RGB camera not found in CARLA world.")

    img_w = int(cam.attributes.get("image_size_x", 1280))
    img_h = int(cam.attributes.get("image_size_y", 720))
    fov_deg = float(cam.attributes.get("fov", 90.0))
    fx = img_w / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    K = np.array([[fx, 0.0, img_w * 0.5], [0.0, fx, img_h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

    q: queue.Queue = queue.Queue(maxsize=4)
    cam.listen(lambda image: q.put(image) if not q.full() else None)

    splits = {
        "train": {"images": [], "annotations": [], "categories": CATEGORIES},
        "valid": {"images": [], "annotations": [], "categories": CATEGORIES},
    }
    ann_id = 1
    tl_counts = {"off": 0, "green": 0, "yellow": 0, "red": 0}
    saved = 0
    seen = 0
    print(f"[collect] Connected to {args.host}:{port}, saving up to {args.max_frames} frames -> {out_root}")

    try:
        while saved < args.max_frames:
            image = q.get(timeout=10.0)
            seen += 1
            if (seen % args.every_n) != 0:
                continue

            arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
            bgr = arr[:, :, :3]
            cam_tf = cam.get_transform()
            cam_fwd = cam_tf.get_forward_vector()
            w2c = np.array(cam_tf.get_inverse_matrix(), dtype=np.float64)

            split = "valid" if (saved % 10 == 0) else "train"
            fname = f"frame_{saved:05d}.jpg"
            cv2.imwrite(os.path.join(coco_root, split, fname), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            splits[split]["images"].append(
                {"id": saved + 1, "file_name": fname, "width": img_w, "height": img_h}
            )

            for actor in world.get_actors():
                if actor.id == hero.id or not actor.is_alive:
                    continue
                cid = actor_category_id(actor)
                if cid is None:
                    continue
                if cid == 10:
                    tl_fwd = actor.get_transform().get_forward_vector()
                    if (tl_fwd.x * cam_fwd.x + tl_fwd.y * cam_fwd.y) > -0.25:
                        continue
                    for lb in actor.get_light_boxes():
                        lb_res = project_world_bbox_2d(lb, w2c, K, img_w, img_h)
                        if lb_res is None:
                            continue
                        (x, y, bw, bh), depth_m = lb_res
                        if depth_m > 55.0:
                            continue
                        splits[split]["annotations"].append(
                            {
                                "id": ann_id,
                                "image_id": saved + 1,
                                "category_id": 10,
                                "bbox": [round(x, 1), round(y, 1), round(bw, 1), round(bh, 1)],
                                "area": round(bw * bh, 1),
                                "iscrowd": 0,
                            }
                        )
                        ann_id += 1
                        if bw >= 8.0 and bh >= 16.0:
                            cls_dir = TL_STATE_DIR.get(actor.get_state(), "off")
                            crop = bgr[int(y) : int(y + bh), int(x) : int(x + bw)]
                            if crop.size > 0:
                                crop_64 = cv2.resize(crop, (32, 64), interpolation=cv2.INTER_AREA)
                                idx = tl_counts[cls_dir]
                                cv2.imwrite(os.path.join(tl_root, cls_dir, f"{idx:05d}.jpg"), crop_64)
                                tl_counts[cls_dir] += 1
                    continue
                res = project_bbox_2d(actor, w2c, K, img_w, img_h)
                if res is None:
                    continue
                bbox, depth_m = res
                if depth_m > 65.0:
                    continue
                x, y, bw, bh = bbox
                splits[split]["annotations"].append(
                    {
                        "id": ann_id,
                        "image_id": saved + 1,
                        "category_id": cid,
                        "bbox": [round(x, 1), round(y, 1), round(bw, 1), round(bh, 1)],
                        "area": round(bw * bh, 1),
                        "iscrowd": 0,
                    }
                )
                ann_id += 1

            saved += 1
            if saved % 100 == 0:
                print(f"[collect] {saved}/{args.max_frames} frames | tl_crops={tl_counts}")
    except KeyboardInterrupt:
        pass
    finally:
        cam.stop()
        for split, data in splits.items():
            with open(os.path.join(coco_root, split, "_annotations.coco.json"), "w") as f:
                json.dump(data, f)
        print(f"[collect] Done: {saved} frames | tl_crops={tl_counts} -> {out_root}")


if __name__ == "__main__":
    main()
