"""Make 2D-box + camera-position labels from the unified fzi-aura dataset.

One output line per camera image:
  {"image": path, "width": W, "height": H,
   "objects": [{"category": "car", "bbox_2d": [x1, y1, x2, y2], "xyz": [forward, left, up], "occlusion": 0.3}]}

category  : fzi-aura's own label (e.g. "car", "person")
bbox_2d   : the 8 corners of the 3D box projected into the image, min/max, clipped to the image
xyz       : box center relative to the camera, metres; forward = optical axis, left, up = camera's up
occlusion : share of this box covered by the boxes of nearer *kept* objects (0 = free, 1 = fully covered);
            objects dropped by a filter do not hide anything

    python perception/scripts/make_labels.py data/unified/fzi-aura data/labels/fzi-aura
    python perception/scripts/make_labels.py data/unified/fzi-aura data/labels/fzi-aura --max-occlusion 0 --max-area 0

Switches (0 = off):
  --max-occlusion 0.5   drop objects covered more than 50% by nearer objects
  --max-area 0.2        drop boxes larger than 20% of the image
  --exclude-cameras front_wide rear_wide    skip these cameras entirely
"""

import argparse
import json
import math
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception import geometry as geo          # noqa: E402
from perception.dataset import UnifiedDataset   # noqa: E402

MIN_BOX_PX = 10        # drop boxes smaller than this (too far / too small to see)
MIN_DEPTH_M = 0.1      # every corner must be at least this far in front of the camera
MASK_STEP = 4          # occlusion is computed on a 1/4-resolution grid


def label_object(o, T_cam_from_rig, K, W, H):
    R = geo.quat_to_matrix(o["rotation_xyzw"])
    corners = geo.transform(T_cam_from_rig, geo.box_corners(o["center"], o["size_lwh"], R))
    if corners[:, 2].min() < MIN_DEPTH_M:
        return None                                    # (partly) behind the camera
    uv = geo.project(corners, K)
    x1, y1 = np.clip(uv.min(0), 0, [W, H])
    x2, y2 = np.clip(uv.max(0), 0, [W, H])
    if x2 - x1 < MIN_BOX_PX or y2 - y1 < MIN_BOX_PX:
        return None                                    # outside the image or too small
    c = geo.transform(T_cam_from_rig, np.asarray([o["center"]], float))[0]   # optical: x right, y down, z fwd
    return {"category": o["source_category"],
            "bbox_2d": [round(float(v), 1) for v in (x1, y1, x2, y2)],
            "xyz": [round(float(v), 3) for v in (c[2], -c[0], -c[1])]}


def label_image(objs, T, K, W, H, opt, stats):
    labels = [lab for o in objs if (lab := label_object(o, T, K, W, H))]
    labels.sort(key=lambda lab: math.dist(lab["xyz"], (0, 0, 0)))          # nearest first
    covered = np.zeros((math.ceil(H / MASK_STEP), math.ceil(W / MASK_STEP)), bool)
    keep = []
    for lab in labels:
        x1, y1, x2, y2 = lab["bbox_2d"]
        region = covered[int(y1 // MASK_STEP):math.ceil(y2 / MASK_STEP), int(x1 // MASK_STEP):math.ceil(x2 / MASK_STEP)]
        lab["occlusion"] = round(float(region.mean()), 2) if region.size else 0.0
        if opt["max_occlusion"] > 0 and lab["occlusion"] > opt["max_occlusion"]:
            stats["dropped_occluded"] += 1
        elif opt["max_area"] > 0 and (x2 - x1) * (y2 - y1) > opt["max_area"] * W * H:
            stats["dropped_too_large"] += 1
        else:
            keep.append(lab)
            region[:] = True         # only kept objects hide what is behind them
    stats["kept"] += len(keep)
    return keep


def label_sequence(args):
    root, seq_id, opt = args
    ds = UnifiedDataset(root)
    seq = ds.sequence(seq_id)
    cams = {k: (np.linalg.inv(c.T_rig_from_cam), c.K, c.width, c.height) for k, c in seq.cameras.items()}
    lines, stats = [], Counter()
    for rec in seq.records():
        ann = rec.get("annotations")
        if ann is None:
            continue
        # 0 lidar points = fully occluded / not visible; None = count unknown, keep
        objs = [o for o in ann["objects"] if (o.get("attrs") or {}).get("lidar_points") != 0]
        for cam_id, rel in rec["images"].items():
            if cam_id in opt["exclude_cameras"]:
                continue
            T, K, W, H = cams[cam_id]
            labels = label_image(objs, T, K, W, H, opt, stats)
            lines.append(json.dumps({"image": str(ds.source_root / rel), "width": W, "height": H,
                                     "objects": labels}))
    return lines, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("unified_root")
    ap.add_argument("out_dir")
    ap.add_argument("--max-occlusion", type=float, default=0.5, help="drop if more covered than this; 0 = off")
    ap.add_argument("--max-area", type=float, default=0.2, help="drop if box > this share of the image; 0 = off")
    ap.add_argument("--exclude-cameras", nargs="*", default=[], help="e.g. front_wide rear_wide")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    opt = {"max_occlusion": a.max_occlusion, "max_area": a.max_area, "exclude_cameras": set(a.exclude_cameras)}
    print("settings:", {**opt, "exclude_cameras": sorted(opt["exclude_cameras"])})
    ds = UnifiedDataset(a.unified_root)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for split in ("train", "val", "test"):
            ids = ds.sequence_ids(split)
            n_img, total = 0, Counter()
            with (out / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
                for lines, stats in ex.map(label_sequence, [(a.unified_root, s, opt) for s in ids], chunksize=4):
                    f.writelines(line + "\n" for line in lines)
                    n_img += len(lines)
                    total += stats
            print(f"{split}: {len(ids)} sequences, {n_img} images, {total['kept']} objects kept, "
                  f"{total['dropped_occluded']} dropped (occluded), {total['dropped_too_large']} dropped (too large)")


if __name__ == "__main__":
    main()
