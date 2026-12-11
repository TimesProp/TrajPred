"""Make labels from the CARLA data_collection output, in the same format as make_labels.py.

One output line per image:
  {"image": path, "width": W, "height": H, "K": [fx, fy, cx, cy],
   "seq": "street_track/batch_00_Town12/site_000", "t": 1.25,
   "cam": {"xyz": [x, y, z], "pitch": p, "yaw": y, "roll": r},
   "objects": [{"category": "car", "id": 3703, "bbox_2d": [x1, y1, x2, y2], "xyz": [forward, left, up],
                "world_xyz": [x, y, z], "occlusion": 0.3}]}

    # detection training labels
    python perception/scripts/carla_labels.py C:/Carla-1.0-Win64-Shipping/data_collection data/labels/carla
    # tracking sequences (batch_track.py output)
    python perception/scripts/carla_labels.py C:/Carla-1.0-Win64-Shipping/data_collection data/labels/carla_track --folders street_track

id        : CARLA actor id, the same object keeps it for the whole sequence (one site = one sequence).
            Parked cars placed by the map have no actor id; they get "s<x>_<y>" from their world position.
seq, t    : sequence (= folder) and time in seconds inside it; frames of one seq are written in order.
cam       : camera position (world, * --distance-scale) and rotation in degrees (CARLA: x fwd, y right, z up).
world_xyz : object centre in the same world frame, * --distance-scale. Use cam + world_xyz for trajectories
            that do not move when the camera turns.

xyz       : center_cam_xyz_raw (or center_cam_xyz when the folder was not scaled) * --distance-scale,
            so every folder ends up with the same scale. Optical (x right, y down, z fwd) -> (z, -x, -y).
bbox_2d   : --box visible = bbox_2d_visible_xyxy (tight, only the visible part, default)
            --box full    = bbox_2d_xyxy (3D box projected, includes hidden parts, like fzi-aura)
occlusion : 1 - visible_ratio / fill[category]
            visible_ratio = visible pixels / full-box area (from the collector). A fully visible object
            does not fill its box either (a person fills ~40%), so it is divided by `fill`, the typical
            visible_ratio of un-truncated objects of that category (90th percentile, measured from the data).

Switches (0 = off):
  --max-occlusion 0.5   drop objects more than 50% hidden
  --max-area 0.2        drop boxes larger than 20% of the image
Split: whole sites/runs go to train or val (every --val-every-th folder -> val), never single frames.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

# street_87x58 = the extraction you were happy with; street_v2 = batch_street.py, same camera settings.
# Earlier extractions (street, output, test_*) used other camera settings and are left out.
# A folder that does not exist yet is simply skipped.
DEFAULT_FOLDERS = ["street_87x58", "street_v2"]

# CARLA type_id -> category. Checked in order; first prefix that matches wins.
CATEGORY_RULES = [
    ("walker.", "person"),
    ("static.bicycle", "bicycle"),
    ("static.motorcycle", "motorcycle"),
    ("static.bus", "bus"),
    ("static.truck", "truck"),
    ("vehicle.firetruck", "truck"),
    ("vehicle.carlacola", "truck"),
    ("vehicle.fuso.mitsubishi", "truck"),
    ("vehicle.mitsubishi.fusorosa", "bus"),
    ("static.car", "car"),
    ("vehicle.", "car"),                    # every other vehicle (sedans, SUVs, vans, police, taxi...)
]


def category_of(type_id):
    for prefix, cat in CATEGORY_RULES:
        if type_id.startswith(prefix):
            return cat
    return None


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def measure_fill(label_files):
    """Per category: 90th percentile of visible_ratio over un-truncated objects = 'fully visible'."""
    ratios = {}
    for lab in label_files:
        for o in json.loads(lab.read_text(encoding="utf-8"))["objects"]:
            cat = category_of(o["type_id"])
            if cat and o.get("truncated", 0) == 0:
                ratios.setdefault(cat, []).append(o["visible_ratio"])
    return {c: round(float(np.percentile(v, 90)), 3) for c, v in ratios.items()}


def convert_frame(label_path, image_path, opt, stats):
    j = json.loads(label_path.read_text(encoding="utf-8"))
    W, H = j["camera"]["width"], j["camera"]["height"]
    objs = []
    for o in j["objects"]:
        cat = category_of(o["type_id"])
        if cat is None:
            stats["unknown_type"] += 1
            continue
        full = [min(max(v, 0), lim) for v, lim in zip(o["bbox_2d_xyxy"], (W, H, W, H))]
        vis = o["bbox_2d_visible_xyxy"]
        occ = round(1 - min(1.0, o["visible_ratio"] / opt["fill"][cat]), 2)
        box = vis if opt["box"] == "visible" else full
        if opt["max_occlusion"] > 0 and occ > opt["max_occlusion"]:
            stats["dropped_occluded"] += 1
            continue
        if opt["max_area"] > 0 and area(box) > opt["max_area"] * W * H:
            stats["dropped_too_large"] += 1
            continue
        x, y, z = o.get("center_cam_xyz_raw") or o["center_cam_xyz"]
        s = opt["distance_scale"]
        wc = o["world_center"]
        oid = o["id"] if o.get("id") is not None else f"s{round(wc['x'])}_{round(wc['y'])}"
        objs.append({"category": cat, "id": oid, "bbox_2d": [round(float(v), 1) for v in box],
                     "xyz": [round(z * s, 3), round(-x * s, 3), round(-y * s, 3)],
                     "world_xyz": [round(wc[k] * s, 3) for k in "xyz"], "occlusion": occ})
        stats["kept"] += 1
    (fx, _, cx), (_, fy, cy) = j["camera"]["K"][:2]
    tf = j["camera"]["world_transform"]
    cam = {"xyz": [round(tf["location"][k] * opt["distance_scale"], 3) for k in "xyz"],
           **{k: round(tf["rotation"][k], 3) for k in ("pitch", "yaw", "roll")}}
    return {"image": str(image_path), "width": W, "height": H,
            "K": [round(fx, 3), round(fy, 3), round(cx, 3), round(cy, 3)],
            "seq": opt["seq"], "t": j.get("time_in_site_s"), "cam": cam, "objects": objs}


def find_groups(root, folders):
    """A group = one folder with labels/ and images/ (a site or a run)."""
    groups = []
    for name in folders:
        for lab in sorted((root / name).glob("**/labels")):
            if (lab.parent / "images").is_dir():
                groups.append(lab.parent)
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("carla_root", help="the data_collection folder")
    ap.add_argument("out_dir")
    ap.add_argument("--folders", nargs="*", default=DEFAULT_FOLDERS)
    ap.add_argument("--distance-scale", type=float, default=1 / 3, help="applied to the simulator's raw distances")
    ap.add_argument("--box", choices=["visible", "full"], default="visible")
    ap.add_argument("--max-occlusion", type=float, default=0.5, help="0 = off")
    ap.add_argument("--max-area", type=float, default=0.2, help="0 = off")
    ap.add_argument("--val-every", type=int, default=5, help="every n-th site/run goes to val")
    a = ap.parse_args()
    opt = {"distance_scale": a.distance_scale, "box": a.box, "max_occlusion": a.max_occlusion, "max_area": a.max_area}
    print("settings:", opt)

    root, out = Path(a.carla_root), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    groups = find_groups(root, a.folders)
    opt["fill"] = measure_fill([lab for g in groups for lab in (g / "labels").glob("*.json")])
    print("fill (visible_ratio of a fully visible object):", opt["fill"])
    splits = {"train": [], "val": []}
    for i, g in enumerate(groups):
        splits["val" if i % a.val_every == a.val_every - 1 else "train"].append(g)

    for split, gs in splits.items():
        stats, n_img = Counter(), 0
        with (out / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for g in gs:
                images = {p.stem: p for p in (g / "images").iterdir()}
                opt["seq"] = g.relative_to(root).as_posix()
                for lab in sorted((g / "labels").glob("*.json")):
                    if lab.stem not in images:
                        stats["missing_image"] += 1
                        continue
                    f.write(json.dumps(convert_frame(lab, images[lab.stem], opt, stats)) + "\n")
                    n_img += 1
        names = ", ".join(str(g.relative_to(root)) for g in gs)
        print(f"{split}: {len(gs)} folders, {n_img} images, {stats['kept']} objects kept, "
              f"{stats['dropped_occluded']} dropped (occluded), {stats['dropped_too_large']} dropped (too large)"
              + (f", {stats['unknown_type']} unknown type" if stats["unknown_type"] else "")
              + (f", {stats['missing_image']} labels without image" if stats["missing_image"] else ""))
        print(f"   [{names}]")


if __name__ == "__main__":
    main()
