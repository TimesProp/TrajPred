"""
Convert the collected JSON annotations to YOLO format (ready for ultralytics / YOLOv5/v8 training)

Two kinds of input:
  single collection folder:   to_yolo.py --data output
  batch collection folder:    to_yolo.py --data dataset      (contains run_000_xxx/ run_001_xxx/ ...)

For a batch, train / val is split by "run" (neighbouring frames of one run look alike; a random split by frame would inflate the validation score).

Output:
  <data>/yolo/images/{train,val}/*.png|jpg
  <data>/yolo/labels/{train,val}/*.txt   one line each: class cx cy w h  (normalised 0~1)
  <data>/yolo/data.yaml
"""
import argparse
import glob
import json
import os
import random
import shutil

CLASSES = ["vehicle", "pedestrian"]


def find_runs(data):
    if os.path.isdir(os.path.join(data, "labels")):
        return [data]
    return sorted(d for d in glob.glob(os.path.join(data, "*")) if os.path.isdir(os.path.join(d, "labels")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="output")
    ap.add_argument("--min-visible", type=float, default=0.2, help="drop objects with a visible fraction below this (almost invisible)")
    ap.add_argument("--box", choices=["visible", "full"], default="visible",
                    help="visible = tight box around visible pixels (recommended), full = bounding box of the projected 3D box")
    ap.add_argument("--val-ratio", type=float, default=0.15, help="validation fraction")
    args = ap.parse_args()

    runs = find_runs(args.data)
    if not runs:
        raise SystemExit(f"No labels/ folder found under {args.data}")
    rng = random.Random(0)
    if len(runs) >= 3:
        shuffled = runs[:]
        rng.shuffle(shuffled)
        n_val = max(1, round(len(runs) * args.val_ratio))
        val_runs = set(shuffled[:n_val])
    else:
        val_runs = set()  # too few runs: split by frame

    out = os.path.join(args.data, "yolo")
    for split in ("train", "val"):
        os.makedirs(os.path.join(out, "images", split), exist_ok=True)
        os.makedirs(os.path.join(out, "labels", split), exist_ok=True)

    stats = {"train": [0, 0], "val": [0, 0]}
    for run in runs:
        prefix = os.path.basename(os.path.normpath(run)) if len(runs) > 1 else ""
        for jf in sorted(glob.glob(os.path.join(run, "labels", "*.json"))):
            name = os.path.splitext(os.path.basename(jf))[0]
            with open(jf, encoding="utf-8") as f:
                d = json.load(f)
            img_rel = d.get("image", f"images/{name}.png")
            ext = os.path.splitext(img_rel)[1]
            if val_runs:
                split = "val" if run in val_runs else "train"
            else:
                split = "val" if rng.random() < args.val_ratio else "train"
            W, H = d["camera"]["width"], d["camera"]["height"]
            lines = []
            for o in d["objects"]:
                if o["visible_ratio"] < args.min_visible:
                    continue
                x0, y0, x1, y1 = o["bbox_2d_visible_xyxy"] if args.box == "visible" else o["bbox_2d_xyxy"]
                lines.append(f'{CLASSES.index(o["class"])} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} '
                             f'{(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}')
            stem = f"{prefix}_{name}" if prefix else name
            shutil.copy(os.path.join(run, img_rel), os.path.join(out, "images", split, stem + ext))
            with open(os.path.join(out, "labels", split, stem + ".txt"), "w") as f:
                f.write("\n".join(lines))
            stats[split][0] += 1
            stats[split][1] += len(lines)

    with open(os.path.join(out, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(out)}\ntrain: images/train\nval: images/val\nnames:\n")
        for i, c in enumerate(CLASSES):
            f.write(f"  {i}: {c}\n")
    for s, (ni, nb) in stats.items():
        print(f"{s}: {ni} images, {nb} boxes")
    print(f"-> {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
