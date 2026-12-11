"""Run the depth model: category + 2D box + (forward, left, up) in metres, camera frame.

    # one image (K from the field of view; default = your camera, 87 deg horizontal)
    python perception/scripts/predict_xyz.py YOLOX_outputs/yolox_s_carla_depth/best_ckpt.pth some.jpg --save out.jpg
    # evaluate on a label file: matches predictions to labels (same class, IoU >= 0.5), distance error per range
    python perception/scripts/predict_xyz.py YOLOX_outputs/yolox_s_carla_depth/best_ckpt.pth data/labels/carla/val.jsonl
    # ... and save metrics.txt + every 20th image drawn (green = prediction "pred m (label m)", red = missed label)
    python perception/scripts/predict_xyz.py <ckpt> data/labels/carla/val.jsonl --save-dir results/carla_val

forward = exp(p) * fx_net / 100   (fx_net = focal length in network-input pixels, see yolox_s_carla_depth.py)
left    = -(u - cx) * forward / fx,  up = -(v - cy) * forward / fy   (u, v = box centre in original pixels)
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE / "YOLOX" / "exps" / "fzi"))
from yolox.data.data_augment import preproc   # noqa: E402
from yolox.exp import get_exp                  # noqa: E402
from yolox_s_carla_depth import DEPTH_C        # noqa: E402

BINS = [(0, 5), (5, 10), (10, 15), (15, 1e9)]   # forward distance ranges for the report (metres)


def load_model(exp_file, ckpt, device):
    exp = get_exp(str(exp_file))
    model = exp.get_model()
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model"])
    return exp, model.to(device).eval()


@torch.no_grad()
def predict(model, exp, img, K, conf, nms, device):
    """img: BGR array, K = [fx, fy, cx, cy] of that image. Returns a list of dicts."""
    fx, fy, cx, cy = K
    x, r = preproc(img, exp.test_size)
    out = model(torch.from_numpy(x)[None].to(device))[0].float()     # [anchors, 4 box + obj + classes + depth]
    nc = exp.num_classes
    cls_conf, cls_id = out[:, 5:5 + nc].max(1)
    score = out[:, 4] * cls_conf
    keep = score >= conf
    out, score, cls_id = out[keep], score[keep], cls_id[keep]
    box = torch.cat([out[:, :2] - out[:, 2:4] / 2, out[:, :2] + out[:, 2:4] / 2], 1)
    keep = torchvision.ops.batched_nms(box, score, cls_id, nms)
    dets = []
    for i in keep.tolist():
        x1, y1, x2, y2 = (box[i] / r).tolist()
        z = math.exp(out[i, -1].item()) * fx * r / DEPTH_C
        u, v = (x1 + x2) / 2, (y1 + y2) / 2
        dets.append({"category": exp.classes[cls_id[i]], "score": round(score[i].item(), 3),
                     "bbox_2d": [round(c, 1) for c in (x1, y1, x2, y2)],
                     "xyz": [round(z, 2), round(-(u - cx) * z / fx, 2), round(-(v - cy) * z / fy, 2)]})
    return dets


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def draw(img, dets, missed=()):
    """Green: prediction, 'category forward m' (+ label forward m when matched). Red: label that was not found."""
    for d in dets:
        x1, y1, x2, y2 = map(int, d["bbox_2d"])
        text = f"{d['category']} {d['xyz'][0]:.1f}m" + (f" ({d['gt']:.1f})" if "gt" in d else "")
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, text, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    for g in missed:
        x1, y1, x2, y2 = map(int, g["bbox_2d"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 1)
    return img


def evaluate(model, exp, label_file, a, device):
    rows = defaultdict(list)          # (category, bin) -> list of (found, rel_err_forward, err_3d)
    lines = open(label_file, encoding="utf-8").read().splitlines()[:: a.step]
    out = Path(a.save_dir) if a.save_dir else None
    if out:
        (out / "images").mkdir(parents=True, exist_ok=True)
    for n, line in enumerate(lines):
        r = json.loads(line)
        img = cv2.imread(r["image"])
        dets = predict(model, exp, img, r["K"], a.conf, a.nms, device)
        used, missed = set(), []
        for g in sorted(r["objects"], key=lambda o: o["xyz"][0]):
            if g["category"] not in exp.classes:
                continue
            best, bi = 0.5, None
            for j, d in enumerate(dets):
                if j not in used and d["category"] == g["category"] and iou(d["bbox_2d"], g["bbox_2d"]) >= best:
                    best, bi = iou(d["bbox_2d"], g["bbox_2d"]), j
            b = next(k for k in BINS if k[0] <= g["xyz"][0] < k[1])
            if bi is None:
                rows[(g["category"], b)].append((0, None, None))
                missed.append(g)
                continue
            used.add(bi)
            p, t = dets[bi]["xyz"], g["xyz"]
            dets[bi]["gt"] = t[0]
            rows[(g["category"], b)].append((1, abs(p[0] - t[0]) / t[0], math.dist(p, t)))
        if out and n % a.save_every == 0:
            name = "_".join(Path(r["image"]).parts[-4:-2] + (Path(r["image"]).stem,)) + ".jpg"
            cv2.imwrite(str(out / "images" / name), draw(img, dets, missed))
        if (n + 1) % 100 == 0:
            print(f"  {n + 1}/{len(lines)} images")

    table = [f"{'category':<11}{'forward m':>11}{'labels':>8}{'found':>7}{'fwd err (median)':>18}{'3D err m (median)':>19}"]
    for cat in exp.classes:
        for b in BINS + [None]:
            rs = [x for (c, bb), v in rows.items() if c == cat and (b is None or bb == b) for x in v]
            if not rs:
                continue
            hits = [x for x in rs if x[0]]
            rel = f"{100 * np.median([x[1] for x in hits]):.1f} %" if hits else "-"
            e3 = f"{np.median([x[2] for x in hits]):.2f}" if hits else "-"
            rng = "all" if b is None else (f"{b[0]}-{b[1]}" if b[1] < 1e9 else f">{b[0]}")
            table.append(f"{cat:<11}{rng:>11}{len(rs):>8}{100 * len(hits) / len(rs):>6.0f}%{rel:>18}{e3:>19}")
        table.append("")
    text = "\n".join(table)
    print("\n" + text)
    if out:
        head = (f"checkpoint: {a.ckpt}\nlabels: {label_file} ({len(lines)} images)\nscore threshold: {a.conf}\n"
                "found = label matched by a prediction of the same class with IoU >= 0.5\n"
                "fwd err = |pred forward - label forward| / label forward;  3D err = distance between the two points\n"
                "images: green = prediction 'category forward m (label forward m)', red = label not found\n\n")
        (out / "metrics.txt").write_text(head + text, encoding="utf-8")
        print(f"saved {out / 'metrics.txt'} and {len(list((out / 'images').glob('*.jpg')))} images in {out / 'images'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("input", help="an image, or a .jsonl label file to evaluate")
    ap.add_argument("--exp", default=str(WORKSPACE / "YOLOX" / "exps" / "fzi" / "yolox_s_carla_depth.py"))
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--nms", type=float, default=0.45)
    ap.add_argument("--fov", type=float, default=87.0, help="horizontal field of view of the camera (image mode)")
    ap.add_argument("--step", type=int, default=1, help="evaluate every n-th image only")
    ap.add_argument("--save", help="image mode: save a picture with boxes and distances")
    ap.add_argument("--save-dir", help="label-file mode: write metrics.txt and drawn images here")
    ap.add_argument("--save-every", type=int, default=20, help="label-file mode: draw every n-th image")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    exp, model = load_model(a.exp, a.ckpt, device)

    if a.input.endswith(".jsonl"):
        evaluate(model, exp, a.input, a, device)
        return
    img = cv2.imread(a.input)
    H, W = img.shape[:2]
    f = W / 2 / math.tan(math.radians(a.fov) / 2)
    dets = predict(model, exp, img, [f, f, W / 2, H / 2], a.conf, a.nms, device)
    print(f"{'category':<11}{'score':>6}{'forward':>9}{'left':>8}{'up':>8}{'dist':>8}")
    for d in sorted(dets, key=lambda d: d["xyz"][0]):
        print(f"{d['category']:<11}{d['score']:>6.2f}{d['xyz'][0]:>9.2f}{d['xyz'][1]:>8.2f}{d['xyz'][2]:>8.2f}"
              f"{math.dist(d['xyz'], (0, 0, 0)):>8.2f}")
    if a.save:
        cv2.imwrite(a.save, draw(img, dets))
        print("saved", a.save)


if __name__ == "__main__":
    main()
