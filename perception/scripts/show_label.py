"""Show the i-th image of a label file with its 2D boxes and positions.

    python perception/scripts/show_label.py data/labels/fzi-aura/val.jsonl 0
    python perception/scripts/show_label.py data/labels/fzi-aura/val.jsonl 123 --save out.jpg
    python perception/scripts/show_label.py data/labels/fzi-aura/val.jsonl --random

Each box is labelled  "<category> <distance>m"  (distance = straight-line from the camera).
The console prints every object with its 2D box, (forward, left, up) in metres and occlusion (0-1).
"""

import argparse
import json
import math
import random
from itertools import islice

from PIL import Image, ImageDraw, ImageFont

COLORS = [(0, 255, 0), (255, 64, 64), (64, 160, 255), (255, 200, 0), (255, 0, 255), (0, 255, 255)]


def read_line(path, i):
    with open(path, encoding="utf-8") as f:
        line = next(islice(f, i, None), None)
    if line is None:
        raise SystemExit(f"{path} has fewer than {i + 1} lines")
    return json.loads(line)


def count_lines(path):
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", help="a .jsonl file from make_labels.py")
    ap.add_argument("index", nargs="?", type=int, default=0, help="line number, starting at 0")
    ap.add_argument("--random", action="store_true", help="pick a random line instead")
    ap.add_argument("--save", help="save the picture here instead of opening a window")
    a = ap.parse_args()

    i = random.randrange(count_lines(a.labels)) if a.random else a.index
    r = read_line(a.labels, i)
    im = Image.open(r["image"]).convert("RGB")
    draw = ImageDraw.Draw(im)
    size = max(14, im.width // 80)
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:                                   # Pillow < 10.1
        font = ImageFont.load_default()

    cats = sorted({o["category"] for o in r["objects"]})
    print(f"#{i}  {r['image']}  ({r['width']}x{r['height']}, {len(r['objects'])} objects)")
    print(f"{'category':<14}{'bbox_2d [x1, y1, x2, y2]':<34}{'forward':>9}{'left':>8}{'up':>7}{'dist':>8}{'occl':>6}")
    for o in sorted(r["objects"], key=lambda o: math.dist(o["xyz"], (0, 0, 0))):
        f, l, u = o["xyz"]
        d = math.dist(o["xyz"], (0, 0, 0))
        color = COLORS[cats.index(o["category"]) % len(COLORS)]
        x1, y1, x2, y2 = o["bbox_2d"]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=max(2, size // 6))
        text = f"{o['category']} {d:.1f}m"
        tx, ty = x1, max(0, y1 - size - 4)
        draw.rectangle(draw.textbbox((tx, ty), text, font=font), fill=(0, 0, 0))
        draw.text((tx, ty), text, fill=color, font=font)
        box = "[" + ", ".join(f"{v:.0f}" for v in o["bbox_2d"]) + "]"
        occ = f"{o['occlusion']:6.2f}" if "occlusion" in o else "     -"
        print(f"{o['category']:<14}{box:<34}{f:9.2f}{l:8.2f}{u:7.2f}{d:8.2f}{occ}")

    if a.save:
        im.save(a.save)
        print("saved", a.save)
    else:
        im.show()


if __name__ == "__main__":
    main()
