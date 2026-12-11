"""Visual + numeric check of a converted dataset: project the ground truth of
random annotated frames into every camera (through the same path a detector's
output takes) and save one grid image per frame. Boxes must sit on the objects.

    python scripts/check_conversion.py ../data/unified/griffin --n 3
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from perception import geometry as geo                        # noqa: E402
from perception.dataset import UnifiedDataset                 # noqa: E402
from perception.detector import create_detector              # noqa: E402
from perception.visualize import draw_frame_result, grid     # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/check")
    a = ap.parse_args()
    ds = UnifiedDataset(a.root)
    rng = random.Random(a.seed)
    det = create_detector("oracle", ds_categories(ds))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = ds.all_sequence_ids
    for k in range(a.n):
        seq = ds.sequence(rng.choice(ids))
        recs = [r for r in seq.records() if r.get("annotations")]
        rec = rng.choice(recs)
        fr = seq.load_frame(rec)
        res = det.process(fr)
        # numeric check: upright objects should have ~0 roll/pitch w.r.t. gravity
        tilts = []
        if fr.gravity_rig is not None:
            up = -fr.gravity_rig / np.linalg.norm(fr.gravity_rig)
            for o in fr.gt_objects:
                z_obj = geo.quat_to_matrix(o.rotation_xyzw)[:, 2]
                tilts.append(np.degrees(np.arccos(np.clip(z_obj @ up, -1, 1))))
        p = out / f"{ds.name}_{seq.seq_id}_{fr.frame_index}.jpg"
        grid(draw_frame_result(fr, res, max_width=640).values()).save(p)
        print(f"{p.name}: {len(fr.gt_objects)} objects, {len(res.detections)} camera-visible, "
              f"median tilt vs gravity {np.median(tilts) if tilts else float('nan'):.1f} deg")


def ds_categories(ds):
    return sorted(set(ds.info["label_map"].values()))


if __name__ == "__main__":
    main()
