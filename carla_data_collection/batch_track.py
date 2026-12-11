"""
Batch collection of continuous video sequences for "tracking / trajectory prediction" — camera settings exactly the same as street_87x58 / street_v2, only filmed continuously

Differences from batch_street.py:
  - Every frame is saved (10 frames/s by default), instead of one frame every 0.5 s
  - Each site is filmed for 30 seconds = 300 frames; one site is one video sequence
  - No preview images by default (many frames, saves disk space); add --preview to see them
  - Different random seed (default 200), does not overlap with street_v2 used for training

The annotations (labels/*.json, exactly the same format as before) already contain what tracking needs:
  objects[].id            CARLA actor id, the same object keeps it within a site (null for parked vehicles from the map,
                          carla_labels.py gives them a fixed id from their world coordinates)
  objects[].world_center  object position in the world frame (metres, raw scale)
  objects[].velocity_mps  velocity
  camera.world_transform  camera pose (needed for trajectory prediction)
  time_in_site_s          time of this frame in the sequence (seconds)

Output:
  street_track/batch_00_Town12/site_000/ images/ labels/ site_info.json
After an interruption, run the same command again: finished batches are skipped, unfinished batches are collected again.

Usage (start CarlaUnreal.exe first):
  ..\\.venv\\Scripts\\python.exe batch_track.py --dry-run     # only print the plan
  ..\\.venv\\Scripts\\python.exe batch_track.py               # 3 batches x 2 sequences x 300 frames = 1800 images, about 1 GB
  ..\\.venv\\Scripts\\python.exe batch_track.py --maps Town12:1 --sites-per-batch 1 --seconds 5 --out test_track   # try it first

Junction traffic (few pedestrians, many cars, short traffic light cycle, cars added far away after they drive off):
  ..\\.venv\\Scripts\\python.exe batch_track.py --out junction_cars --seed 400 --vehicles 60,90 --walkers 0,8 --cross-factor 0,0.05 --light-times 8,2,1 --refill 2 --warmup 8 --seconds 20
"""
import argparse
import os
import random
import shutil
import subprocess
import sys

from batch_street import CAMERA_ARGS, batch_done   # camera and annotation settings shared with street_v2, to keep them consistent

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description="Batch collection of continuous sequences for tracking")
    ap.add_argument("--out", default="street_track")
    ap.add_argument("--maps", default="Town12:1,Town10HD_Opt:1,Town15:1", help="map:number of batches, comma-separated")
    ap.add_argument("--sites-per-batch", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=30.0, help="seconds to film per site (one sequence)")
    ap.add_argument("--fps", type=int, default=10, help="frame rate: both the simulation step and image saving use this rate")
    ap.add_argument("--vehicles", default="20,50", help="number of vehicles per batch, range min,max")
    ap.add_argument("--walkers", default="30,80", help="number of pedestrians per batch, range min,max")
    ap.add_argument("--cross-factor", default="0.1,0.4", help="range of the fraction of pedestrians crossing the road, per batch")
    ap.add_argument("--light-times", default=None, help="junction traffic light green,yellow,red seconds, e.g. 8,2,1; empty = map default")
    ap.add_argument("--ignore-lights", type=float, default=0.0, help="percentage of cars running red lights 0~100 (%%)")
    ap.add_argument("--refill", type=float, default=0.0, help="add cars far away every n seconds, to keep many cars at the junction (0 = off)")
    ap.add_argument("--warmup", type=float, default=4.0, help="seconds to let the cars drive before filming")
    ap.add_argument("--no-two-wheelers", action="store_true", help="do not spawn bicycles/motorcycles")
    ap.add_argument("--preview", action="store_true", help="also save preview images with boxes (doubles disk usage)")
    ap.add_argument("--seed", type=int, default=200, help="street_87x58 used 0, street_v2 used 100")
    ap.add_argument("--dry-run", action="store_true", help="only print the plan")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    def pick(spec, cast):
        lo, hi = (cast(x) for x in spec.split(","))
        return rng.randint(lo, hi) if cast is int else round(rng.uniform(lo, hi), 2)

    plans = []
    for item in args.maps.split(","):
        name, n = item.split(":")
        for _ in range(int(n)):
            i = len(plans)
            plans.append(dict(i=i, map=name, seed=args.seed * 1000 + i,
                              vehicles=pick(args.vehicles, int), walkers=pick(args.walkers, int),
                              cross=pick(args.cross_factor, float)))

    frames = int(args.seconds * args.fps)
    total = len(plans) * args.sites_per_batch * frames
    gb = total * (1.2 if args.preview else 0.6) / 1000
    print(f"Plan: {len(plans)} batches x {args.sites_per_batch} sequences x {frames} frames ({args.fps} frames/s) "
          f"= {total} images, about {gb:.0f} GB  ->  {os.path.abspath(args.out)}")
    for p in plans:
        print(f"  batch_{p['i']:02d}_{p['map']:<13} seed={p['seed']}  vehicles={p['vehicles']}  walkers={p['walkers']}  crossing={p['cross']}")
    if args.dry_run:
        return

    for n, p in enumerate(plans, 1):
        batch_dir = os.path.join(args.out, f"batch_{p['i']:02d}_{p['map']}")
        if batch_done(batch_dir, args.sites_per_batch):
            print(f"[{n}/{len(plans)}] skipped (already done) {batch_dir}")
            continue
        if os.path.isdir(batch_dir):          # half-finished batch from an interruption: delete and redo
            shutil.rmtree(batch_dir)
        cmd = [sys.executable, os.path.join(HERE, "collect_street_view.py"), *CAMERA_ARGS,
               "--map", p["map"], "--out", batch_dir, "--sites", str(args.sites_per_batch),
               "--seconds", str(args.seconds), "--fps", str(args.fps), "--interval", str(1.0 / args.fps),
               "--seed", str(p["seed"]), "--vehicles", str(p["vehicles"]), "--walkers", str(p["walkers"]),
               "--cross-factor", str(p["cross"]), "--weather", "random", "--warmup", str(args.warmup),
               "--ignore-lights", str(args.ignore_lights), "--refill", str(args.refill)]
        if args.light_times:
            cmd += ["--light-times", args.light_times]
        if not args.no_two_wheelers:
            cmd.append("--two-wheelers")
        if not args.preview:
            cmd.append("--no-preview")
        print(f"\n[{n}/{len(plans)}] {batch_dir}")
        r = subprocess.run(cmd, cwd=HERE)
        if r.returncode != 0:
            print(f"!! this batch failed (return code {r.returncode}), continuing with the next batch; running the same command again will collect it again")
    print(f"\nAll done, data is in {os.path.abspath(args.out)}")
    print("Make tracking labels (in C:\\workspace2):  python perception/scripts/carla_labels.py "
          f"C:/Carla-1.0-Win64-Shipping/data_collection data/labels/carla_track --folders {args.out}")


if __name__ == "__main__":
    main()
