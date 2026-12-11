"""
Batch collection of "street-corner pedestrian view" data — camera settings exactly the same as street_87x58 (the satisfactory run), only scene diversity is added

Camera (fixed, same as street_87x58):
  1920x1122, field of view 87° x 58°, 1.4~1.7 m above the ground, pitch -8°~0°, handheld shake 0.4°,
  distance x 1/3, only objects within 80 m (raw distance) are annotated, jpg

Diversity (different for each batch):
  - Maps: mainly Town12 (large city, most junctions), plus Town10HD_Opt (downtown) and Town15 (suburbs)
  - Each site: new junction / new corner / new direction, random weather (clear/cloudy/rain/fog x day/dusk/night)
  - Each batch: different random seed, different number of vehicles, pedestrians and road-crossing fraction
  - Vehicles include bicycles and motorcycles (--two-wheelers)
  - Each site is filmed for only 15 seconds (30 frames): many junctions with few frames each is more useful than filming one junction for a long time

Output:
  street_v2/batch_00_Town12/site_000/ images/ labels/ preview/ site_info.json
  street_v2/batch_00_Town12/site_001/ ...
After an interruption, run the same command again: finished batches are skipped, unfinished batches are collected again.

Usage (start CarlaUnreal.exe first):
  ..\\.venv\\Scripts\\python.exe batch_street.py                 # default 10 batches x 10 sites x 30 frames = about 3000 images
  ..\\.venv\\Scripts\\python.exe batch_street.py --dry-run       # only print the plan, no collection
  ..\\.venv\\Scripts\\python.exe batch_street.py --seed 1 --out street_v3   # a completely different batch of data
"""
import argparse
import os
import random
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# Same camera and annotation settings as street_87x58 — do not change them here, otherwise old and new data become inconsistent
CAMERA_ARGS = [
    "--width", "1920", "--fov", "87", "--vfov", "58",
    # "--pitch=-8,0" with "=": a separate "-8,0" would be read as an option name because it starts with "-"
    "--cam-height=1.4,1.7", "--pitch=-8,0", "--shake", "0.4",
    "--distance-scale", str(1 / 3), "--max-dist", "80",
    "--format", "jpg",
]


def batch_done(batch_dir, sites):
    if not os.path.isdir(batch_dir):
        return False
    n = sum(os.path.exists(os.path.join(batch_dir, d, "site_info.json")) for d in os.listdir(batch_dir))
    return n >= sites


def main():
    ap = argparse.ArgumentParser(description="Street-corner pedestrian view batch diverse collection")
    ap.add_argument("--out", default="street_v2")
    ap.add_argument("--maps", default="Town12:6,Town10HD_Opt:2,Town15:2",
                    help="map:number of batches, comma-separated. Town10 has only 9 large junctions, so fewer batches")
    ap.add_argument("--sites-per-batch", type=int, default=10)
    ap.add_argument("--seconds", type=float, default=15.0, help="seconds to film per site")
    ap.add_argument("--interval", type=float, default=0.5, help="save one frame every n seconds")
    ap.add_argument("--vehicles", default="20,50", help="number of vehicles per batch, range min,max")
    ap.add_argument("--walkers", default="30,80", help="number of pedestrians per batch, range min,max")
    ap.add_argument("--cross-factor", default="0.1,0.4", help="range of the fraction of pedestrians crossing the road, per batch")
    ap.add_argument("--no-two-wheelers", action="store_true", help="do not spawn bicycles/motorcycles")
    ap.add_argument("--no-preview", action="store_true", help="do not save preview images (saves about 40% disk space)")
    ap.add_argument("--seed", type=int, default=100, help="random seed of the whole batch; street_87x58 used 0")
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

    frames = int(args.seconds / args.interval)
    total = len(plans) * args.sites_per_batch * frames
    print(f"Plan: {len(plans)} batches x {args.sites_per_batch} sites x {frames} frames = about {total} images  ->  {os.path.abspath(args.out)}")
    for p in plans:
        print(f"  batch_{p['i']:02d}_{p['map']:<13} seed={p['seed']}  vehicles={p['vehicles']}  walkers={p['walkers']}  crossing={p['cross']}")
    if args.dry_run:
        return

    python = sys.executable
    for n, p in enumerate(plans, 1):
        batch_dir = os.path.join(args.out, f"batch_{p['i']:02d}_{p['map']}")
        if batch_done(batch_dir, args.sites_per_batch):
            print(f"[{n}/{len(plans)}] skipped (already done) {batch_dir}")
            continue
        if os.path.isdir(batch_dir):          # half-finished batch from an interruption: delete and redo, to avoid mixed-up site numbers
            shutil.rmtree(batch_dir)
        cmd = [python, os.path.join(HERE, "collect_street_view.py"), *CAMERA_ARGS,
               "--map", p["map"], "--out", batch_dir, "--sites", str(args.sites_per_batch),
               "--seconds", str(args.seconds), "--interval", str(args.interval),
               "--seed", str(p["seed"]), "--vehicles", str(p["vehicles"]), "--walkers", str(p["walkers"]),
               "--cross-factor", str(p["cross"]), "--weather", "random"]
        if not args.no_two_wheelers:
            cmd.append("--two-wheelers")
        if args.no_preview:
            cmd.append("--no-preview")
        print(f"\n[{n}/{len(plans)}] {batch_dir}")
        r = subprocess.run(cmd, cwd=HERE)
        if r.returncode != 0:
            print(f"!! this batch failed (return code {r.returncode}), continuing with the next batch; running the same command again will collect it again")
    print(f"\nAll done, data is in {os.path.abspath(args.out)}")
    print("Make training labels:  python perception/scripts/carla_labels.py "
          f"C:/Carla-1.0-Win64-Shipping/data_collection data/labels/carla --folders street_87x58 {args.out}")


if __name__ == "__main__":
    main()
