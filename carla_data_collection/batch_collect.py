"""
Batch collection: automatically rotates map x weather x random seed x camera angle to build a diverse dataset

Each run is an independent collect_dataset.py:
  different map, different start point and traffic (seed), random weather (also changes within a run), random camera height/pitch
Output:
  dataset/run_000_Town10HD_Opt/ images/ labels/ preview/ run_info.json
  dataset/run_001_Town15/ ...
After an interruption, running the same command again skips the finished runs and continues.

Usage:
  ..\\.venv\\Scripts\\python.exe batch_collect.py --runs 20 --frames-per-run 300
  ..\\.venv\\Scripts\\python.exe batch_collect.py --runs 6 --maps Town10HD_Opt --weathers ClearNoon,HardRainNoon,ClearNight
"""
import argparse
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description="CARLA batch diverse collection")
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--runs", type=int, default=12, help="total number of runs")
    ap.add_argument("--frames-per-run", type=int, default=300)
    ap.add_argument("--maps", default="Town10HD_Opt,Town15,Town12", help="comma-separated list of maps")
    ap.add_argument("--weathers", default="random",
                    help="random = random per run and changed again every --weather-every frames within a run; or comma-separated preset names used in turn")
    ap.add_argument("--weather-every", type=int, default=100)
    ap.add_argument("--vehicles", default="40,100", help="number of vehicles range min,max")
    ap.add_argument("--walkers", default="20,60", help="number of pedestrians range min,max")
    ap.add_argument("--pitch", default="-15,0", help="camera pitch range (degrees)")
    ap.add_argument("--cam-z", default="1.4,2.6", help="camera height range (metres)")
    ap.add_argument("--save-every", type=int, default=10, help="save one frame every n ticks (10 = 0.5 seconds)")
    ap.add_argument("--format", choices=["png", "jpg"], default="jpg")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="random seed of the whole batch; a different one gives a different batch of data")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    def rng_pair(spec, cast=float):
        lo, hi = (cast(x) for x in spec.split(","))
        return rng.randint(lo, hi) if cast is int else rng.uniform(lo, hi)
    maps = args.maps.split(",")
    weathers = args.weathers.split(",")

    plans = []
    for i in range(args.runs):
        plans.append(dict(
            i=i,
            map=maps[i % len(maps)],
            weather=weathers[i % len(weathers)],
            seed=args.seed * 1000 + i,
            vehicles=rng_pair(args.vehicles, int),
            walkers=rng_pair(args.walkers, int),
            pitch=round(rng_pair(args.pitch), 1),
            cam_z=round(rng_pair(args.cam_z), 2),
        ))
    plans.sort(key=lambda p: (maps.index(p["map"]), p["i"]))  # group runs of the same map, fewer map switches

    python = sys.executable
    for n, p in enumerate(plans, 1):
        run_dir = os.path.join(args.out, f'run_{p["i"]:03d}_{p["map"]}')
        if os.path.exists(os.path.join(run_dir, "run_info.json")):
            print(f"[{n}/{len(plans)}] skipped (already done) {run_dir}")
            continue
        cmd = [python, os.path.join(HERE, "collect_dataset.py"),
               "--map", p["map"], "--out", run_dir, "--frames", str(args.frames_per_run),
               "--seed", str(p["seed"]), "--vehicles", str(p["vehicles"]), "--walkers", str(p["walkers"]),
               "--cam-pitch", str(p["pitch"]), "--cam-z", str(p["cam_z"]),
               "--save-every", str(args.save_every), "--format", args.format,
               "--weather", p["weather"]]
        if p["weather"] == "random":
            cmd += ["--weather-every", str(args.weather_every)]
        if args.no_preview:
            cmd.append("--no-preview")
        print(f'\n[{n}/{len(plans)}] {p["map"]} weather={p["weather"]} seed={p["seed"]} vehicles={p["vehicles"]} '
              f'walkers={p["walkers"]} pitch={p["pitch"]} height={p["cam_z"]}')
        r = subprocess.run(cmd)
        if r.returncode != 0 and not os.path.exists(os.path.join(run_dir, "run_info.json")):
            print(f"!! this run failed (return code {r.returncode}), continuing with the next run")
    print(f"\nAll done, data is in {os.path.abspath(args.out)}")
    print(f"Convert to YOLO:  {os.path.basename(python)} to_yolo.py --data {args.out}")


if __name__ == "__main__":
    main()
