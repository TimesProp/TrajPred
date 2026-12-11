# CARLA dynamic detection data collection — user guide

## Overview

CARLA has two parts:

| Part | What it is | Where |
|---|---|---|
| **Server** | The 3D virtual city itself, renders the images and runs the physics | `C:\Carla-1.0-Win64-Shipping\CarlaUnreal.exe` |
| **Client** | Your Python script, controls the server: spawns cars, mounts cameras, gets the data | `data_collection\collect_dataset.py` |

So every time: **start the server first → then run the Python script**.

## Step 1: start the CARLA server

Double-click `C:\Carla-1.0-Win64-Shipping\CarlaUnreal.exe`, or run in PowerShell:

```powershell
C:\Carla-1.0-Win64-Shipping\CarlaUnreal.exe -RenderOffScreen
```

`-RenderOffScreen` means no window is shown (uses fewer resources). Remove it to see the view.
Wait about 20~60 seconds for it to finish loading.

## Step 2: run the collection script

The Python environment is already installed in `C:\Carla-1.0-Win64-Shipping\.venv` (contains carla 1.0, numpy, opencv).

```powershell
cd C:\Carla-1.0-Win64-Shipping\data_collection
..\.venv\Scripts\python.exe collect_dataset.py --frames 500 --out output
```

The script does the following automatically:
1. Spawns 60 autopilot cars and 40 walking pedestrians (the city comes "alive")
2. Spawns an ego car with three cameras: RGB, depth, semantic segmentation
3. Saves one frame every 0.25 seconds, 500 frames in total
4. When finished, removes all vehicles and pedestrians and restores the server to normal

## Output

```
output/
  images/000000.png     raw image (1280x720)
  labels/000000.json    annotations
  preview/000000.jpg    preview with boxes drawn (green = moving vehicle, cyan = parked vehicle, orange = pedestrian)
```

Each `labels/*.json` contains:

| Field | Meaning |
|---|---|
| `camera.world_transform.rotation` | **Camera pitch / yaw / roll**, in degrees |
| `camera.world_transform.location` | Camera position in the world (metres) |
| `camera.K` | Camera intrinsic matrix (focal length, principal point) |
| `ego` | Position, heading and speed of the ego car |
| `objects[]` | Every **visible** object in the image (see the table below) |

Each object:

| Field | Meaning |
|---|---|
| `class` | `vehicle` or `pedestrian` |
| `type_id` | Specific model, e.g. `vehicle.ambulance.ford`; `static.car` is a parked vehicle that comes with the map |
| `bbox_2d_visible_xyxy` | **2D box (visible part only)**, recommended for detection training |
| `bbox_2d_xyxy` | 2D bounding box of the projected 3D box (including occluded parts) |
| `distance_m` | **Distance from the camera to the object centre (metres)** |
| `depth_m` | Depth along the camera optical axis (metres) |
| `center_cam_xyz` | Object centre in the camera frame (x right, y down, z forward) |
| `dimensions_lwh` | Object length, width, height (metres) |
| `yaw_relative_to_camera_deg` | Object heading relative to the camera |
| `velocity_mps` / `speed_kmh` | Object speed |
| `visible_ratio` | Visibility 0~1, smaller means more occluded |
| `truncated` | Fraction outside the image border |
| `corners_2d` | Pixel coordinates of the 8 corners of the 3D box projected into the image |

Objects completely hidden by walls, trees or other cars **do not** appear in the annotations (the script uses the depth image + semantic segmentation to detect occlusion).

## Common parameters

```powershell
# Change map (this package has: Town10HD_Opt, Town12, Town15)
..\.venv\Scripts\python.exe collect_dataset.py --map Town15 --frames 500

# More cars, fewer pedestrians
..\.venv\Scripts\python.exe collect_dataset.py --vehicles 100 --walkers 10

# Camera tilted down 15 degrees, 2.5 m high (like an elevated surveillance view)
..\.venv\Scripts\python.exe collect_dataset.py --cam-pitch -15 --cam-z 2.5

# Camera facing right
..\.venv\Scripts\python.exe collect_dataset.py --cam-yaw 90

# Fixed weather preset (--list-weathers lists all: ClearNoon, HardRainSunset, ClearNight, ...)
..\.venv\Scripts\python.exe collect_dataset.py --weather HardRainNight

# Random weather (clear/cloudy/rain/fog x day/dusk/night), changed every 50 frames
..\.venv\Scripts\python.exe collect_dataset.py --weather random --weather-every 50

# Save images as jpg (~0.3MB each, png about 1.5MB)
..\.venv\Scripts\python.exe collect_dataset.py --format jpg

# Wider field of view, higher resolution
..\.venv\Scripts\python.exe collect_dataset.py --fov 110 --width 1920 --height 1080

# Different random seed -> different traffic and start point
..\.venv\Scripts\python.exe collect_dataset.py --seed 7 --out output_seed7
```

`--help` shows all parameters.

While the ego car is stopped at a red light, the script by default saves only one frame every 2 seconds (`--stationary-every 40`), to avoid dozens of identical images.

## Batch collection: multiple maps × weathers × viewpoints (recommended)

```powershell
..\.venv\Scripts\python.exe batch_collect.py --runs 20 --frames-per-run 300
```

Automatically collects 20 runs, each run:
- Rotates between Town10HD_Opt (downtown), Town15 (suburbs/highway), Town12 (large city)
- Different random seeds: start point, traffic, car models/colours and pedestrians all differ
- Random weather, changed again every 100 frames within a run
- Random camera height (1.4~2.6 m) and pitch (-15°~0°)
- One frame saved every 0.5 seconds, jpg by default

Output goes to `dataset/run_000_Town10HD_Opt/`, `dataset/run_001_Town15/`, ...
**If stopped midway, running the same command again skips the finished runs and continues.**

```powershell
# Only rotate through some weathers
..\.venv\Scripts\python.exe batch_collect.py --runs 6 --maps Town10HD_Opt --weathers ClearNoon,HardRainNoon,ClearNight

# A completely different batch of data (does not repeat the previous batch)
..\.venv\Scripts\python.exe batch_collect.py --runs 20 --seed 1 --out dataset2
```

## Fixed street-corner viewpoint (pedestrian view, like filming a junction with a phone)

```powershell
..\.venv\Scripts\python.exe collect_street_view.py --sites 10
```

- Junctions are picked automatically; the camera is placed on the sidewalk next to the junction, facing it, 1.4~1.7 m above the ground
- Landscape 1920x1122, field of view 87° x 58° (horizontal x vertical), with slight handheld shake (about ±0.3°)
- Each site is filmed for 30 seconds (one frame every 0.5 s = 60 frames), then moves to the next junction
- At each site, cars (35 by default) and pedestrians (50 by default) are respawned nearby; some pedestrians cross the road
- Output `street/site_000/`, `street/site_001/`, ...; the annotation format is exactly as above; object ids stay the same within a site and can be used for tracking
- Town10 has only 9 large junctions; with more sites than that, junctions are reused but with a different corner and direction; for more scenes use `--map Town12`

Common parameters:

```powershell
# Completely still (tripod)
..\.venv\Scripts\python.exe collect_street_view.py --shake 0

# Stronger shake
..\.venv\Scripts\python.exe collect_street_view.py --shake 1.0

# 60 seconds per site, one frame every 0.2 seconds (more like video, suitable for tracking)
..\.venv\Scripts\python.exe collect_street_view.py --seconds 60 --interval 0.2

# Random weather per site, more pedestrians who cross the road more often
..\.venv\Scripts\python.exe collect_street_view.py --weather random --walkers 80 --cross-factor 0.4

# Large city map
..\.venv\Scripts\python.exe collect_street_view.py --map Town12 --sites 20 --out street_town12
```

Convert to YOLO: `..\.venv\Scripts\python.exe to_yolo.py --data street`

## How much can be generated?

As much as you want, there is no upper limit. The only limits are time and disk space:

| Map | Speed (one frame saved every 0.5 s) | Per hour about |
|---|---|---|
| Town10HD_Opt | ~0.7 s/frame | ~5000 images |
| Town15 / Town12 (large maps) | ~2~3 s/frame | ~1500 images |

A jpg is about 0.3MB (about 0.5MB with the preview), 10,000 images are about 5GB.

**Data diversity matters more than quantity**: neighbouring frames in one run look alike; 10,000 images from 30 different scenes are much better than 10,000 images from 1 run.
Suggestion: first collect 20~30 runs of 200~300 frames each (about 5000 images in total), train and check the results, then add more as needed.

## Distance scaling

Both collection scripts by default multiply `distance_m`, `depth_m` and `center_cam_xyz` in the annotations by **1/3** (`--distance-scale`, default 0.3333).
The simulator's raw values are stored separately as `distance_raw_m`, `depth_raw_m`, `center_cam_xyz_raw`; `distance_scale` at the top level of each JSON records the factor used.
`--max-dist` still filters by the raw distance. For raw distances add `--distance-scale 1`.

## Camera field of view

Both collection scripts default to **87° horizontal, 58° vertical**. CARLA's `fov` parameter is the horizontal field of view; the vertical one follows from the image aspect ratio,
so the scripts compute the image height from `--fov` (horizontal) and `--vfov` (vertical) (square pixels, fx = fy):

| Script | Default resolution | Field of view |
|---|---|---|
| collect_street_view.py | 1920 x 1122 | 87° x 58° |
| collect_dataset.py / batch_collect.py | 1280 x 748 | 87° x 58° |

```powershell
# A different field of view, e.g. 70° x 42°
..\.venv\Scripts\python.exe collect_street_view.py --fov 70 --vfov 42
# No vertical field of view, set the resolution directly
..\.venv\Scripts\python.exe collect_street_view.py --vfov 0 --width 1920 --height 1080
```

The `camera` of each annotation JSON contains `fov_deg` (horizontal), `vfov_deg` (vertical) and the intrinsic matrix `K`.

## Convert to YOLO format (ready for training)

```powershell
..\.venv\Scripts\python.exe to_yolo.py --data dataset --min-visible 0.2
```

This creates `dataset/yolo/`; its `data.yaml` can be given directly to ultralytics YOLO for training.
Batch data is split into train/val by "run" (about 15% of the runs for validation), so that neighbouring frames do not end up on both sides and inflate the validation score.

## FAQ

- **`No connection could be made...`**: the server is not started or has not finished loading. Start `CarlaUnreal.exe` first and wait a bit.
- **The server looks "stuck"**: the script was killed (e.g. by closing the window) and the server stayed in synchronous mode. Run the script again and let it finish normally to recover, or restart CarlaUnreal.exe. To stop midway press `Ctrl+C`; the script cleans up automatically.
- **`WARNING: NAV: could not restore movement of walker ...` at the end**: harmless. The pedestrians were already removed during cleanup and the navigation system still tries to restore them; can be ignored.
- **A pedestrian's `speed_kmh` is always about 0**: a known issue of this CARLA version (pedestrians walk but the speed reading is 0); the position is correct.
