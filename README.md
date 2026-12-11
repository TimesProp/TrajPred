# Monocular 3D Detection and Tracking

Monocular camera perception for vehicles and pedestrians: 2D detection with per-object 3D position
(forward, left, up in metres), multi-object tracking on the ground plane, and short-term trajectory
prediction. The detector is YOLOX-s with an extra distance output, trained on synthetic data
collected in the CARLA simulator.

## Pipeline

```text
CARLA simulator ──carla_data_collection/──▶ images + JSON labels
        │
        └──perception/scripts/carla_labels.py──▶ data/labels/carla/{train,val}.jsonl
                                                 data/labels/carla_track/val.jsonl
                │
                └──YOLOX/exps/fzi/yolox_s_carla_depth.py──▶ YOLOX-s + distance head (checkpoint)
                        │
                        ├──perception/scripts/predict_xyz.py──▶ category + 2D box + (forward, left, up)
                        └──perception/scripts/track.py────────▶ tracks + velocity + future positions
```

## Repository layout

```text
carla_data_collection/   CARLA client scripts that generate the synthetic dataset (see its README.md)
perception/              unified data format, label generation, inference, tracking (see its README.md)
  configs/               categories and run parameters for the streaming pipeline
  perception/            library: dataset converters (fzi-aura, griffin), geometry, replay stream, detector interface
  scripts/               command-line tools (listed below)
  tests/                 pytest tests
YOLOX/                   YOLOX (Megvii, Apache-2.0) with the project experiments in exps/fzi/
  exps/fzi/yolox_s_fzi.py          YOLOX-s on fzi-aura labels (2D), shared jsonl dataset loader
  exps/fzi/yolox_s_carla.py        YOLOX-s on CARLA labels (2D)
  exps/fzi/yolox_s_carla_depth.py  YOLOX-s on CARLA labels + forward distance per box (main model)
```

The scripts locate each other by relative path, so `perception/` and `YOLOX/` must stay side by side
in the same parent folder. Data is expected under `data/` in that same parent folder.

## Requirements

- Python 3.11+
- `perception`: numpy, Pillow, pytest (`perception/requirements.txt`)
- Model, inference and tracking: PyTorch, torchvision, OpenCV, SciPy, pycocotools, plus YOLOX:
  ```powershell
  cd YOLOX
  pip install -r requirements.txt
  pip install -v -e .
  ```
- Data collection: CARLA 1.0 (packaged simulator) and its Python client, numpy, opencv

## Usage

All commands below are run from the parent folder that contains `perception/` and `YOLOX/`,
unless stated otherwise.

### 1. Collect data in CARLA

Start the CARLA server (`CarlaUnreal.exe`), then run the scripts in `carla_data_collection/`
with the CARLA Python environment:

```powershell
python batch_street.py                     # detection training data: street-corner views, many sites
python batch_track.py                      # continuous 10 fps sequences for tracking evaluation
```

Each frame produces an image and a JSON label with 2D boxes, 3D boxes, distances, occlusion,
object ids, velocities and the camera pose. Distances are scaled by 1/3 by default (`--distance-scale`).
Camera: 1920x1122, field of view 87° x 58°, 1.4–1.7 m above the ground.

### 2. Make labels

```powershell
python perception/scripts/carla_labels.py <data_collection folder> data/labels/carla
python perception/scripts/carla_labels.py <data_collection folder> data/labels/carla_track --folders street_track
python perception/scripts/show_label.py data/labels/carla/val.jsonl --random
```

One line per image: image path, size, intrinsics `K`, sequence id and time, camera pose, and for each
object its category, id, 2D box, `xyz` = (forward, left, up) in metres relative to the camera,
world position and occlusion. Categories: car, truck, bus, bicycle, motorcycle, person.

### 3. Train

```powershell
cd YOLOX
python tools/train.py -f exps/fzi/yolox_s_carla_depth.py -d 1 -b 16 --fp16 -c weights/yolox_s.pth
```

`weights/yolox_s.pth` is the official COCO-pretrained YOLOX-s checkpoint. Each box gets one extra
output `p`; the forward distance is `z = exp(p) * fx / 100`, with `fx` the focal length in network-input
pixels, so the output stays valid under resizing and scale augmentation. Left and up follow from the
box centre and `K`. Mixup is disabled.

### 4. Detect and evaluate distance

```powershell
python perception/scripts/predict_xyz.py <ckpt> some.jpg --save out.jpg
python perception/scripts/predict_xyz.py <ckpt> data/labels/carla/val.jsonl --save-dir results/carla_val
```

On a label file, predictions are matched to labels (same class, IoU >= 0.5) and the distance error is
reported per distance range in `metrics.txt`.

### 5. Track and predict trajectories

```powershell
python perception/scripts/track.py <ckpt> data/labels/carla_track/val.jsonl --save-dir results/track
python perception/scripts/track.py <ckpt> some.mp4 --fov 87 --pitch -5 --save-dir results/track_real
```

- Association in the style of ByteTrack on image boxes with a constant-velocity Kalman filter.
- Each detection is turned into a ground point and filtered by a 3D Kalman filter in a gravity-aligned
  ground frame (X forward, Y left, Z up). Measurement noise is elongated along the viewing ray, and a
  ground constraint (camera height, `auto` by default) fixes the position along the ray.
- Future positions for each horizon (`--horizons`, default 0.5, 1, 2, 3 s) with a constant turn rate
  and velocity model (`--motion ctrv`, default) or constant velocity (`--motion cv`).
- Outputs a video and a tracks file per sequence. On label files it also reports MOTA, IDF1,
  ID switches, position / velocity / heading errors, jitter and prediction errors.

### 6. Real-world datasets and streaming interface

`perception/` also converts the fzi-aura and griffin datasets into a unified format (uds-v1) and replays
them as a real-time stream with a pluggable detector. See `perception/README.md`.

```powershell
python perception/scripts/convert.py --dataset fzi-aura --src data/fzi-aura --out data/unified/fzi-aura
python perception/scripts/make_labels.py data/unified/fzi-aura data/labels/fzi-aura
python -m pytest -q perception/tests
```

## Results (CARLA tracking validation set)

6 sequences x 300 frames, 26,268 labelled objects:

| MOTA | IDF1 | ID switches | Position error (median) | Velocity error (median) | Detector / tracker time per frame |
|---|---|---|---|---|---|
| 0.733 | 0.660 | 316 | 0.27 m | 0.18 m/s | 35.7 ms / 6.4 ms |

## Coordinate conventions

| Frame | Convention |
|---|---|
| Label `xyz` | Camera-relative: forward along the optical axis, left, up (metres) |
| Ground frame (tracking) | Origin at the camera, X forward and Y left along the ground, Z up along gravity |
| OpenCV camera | X right, Y down, Z forward |
| CARLA world | X forward, Y right, Z up; rotations in degrees |
