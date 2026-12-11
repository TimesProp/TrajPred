# perception: unified data format + real-time detection interface (MVP step 1)

```text
Raw dataset ──convert.py──▶ unified format uds-v1 ──ReplaySource(configurable fps)──▶ Frame ──Detector──▶ FrameResult
(fzi-aura / griffin)       data/unified/<name>/     later replaced by a real camera source     (swappable model)   3D boxes in gcam coords
```

- **Raw data is not copied**: conversion only builds an index (fzi-aura about 480 MB, griffin about 31 MB) that stores the relative paths of the original images.
- **Categories** are managed in one place, [configs/categories.toml](configs/categories.toml); the labels of both datasets are mapped to unified names.
- **Run parameters** (frame rate, cameras, categories, model...) are all set in [configs/default.toml](configs/default.toml) and can each be overridden on the command line.

Requirements: Python 3.11+, numpy, Pillow (pytest for the tests).

## 1. Quick start

```powershell
cd C:\workspace2\perception
python scripts/convert.py --dataset fzi-aura --src ../data/fzi-aura --out ../data/unified/fzi-aura
python scripts/convert.py --dataset griffin  --src ../data/griffin  --out ../data/unified/griffin
python scripts/check_conversion.py ../data/unified/griffin --n 3
python scripts/run_stream.py detector.name=oracle source.max_frames=40 output.vis_every=20
python -m pytest -q tests
```

Changing parameters does not require changing code:

```powershell
python scripts/run_stream.py stream.fps=20
python scripts/run_stream.py 'source.cameras=["front_medium","front"]' 'detector.categories=["car","pedestrian"]'
python scripts/run_stream.py --config my_run.toml
```

Each run writes `outputs/<dir>/results.jsonl` (detections per frame), `stats.json` (frame rate, latency, dropped frames) and `config_used.json` (the configuration actually used for this run).

## 2. Unified data format uds-v1

The full specification is at the top of [perception/schema.py](perception/schema.py). The layout is:

```text
data/unified/<dataset>/
  dataset.json                 name, source_root, splits, label mapping, notes
  sequences/<seq_id>/
    sequence.json              sensor setup: K, dist, T_rig_from_cam of each camera (given once at the start)
    frames.jsonl               one time step per line: timestamp, image path per camera, gravity direction,
                               reserved slots sensors{depth, lidar, imu}, annotations (optional), extra
```

Coordinate conventions:

| Frame | Convention |
|---|---|
| `rig` | Platform frame (the car's base_link or the drone body): X forward, Y left, Z up |
| `cam` | OpenCV optical frame: X right, Y down, Z forward |
| `gcam` | **Detection output frame**: origin at the camera, Z vertical up, X horizontal forward |

Other conventions:

- `ego.gravity_rig` of each frame is the downward gravity direction in the rig frame; the detector uses it to "level" the camera.
- Annotation boxes are given as `center` (geometric center), `size_lwh` and `rotation_xyzw` (quaternion), in the rig frame.
- Adding depth, LiDAR or other data later: just fill in the paths in `sensors`; neither the reader nor the detector interface needs to change.

## 3. Findings from converting the two datasets (verified by projection)

| | fzi-aura | griffin |
|---|---|---|
| Sequences | 1073 (official train/val/test = 859/107/107, excluding 8 scenes with faulty official annotations) | 47 (no official split; split by scene number into 37/5/5) |
| Usable frame rate | **Only the 2 Hz keyframe images are on disk** (the official index is 10 Hz, but only the keyframe layer was downloaded) | Frame rate is not documented, **assumed to be 10 Hz** |
| Cameras | 8, images already undistorted | 5, **the distortion parameters in the calibration file do not match the images and are not used** (the images themselves have no distortion) |
| Annotations | base_link frame, quaternions | Drone body frame, Euler angles converted to quaternions; cameras are fixed to the body |
| Gravity direction | From the ego pose | From the drone's roll/pitch (verified: after leveling, the ground height deviates by about 5 cm) |
| Missing data | LiDAR and radar are not on disk | No vehicle-side data, no point clouds |

Verification: [check_conversion.py](scripts/check_conversion.py) projects the ground-truth boxes back into each camera along exactly the same path as the detector output; the boxes should fit tightly around the objects. Output images are in `outputs/check/`.

## 4. Real-time run

- `stream.fps`: frame sending rate, can be changed at any time. 0 means using the original frame rate of each sequence.
- A warning is given when the requested frame rate is higher than the original one (e.g. fzi-aura is only 2 fps, so replaying at 10 fps is fast-forwarding).
- `stream.drop_policy`:
  - `drop_oldest`: real-time mode. When the detector cannot keep up, old frames are dropped and only the newest is processed.
  - `block`: offline mode. No frame is dropped; the source waits for the detector.
- `stats.json` contains two checks:
  - `source_keeps_up`: whether the source can deliver frames on time.
  - `detector_keeps_up`: whether the detector can process them on time.

Measured on this machine (oracle detector):

| Scenario | Actual frame rate | Notes |
|---|---|---|
| fzi-aura, 8 cameras | 10.0 fps | Decoding 8 JPEGs of 1920×1200 takes about 100 ms, **right at the 10 fps limit** |
| griffin, 5 cameras | 9.8 fps | |
| 2 cameras | 20 fps | |

## 5. Extending

**New category**: add a `[category.xxx]` section to `categories.toml` (e.g. the predefined `box`). If a dataset has this category, add a mapping line to its `[map.<dataset>]`.

**New detection model**: write a class in [perception/detector.py](perception/detector.py), then run with `detector.name=my_model`:

```python
@register("my_model")
class MyModel(Detector):
    def __init__(self, categories, table, score_thr=0.3, cameras=None, weights="..."):
        super().__init__(categories, table, score_thr, cameras)
        ...                                     # load the model, only once
    def detect_camera(self, frame, cam_id, R_gcam_from_cam):
        img, cam = frame.images[cam_id], frame.cameras[cam_id]      # RGB image and K
        ...                                     # inference, return [Detection(...)] in gcam coordinates
```

**New dataset**: write a converter in `perception/convert/` that outputs the same `sequence.json` and `frames.jsonl`, then register it in `__init__.py`.

**Real camera**: write a source class that yields `Frame` like `ReplaySource` does; the rest of the pipeline stays unchanged.

## 6. Built-in detectors

| Name | Purpose |
|---|---|
| `null` | Detects nothing, used to get the pipeline connected first |
| `oracle` | Converts the ground truth into the detection output format, used to verify the conversion, coordinates and pipeline. **It does not look at the images** |

The real detection model is not connected yet; that is the next step.
