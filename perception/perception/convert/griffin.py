"""Griffin (drone side) -> uds-v1.

Conventions established by projection + geometry checks (scripts/check_conversion.py):
* rig = drone BODY frame (X forward, Y left, Z up), cameras rigidly mounted.
* calib/<cam>.json "extrinsic" = T_body_from_cam (OpenCV optical camera).
* Images are rendered undistorted (pinhole). The "distortion" coefficients in the
  calib files do NOT match the images (applying them pulls boxes toward the
  image center), so dist = None; the raw values are kept in meta.
* label/<id>.txt columns: class x y z l w h roll pitch yaw(deg) track_id visibility,
  geometric center, already in the body frame -> used as-is.
* gravity: R_level_from_body = Rz(0) Ry(pose.pitch) Rx(pose.roll) (degrees);
  with it, box bottoms lie at height -pose.z (std ~5 cm) and objects are upright.
  gravity_rig = R_level_from_body^T @ (0, 0, -1).
Frame rate is not documented: 10 Hz is assumed (native_fps_source = "assumed").
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .. import geometry as geo
from ..categories import CategoryTable
from .common import empty_sensors, round_list, write_dataset, write_sequence

NAME = "griffin"
REL = "griffin_50scenes_25m/griffin-release/drone-side"
CAMS = ["front", "back", "left", "right", "bottom"]
ASSUMED_FPS = 10.0


def _split_of(i: int) -> str:
    return {0: "val", 5: "test"}.get(i % 10, "train")


def convert(src_root, out_root, max_sequences=None, workers=None, log=print):
    src_root, out_root = Path(src_root), Path(out_root)
    base = src_root / REL
    cats = CategoryTable()

    cameras = {}
    for cam in CAMS:
        c = json.loads((base / "calib" / f"{cam}.json").read_text(encoding="utf-8"))
        first = next(iter(sorted(os.listdir(base / "camera" / cam))))
        w, h = Image.open(base / "camera" / cam / first).size
        cameras[cam] = {"width": w, "height": h, "K": c["intrinsic"], "dist": None,
                        "T_rig_from_cam": c["extrinsic"]}
    unused_dist = {cam: json.loads((base / "calib" / f"{cam}.json").read_text(encoding="utf-8"))["distortion"]
                   for cam in CAMS}
    on_disk = {cam: set(os.listdir(base / "camera" / cam)) for cam in CAMS}

    scenes = json.loads((base / "scene_infos.json").read_text(encoding="utf-8"))
    scenes = sorted(scenes, key=lambda s: s["name"])
    if max_sequences:
        scenes = scenes[:max_sequences]
    split_lists = defaultdict(list)
    dt_ns = int(round(1e9 / ASSUMED_FPS))
    for i, sc in enumerate(scenes):
        info = sc["info"]
        frames = []
        for fid in info["frames"]:
            images = {cam: f"{REL}/camera/{cam}/{fid}.png" for cam in CAMS if f"{fid}.png" in on_disk[cam]}
            if not images:
                continue
            pose = json.loads((base / "pose" / f"{fid}.json").read_text(encoding="utf-8"))
            R = geo.euler_zyx_deg(pose["roll"], pose["pitch"], 0.0)
            objs = []
            lp = base / "label" / f"{fid}.txt"
            if lp.is_file():
                for line in lp.read_text(encoding="utf-8").splitlines():
                    p = line.split()
                    if len(p) != 12:
                        continue
                    v = [float(x) for x in p[1:]]
                    Ro = geo.euler_zyx_deg(v[6], v[7], v[8])
                    objs.append({"category": cats.map_label(NAME, p[0]), "source_category": p[0],
                                 "track_id": str(int(v[9])), "center": round_list(v[0:3]),
                                 "size_lwh": round_list(v[3:6]), "rotation_xyzw": round_list(geo.matrix_to_quat(Ro), 8),
                                 "attrs": {"visibility": v[10]}})
            frames.append({
                "frame_index": int(fid), "timestamp_ns": int(fid) * dt_ns, "images": images,
                "ego": {"gravity_rig": round_list(R.T @ np.array([0.0, 0.0, -1.0]), 8),
                        "gravity_source": "ego_pose", "T_world_from_rig": None},
                "sensors": empty_sensors(),
                "annotations": {"frame": "rig", "objects": objs} if lp.is_file() else None,
                "extra": {"carla_pose": pose},        # raw CARLA pose (left-handed world), kept as-is
            })
        sp = _split_of(i)
        write_sequence(out_root, {
            "dataset": NAME, "seq_id": sc["name"], "rig_frame": "drone_body",
            "native_fps": ASSUMED_FPS, "native_fps_source": "assumed",
            "cameras": cameras,
            "meta": {"split": sp, "calib_distortion_unused": unused_dist,
                     **{k: v for k, v in info.items() if k != "frames"}},
        }, frames)
        split_lists[sp].append(sc["name"])
    log(f"  {len(scenes)}/{len(scenes)} scenes")

    write_dataset(out_root, {
        "name": NAME, "source_root": str(src_root.resolve()).replace("\\", "/"),
        "source_format": "Griffin drone-side release",
        "rig_frame": "drone_body (X fwd, Y left, Z up; tilts with the drone, see ego.gravity_rig)",
        "label_map": cats.maps[NAME],
        "splits": {k: sorted(v) for k, v in split_lists.items()},
        "notes": ["Cameras rigid on the drone body; labels used as given (body frame).",
                  "Images are undistorted; calib distortion values do not match and are unused.",
                  "No official split: scene-level split by sorted index (i%10==0 val, ==5 test).",
                  "Frame rate undocumented; timestamps = frame_number / 10 Hz (assumed)."],
    })
    return len(scenes)
