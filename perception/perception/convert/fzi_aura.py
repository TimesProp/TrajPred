"""FZI-AURA -> uds-v1.

Verified by projection (scripts/check_conversion.py): boxes_3d.jsonl is in
base_link, calibration.json gives T_base_link_from_camera with the camera in
the OpenCV optical frame, and P[:3,:3] is the intrinsics of the (already
rectified) images. Only the frames whose image files are on disk are written
(with the camera_keyframes layer that is the 2 Hz keyframes).
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import geometry as geo
from ..categories import CategoryTable
from .common import empty_sensors, round_list, write_dataset, write_sequence

NAME = "fzi-aura"


def _scene_dir_name(scene_id: str) -> str:
    return scene_id.replace("|", "_")


def _read_jsonl(p: Path):
    with p.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def convert_scene(src_root: str, scene_dir: str, out_root: str, split: str) -> tuple[str, int, int]:
    src_root, out_root = Path(src_root), Path(out_root)
    S = src_root / "scenes" / scene_dir
    cats = CategoryTable()
    scene = json.loads((S / "scene.json").read_text(encoding="utf-8"))
    calib = json.loads((S / "calibration.json").read_text(encoding="utf-8"))

    cameras = {}
    for key, c in calib["sensors"].items():
        if c.get("modality") != "camera":
            continue
        t = c["transform_base_link_from_sensor"]
        P = np.asarray(c["intrinsics"]["P"], float).reshape(3, 4)
        cameras[c["sensor_id"]] = {
            "width": c["intrinsics"]["width"], "height": c["intrinsics"]["height"],
            "K": P[:3, :3].tolist(), "dist": None,
            "T_rig_from_cam": geo.make_T(geo.quat_to_matrix(t["rotation_xyzw"]), t["translation_xyz"]).tolist(),
        }
    on_disk = {cam: set(os.listdir(S / "camera" / cam)) if (S / "camera" / cam).is_dir() else set()
               for cam in cameras}

    boxes_by_frame = defaultdict(list)
    if (S / "labels" / "boxes_3d.jsonl").is_file():
        for b in _read_jsonl(S / "labels" / "boxes_3d.jsonl"):
            boxes_by_frame[b["frame_index"]].append(b)
    lidar_pts = defaultdict(int)          # (frame_index, object_id) -> max points over LiDARs
    sf = S / "labels" / "boxes_3d_sensor_frame"
    if sf.is_dir():
        for sensor in os.listdir(sf):
            p = sf / sensor / "boxes_3d.jsonl"
            if p.is_file():
                for b in _read_jsonl(p):
                    k = (b["frame_index"], b["object_id"])
                    lidar_pts[k] = max(lidar_pts[k], int(b.get("points_in_box", 0)))

    frames = []
    for s in _read_jsonl(S / "samples.jsonl"):
        images = {cam: f"scenes/{scene_dir}/{rel}" for cam, rel in s.get("cameras", {}).items()
                  if cam in on_disk and os.path.basename(rel) in on_disk[cam]}
        if not images:
            continue
        ep = s.get("ego_pose") or {}
        if ep.get("orientation_xyzw") is not None:
            R = geo.quat_to_matrix(ep["orientation_xyzw"])
            g_rig = R.T @ np.array([0.0, 0.0, -1.0])
            ego = {"gravity_rig": round_list(g_rig, 8), "gravity_source": "ego_pose",
                   "T_world_from_rig": geo.make_T(R, ep["position"]).tolist()}
        else:
            ego = {"gravity_rig": None, "gravity_source": None, "T_world_from_rig": None}
        ann = None
        if s.get("labels", {}).get("boxes_3d") is True:
            objs = []
            for b in boxes_by_frame.get(s["frame_index"], []):
                bx = b["box"]
                objs.append({"category": cats.map_label(NAME, b["category"]), "source_category": b["category"],
                             "track_id": b["object_id"], "center": round_list(bx["center"]),
                             "size_lwh": round_list(bx["size_lwh"]), "rotation_xyzw": round_list(bx["rotation_xyzw"], 8),
                             "attrs": {"lidar_points": lidar_pts.get((s["frame_index"], b["object_id"])) if lidar_pts else None}})
            ann = {"frame": "rig", "objects": objs}
        frames.append({"frame_index": s["frame_index"], "timestamp_ns": s["timestamp_ns"], "images": images,
                       "ego": ego, "sensors": empty_sensors(), "annotations": ann, "extra": {}})

    ts = np.array([f["timestamp_ns"] for f in frames], np.int64)
    fps = float(round(1e9 / np.median(np.diff(ts)), 3)) if len(ts) > 1 else None
    write_sequence(out_root, {
        "dataset": NAME, "seq_id": scene_dir, "rig_frame": "base_link",
        "native_fps": fps, "native_fps_source": "measured",
        "cameras": cameras,
        "meta": {"scene_id": scene["scene_id"], "split": split, "duration_s": scene.get("duration_s"),
                 "index_fps": scene.get("sample_rate_hz"), "warnings": scene.get("warnings", []),
                 "modalities": scene.get("modalities", [])},
    }, frames)
    return scene_dir, len(frames), sum(1 for f in frames if f["annotations"] is not None)


def convert(src_root, out_root, max_sequences=None, workers=4, log=print):
    src_root, out_root = Path(src_root), Path(out_root)
    ds = json.loads((src_root / "dataset.json").read_text(encoding="utf-8"))
    excluded = {e["scene_id"] for e in ds.get("consumer_excluded_scenes", [])}
    splits = {}
    for sp in ("train", "val", "test"):
        p = src_root / "splits" / "v1.0" / f"{sp}.txt"
        for sid in p.read_text(encoding="utf-8").split():
            splits[sid] = sp
    present = sorted(d.name for d in (src_root / "scenes").iterdir() if (d / "samples.jsonl").is_file())
    todo = []
    for d in present:
        sid = json.loads((src_root / "scenes" / d / "scene.json").read_text(encoding="utf-8"))["scene_id"]
        if sid in excluded:
            continue
        todo.append((d, splits.get(sid, "unassigned")))
    if max_sequences:
        todo = todo[:max_sequences]

    done = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(convert_scene, str(src_root), d, str(out_root), sp) for d, sp in todo]
        for i, f in enumerate(futs, 1):
            name, n, na = f.result()
            done.append((name, dict(todo)[name]))
            if i % 50 == 0 or i == len(futs):
                log(f"  {i}/{len(futs)} scenes")

    split_lists = defaultdict(list)
    for name, sp in done:
        split_lists[sp].append(name)
    write_dataset(out_root, {
        "name": NAME, "source_root": str(src_root.resolve()).replace("\\", "/"),
        "source_format": f"FZI-AURA {ds.get('format_version')}",
        "rig_frame": "base_link (X fwd, Y left, Z up)",
        "label_map": CategoryTable().maps[NAME],
        "splits": {k: sorted(v) for k, v in split_lists.items()},
        "excluded_sequences": sorted(_scene_dir_name(s) for s in excluded),
        "notes": ["Only frames whose image files exist are listed (camera_keyframes layer = 2 Hz).",
                  "LiDAR/radar not on disk; sensors.lidar left empty."],
    })
    return len(done)
