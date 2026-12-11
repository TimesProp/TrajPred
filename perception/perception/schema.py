"""Unified data format (on disk) and runtime objects (in memory).

ON DISK  (written by converters, read by perception.dataset)   format "uds-v1"
------------------------------------------------------------------------------
unified/<dataset>/
  dataset.json                 dataset info, splits, category mapping used
  sequences/<seq_id>/
    sequence.json              rig + cameras (static, once per sequence)
    frames.jsonl               one line per time step (dynamic)

Original images are NOT copied: paths are relative to dataset.json["source_root"].

sequence.json
  { "format_version": "uds-v1", "dataset": "...", "seq_id": "...",
    "rig_frame": "base_link",                      # X fwd, Y left, Z up
    "native_fps": 2.0, "native_fps_source": "measured|assumed",
    "cameras": { "<cam_id>": {
        "width": 1920, "height": 1200,
        "K": [[fx,0,cx],[0,fy,cy],[0,0,1]], "dist": [k1,k2,p1,p2,k3] | null,
        "T_rig_from_cam": 4x4 } },                 # cam = OpenCV optical frame
    "num_frames": 40, "meta": {...} }              # weather, map, ... (free)

frames.jsonl (one line)
  { "frame_index": 0, "timestamp_ns": 1747416768600000000,
    "images": {"<cam_id>": "relative/path.jpg", ...},
    "ego": { "gravity_rig": [gx,gy,gz],            # unit vector pointing down, in rig frame
             "gravity_source": "ego_pose|level_frame|imu|null",
             "T_world_from_rig": 4x4 | null },
    "sensors": { "depth": {}, "lidar": {}, "imu": null },   # reserved slots, {cam_id: path}
    "annotations": null | { "frame": "rig", "objects": [
        { "category": "car",                       # unified name (configs/categories.toml)
          "source_category": "car",
          "track_id": "car:1",
          "center": [x,y,z], "size_lwh": [l,w,h], "rotation_xyzw": [qx,qy,qz,qw],
          "attrs": {"visibility": 0.8, "lidar_points": 12, ...} } ] },
    "extra": {} }

IN MEMORY  (what flows through the real-time pipeline)
------------------------------------------------------
CameraInfo    static per camera (from sequence.json, or from a live camera's calibration)
Frame         one time step: images of all requested cameras + optional data
Detection     one detected object, 3D box in that camera's gcam frame
FrameResult   detector output for one Frame, with timing
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

FORMAT_VERSION = "uds-v1"


@dataclass
class CameraInfo:
    cam_id: str
    width: int
    height: int
    K: np.ndarray                      # 3x3
    dist: Optional[np.ndarray]         # None = no distortion
    T_rig_from_cam: np.ndarray         # 4x4

    @staticmethod
    def from_dict(cam_id: str, d: dict) -> "CameraInfo":
        return CameraInfo(cam_id, int(d["width"]), int(d["height"]), np.asarray(d["K"], float),
                          None if d.get("dist") is None else np.asarray(d["dist"], float),
                          np.asarray(d["T_rig_from_cam"], float))

    def to_dict(self) -> dict:
        return {"width": self.width, "height": self.height, "K": self.K.tolist(),
                "dist": None if self.dist is None else self.dist.tolist(),
                "T_rig_from_cam": self.T_rig_from_cam.tolist()}

    def gravity_cam(self, gravity_rig) -> np.ndarray:
        return self.T_rig_from_cam[:3, :3].T @ np.asarray(gravity_rig, float)


@dataclass
class Object3D:
    """Ground-truth object (rig frame) as stored in frames.jsonl."""
    category: str
    center: np.ndarray
    size_lwh: np.ndarray
    rotation_xyzw: np.ndarray
    track_id: Optional[str] = None
    source_category: Optional[str] = None
    attrs: dict = field(default_factory=dict)

    @staticmethod
    def from_dict(d: dict) -> "Object3D":
        return Object3D(d["category"], np.asarray(d["center"], float), np.asarray(d["size_lwh"], float),
                        np.asarray(d["rotation_xyzw"], float), d.get("track_id"),
                        d.get("source_category"), dict(d.get("attrs") or {}))


@dataclass
class Frame:
    seq_id: str
    frame_index: int
    timestamp_ns: int
    cameras: dict                       # cam_id -> CameraInfo
    images: dict                        # cam_id -> HxWx3 uint8 (RGB)
    gravity_rig: Optional[np.ndarray] = None
    gravity_source: Optional[str] = None
    T_world_from_rig: Optional[np.ndarray] = None
    sensors: dict = field(default_factory=dict)     # depth / lidar / imu ... (reserved)
    gt_objects: Optional[list] = None               # list[Object3D] in rig, None = not annotated
    extra: dict = field(default_factory=dict)
    t_emitted: float = 0.0                          # wall clock when the source emitted it


@dataclass
class Detection:
    category: str
    score: float
    cam_id: str
    center: list                         # gcam of cam_id, m (geometric center)
    size_lwh: list
    yaw: float                           # rad around gcam Z
    bbox_2d: Optional[list] = None       # [x1, y1, x2, y2] pixels
    track_id: Optional[str] = None
    attrs: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"category": self.category, "score": float(self.score), "cam_id": self.cam_id,
                "center": [float(v) for v in self.center], "size_lwh": [float(v) for v in self.size_lwh],
                "yaw": float(self.yaw), "bbox_2d": None if self.bbox_2d is None else [float(v) for v in self.bbox_2d],
                "track_id": self.track_id, "attrs": self.attrs}


@dataclass
class FrameResult:
    seq_id: str
    frame_index: int
    timestamp_ns: int
    detections: list                     # list[Detection]
    R_gcam_from_cam: dict                # cam_id -> 3x3 used for that camera
    gravity_source: Optional[str]
    latency_ms: float = 0.0              # emitted -> result ready
    process_ms: float = 0.0              # detector time only
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"format_version": FORMAT_VERSION, "seq_id": self.seq_id, "frame_index": self.frame_index,
                "timestamp_ns": self.timestamp_ns, "frame": "gcam",
                "gravity_source": self.gravity_source,
                "R_gcam_from_cam": {k: np.asarray(v).tolist() for k, v in self.R_gcam_from_cam.items()},
                "latency_ms": round(self.latency_ms, 3), "process_ms": round(self.process_ms, 3),
                "detections": [d.to_dict() for d in self.detections], "extra": self.extra}
