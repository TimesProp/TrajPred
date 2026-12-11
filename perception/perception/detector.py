"""Detector interface. A detector is created once (loads its model) and then
called once per Frame. Real models are added as new registered classes; the
pipeline, config and output format do not change.

    det = create_detector("my_model", categories=["car", "pedestrian"], params={...})
    result = det.process(frame)            # -> FrameResult, boxes in each camera's gcam
"""

from __future__ import annotations

import time

import numpy as np

from . import geometry as geo
from .categories import CategoryTable
from .schema import Detection, Frame, FrameResult

_REGISTRY: dict = {}


def register(name: str):
    def deco(cls):
        _REGISTRY[name] = cls
        cls.name = name
        return cls
    return deco


def available() -> list[str]:
    return sorted(_REGISTRY)


def create_detector(name: str, categories, params=None, category_table=None):
    if name not in _REGISTRY:
        raise KeyError(f"unknown detector {name!r}; available: {available()}")
    table = category_table or CategoryTable()
    unknown = [c for c in categories if c not in table]
    if unknown:
        raise KeyError(f"categories {unknown} not defined in categories.toml")
    return _REGISTRY[name](list(categories), table, **(params or {}))


class Detector:
    """Base class. Subclasses implement detect_camera (per image) or override process."""

    def __init__(self, categories, table, score_thr: float = 0.0, cameras=None):
        self.categories = categories
        self.table = table
        self.score_thr = score_thr
        self.cameras = cameras           # None = every camera in the frame

    # gravity handling shared by all detectors: frame data > assumed level camera
    @staticmethod
    def gravity_for(frame: Frame, cam_id: str):
        if frame.gravity_rig is not None:
            return geo.R_gcam_from_cam(frame.cameras[cam_id].gravity_cam(frame.gravity_rig)), frame.gravity_source
        return geo.R_gcam_from_cam([0.0, 1.0, 0.0]), "assumed"

    def detect_camera(self, frame: Frame, cam_id: str, R_gcam_from_cam: np.ndarray) -> list:
        raise NotImplementedError

    def process(self, frame: Frame) -> FrameResult:
        t0 = time.perf_counter()
        dets, Rs, src = [], {}, None
        for cam_id in frame.images:
            if self.cameras and cam_id not in self.cameras:
                continue
            R, src = self.gravity_for(frame, cam_id)
            Rs[cam_id] = R
            dets += [d for d in self.detect_camera(frame, cam_id, R)
                     if d.score >= self.score_thr and d.category in self.categories]
        return FrameResult(frame.seq_id, frame.frame_index, frame.timestamp_ns, dets, Rs, src,
                           process_ms=(time.perf_counter() - t0) * 1e3)


@register("null")
class NullDetector(Detector):
    """Detects nothing. For integrating the pipeline before a model exists."""

    def detect_camera(self, frame, cam_id, R):
        return []


@register("oracle")
class OracleDetector(Detector):
    """Returns ground truth (if the frame has it), converted exactly like a real
    detector's output must be: rig -> camera -> gcam, only objects visible in that
    camera. Used to verify converters, geometry and the pipeline end to end."""

    def __init__(self, categories, table, score_thr=0.0, cameras=None, min_depth=0.5, max_depth=150.0):
        super().__init__(categories, table, score_thr, cameras)
        self.min_depth, self.max_depth = min_depth, max_depth

    def detect_camera(self, frame, cam_id, R_gcam_from_cam):
        if not frame.gt_objects:
            return []
        cam = frame.cameras[cam_id]
        T_cam_from_rig = np.linalg.inv(cam.T_rig_from_cam)
        R_gcam_from_rig = R_gcam_from_cam @ T_cam_from_rig[:3, :3]
        out = []
        for o in frame.gt_objects:
            Ro = geo.quat_to_matrix(o.rotation_xyzw)
            pts_cam = geo.transform(T_cam_from_rig, geo.box_corners(o.center, o.size_lwh, Ro))
            c_cam = geo.transform(T_cam_from_rig, o.center[None])[0]
            if not (self.min_depth < c_cam[2] < self.max_depth) or (pts_cam[:, 2] <= 0.1).any():
                continue
            uv = geo.project(pts_cam, cam.K, cam.dist)
            x1, y1 = np.clip(uv.min(0), 0, [cam.width, cam.height])
            x2, y2 = np.clip(uv.max(0), 0, [cam.width, cam.height])
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue                                   # not in this image
            out.append(Detection(
                category=o.category, score=1.0, cam_id=cam_id,
                center=(R_gcam_from_cam @ c_cam).tolist(), size_lwh=o.size_lwh.tolist(),
                yaw=geo.yaw_of(R_gcam_from_rig @ Ro), bbox_2d=[x1, y1, x2, y2],
                track_id=o.track_id, attrs=dict(o.attrs)))
        return out
