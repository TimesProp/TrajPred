"""Read a unified (uds-v1) dataset."""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
from PIL import Image

from .schema import FORMAT_VERSION, CameraInfo, Frame, Object3D


def load_rgb(path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


class Sequence:
    def __init__(self, dataset: "UnifiedDataset", seq_dir: Path):
        self.dataset = dataset
        self.dir = seq_dir
        self.info = json.loads((seq_dir / "sequence.json").read_text(encoding="utf-8"))
        if self.info.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"{seq_dir}: format {self.info.get('format_version')} != {FORMAT_VERSION}")
        self.seq_id = self.info["seq_id"]
        self.cameras = {k: CameraInfo.from_dict(k, v) for k, v in self.info["cameras"].items()}

    @property
    def native_fps(self) -> Optional[float]:
        return self.info.get("native_fps")

    def records(self) -> Iterator[dict]:
        with (self.dir / "frames.jsonl").open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

    def load_frame(self, rec: dict, cameras=None, load_images: bool = True, executor=None) -> Frame:
        """executor: optional concurrent.futures executor to decode cameras in parallel."""
        cams = [c for c in (cameras or self.cameras) if c in rec["images"]]
        root = self.dataset.source_root
        imgs = {}
        if load_images:
            paths = [root / rec["images"][c] for c in cams]
            loaded = executor.map(load_rgb, paths) if executor else map(load_rgb, paths)
            imgs = dict(zip(cams, loaded))
        ego = rec.get("ego") or {}
        ann = rec.get("annotations")
        return Frame(
            seq_id=self.seq_id, frame_index=rec["frame_index"], timestamp_ns=rec["timestamp_ns"],
            cameras={c: self.cameras[c] for c in cams}, images=imgs,
            gravity_rig=None if ego.get("gravity_rig") is None else np.asarray(ego["gravity_rig"], float),
            gravity_source=ego.get("gravity_source"),
            T_world_from_rig=None if ego.get("T_world_from_rig") is None else np.asarray(ego["T_world_from_rig"]),
            sensors=rec.get("sensors") or {},
            gt_objects=None if ann is None else [Object3D.from_dict(o) for o in ann["objects"]],
            extra={"dataset": self.dataset.name, "image_paths": {c: str(root / rec["images"][c]) for c in cams},
                   **(rec.get("extra") or {})},
        )


class UnifiedDataset:
    def __init__(self, root):
        self.root = Path(root)
        self.info = json.loads((self.root / "dataset.json").read_text(encoding="utf-8"))
        self.name = self.info["name"]
        self.source_root = Path(self.info["source_root"])

    @cached_property
    def all_sequence_ids(self) -> list[str]:
        return sorted(p.name for p in (self.root / "sequences").iterdir() if (p / "sequence.json").is_file())

    def sequence_ids(self, split: Optional[str] = None) -> list[str]:
        if split in (None, "all"):
            return self.all_sequence_ids
        return list(self.info.get("splits", {}).get(split, []))

    def sequence(self, seq_id: str) -> Sequence:
        return Sequence(self, self.root / "sequences" / seq_id)
