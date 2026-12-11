from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..schema import FORMAT_VERSION


def _default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def dump_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=_default), encoding="utf-8")


def write_sequence(out_root: Path, seq: dict, frames: list) -> None:
    """seq: sequence.json content (without format_version / num_frames); frames: frames.jsonl rows."""
    d = out_root / "sequences" / seq["seq_id"]
    seq = {"format_version": FORMAT_VERSION, **seq, "num_frames": len(frames)}
    dump_json(d / "sequence.json", seq)
    with (d / "frames.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for fr in frames:
            f.write(json.dumps(fr, default=_default, separators=(",", ":")) + "\n")


def write_dataset(out_root: Path, info: dict) -> None:
    dump_json(out_root / "dataset.json", {"format_version": FORMAT_VERSION, **info})


def empty_sensors() -> dict:
    return {"depth": {}, "lidar": {}, "imu": None}


def round_list(a, nd=6):
    return [round(float(v), nd) for v in np.asarray(a).ravel()]
