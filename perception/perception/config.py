"""Config = configs/default.toml, overlaid by an optional user TOML file, overlaid
by command-line overrides like  stream.fps=15  detector.categories=["car"] ."""

from __future__ import annotations

import copy
import tomllib
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "configs" / "default.toml"


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _parse_value(s: str):
    try:
        return tomllib.loads(f"v = {s}")["v"]
    except tomllib.TOMLDecodeError:
        return s                                # bare string


def load_config(path=None, overrides=()) -> dict:
    with open(DEFAULT, "rb") as f:
        cfg = tomllib.load(f)
    if path:
        with open(path, "rb") as f:
            cfg = _merge(cfg, tomllib.load(f))
    for ov in overrides:
        key, _, val = ov.partition("=")
        if not _:
            raise ValueError(f"override must look like section.key=value, got {ov!r}")
        node = cfg
        *parents, leaf = key.strip().split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = _parse_value(val.strip())
    return cfg
