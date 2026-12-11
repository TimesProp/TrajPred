from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "configs" / "categories.toml"


@dataclass(frozen=True)
class Category:
    name: str
    prompt: str
    yaw_symmetry_deg: float = 360
    upright: bool = True
    iou_thr: float = 0.5


class CategoryTable:
    def __init__(self, path=DEFAULT_PATH):
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        self.categories = {n: Category(name=n, **v) for n, v in raw.get("category", {}).items()}
        self.maps = raw.get("map", {})
        for ds, m in self.maps.items():
            bad = {v for v in m.values() if v not in self.categories}
            if bad:
                raise ValueError(f"[map.{ds}] maps to undefined categories {bad}")

    def __getitem__(self, name) -> Category:
        return self.categories[name]

    def __contains__(self, name) -> bool:
        return name in self.categories

    def names(self) -> list[str]:
        return list(self.categories)

    def map_label(self, dataset: str, label: str) -> str:
        """Dataset label -> unified name. Unknown labels raise so nothing is silently dropped."""
        try:
            return self.maps[dataset][label]
        except KeyError:
            raise KeyError(f"label {label!r} of dataset {dataset!r} has no entry in categories.toml") from None
