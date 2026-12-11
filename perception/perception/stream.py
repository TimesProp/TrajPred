"""Real-time style pipeline: a source emits Frames at a configurable rate, a
detector consumes them, results are collected with timing statistics.

The source runs in its own thread (like a camera driver). If the detector is
slower than the source, `drop_policy` decides what happens:
  "drop_oldest" : keep only the newest frames (real-time behaviour, frames are skipped)
  "block"       : the source waits (offline behaviour, nothing is skipped)

Swapping ReplaySource for a live camera source changes nothing downstream.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Iterator, Optional

import numpy as np

from .dataset import UnifiedDataset

_STOP = object()


class ReplaySource:
    """Replays one or more unified datasets as a camera stream.

    fps   : emission rate. None = use each sequence's native fps.
    speed : only for fps=None; 2.0 = twice as fast as recorded.
    realtime=False emits as fast as possible (for offline processing).
    """

    def __init__(self, dataset_roots, split="val", sequences=None, cameras=None, fps: Optional[float] = 10.0,
                 speed: float = 1.0, realtime: bool = True, stride: int = 1, max_frames: Optional[int] = None,
                 only_annotated: bool = False, loop: bool = False, decode_workers: int = 8):
        self.decode_workers = decode_workers
        self.datasets = [UnifiedDataset(r) for r in dataset_roots]
        self.split, self.sequences, self.cameras = split, sequences, cameras
        self.fps, self.speed, self.realtime = fps, speed, realtime
        self.stride, self.max_frames = max(1, stride), max_frames
        self.only_annotated, self.loop = only_annotated, loop
        self.warnings: list[str] = []

    def _items(self):
        for ds in self.datasets:
            ids = self.sequences or ds.sequence_ids(self.split)
            for sid in ids:
                if sid not in ds.all_sequence_ids:
                    continue
                seq = ds.sequence(sid)
                if self.fps and seq.native_fps and self.fps > seq.native_fps + 1e-6:
                    msg = (f"{ds.name}/{sid}: requested {self.fps} fps > native {seq.native_fps} fps; "
                           "frames are replayed faster than recorded")
                    if msg not in self.warnings:
                        self.warnings.append(msg)
                recs = list(seq.records())[::self.stride]
                for rec in recs:
                    if self.only_annotated and rec.get("annotations") is None:
                        continue
                    if self.cameras and not any(c in rec["images"] for c in self.cameras):
                        continue
                    yield seq, rec

    def __iter__(self) -> Iterator:
        from concurrent.futures import ThreadPoolExecutor
        ex = ThreadPoolExecutor(self.decode_workers) if self.decode_workers > 1 else None
        try:
            yield from self._emit(ex)
        finally:
            if ex:
                ex.shutdown(wait=False)

    def _emit(self, ex) -> Iterator:
        n = 0
        t_start = time.perf_counter()
        t0_ns = None
        while True:
            for seq, rec in self._items():
                if self.max_frames and n >= self.max_frames:
                    return
                if self.realtime:
                    if self.fps:
                        target = t_start + n / self.fps
                    else:
                        t0_ns = rec["timestamp_ns"] if t0_ns is None else t0_ns
                        target = t_start + (rec["timestamp_ns"] - t0_ns) / 1e9 / self.speed
                    wait = target - time.perf_counter()
                    if wait > 0:
                        time.sleep(wait)
                frame = seq.load_frame(rec, self.cameras, executor=ex)
                frame.t_emitted = time.perf_counter()
                frame.extra["source_lag_ms"] = (frame.t_emitted - target) * 1e3 if self.realtime else 0.0
                n += 1
                yield frame
            if not self.loop:
                return
            t0_ns = None


@dataclass
class RunStats:
    emitted: int = 0
    processed: int = 0
    dropped: int = 0
    wall_s: float = 0.0
    latency_ms: list = field(default_factory=list)
    process_ms: list = field(default_factory=list)
    source_lag_ms: list = field(default_factory=list)

    def summary(self, target_fps=None) -> dict:
        def pct(x, q):
            return round(float(np.percentile(x, q)), 2) if x else None
        return {
            "target_fps": target_fps,
            "emitted": self.emitted, "processed": self.processed, "dropped": self.dropped,
            "achieved_fps": round(self.processed / self.wall_s, 2) if self.wall_s else None,
            "latency_ms_p50": pct(self.latency_ms, 50), "latency_ms_p95": pct(self.latency_ms, 95),
            "process_ms_p50": pct(self.process_ms, 50), "process_ms_p95": pct(self.process_ms, 95),
            "source_lag_ms_p95": pct(self.source_lag_ms, 95),
            # source: could it deliver frames on time?  detector: could it process them in time?
            "source_keeps_up": (pct(self.source_lag_ms, 95) or 0) < 1000 / target_fps if target_fps else None,
            "detector_keeps_up": (self.dropped == 0 and (pct(self.process_ms, 95) or 0) < 1000 / target_fps)
            if target_fps else None,
        }


def run(source, detector, on_result=None, queue_size: int = 2, drop_policy: str = "drop_oldest") -> RunStats:
    if drop_policy not in ("drop_oldest", "block"):
        raise ValueError(drop_policy)
    q: queue.Queue = queue.Queue(maxsize=max(1, queue_size))
    stats = RunStats()
    err: list = []

    def produce():
        try:
            for fr in source:
                stats.emitted += 1
                stats.source_lag_ms.append(fr.extra.get("source_lag_ms", 0.0))
                if drop_policy == "block":
                    q.put(fr)
                else:
                    while True:
                        try:
                            q.put_nowait(fr)
                            break
                        except queue.Full:
                            try:
                                q.get_nowait()
                                stats.dropped += 1
                            except queue.Empty:
                                pass
        except BaseException as e:      # surface source errors in the main thread
            err.append(e)
        finally:
            q.put(_STOP)

    th = threading.Thread(target=produce, daemon=True)
    t0 = time.perf_counter()
    th.start()
    while True:
        fr = q.get()
        if fr is _STOP:
            break
        res = detector.process(fr)
        res.latency_ms = (time.perf_counter() - fr.t_emitted) * 1e3
        stats.processed += 1
        stats.latency_ms.append(res.latency_ms)
        stats.process_ms.append(res.process_ms)
        if on_result:
            on_result(fr, res)
    th.join()
    stats.wall_s = time.perf_counter() - t0
    if err:
        raise err[0]
    return stats
