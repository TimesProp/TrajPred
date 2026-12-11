"""Run the real-time pipeline from a config.

    python scripts/run_stream.py                                   # configs/default.toml
    python scripts/run_stream.py --config my.toml stream.fps=15 detector.name=oracle
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from perception import detector as det_mod   # noqa: E402
from perception.config import load_config     # noqa: E402
from perception.stream import ReplaySource, run   # noqa: E402
from perception.visualize import draw_frame_result, grid   # noqa: E402


def _path(p):
    p = Path(p)
    return p if p.is_absolute() else (ROOT / p).resolve()


def build_source(cfg):
    s, st = cfg["source"], cfg["stream"]
    if s["type"] != "replay":
        raise NotImplementedError(f"source type {s['type']!r} (only 'replay' for now)")
    return ReplaySource([_path(d) for d in s["datasets"]], split=s["split"], sequences=s["sequences"] or None,
                        cameras=s["cameras"] or None, fps=st["fps"] or None, speed=st["speed"],
                        realtime=st["realtime"], stride=s["stride"], max_frames=s["max_frames"] or None,
                        only_annotated=s["only_annotated"], loop=s["loop"],
                        decode_workers=st.get("decode_workers", 8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("overrides", nargs="*", help="section.key=value")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    d = cfg["detector"]
    detector = det_mod.create_detector(d["name"], d["categories"], {"score_thr": d["score_thr"], **d.get("params", {})})
    source = build_source(cfg)
    out = _path(cfg["output"]["dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config_used.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    res_f = (out / "results.jsonl").open("w", encoding="utf-8", newline="\n") if cfg["output"]["save_results"] else None
    vis_every = cfg["output"]["vis_every"]
    count = [0]

    def on_result(frame, res):
        count[0] += 1
        if res_f:
            res_f.write(json.dumps({"dataset": frame.extra.get("dataset"), **res.to_dict()}) + "\n")
        if vis_every and count[0] % vis_every == 0:
            (out / "vis").mkdir(exist_ok=True)
            ims = draw_frame_result(frame, res, max_width=640)
            grid(ims.values()).save(out / "vis" / f"{frame.extra.get('dataset')}_{frame.seq_id}_{frame.frame_index}.jpg")

    stats = run(source, detector, on_result, queue_size=cfg["stream"]["queue_size"],
                drop_policy=cfg["stream"]["drop_policy"])
    if res_f:
        res_f.close()
    summary = {**stats.summary(cfg["stream"]["fps"] or None), "warnings": source.warnings}
    (out / "stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
