import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perception import geometry as geo                       # noqa: E402
from perception.categories import CategoryTable              # noqa: E402
from perception.config import load_config                     # noqa: E402
from perception.convert.common import write_dataset, write_sequence   # noqa: E402
from perception.dataset import UnifiedDataset                # noqa: E402
from perception.detector import Detector, create_detector, register   # noqa: E402
from perception.stream import ReplaySource, run              # noqa: E402

UNIFIED = ROOT.parent / "data" / "unified"


# ------------------------------------------------------------------ geometry

def test_quaternion_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = geo.quat_to_matrix(q)
        np.testing.assert_allclose(geo.quat_to_matrix(geo.matrix_to_quat(R)), R, atol=1e-9)


def test_gcam_level_camera():
    R = geo.R_gcam_from_cam([0, 1, 0])
    np.testing.assert_allclose(R @ [0, 0, 1], [1, 0, 0], atol=1e-12)    # optical axis -> forward
    np.testing.assert_allclose(R @ [0, 1, 0], [0, 0, -1], atol=1e-12)   # image down -> down
    np.testing.assert_allclose(R @ [1, 0, 0], [0, -1, 0], atol=1e-12)   # image right -> right


def test_projection_distortion_zero_equals_pinhole():
    K = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1.0]])
    p = np.array([[0.3, -0.2, 4.0], [1.0, 1.0, 10.0]])
    np.testing.assert_allclose(geo.project(p, K, [0, 0, 0, 0, 0]), geo.project(p, K, None))


# ------------------------------------------------------------------ config & categories

def test_config_overrides():
    cfg = load_config(overrides=["stream.fps=15", 'detector.categories=["car"]', "detector.name=oracle"])
    assert cfg["stream"]["fps"] == 15 and cfg["detector"]["categories"] == ["car"]
    assert cfg["detector"]["name"] == "oracle"


def test_category_maps_cover_and_resolve():
    t = CategoryTable()
    assert t.map_label("fzi-aura", "person") == "pedestrian"
    assert t.map_label("griffin", "bicycle") == "cyclist"
    with pytest.raises(KeyError):
        t.map_label("griffin", "spaceship")
    assert t["box"].yaw_symmetry_deg == 90          # new categories need no dataset


def test_unknown_category_rejected():
    with pytest.raises(KeyError):
        create_detector("null", ["car", "unicorn"])


# ------------------------------------------------------------------ tiny synthetic unified dataset

@pytest.fixture()
def tiny(tmp_path):
    """One sequence, one level camera at the rig origin, a car 10 m ahead."""
    src = tmp_path / "src"
    (src / "img").mkdir(parents=True)
    W, H = 64, 48
    K = [[50, 0, 32], [0, 50, 24], [0, 0, 1]]
    # camera optical frame -> rig (X fwd, Y left, Z up): x_cam=-Y, y_cam=-Z, z_cam=X
    R_rig_cam = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    frames = []
    for i in range(20):
        Image.new("RGB", (W, H), (i * 10, 0, 0)).save(src / "img" / f"{i}.png")
        frames.append({"frame_index": i, "timestamp_ns": i * 100_000_000, "images": {"cam": f"img/{i}.png"},
                       "ego": {"gravity_rig": [0, 0, -1], "gravity_source": "level_frame", "T_world_from_rig": None},
                       "sensors": {}, "extra": {},
                       "annotations": {"frame": "rig", "objects": [
                           {"category": "car", "center": [10, 0, -1], "size_lwh": [4, 2, 1.5],
                            "rotation_xyzw": geo.matrix_to_quat(geo.euler_zyx_deg(0, 0, 30)), "attrs": {}}]}})
    out = tmp_path / "unified"
    write_sequence(out, {"dataset": "tiny", "seq_id": "s0", "rig_frame": "rig", "native_fps": 10.0,
                         "cameras": {"cam": {"width": W, "height": H, "K": K, "dist": None,
                                             "T_rig_from_cam": geo.make_T(R_rig_cam, [0, 0, 0]).tolist()}},
                         "meta": {}}, frames)
    write_dataset(out, {"name": "tiny", "source_root": str(src), "label_map": {}, "splits": {"val": ["s0"]}})
    return out


def test_oracle_output_in_gcam(tiny):
    det = create_detector("oracle", ["car"])
    fr = next(iter(ReplaySource([tiny], realtime=False)))
    res = det.process(fr)
    (d,) = res.detections
    np.testing.assert_allclose(d.center, [10, 0, -1], atol=1e-9)     # level camera at origin: gcam == rig
    assert math.degrees(d.yaw) == pytest.approx(30)
    assert res.gravity_source == "level_frame"
    json.dumps(res.to_dict())


def test_stream_paces_at_requested_fps(tiny):
    src = ReplaySource([tiny], fps=40.0, realtime=True, max_frames=12)
    t = time.perf_counter()
    stats = run(src, create_detector("null", ["car"]), drop_policy="block")
    dt = time.perf_counter() - t
    assert stats.processed == 12
    assert 11 / 40 * 0.9 < dt < 11 / 40 + 0.5


def test_slow_detector_drops_frames_in_realtime_mode(tiny):
    @register("slow_test")
    class Slow(Detector):
        def detect_camera(self, frame, cam_id, R):
            time.sleep(0.05)
            return []
    src = ReplaySource([tiny], fps=100.0, realtime=True)
    stats = run(src, create_detector("slow_test", ["car"]), queue_size=1, drop_policy="drop_oldest")
    assert stats.emitted == 20 and stats.dropped > 0 and stats.processed + stats.dropped == 20
    stats2 = run(ReplaySource([tiny], fps=100.0, realtime=True), create_detector("slow_test", ["car"]),
                 drop_policy="block")
    assert stats2.processed == 20 and stats2.dropped == 0


def test_requesting_more_than_native_fps_warns(tiny):
    src = ReplaySource([tiny], fps=30.0, realtime=False, max_frames=1)
    list(src)
    assert src.warnings


# ------------------------------------------------------------------ real converted data (skipped if absent)

need = lambda name: pytest.mark.skipif(not (UNIFIED / name / "dataset.json").is_file(),
                                       reason=f"run scripts/convert.py for {name} first")


@need("griffin")
def test_griffin_ground_is_flat_and_objects_upright():
    ds = UnifiedDataset(UNIFIED / "griffin")
    seq = ds.sequence(ds.all_sequence_ids[3])
    for rec in list(seq.records())[::30]:
        fr = seq.load_frame(rec, load_images=False)
        alt = fr.extra["carla_pose"]["z"]
        up = -fr.gravity_rig / np.linalg.norm(fr.gravity_rig)
        bottoms = [o.center @ up - o.size_lwh[2] / 2 for o in fr.gt_objects]
        assert np.median(np.abs(np.array(bottoms) + alt)) < 0.3          # boxes stand on the ground
        tilt = [np.degrees(np.arccos(np.clip(geo.quat_to_matrix(o.rotation_xyzw)[:, 2] @ up, -1, 1)))
                for o in fr.gt_objects]
        assert np.median(tilt) < 3                                       # objects upright w.r.t. gravity


@need("fzi-aura")
def test_fzi_frames_have_images_and_visible_objects():
    ds = UnifiedDataset(UNIFIED / "fzi-aura")
    assert set(ds.info["splits"]) >= {"train", "val", "test"}
    seq = ds.sequence(ds.sequence_ids("val")[0])
    rec = next(r for r in seq.records() if r["annotations"] and r["annotations"]["objects"])
    fr = seq.load_frame(rec)
    assert all(img.ndim == 3 and img.shape[2] == 3 for img in fr.images.values())
    res = create_detector("oracle", sorted(set(ds.info["label_map"].values()))).process(fr)
    assert res.detections and res.gravity_source == "ego_pose"
