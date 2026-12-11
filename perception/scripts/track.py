"""Multi-object tracking + trajectory prediction on top of the depth model, with the motion handled in 3D.

    # CARLA sequences (labels with ids): metrics + one video and one tracks file per sequence
    python perception/scripts/track.py YOLOX/YOLOX_outputs/yolox_s_carla_depth/best_ckpt.pth data/labels/carla_track/val.jsonl --save-dir results/track
    # a real video or a folder of frames (K from the field of view; camera pitch/roll in degrees if known)
    python perception/scripts/track.py <ckpt> some.mp4 --fov 87 --pitch -5 --save-dir results/track_real

Ground frame (all motion lives here): origin at the camera, X forward and Y left along the ground, Z up along
gravity, i.e. the camera frame with its pitch and roll taken out. Label files give pitch/roll per frame (CARLA pose);
for a video use --pitch/--roll (0 = camera level). --no-level uses the camera frame itself (the old behaviour).

Per frame:
  1. detector (predict_xyz.predict) with a low score threshold
  2. association, as in ByteTrack (Zhang et al. 2022), on image boxes predicted by a constant-velocity Kalman filter:
       a. high-score detections  <-> confirmed tracks (also lost ones)   IoU >= --match-iou
       b. low-score detections   <-> confirmed tracks still unmatched that were seen in the previous frame  IoU >= 0.5
       c. remaining high-score   <-> tentative tracks (seen once)          IoU >= 0.3
       d. remaining detections with score >= --new-thresh start a tentative track; it is confirmed when matched again
       e. a track not matched for --buffer seconds is deleted
  3. 3D: each detection -> its ground point (box bottom centre at the predicted distance) -> ground frame.
     A 3D Kalman filter per track (position + velocity, constant velocity) smooths it. The distance error lies along
     the viewing ray, so the measurement noise is an ellipsoid along the ray, rotated into the ground frame.
     A measurement more than --gate sigmas off is trusted less (a jumping box cannot pull the track away).
     Ground constraint (--cam-height): a ground point must lie on the ground, Z = -camera height. This extra
     measurement fixes the position along the ray where the distance is unsure. "auto" = camera height estimated
     as the median ground-point height of the detections in the sequence so far.
  4. prediction on the ground for each --horizons; only for tracks older than --min-history; speed 0 when slower
     than --static-speed. --motion cv: straight line, position + velocity * h. --motion ctrv (default): constant
     speed and turn rate; the turn rate is the slope of the filtered heading over the last --turn-window seconds
     (used only when clearly above the heading noise, --turn-sigma), so a track that has been bending keeps
     bending (an arc); limited to --max-turn. Vehicles only unless --person-turn.
  5. drawing: past positions (ground frame, last 3 s) and predicted positions are projected back into the image.
Output per track and frame: id, category (score-weighted vote over the track), bbox_2d, ground = smoothed ground
point [X, Y, Z], vel = [vX, vY, vZ] m/s, ground_raw = this frame's measurement, xyz_raw = detector output (camera
frame, object centre), future = [[h, X, Y, 1-sigma radius], ...] or null.

Evaluation (label file only): CLEAR-MOT (MOTA, ID switches), IDF1, ground-plane position / velocity / heading error
against the labels (label centre -> ground frame), jitter, and the prediction error after each horizon.
Labels more than 50% occluded or larger than 20% of the image (not used for detector training) are "ignore":
missing them is not an error, and a track on them is not a false positive.
"""

import argparse
import colorsys
import json
import math
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict_xyz import WORKSPACE, load_model, predict   # noqa: E402


# ---------------------------------------------------------------------------- matching helpers
def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def match(iou, thr):
    """Hungarian on IoU. Returns pairs with IoU >= thr, unmatched rows, unmatched columns."""
    if iou.size == 0:
        return [], list(range(iou.shape[0])), list(range(iou.shape[1]))
    r, c = linear_sum_assignment(-iou)
    pairs = [(i, j) for i, j in zip(r, c) if iou[i, j] >= thr]
    mr, mc = {i for i, _ in pairs}, {j for _, j in pairs}
    return pairs, [i for i in range(iou.shape[0]) if i not in mr], [j for j in range(iou.shape[1]) if j not in mc]


# ---------------------------------------------------------------------------- 3D geometry
def level_rotation(pitch, roll):
    """Camera frame (forward, left, up) -> ground frame (same origin and heading, Z along gravity).
    CARLA angles in degrees, pitch > 0 = looking up (checked against the CARLA world poses: error < 1 mm)."""
    p, r = math.radians(pitch), math.radians(roll)
    Rp = np.array([[math.cos(p), 0, -math.sin(p)], [0, 1, 0], [math.sin(p), 0, math.cos(p)]])
    Rr = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    return Rp @ Rr


def ground_point_cam(box, z, K):
    """Bottom centre of the box at forward distance z, camera frame."""
    fx, fy, cx, cy = K
    u, v = (box[0] + box[2]) / 2, box[3]
    return np.array([z, -(u - cx) * z / fx, -(v - cy) * z / fy])


def ray_cov(p_cam):
    """Measurement noise of a camera-frame point: ~6 % along the viewing ray (the distance), small across it."""
    d = np.linalg.norm(p_cam)
    ray = p_cam / d
    along, across = 0.06 * d + 0.1, 0.01 * d + 0.05
    return across ** 2 * np.eye(3) + (along ** 2 - across ** 2) * np.outer(ray, ray)


def project(P, R, K):
    """Ground-frame points (n x 3) -> pixels; points behind or very close to the camera are dropped."""
    fx, fy, cx, cy = K
    out = []
    for f, l, u in np.atleast_2d(P) @ R:            # R.T @ p for every row
        if f > 0.3:
            out.append((int(cx - l * fx / f), int(cy - u * fy / f)))
    return out


# ---------------------------------------------------------------------------- Kalman filters
def xyah(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, w / h, h])


class KF2D:
    """Image box (cx, cy, aspect, h) + velocities per frame; noise relative to box height (DeepSORT/ByteTrack).
    Only used for association."""
    F = np.eye(8) + np.eye(8, k=4)
    H = np.eye(4, 8)
    WP, WV = 1 / 20, 1 / 160

    def __init__(self, z):
        h = z[3]
        self.x = np.r_[z, np.zeros(4)]
        self.P = np.diag(np.square([2 * self.WP * h, 2 * self.WP * h, 1e-2, 2 * self.WP * h,
                                    10 * self.WV * h, 10 * self.WV * h, 1e-5, 10 * self.WV * h]))

    def predict(self, lost):
        if lost:
            self.x[7] = 0                                    # do not let the height run away while unseen
        h = self.x[3]
        q = np.square([self.WP * h, self.WP * h, 1e-2, self.WP * h, self.WV * h, self.WV * h, 1e-5, self.WV * h])
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + np.diag(q)

    def update(self, z):
        h = self.x[3]
        S = self.H @ self.P @ self.H.T + np.diag(np.square([self.WP * h, self.WP * h, 1e-1, self.WP * h]))
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(8) - K @ self.H) @ self.P

    def box(self):
        cx, cy, a, h = self.x[:4]
        return [cx - a * h / 2, cy - h / 2, cx + a * h / 2, cy + h / 2]


class KF3D:
    """Ground point (X, Y, Z) in metres + velocities in m/s, ground frame, constant velocity."""

    def __init__(self, p, cov, acc):
        self.acc = np.array([acc, acc, 0.2 * acc])            # little vertical motion on the ground
        self.x = np.r_[p, np.zeros(3)]
        self.P = np.zeros((6, 6))
        self.P[:3, :3] = cov
        self.P[3:, 3:] = np.diag([4.0, 4.0, 0.25])

    def predict(self, dt):
        F = np.eye(6) + dt * np.eye(6, k=3)
        G = np.r_[np.full(3, dt * dt / 2), np.full(3, dt)]
        A = np.r_[self.acc, self.acc]
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + np.outer(G * A, G * A) * np.kron(np.ones((2, 2)), np.eye(3))

    def update(self, z, R, H, gate):
        """Generic update; a measurement more than `gate` sigmas off gets its noise scaled up."""
        y = np.atleast_1d(z - H @ self.x)
        d2 = float(y @ np.linalg.inv(H @ self.P @ H.T + R) @ y)
        lim = len(y) * gate ** 2
        if gate > 0 and d2 > lim:
            R = R * d2 / lim
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ H) @ self.P

    def future(self, horizons, static_speed, omega=0.0, step=0.05):
        """On the ground: (X, Y) after h seconds + 1-sigma radius. omega = 0: constant velocity (straight line);
        omega != 0: constant speed and turn rate (CTRV), the heading turns by omega rad/s -> an arc."""
        speed = float(np.hypot(*self.x[3:5]))
        if speed < static_speed:
            speed = 0.0
        th = math.atan2(self.x[4], self.x[3])
        X, Y, t, out = float(self.x[0]), float(self.x[1]), 0.0, []
        for h in horizons:
            while t < h - 1e-9:                                 # integrate the arc in small steps
                dt = min(step, h - t)
                a = th + omega * (t + dt / 2)                   # heading at the middle of the step
                X, Y, t = X + speed * math.cos(a) * dt, Y + speed * math.sin(a) * dt, t + dt
            F = np.eye(6) + h * np.eye(6, k=3)
            P = F @ self.P @ F.T
            out.append([h, round(X, 2), round(Y, 2), round(float(np.sqrt(P[0, 0] + P[1, 1])), 2)])
        return out


# ---------------------------------------------------------------------------- tracker
def measure(det, R, K):
    """Detection -> ground point in the ground frame + its noise covariance."""
    pc = ground_point_cam(det["bbox_2d"], det["xyz"][0], K)
    return R @ pc, R @ ray_cov(pc) @ R.T


class Track:
    def __init__(self, tid, det, t, frame, a, R, K, confirmed):
        self.id, self.confirmed, self.a = tid, confirmed, a
        g, cov = measure(det, R, K)
        self.kf, self.kf3 = KF2D(xyah(det["bbox_2d"])), KF3D(g, cov, a.acc)
        self.cats = Counter({det["category"]: det["score"]})
        self.t, self.t0, self.frame, self.det, self.g = t, t, frame, det, g
        self.vhist = deque()                                    # (t, vX, vY) of the filter, for the turn rate

    def update(self, det, t, frame, R, K, cam_height):
        self.kf.update(xyah(det["bbox_2d"]))
        self.kf3.predict(t - self.t)
        g, cov = measure(det, R, K)
        self.kf3.update(g, cov, np.eye(3, 6), self.a.gate)
        x1, _, x2, y2 = det["bbox_2d"]                         # a box cut by the image border has no ground contact
        cut = y2 > 2 * K[3] - 4 or x1 < 4 or x2 > 2 * K[2] - 4
        if cam_height and not cut:                             # ground constraint: Z = -camera height
            self.kf3.update(np.array([-cam_height]), np.array([[self.a.height_sigma ** 2]]),
                            np.eye(1, 6, k=2), self.a.gate)
        self.cats[det["category"]] += det["score"]
        self.t, self.frame, self.det, self.g, self.confirmed = t, frame, det, g, True
        self.vhist.append((t, *self.kf3.x[3:5]))
        while self.vhist and t - self.vhist[0][0] > self.a.turn_window:
            self.vhist.popleft()

    def turn_rate(self):
        """Turn rate (rad/s, > 0 = turning left) from the heading of the filtered velocity over the last
        --turn-window seconds: weighted straight-line fit heading(t); slow samples (unsure heading) count less.
        0 if too few samples or too slow; limited to --max-turn."""
        a = self.a
        person = self.cats.most_common(1)[0][0] == "person"
        if a.motion != "ctrv" or len(self.vhist) < 5 or (person and not a.person_turn):
            return 0.0
        t, vx, vy = np.array(self.vhist).T
        sp = np.hypot(vx, vy)
        if np.median(sp) < a.static_speed:
            return 0.0
        th = np.unwrap(np.arctan2(vy, vx))
        w = np.clip(sp - a.static_speed, 0, None) ** 2 + 1e-6
        tm, hm = np.average(t, weights=w), np.average(th, weights=w)
        var = np.average((t - tm) ** 2, weights=w)
        if var < 1e-4:
            return 0.0
        om = np.average((t - tm) * (th - hm), weights=w) / var
        res = th - hm - om * (t - tm)                           # how well a steady turn explains the headings
        se = math.sqrt(np.average(res ** 2, weights=w) / (var * max(1, len(t) - 2)))
        if abs(om) < a.turn_sigma * se:                         # turn not clearly above the heading noise: straight
            return 0.0
        lim = a.max_turn * (1.0 if person else 0.6)
        return float(np.clip(om * a.turn_gain, -lim, lim))

    def output(self):
        r = lambda v: [round(float(x), 3) for x in v]
        a = self.a
        future = (self.kf3.future(a.horizons, a.static_speed, self.turn_rate())
                  if self.t - self.t0 >= a.min_history else None)
        return {"id": self.id, "category": self.cats.most_common(1)[0][0], "score": self.det["score"],
                "bbox_2d": self.det["bbox_2d"], "ground": r(self.kf3.x[:3]), "vel": r(self.kf3.x[3:]),
                "ground_raw": r(self.g), "xyz_raw": self.det["xyz"], "future": future}


class Tracker:
    def __init__(self, a):
        self.a, self.tracks, self.next_id, self.frame = a, [], 1, -1
        self.heights = deque(maxlen=500)                    # ground-point heights of good detections (auto height)

    def cam_height(self):
        h = self.a.cam_height
        if h == "off":
            return None
        if h != "auto":
            return float(h)
        return float(np.median(self.heights)) if len(self.heights) >= 30 else None

    def step(self, dets, t, R, K):
        a = self.a
        self.frame += 1
        for d in dets:
            if d["score"] >= 0.6:
                self.heights.append(-measure(d, R, K)[0][2])
        h_cam = self.cam_height()
        for tr in self.tracks:
            tr.kf.predict(lost=tr.frame < self.frame - 1)
        high = [d for d in dets if d["score"] >= a.track_thresh]
        low = [d for d in dets if a.low_thresh <= d["score"] < a.track_thresh]
        boxes = lambda xs: [x.kf.box() for x in xs]
        bb = lambda ds: [d["bbox_2d"] for d in ds]
        matched = []

        def assign(trs, ds, thr):
            pairs, ut, ud = match(iou_matrix(boxes(trs), bb(ds)), thr)
            for i, j in pairs:
                trs[i].update(ds[j], t, self.frame, R, K, h_cam)
                matched.append(trs[i])
            return [trs[i] for i in ut], [ds[j] for j in ud]

        confirmed = [tr for tr in self.tracks if tr.confirmed]
        tentative = [tr for tr in self.tracks if not tr.confirmed]
        left_tr, left_high = assign(confirmed, high, a.match_iou)                                   # a
        assign([tr for tr in left_tr if tr.frame == self.frame - 1], low, 0.5)                      # b
        left_tent, left_high = assign(tentative, left_high, 0.3)                                    # c
        for d in left_high:                                                                         # d
            if d["score"] >= a.new_thresh:
                tr = Track(self.next_id, d, t, self.frame, a, R, K, confirmed=self.frame == 0)
                self.next_id += 1
                self.tracks.append(tr)
                if tr.confirmed:
                    matched.append(tr)
        dead = {id(tr) for tr in left_tent}                                                         # e
        self.tracks = [tr for tr in self.tracks if id(tr) not in dead and t - tr.t <= a.buffer]
        return [tr.output() for tr in matched if tr.confirmed]


# ---------------------------------------------------------------------------- inputs
def label_sequences(path, level):
    seqs = defaultdict(list)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        seqs[r["seq"]].append(r)
    for name, rows in seqs.items():
        fps = 1 / np.median(np.diff([r["t"] for r in rows])) if len(rows) > 1 else 10.0
        yield name, ((r["image"], r["K"], r["t"], r,
                      level_rotation(r["cam"]["pitch"], r["cam"]["roll"]) if level else np.eye(3)) for r in rows), fps


def video_sequence(path, a):
    p = Path(path)
    fps = a.fps
    if not p.exists():
        sys.exit(f"input not found: {p.resolve()}")
    if not p.is_dir() and not cv2.VideoCapture(str(p)).isOpened():
        sys.exit(f"cannot open this video (format/codec not supported by OpenCV): {p.resolve()}")
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
        frames = (cv2.imread(str(f)) for f in files)
    else:
        cap = cv2.VideoCapture(str(p))
        fps = cap.get(cv2.CAP_PROP_FPS) or fps
        frames = iter(lambda: cap.read()[1], None)
    R = level_rotation(a.pitch, a.roll) if not a.no_level else np.eye(3)

    def gen():
        for i, img in enumerate(frames):
            H, W = img.shape[:2]
            f = W / 2 / math.tan(math.radians(a.fov) / 2)
            yield img, [f, f, W / 2, H / 2], i / fps, None, R
    return p.stem, gen(), fps


# ---------------------------------------------------------------------------- drawing
def color(tid):
    r, g, b = colorsys.hsv_to_rgb((tid * 0.618034) % 1, 0.85, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def dashed_rect(img, p1, p2, c, dash=10, th=2):
    (x1, y1), (x2, y2) = p1, p2
    for a, b in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / dash))
        for i in range(0, n, 2):
            q0 = (int(a[0] + (b[0] - a[0]) * i / n), int(a[1] + (b[1] - a[1]) * i / n))
            q1 = (int(a[0] + (b[0] - a[0]) * min(i + 1, n) / n), int(a[1] + (b[1] - a[1]) * min(i + 1, n) / n))
            cv2.line(img, q0, q1, c, th)


def future_boxes(p, R, K):
    """Predicted boxes: the current box moved so its bottom centre sits on the predicted ground point, and
    scaled by distance (now / then). Returns [(h, x1, y1, x2, y2)]."""
    fx, fy, cx, cy = K
    f0 = (np.asarray(p["ground"]) @ R)[0]
    x1, y1, x2, y2 = p["bbox_2d"]
    w, hgt = x2 - x1, y2 - y1
    out = []
    for h, X, Y, _ in p["future"]:
        f, l, u = np.array([X, Y, p["ground"][2]]) @ R
        if f <= 0.3:
            continue
        s = f0 / f
        u_px, v_px = cx - l * fx / f, cy - u * fy / f
        out.append((h, int(u_px - w * s / 2), int(v_px - hgt * s), int(u_px + w * s / 2), int(v_px)))
    return out


def draw(img, outs, trails, R, K, show_person=True, alpha=0.18):
    """Box; past path (ground frame, projected); predicted positions as dashed, semi-transparent boxes
    (fainter further ahead)."""
    fills = []                                          # (alpha, box, colour), blended once per frame
    for p in outs:
        c = color(p["id"])
        x1, y1, x2, y2 = map(int, p["bbox_2d"])
        trails[p["id"]].append(p["ground"])
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
        past = project(np.array(trails[p["id"]]), R, K)
        if len(past) > 1:
            cv2.polylines(img, [np.array(past, np.int32)], False, c, 1)
        moving = p["future"] and math.dist(p["future"][-1][1:3], p["ground"][:2]) > 0.05   # still: nothing to show
        if moving and (show_person or p["category"] != "person"):
            boxes = future_boxes(p, R, K)
            for k, (h, a1, b1, a2, b2) in enumerate(boxes):
                fade = 1 - k / max(1, len(boxes))       # 1 for the nearest horizon, smaller further ahead
                fills.append((alpha * fade, (a1, b1, a2, b2), c))
                dashed_rect(img, (a1, b1), (a2, b2), c, th=1 if k else 2)
                cv2.putText(img, f"{h:g}s", (a1 + 2, b1 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)
        speed = math.hypot(*p["vel"][:2])
        cv2.putText(img, f"#{p['id']} {p['category']} {p['ground'][0]:.1f}m {speed:.1f}m/s",
                    (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
    for a, (a1, b1, a2, b2), c in fills:
        H, W = img.shape[:2]
        a1, b1, a2, b2 = max(0, a1), max(0, b1), min(W, a2), min(H, b2)
        if a2 > a1 and b2 > b1:
            roi = img[b1:b2, a1:a2]
            roi[:] = (roi * (1 - a) + np.array(c) * a).astype(np.uint8)
    return cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------- evaluation
def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def evaluate_seq(records, classes):
    """records: (label row, track outputs, t, R). Positions are compared on the ground plane (X, Y)."""
    s, last, idpairs = Counter(), {}, Counter()
    pos = defaultdict(dict)                     # label id -> {frame: (t, ground-frame centre)}
    hits = []                                   # (frame, label object, track output)
    for k, (gt, outs, t, R) in enumerate(records):
        W, H = gt["width"], gt["height"]
        g = [o for o in gt["objects"] if o["category"] in classes]
        ign = [o["occlusion"] > 0.5 or area(o["bbox_2d"]) > 0.2 * W * H for o in g]
        for o in g:
            pos[o["id"]][k] = (t, R @ np.array(o["xyz"]))
        iou = iou_matrix([o["bbox_2d"] for o in g], [p["bbox_2d"] for p in outs])
        pairs, ug, up = [], set(), set()
        for i, o in enumerate(g):               # CLEAR-MOT: keep last frame's pairing while IoU >= 0.5
            for j, p in enumerate(outs):
                if p["id"] == last.get(o["id"]) and j not in up and iou[i, j] >= 0.5:
                    pairs.append((i, j)); ug.add(i); up.add(j)
                    break
        rg = [i for i in range(len(g)) if i not in ug]
        rp = [j for j in range(len(outs)) if j not in up]
        pp, _, _ = match(iou[np.ix_(rg, rp)], 0.5)
        pairs += [(rg[i], rp[j]) for i, j in pp]
        ign_p = {j for i, j in pairs if ign[i]}
        for i, j in pairs:
            if ign[i]:
                continue
            o, p = g[i], outs[j]
            s["tp"] += 1
            if o["id"] in last and last[o["id"]] != p["id"]:
                s["idsw"] += 1
            last[o["id"]] = p["id"]
            hits.append((k, o, p))
        matched_g = {i for i, _ in pairs}
        s["gt"] += ign.count(False)
        s["fn"] += sum(1 for i in range(len(g)) if not ign[i] and i not in matched_g)
        s["fp"] += len(outs) - len(pairs)
        s["pred"] += len(outs) - len(ign_p)
        for i in range(len(g)):
            for j in range(len(outs)):
                if not ign[i] and j not in ign_p and iou[i, j] >= 0.5:
                    idpairs[(g[i]["id"], outs[j]["id"])] += 1

    gids = sorted({x for x, _ in idpairs}, key=str)
    pids = sorted({y for _, y in idpairs})
    M = np.zeros((len(gids), len(pids)))
    for (x, y), n in idpairs.items():
        M[gids.index(x), pids.index(y)] = n
    r, c = linear_sum_assignment(-M) if M.size else ([], [])
    s["idtp"] = int(M[r, c].sum()) if M.size else 0

    dt = float(np.median(np.diff([r[2] for r in records]))) if len(records) > 1 else 0.1
    e = defaultdict(list)                       # err_raw, err_kf, err_v, speed, heading, jit_raw, jit_kf
    preds, prev = [], {}    # (is_vehicle, is_moving, h, err cv, err stay, motion err cv, motion err stay)
    for k, o, p in hits:
        G = pos[o["id"]][k][1][:2]
        e["raw"].append(math.dist(p["ground_raw"][:2], G))
        e["kf"].append(math.dist(p["ground"][:2], G))
        a, b = pos[o["id"]].get(k - 2), pos[o["id"]].get(k + 2)
        v = (b[1][:2] - a[1][:2]) / (b[0] - a[0]) if a and b else None
        moving = v is not None and np.hypot(*v) > 0.3
        if v is not None:
            e["vel"].append(math.dist(p["vel"][:2], v))
            e["speed"].append(float(np.hypot(*v)))
            if moving and np.hypot(*p["vel"][:2]) > 0.1:
                ang = math.atan2(p["vel"][1], p["vel"][0]) - math.atan2(v[1], v[0])
                e["heading"].append(abs(math.degrees((ang + math.pi) % (2 * math.pi) - math.pi)))
        key = (o["id"], p["id"])                # jitter: frame-to-frame step minus the label's step
        if key in prev and prev[key][0] == k - 1:
            _, o0, p0, G0 = prev[key]
            step = G - G0
            e["jit_raw"].append(float(np.linalg.norm(np.subtract(p["ground_raw"][:2], p0["ground_raw"][:2]) - step)))
            e["jit_kf"].append(float(np.linalg.norm(np.subtract(p["ground"][:2], p0["ground"][:2]) - step)))
        prev[key] = (k, o, p, G)
        for h, X, Y, _ in p["future"] or []:
            gf = pos[o["id"]].get(k + int(round(h / dt)))
            if gf:
                moved = gf[1][:2] - G                                     # true displacement
                pred = np.subtract((X, Y), p["ground"][:2])               # predicted displacement
                turning = False                                           # true path bends > 15 deg
                if moving and np.linalg.norm(moved) > 0.3:
                    d = math.atan2(moved[1], moved[0]) - math.atan2(v[1], v[0])
                    turning = abs((d + math.pi) % (2 * math.pi) - math.pi) > math.radians(15)
                preds.append((o["category"] != "person", moving, h,
                              math.dist((X, Y), gf[1][:2]), math.dist(p["ground"][:2], gf[1][:2]),
                              float(np.linalg.norm(pred - moved)), float(np.linalg.norm(moved)), turning))
    return s, e, len(records), preds


COLS = [("raw", "pos err raw"), ("kf", "pos err kf"), ("vel", "vel err"), ("speed", "speed"),
        ("heading", "heading err"), ("jit_raw", "jitter raw"), ("jit_kf", "jitter kf")]


def report(rows):
    head = (f"{'sequence':<34}{'frames':>7}{'objects':>8}{'MOTA':>7}{'IDF1':>7}{'IDsw':>6}{'FP':>6}{'FN':>6}"
            + "".join(f"{n:>12}" for _, n in COLS))
    lines = [head]
    tot, e_all, nf_all = Counter(), defaultdict(list), 0
    for name, (s, e, nf, _) in rows + [("ALL", (None, None, None, None))]:
        if name == "ALL":
            s, e, nf = tot, e_all, nf_all
        else:
            tot.update(s)
            nf_all += nf
            for k, v in e.items():
                e_all[k].extend(v)
        mota = 1 - (s["fn"] + s["fp"] + s["idsw"]) / max(1, s["gt"])
        idf1 = 2 * s["idtp"] / max(1, s["gt"] + s["pred"])
        med = lambda x: (f"{np.median(x):.1f}" if x and np.median(x) > 5 else f"{np.median(x):.2f}") if x else "-"
        lines.append(f"{name:<34}{nf:>7}{s['gt']:>8}{mota:>7.3f}{idf1:>7.3f}{s['idsw']:>6}{s['fp']:>6}{s['fn']:>6}"
                     + "".join(f"{med(e[k]):>12}" for k, _ in COLS))
    return "\n".join(lines)


def pred_report(rows, horizons):
    preds = [x for _, (_, _, _, pr) in rows for x in pr]
    titles = {3: "prediction: mean position error (m) on the ground after h seconds, "
                 "model (--motion) / stay still (baseline)",
              5: "prediction, motion only: mean error (m) of the predicted displacement vs the true displacement "
                 "(error of the current position left out), model (--motion) / stay still"}
    lines = []
    for col, title in titles.items():
        lines += ([""] if lines else []) + [
            title, f"{'class':<9}{'motion':<9}{'samples':>8}" + "".join(f"{f'{h:g} s':>14}" for h in horizons)]
        for veh, mov in [(True, True), (True, "turn"), (True, False), (False, True), (False, "turn"),
                         (False, False), (None, None)]:
            sel = [x for x in preds if veh is None or (x[0] == veh and (x[7] if mov == "turn" else x[1] == mov))]
            name = "all" if veh is None else ("vehicle" if veh else "person")
            motion = "" if veh is None else ("turning" if mov == "turn" else "moving" if mov else "still")
            cells = []
            for h in horizons:
                ee = [(x[col], x[col + 1]) for x in sel if x[2] == h]
                cells.append(f"{np.mean([a for a, _ in ee]):.2f} / {np.mean([b for _, b in ee]):.2f}" if ee else "-")
            n = sum(1 for x in sel if x[2] == horizons[0])
            lines.append(f"{name:<9}{motion:<9}{n:>8}" + "".join(f"{c:>14}" for c in cells))
    return "\n".join(lines)


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("input", help=".jsonl label file (sequences with ids), a video, or a folder of frames")
    ap.add_argument("--exp", default=str(WORKSPACE / "YOLOX" / "exps" / "fzi" / "yolox_s_carla_depth.py"))
    ap.add_argument("--fov", type=float, default=87.0, help="video/folder: horizontal field of view")
    ap.add_argument("--fps", type=float, default=10.0, help="folder of frames: frame rate")
    ap.add_argument("--pitch", type=float, default=0.0, help="video/folder: camera pitch, degrees (> 0 = up)")
    ap.add_argument("--roll", type=float, default=0.0, help="video/folder: camera roll, degrees")
    ap.add_argument("--no-level", action="store_true", help="work in the camera frame (ignore pitch/roll)")
    ap.add_argument("--nms", type=float, default=0.45)
    ap.add_argument("--track-thresh", type=float, default=0.5, help="high / low score split")
    ap.add_argument("--low-thresh", type=float, default=0.1, help="detections below this are dropped")
    ap.add_argument("--new-thresh", type=float, default=0.6, help="score needed to start a track")
    ap.add_argument("--match-iou", type=float, default=0.2, help="first association step")
    ap.add_argument("--buffer", type=float, default=1.5, help="seconds a lost track is kept")
    ap.add_argument("--acc", type=float, default=0.5, help="3D filter: acceleration noise (m/s^2)")
    ap.add_argument("--gate", type=float, default=3.0, help="3D filter: measurements beyond this many sigmas "
                                                             "are trusted less; 0 = off")
    ap.add_argument("--cam-height", default="auto", help="ground constraint: camera height in m, auto, or off")
    ap.add_argument("--height-sigma", type=float, default=0.05, help="ground constraint: how strict (m)")
    ap.add_argument("--horizons", default="0.5,1,2,3", help="prediction: seconds ahead")
    ap.add_argument("--min-history", type=float, default=1.0, help="prediction: seconds a track must exist")
    ap.add_argument("--motion", choices=["ctrv", "cv"], default="ctrv",
                    help="prediction model: ctrv = keeps turning at the recent turn rate (curved), cv = straight line")
    ap.add_argument("--turn-window", type=float, default=1.0, help="ctrv: seconds of history for the turn rate")
    ap.add_argument("--turn-gain", type=float, default=1.0, help="ctrv: scale on the measured turn rate (<1 = careful)")
    ap.add_argument("--person-turn", action="store_true",
                    help="ctrv: pedestrians turn too (off by default: their heading noise looks like turning)")
    ap.add_argument("--turn-sigma", type=float, default=3.0,
                    help="ctrv: use the turn only if it is this many standard errors above the heading noise")
    ap.add_argument("--max-turn", type=float, default=1.0, help="ctrv: max turn rate, rad/s (vehicles get 0.6 of it)")
    ap.add_argument("--static-speed", type=float, default=0.3, help="prediction: slower than this = standing still")
    ap.add_argument("--show-person-pred", type=lambda v: v.lower() in ("1", "true", "yes", "y"), default=True,
                    help="video: draw predicted boxes for pedestrians (true / false); vehicles always")
    ap.add_argument("--save-dir")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    a.horizons = [float(h) for h in a.horizons.split(",")]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    exp, model = load_model(a.exp, a.ckpt, device)
    labelled = a.input.endswith(".jsonl")
    seqs = label_sequences(a.input, not a.no_level) if labelled else [video_sequence(a.input, a)]
    out = Path(a.save_dir) if a.save_dir else None
    if out:
        (out / "tracks").mkdir(parents=True, exist_ok=True)

    rows, t_det, t_trk, n_frames = [], 0.0, 0.0, 0
    for name, frames, fps in seqs:
        short = name.replace("/", "_").replace("street_track_", "")
        tracker, trails, records, writer = Tracker(a), defaultdict(lambda: deque(maxlen=int(3 * fps))), [], None
        ftracks = open(out / "tracks" / f"{short}.jsonl", "w", encoding="utf-8") if out else None
        for img, K, t, gt, R in frames:
            if isinstance(img, str):
                img = cv2.imread(img)
            t0 = time.perf_counter()
            dets = predict(model, exp, img, K, a.low_thresh, a.nms, device)
            t1 = time.perf_counter()
            outs = tracker.step(dets, t, R, K)
            t2 = time.perf_counter()
            t_det, t_trk, n_frames = t_det + t1 - t0, t_trk + t2 - t1, n_frames + 1
            records.append((gt, outs, t, R))
            if ftracks:
                ftracks.write(json.dumps({"t": t, "R": np.round(R, 5).tolist(), "tracks": outs}) + "\n")
            if out and not a.no_video:
                frame = draw(img, outs, trails, R, K, a.show_person_pred)
                if writer is None:
                    writer = cv2.VideoWriter(str(out / f"{short}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                             (frame.shape[1], frame.shape[0]))
                writer.write(frame)
        if writer:
            writer.release()
        if ftracks:
            ftracks.close()
        n_ids = len({p["id"] for _, outs, _, _ in records for p in outs})
        h = tracker.cam_height()
        print(f"{short}: {len(records)} frames, {n_ids} track ids, camera height used {h if h is None else round(h, 3)}")
        if labelled:
            rows.append((short, evaluate_seq(records, exp.classes)))

    speed = (f"time per frame: detector {1000 * t_det / max(1, n_frames):.1f} ms, "
             f"tracker {1000 * t_trk / max(1, n_frames):.1f} ms")
    print(speed)
    if not labelled:
        return
    text = report(rows) + "\n\n" + pred_report(rows, a.horizons)
    head = (f"checkpoint: {a.ckpt}\nlabels: {a.input}\n"
            f"settings: track {a.track_thresh}, low {a.low_thresh}, new {a.new_thresh}, match IoU {a.match_iou}, "
            f"buffer {a.buffer} s, acc {a.acc}, gate {a.gate}, frame {'camera' if a.no_level else 'ground (level)'}, "
            f"camera height {a.cam_height} (sigma {a.height_sigma}), min history {a.min_history} s, "
            f"static speed {a.static_speed} m/s, motion {a.motion}"
            + (f" (turn window {a.turn_window} s, gain {a.turn_gain}, sigma {a.turn_sigma}, person turn {a.person_turn}, max {a.max_turn} rad/s)"
               if a.motion == "ctrv" else "") + f"\n{speed}\n"
            "MOTA = 1 - (FN + FP + ID switches) / objects;  IDF1 = share of detections with the right identity\n"
            "objects = label boxes counted (not >50% occluded, not >20% of the image); match = IoU >= 0.5\n"
            "all errors on the ground plane (X forward, Y left), medians: pos err (m) raw measurement vs filtered; "
            "vel err (m/s); speed = label speed;\nheading err (deg) = direction of the velocity, moving objects only; "
            "jitter = |frame-to-frame step - label step| (m)\n"
            "prediction: future (X, Y) = filtered position + velocity * h (0 when slower than static speed); "
            "moving = label speed > 0.3 m/s\n\n")
    print("\n" + text)
    if out:
        (out / "metrics.txt").write_text(head + text + "\n", encoding="utf-8")
        print(f"saved {out / 'metrics.txt'}, videos and tracks/ in {out}")


if __name__ == "__main__":
    main()
