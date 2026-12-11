"""Rotations, frame conversions and projection. numpy only.

Conventions used everywhere in this project
-------------------------------------------
rig   : the platform frame of a dataset (car base_link, drone level frame).
        X forward, Y left, Z up, meters.
cam   : OpenCV optical frame. X right, Y down, Z forward.
gcam  : gravity-aligned camera frame (detector OUTPUT frame).
        origin = camera center, Z up (against gravity),
        X = optical axis projected on the horizontal plane, Y = left.
Quaternions are [x, y, z, w]. Transforms T_a_from_b are 4x4: p_a = T_a_from_b @ p_b.
"""

from __future__ import annotations

import math

import numpy as np


# ---------------------------------------------------------------- rotations

def quat_to_matrix(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_quat(R) -> list:
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0.0, 0.0, 0.0, (R[k, j] - R[j, k]) / s]
        q[i] = 0.25 * s
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
    q = np.asarray(q)
    if q[3] < 0:
        q = -q
    return (q / np.linalg.norm(q)).tolist()


def euler_zyx_deg(roll, pitch, yaw) -> np.ndarray:
    """R = Rz(yaw) @ Ry(pitch) @ Rx(roll), angles in degrees."""
    r, p, y = map(math.radians, (roll, pitch, yaw))
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def yaw_of(R) -> float:
    """Heading of a rotation's X axis in the XY plane (rad)."""
    return math.atan2(R[1, 0], R[0, 0])


def make_T(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def transform(T, pts) -> np.ndarray:
    pts = np.asarray(pts, float)
    return pts @ T[:3, :3].T + T[:3, 3]


# ---------------------------------------------------------------- gravity

def R_gcam_from_cam(g_cam) -> np.ndarray:
    """Rotation cam -> gcam from the gravity direction in camera coords (pointing down)."""
    g = np.asarray(g_cam, float)
    z_up = -g / np.linalg.norm(g)
    fwd = np.array([0.0, 0.0, 1.0])
    x = fwd - z_up * (fwd @ z_up)
    if np.linalg.norm(x) < 1e-3:                      # looking straight down/up
        up_img = np.array([0.0, -1.0, 0.0])
        x = up_img - z_up * (up_img @ z_up)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z_up, x), z_up])


# ---------------------------------------------------------------- boxes & projection

def box_corners(center, size_lwh, R) -> np.ndarray:
    """8 corners; bottom 4 then top 4 (bottom/top along the box's local Z)."""
    l, w, h = size_lwh
    x = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * l / 2
    y = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * w / 2
    z = np.array([-1, -1, -1, -1, 1, 1, 1, 1]) * h / 2
    return np.stack([x, y, z], 1) @ np.asarray(R).T + np.asarray(center, float)


BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]


def project(pts_cam, K, dist=None) -> np.ndarray:
    """Pinhole + optional OpenCV distortion (k1, k2, p1, p2[, k3])."""
    p = np.asarray(pts_cam, float)
    x, y = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
    if dist is not None and np.any(np.asarray(dist) != 0):
        d = list(dist) + [0.0] * (5 - len(dist))
        k1, k2, p1, p2, k3 = d[:5]
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        x, y = (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)
    K = np.asarray(K, float)
    return np.stack([K[0, 0] * x + K[0, 1] * y + K[0, 2], K[1, 1] * y + K[1, 2]], 1)
