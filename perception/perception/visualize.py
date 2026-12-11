from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from . import geometry as geo

PALETTE = {"car": (255, 70, 70), "truck": (255, 160, 40), "bus": (255, 220, 0), "pedestrian": (60, 200, 255),
           "cyclist": (180, 100, 255), "motorcyclist": (255, 100, 200)}


def draw_frame_result(frame, result, max_width=960) -> dict:
    """Returns {cam_id: PIL image} with each detection's 3D box drawn."""
    out = {}
    for cam_id, img in frame.images.items():
        cam = frame.cameras[cam_id]
        R = result.R_gcam_from_cam.get(cam_id)
        im = Image.fromarray(img)
        d = ImageDraw.Draw(im)
        lw = max(2, cam.width // 500)
        for det in result.detections:
            if det.cam_id != cam_id:
                continue
            corners = geo.box_corners(det.center, det.size_lwh, geo.euler_zyx_deg(0, 0, np.degrees(det.yaw)))
            pts_cam = corners @ np.asarray(R)          # gcam -> cam  (R^T applied row-wise)
            if (pts_cam[:, 2] <= 0.1).any():
                continue
            uv = geo.project(pts_cam, cam.K, cam.dist)
            col = PALETTE.get(det.category, (0, 255, 0))
            for a, b in geo.BOX_EDGES:
                d.line([tuple(uv[a]), tuple(uv[b])], fill=col, width=lw)
            d.text((uv[:, 0].min(), uv[:, 1].min() - 12), det.category, fill=col)
        if im.width > max_width:
            im = im.resize((max_width, int(im.height * max_width / im.width)))
        out[cam_id] = im
    return out


def grid(images, cols=3) -> Image.Image:
    images = list(images)
    w = max(i.width for i in images)
    h = max(i.height for i in images)
    rows = (len(images) + cols - 1) // cols
    g = Image.new("RGB", (w * min(cols, len(images)), h * rows))
    for k, im in enumerate(images):
        g.paste(im, ((k % cols) * w, (k // cols) * h))
    return g
