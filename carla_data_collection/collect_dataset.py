"""
CARLA dynamic data collection script — vehicle/pedestrian detection dataset

What it does:
  1. Spawns N autopilot cars (Traffic Manager) and M walking pedestrians on the map
  2. Spawns an "ego" car with an RGB camera + a depth camera at the same position
  3. Collects frame by frame in synchronous mode, each frame saves:
       images/000123.png          raw RGB image
       labels/000123.json         annotations: camera intrinsics/extrinsics (position + pitch/yaw/roll),
                                  2D box, 3D box, distance, relative position, velocity of each visible object
       preview/000123.jpg         (optional) preview with boxes drawn, for visual checking
  4. Uses the depth image to detect occlusion: objects hidden by walls/other cars are not annotated

Usage (in PowerShell, with the CARLA server already started):
  C:\\Carla-1.0-Win64-Shipping\\.venv\\Scripts\\python.exe collect_dataset.py --frames 200
  add --help to see all parameters
"""
import argparse
import json
import math
import os
import queue
import random
import time

import numpy as np
import cv2
import carla


# ----------------------------------------------------------------------------
# Geometry tools
# ----------------------------------------------------------------------------
def resolve_resolution(args):
    """CARLA's fov is the horizontal field of view; the vertical one follows from the aspect ratio.
    If --vfov is given, the image height (even) is computed from the horizontal/vertical fields of view, so pixels are square (fx = fy)."""
    if getattr(args, "vfov", None):
        h = args.width * math.tan(math.radians(args.vfov) / 2) / math.tan(math.radians(args.fov) / 2)
        args.height = int(round(h / 2)) * 2
    args.vfov_actual = math.degrees(2 * math.atan(math.tan(math.radians(args.fov) / 2) * args.height / args.width))
    return args


def build_K(w, h, fov):
    """Pinhole camera intrinsic matrix"""
    f = w / (2.0 * math.tan(fov * math.pi / 360.0))
    return np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])


def world_to_cam(points_world, world_2_cam):
    """N x 3 world coordinates -> N x 3 camera coordinates (x right, y down, z forward; metres)"""
    pts = np.hstack([points_world, np.ones((len(points_world), 1))]).T  # 4 x N
    p = world_2_cam @ pts  # UE coordinates: x forward, y right, z up
    return np.stack([p[1], -p[2], p[0]], axis=1)


def project(cam_pts, K):
    img = (K @ cam_pts.T).T
    return img[:, :2] / img[:, 2:3]


def decode_depth(image):
    """CARLA depth camera -> per-pixel depth (metres), the z depth along the camera forward axis"""
    a = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4).astype(np.float32)
    b, g, r = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    return (r + g * 256.0 + b * 65536.0) / (256.0 ** 3 - 1) * 1000.0


def tf_dict(t):
    return {
        "location": {"x": t.location.x, "y": t.location.y, "z": t.location.z},
        "rotation": {"pitch": t.rotation.pitch, "yaw": t.rotation.yaw, "roll": t.rotation.roll},
    }


def vec(v):
    return {"x": v.x, "y": v.y, "z": v.z}


def norm_angle(a):
    return (a + 180.0) % 360.0 - 180.0


# ----------------------------------------------------------------------------
# Weather
# ----------------------------------------------------------------------------
WEATHER_PRESETS = sorted(n for n in dir(carla.WeatherParameters)
                         if n[0].isupper() and n != "Default"
                         and isinstance(getattr(carla.WeatherParameters, n), carla.WeatherParameters))
WEATHER_FIELDS = ("cloudiness", "precipitation", "precipitation_deposits", "wind_intensity", "sun_azimuth_angle",
                  "sun_altitude_angle", "fog_density", "fog_distance", "fog_falloff", "wetness")


def weather_dict(w):
    return {k: round(getattr(w, k), 2) for k in WEATHER_FIELDS}


def random_weather(rng):
    """Random weather combination, returns (WeatherParameters, description)"""
    r = rng.random()
    tod = "night" if r < 0.15 else ("sunset" if r < 0.35 else "day")
    sun = {"night": rng.uniform(-40, -10), "sunset": rng.uniform(2, 15), "day": rng.uniform(20, 85)}[tod]
    sky = rng.choices(["clear", "cloudy", "rain", "fog"], weights=[4, 3, 2, 1])[0]
    w = carla.WeatherParameters(
        cloudiness={"clear": rng.uniform(0, 20), "cloudy": rng.uniform(50, 90),
                    "rain": rng.uniform(80, 100), "fog": rng.uniform(40, 90)}[sky],
        precipitation=rng.uniform(30, 100) if sky == "rain" else 0.0,
        precipitation_deposits=rng.uniform(30, 90) if sky == "rain" else rng.choice([0.0, rng.uniform(0, 30)]),
        wind_intensity=rng.uniform(0, 60),
        sun_azimuth_angle=rng.uniform(0, 360),
        sun_altitude_angle=sun,
        fog_density=rng.uniform(25, 60) if sky == "fog" else rng.uniform(0, 5),
        fog_distance=rng.uniform(5, 30) if sky == "fog" else 60.0,
        fog_falloff=0.5 if sky == "fog" else 0.1,
        wetness=rng.uniform(30, 100) if sky == "rain" else 0.0,
    )
    return w, f"random:{sky}-{tod}"


def apply_weather(world, spec, rng):
    if not spec:
        return None
    if spec == "random":
        w, name = random_weather(rng)
    elif spec in WEATHER_PRESETS:
        w, name = getattr(carla.WeatherParameters, spec), spec
    else:
        raise SystemExit(f"Unknown weather '{spec}'. Options: random, " + ", ".join(WEATHER_PRESETS))
    world.set_weather(w)
    return name


# ----------------------------------------------------------------------------
# Scene setup
# ----------------------------------------------------------------------------
def spawn_traffic(client, world, tm, n_vehicles, n_walkers, seed):
    rng = random.Random(seed)
    bl = world.get_blueprint_library()
    actors, walker_ctrls = [], []

    # --- Vehicles ---
    vbps = [b for b in bl.filter("vehicle.*")
            if not b.has_attribute("number_of_wheels") or int(b.get_attribute("number_of_wheels")) == 4]
    points = world.get_map().get_spawn_points()
    rng.shuffle(points)
    ego_point, points = points[0], points[1:]
    # Spawn cars near the ego car (large maps Town12/15 have thousands of spawn points; spread randomly, there would be almost no cars around the ego car)
    points.sort(key=lambda p: p.location.distance(ego_point.location))
    near = points[:max(n_vehicles * 2, 1)]
    rng.shuffle(near)
    points = near + points[len(near):]

    batch = []
    for sp in points[:n_vehicles]:
        bp = rng.choice(vbps)
        if bp.has_attribute("color"):
            bp.set_attribute("color", rng.choice(bp.get_attribute("color").recommended_values))
        bp.set_attribute("role_name", "autopilot")
        batch.append(carla.command.SpawnActor(bp, sp).then(
            carla.command.SetAutopilot(carla.command.FutureActor, True, tm.get_port())))
    for r in client.apply_batch_sync(batch, True):
        if not r.error:
            actors.append(r.actor_id)

    # --- Pedestrians ---
    if n_walkers > 0:
        wbps = list(bl.filter("walker.pedestrian.*"))
        batch = []
        locs = []
        for _ in range(n_walkers * 50):  # only locations within 200 m of the ego car
            loc = world.get_random_location_from_navigation()
            if loc is not None and loc.distance(ego_point.location) < 200:
                locs.append(loc)
            if len(locs) >= n_walkers:
                break
        for loc in locs:
            loc.z += 2.0  # without the offset spawning fails due to collision
            bp = rng.choice(wbps)
            if bp.has_attribute("is_invincible"):
                bp.set_attribute("is_invincible", "false")
            batch.append(carla.command.SpawnActor(bp, carla.Transform(loc)))
        walkers = [r.actor_id for r in client.apply_batch_sync(batch, True) if not r.error]
        ctrl_bp = bl.find("controller.ai.walker")
        res = client.apply_batch_sync([carla.command.SpawnActor(ctrl_bp, carla.Transform(), w) for w in walkers], True)
        walker_ctrls = [r.actor_id for r in res if not r.error]
        world.tick()
        for c in world.get_actors(walker_ctrls):
            c.start()
            c.go_to_location(world.get_random_location_from_navigation())
            c.set_max_speed(1.0 + rng.random() * 0.8)
        actors += walkers

    # --- Ego car ---
    ego_bp = bl.find("vehicle.lincoln.mkz") if bl.filter("vehicle.lincoln.mkz") else rng.choice(vbps)
    ego_bp.set_attribute("role_name", "hero")
    ego = world.try_spawn_actor(ego_bp, ego_point)
    if ego is None:
        for sp in points[n_vehicles:]:
            ego = world.try_spawn_actor(ego_bp, sp)
            if ego:
                break
    ego.set_autopilot(True, tm.get_port())
    # Let the Traffic Manager switch vehicle lights by weather (on at night/in rain)
    for v in list(world.get_actors(actors).filter("vehicle.*")) + [ego]:
        tm.update_vehicle_lights(v, True)
    return ego, actors, walker_ctrls


def attach_cameras(world, ego, args):
    bl = world.get_blueprint_library()
    mount = carla.Transform(carla.Location(x=args.cam_x, z=args.cam_z),
                            carla.Rotation(pitch=args.cam_pitch, yaw=args.cam_yaw))
    cams = []
    for name in ("sensor.camera.rgb", "sensor.camera.depth", "sensor.camera.semantic_segmentation"):
        bp = bl.find(name)
        bp.set_attribute("image_size_x", str(args.width))
        bp.set_attribute("image_size_y", str(args.height))
        bp.set_attribute("fov", str(args.fov))
        bp.set_attribute("sensor_tick", "0.0")  # an image every tick
        cams.append(world.spawn_actor(bp, mount, attach_to=ego))
    return cams


# ----------------------------------------------------------------------------
# Annotation
# ----------------------------------------------------------------------------
STATIC_VEHICLE_BBS = []  # 3D boxes of the parked vehicles that come with the map (world coordinates), read once at start


def load_static_vehicles(world):
    L = carla.CityObjectLabel
    out = []
    for name in ("Car", "Truck", "Bus", "Motorcycle", "Bicycle"):
        if hasattr(L, name):
            out += [(name.lower(), bb) for bb in world.get_level_bbs(getattr(L, name))]
    # A parked car often consists of several meshes (body + interior); boxes with close centres are merged, keeping only the largest
    out.sort(key=lambda t: -(t[1].extent.x * t[1].extent.y * t[1].extent.z))
    merged = []
    for name, bb in out:
        if all(bb.location.distance(m.location) > 1.5 for _, m in merged):
            merged.append((name, bb))
    return merged


# Semantic segmentation labels: pedestrian 12, rider 13, car 14, truck 15, bus 16, train 17, motorcycle 18, bicycle 19
VEHICLE_TAGS = (13, 14, 15, 16, 17, 18, 19)
PEDESTRIAN_TAGS = (12,)


_PREV_WALKER = {}  # pedestrian id -> (time, position), used to compute pedestrian speed


def label_frame(world, rgb_cam, ego, depth, sem, K, args, snapshot):
    """ego can be None (fixed camera mode)"""
    ds = float(getattr(args, "distance_scale", 1.0))  # distance scale factor
    W, H = args.width, args.height
    cam_tf = rgb_cam.get_transform()
    world_2_cam = np.array(cam_tf.get_inverse_matrix())
    cam_2_world = np.array(cam_tf.get_matrix())
    cam_loc = cam_tf.location
    objects = []

    # Candidate objects: (id, class, type_id, 3D box, pose, velocity, is static)
    cands = []
    actor_locs = []
    t_now = snapshot.timestamp.elapsed_seconds
    for a in list(world.get_actors().filter("vehicle.*")) + list(world.get_actors().filter("walker.pedestrian.*")):
        if ego is not None and a.id == ego.id:
            continue
        tf = a.get_transform()
        actor_locs.append(tf.location)
        cls = "vehicle" if a.type_id.startswith("vehicle") else "pedestrian"
        vel = a.get_velocity()
        if cls == "pedestrian":
            # In this version a pedestrian's get_velocity() reads about 0, so use the displacement between two samples instead
            prev = _PREV_WALKER.get(a.id)
            if prev and 0 < t_now - prev[0] < 3.0:
                dt = t_now - prev[0]
                vel = carla.Vector3D((tf.location.x - prev[1].x) / dt, (tf.location.y - prev[1].y) / dt,
                                     (tf.location.z - prev[1].z) / dt)
            _PREV_WALKER[a.id] = (t_now, tf.location)
        cands.append((a.id, cls, a.type_id, a.bounding_box, tf, vel, False))
    # Parked vehicles that come with the map (not actors, but visible in the image; they must be annotated, otherwise they become "missing labels")
    ego_loc = ego.get_transform().location if ego is not None else cam_loc
    for label_name, bb in STATIC_VEHICLE_BBS:
        if bb.location.distance(ego_loc) < 3.0:
            continue
        if any(bb.location.distance(l) < 2.0 for l in actor_locs):
            continue  # duplicate of a dynamic vehicle
        cands.append((None, "vehicle", "static." + label_name, bb, carla.Transform(), carla.Vector3D(), True))

    for aid, cls, type_id, bbox, tf, vel, is_static in cands:
        # Note: do not use tf.transform(bbox.location), it modifies bbox.location in place
        verts = np.array([[v.x, v.y, v.z] for v in bbox.get_world_vertices(tf)])
        cw = verts.mean(0)
        center_w = carla.Location(x=float(cw[0]), y=float(cw[1]), z=float(cw[2]))
        dist = center_w.distance(cam_loc)
        if dist > args.max_dist:
            continue
        cam_pts = world_to_cam(verts, world_2_cam)
        if np.any(cam_pts[:, 2] <= 0.1):  # a corner is behind the camera -> skip (avoids projection errors)
            continue
        px = project(cam_pts, K)
        x0, y0 = px.min(0)
        x1, y1 = px.max(0)
        if x1 < 0 or y1 < 0 or x0 >= W or y0 >= H:
            continue  # not in the image
        truncated = float(1.0 - (max(0, min(x1, W) - max(x0, 0)) * max(0, min(y1, H) - max(y0, 0)))
                          / max(1e-6, (x1 - x0) * (y1 - y0)))
        cx0, cy0, cx1, cy1 = int(max(0, x0)), int(max(0, y0)), int(min(W - 1, x1)), int(min(H - 1, y1))
        if (cx1 - cx0) < args.min_px or (cy1 - cy0) < args.min_px:
            continue

        # --- Occlusion check: each pixel in the box is back-projected to 3D with its depth; it counts as visible only if it falls inside "this object's 3D box" and has the right semantic class ---
        # (so an adjacent car or a wall behind is not counted)
        patch = depth[cy0:cy1 + 1, cx0:cx1 + 1]
        tags = sem[cy0:cy1 + 1, cx0:cx1 + 1]
        ok_tag = np.isin(tags, PEDESTRIAN_TAGS if cls == "pedestrian" else VEHICLE_TAGS)
        vv, uu = np.mgrid[cy0:cy1 + 1, cx0:cx1 + 1]
        f, ccx, ccy = K[0, 0], K[0, 2], K[1, 2]
        # camera coordinates (x right y down z forward) -> UE camera coordinates (x forward y right z up)
        pts = np.stack([patch, (uu - ccx) * patch / f, -(vv - ccy) * patch / f, np.ones_like(patch)], 0).reshape(4, -1)
        box_m = np.array(tf.get_matrix()) @ np.array(carla.Transform(bbox.location, bbox.rotation).get_matrix())
        local = (np.linalg.inv(box_m) @ cam_2_world @ pts)[:3].reshape(3, *patch.shape)
        e, m = bbox.extent, 0.3
        inside = (np.abs(local[0]) < e.x + m) & (np.abs(local[1]) < e.y + m) & (np.abs(local[2]) < e.z + m)
        vis_mask = ok_tag & inside
        visible_ratio = float(vis_mask.mean())
        visible_px = int(vis_mask.sum())
        if visible_ratio < args.min_visible or visible_px < args.min_visible_px:
            continue
        ys, xs = np.nonzero(vis_mask)  # tight box around only the "really visible pixels"
        tight = [int(cx0 + xs.min()), int(cy0 + ys.min()), int(cx0 + xs.max()), int(cy0 + ys.max())]

        # object centre in the camera frame
        c_cam = world_to_cam(np.array([[center_w.x, center_w.y, center_w.z]]), world_2_cam)[0]
        ext = bbox.extent
        yaw = bbox.rotation.yaw if is_static else tf.rotation.yaw
        objects.append({
            "id": aid,                      # null for static parked vehicles
            "class": cls,
            "type_id": type_id,
            "is_static": is_static,
            "bbox_2d_xyxy": [cx0, cy0, cx1, cy1],          # bounding box of the projected 3D box (including occluded parts)
            "bbox_2d_visible_xyxy": tight,                  # tight box around visible pixels only (recommended for detection training)
            "truncated": round(truncated, 3),               # fraction outside the image border
            "visible_ratio": round(visible_ratio, 3),       # fraction of visible pixels in the bounding box (smaller = more occluded)
            "visible_pixels": visible_px,
            # The three distances below are multiplied by --distance-scale (default 1/3); raw values are kept in the *_raw fields
            "distance_m": round(dist * ds, 3),                       # straight-line distance from the camera to the object centre
            "depth_m": round(float(c_cam[2]) * ds, 3),               # depth along the camera optical axis
            "center_cam_xyz": [round(float(v) * ds, 3) for v in c_cam],  # camera coordinates (x right y down z forward)
            "distance_raw_m": round(dist, 3),                        # raw simulator distance (unscaled)
            "depth_raw_m": round(float(c_cam[2]), 3),
            "center_cam_xyz_raw": [round(float(v), 3) for v in c_cam],
            "corners_2d": [[round(float(u), 1), round(float(v), 1)] for u, v in px],
            "dimensions_lwh": [round(2 * ext.x, 3), round(2 * ext.y, 3), round(2 * ext.z, 3)],
            "world_center": vec(center_w),
            "world_yaw_deg": round(yaw, 2),
            "yaw_relative_to_camera_deg": round(norm_angle(yaw - cam_tf.rotation.yaw), 2),
            "velocity_mps": vec(vel),
            "speed_kmh": round(3.6 * vel.length(), 2),
        })

    camera = {
        "width": W, "height": H, "fov_deg": args.fov,            # horizontal field of view
        "vfov_deg": round(getattr(args, "vfov_actual", 0.0), 3),  # vertical field of view
        "K": K.tolist(),
        "world_transform": tf_dict(cam_tf),      # camera world pose: pitch/yaw/roll are here
        "world_to_camera_4x4": world_2_cam.tolist(),
    }
    ego_info = None
    if ego is not None:
        camera["mount_on_ego"] = {"x": args.cam_x, "z": args.cam_z, "pitch": args.cam_pitch, "yaw": args.cam_yaw}
        v = ego.get_velocity()
        ego_info = {"id": ego.id, "world_transform": tf_dict(ego.get_transform()),
                    "velocity_mps": vec(v), "speed_kmh": round(3.6 * v.length(), 2)}
    return {
        "frame": snapshot.frame,
        "timestamp_s": snapshot.timestamp.elapsed_seconds,
        "map": world.get_map().name,
        "weather": weather_dict(world.get_weather()),
        "camera": camera,
        "distance_scale": ds,   # distance_m / depth_m / center_cam_xyz in objects are already multiplied by this factor
        "ego": ego_info,
        "objects": objects,
    }


def draw_preview(bgr, label):
    img = bgr.copy()
    for o in label["objects"]:
        x0, y0, x1, y1 = o["bbox_2d_visible_xyxy"]
        # green = moving vehicle  cyan = parked vehicle  orange = pedestrian
        color = (0, 128, 255) if o["class"] == "pedestrian" else ((255, 255, 0) if o["is_static"] else (0, 255, 0))
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
        cv2.putText(img, f'{o["class"][0].upper()} {o["distance_m"]:.1f}m', (x0, max(12, y0 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    r = label["camera"]["world_transform"]["rotation"]
    extra = f'  ego {label["ego"]["speed_kmh"]:.0f} km/h' if label.get("ego") else ""
    cv2.putText(img, f'pitch {r["pitch"]:.1f} yaw {r["yaw"]:.1f} roll {r["roll"]:.1f}' + extra, (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="CARLA dynamic detection data collection")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--tm-port", type=int, default=8000)
    ap.add_argument("--map", default=None, help="Town10HD_Opt / Town12 / Town15 (default: current map)")
    ap.add_argument("--out", default="output")
    ap.add_argument("--frames", type=int, default=200, help="number of frames to save")
    ap.add_argument("--save-every", type=int, default=5, help="save one frame every n ticks (at fps=20, 5 = every 0.25s)")
    ap.add_argument("--warmup", type=int, default=40, help="ticks to run before saving starts, so the cars get moving")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--vehicles", type=int, default=60)
    ap.add_argument("--walkers", type=int, default=40)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=748, help="overridden by the computed value when --vfov is given")
    ap.add_argument("--fov", type=float, default=87.0, help="horizontal field of view (degrees)")
    ap.add_argument("--vfov", type=float, default=58.0, help="vertical field of view (degrees), 0 = use --height")
    ap.add_argument("--cam-x", type=float, default=1.5, help="camera position relative to the ego car (metres, forward)")
    ap.add_argument("--cam-z", type=float, default=1.6, help="camera height (metres)")
    ap.add_argument("--cam-pitch", type=float, default=-5.0, help="camera pitch (negative = looking down)")
    ap.add_argument("--cam-yaw", type=float, default=0.0, help="camera yaw (0 = forward, 90 = right)")
    ap.add_argument("--max-dist", type=float, default=100.0, help="objects farther than this (raw distance) are not annotated")
    ap.add_argument("--distance-scale", type=float, default=1 / 3,
                    help="distances in the annotations are multiplied by this factor (default 1/3; 1 = raw simulator distance)")
    ap.add_argument("--min-px", type=int, default=8, help="minimum 2D box side length (pixels)")
    ap.add_argument("--min-visible", type=float, default=0.10, help="visible fraction below this counts as occluded")
    ap.add_argument("--min-visible-px", type=int, default=40, help="objects with fewer visible pixels than this are not annotated")
    ap.add_argument("--weather", default=None,
                    help="weather: preset name (ClearNoon / WetCloudySunset / HardRainNoon / ClearNight / ...), "
                         "or random (random combination: clear/cloudy/rain/fog/dusk/night), empty = map default")
    ap.add_argument("--weather-every", type=int, default=0, help="with --weather random: change the weather every n frames (0 = never within a run)")
    ap.add_argument("--random-weather", action="store_true", help="same as --weather random --weather-every 50")
    ap.add_argument("--stationary-every", type=int, default=40,
                    help="while the ego car is stopped (red light), save only one frame every n ticks, to avoid many duplicate images (0 = save as usual)")
    ap.add_argument("--format", choices=["png", "jpg"], default="png", help="image format (jpg is about 8x smaller)")
    ap.add_argument("--list-weathers", action="store_true", help="list all weather preset names and exit")
    ap.add_argument("--no-preview", action="store_true", help="do not save preview images with boxes")
    ap.add_argument("--no-static", action="store_true", help="do not annotate the parked vehicles that come with the map")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.list_weathers:
        print("\n".join(WEATHER_PRESETS))
        return
    if args.random_weather:
        args.weather, args.weather_every = "random", args.weather_every or 50
    resolve_resolution(args)
    print(f"Camera: {args.width}x{args.height}, field of view {args.fov:.1f}° x {args.vfov_actual:.1f}° (horizontal x vertical)")

    for d in ("images", "labels", "preview"):
        os.makedirs(os.path.join(args.out, d), exist_ok=True)

    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    world = client.get_world()
    if args.map and args.map not in world.get_map().name:
        print(f"Loading map {args.map} ...")
        world = client.load_world(args.map)

    original = world.get_settings()
    tm = client.get_trafficmanager(args.tm_port)
    tm.set_global_distance_to_leading_vehicle(2.5)
    tm.set_random_device_seed(args.seed)

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 1.0 / args.fps
    world.apply_settings(settings)
    tm.set_synchronous_mode(True)

    ego, actors, walker_ctrls, sensors = None, [], [], []
    try:
        # Must be read before spawning traffic: reading afterwards would also treat moving cars as "parked vehicles"
        if not args.no_static:
            world.tick()
            STATIC_VEHICLE_BBS[:] = load_static_vehicles(world)
            print(f"Parked vehicles from the map (incl. bicycles/motorcycles): {len(STATIC_VEHICLE_BBS)}")
        ego, actors, walker_ctrls = spawn_traffic(client, world, tm, args.vehicles, args.walkers, args.seed)
        print(f"Spawned: ego car id={ego.id}, other vehicles/pedestrians {len(actors)}")
        sensors = attach_cameras(world, ego, args)  # [rgb, depth, semantic]
        rgb_cam = sensors[0]
        queues = [queue.Queue() for _ in sensors]
        for s, q in zip(sensors, queues):
            s.listen(q.put)
        K = build_K(args.width, args.height, args.fov)

        def get_frame(q, frame):
            data = q.get(timeout=10.0)
            while data.frame < frame:
                data = q.get(timeout=10.0)
            return data

        wrng = random.Random(args.seed + 1000)
        weather_name = apply_weather(world, args.weather, wrng)
        if weather_name:
            print(f"Weather: {weather_name}")

        saved, tick, last_save = 0, 0, -10 ** 9
        t0 = time.time()
        while saved < args.frames:
            frame = world.tick()
            tick += 1
            # Get the images of this tick (synchronous mode keeps frames aligned)
            rgb, dep, seg = (get_frame(q, frame) for q in queues)

            if tick <= args.warmup or tick % args.save_every:
                continue
            # The view barely changes while the ego car is stopped, save fewer frames
            if args.stationary_every and ego.get_velocity().length() < 0.3 and tick - last_save < args.stationary_every:
                continue
            last_save = tick

            snapshot = world.get_snapshot()
            depth = decode_depth(dep)
            sem = np.frombuffer(seg.raw_data, dtype=np.uint8).reshape(seg.height, seg.width, 4)[:, :, 2]  # R channel = class
            label = label_frame(world, rgb_cam, ego, depth, sem, K, args, snapshot)
            label["weather_name"] = weather_name
            label["seed"] = args.seed
            bgr = np.frombuffer(rgb.raw_data, dtype=np.uint8).reshape(rgb.height, rgb.width, 4)[:, :, :3]

            name = f"{saved:06d}"
            label["image"] = f"images/{name}.{args.format}"
            cv2.imwrite(os.path.join(args.out, label["image"]), bgr,
                        [cv2.IMWRITE_JPEG_QUALITY, 95] if args.format == "jpg" else [])
            with open(os.path.join(args.out, "labels", name + ".json"), "w", encoding="utf-8") as f:
                json.dump(label, f, indent=1, ensure_ascii=False)
            if not args.no_preview:
                cv2.imwrite(os.path.join(args.out, "preview", name + ".jpg"), draw_preview(bgr, label))

            saved += 1
            if saved % 10 == 0 or saved == 1:
                print(f"[{saved}/{args.frames}] frame={frame} objects={len(label['objects'])} "
                      f"ego speed={label['ego']['speed_kmh']:.0f}km/h  elapsed {time.time() - t0:.0f}s")
            if args.weather == "random" and args.weather_every and saved % args.weather_every == 0:
                weather_name = apply_weather(world, "random", wrng)
                print(f"Weather changed: {weather_name}")
        with open(os.path.join(args.out, "run_info.json"), "w", encoding="utf-8") as f:
            json.dump({"args": vars(args), "map": world.get_map().name, "frames_saved": saved,
                       "seconds": round(time.time() - t0, 1)}, f, indent=1, ensure_ascii=False)
        print(f"Done, data is in: {os.path.abspath(args.out)}")
    finally:
        print("Cleaning up ...")
        for s in sensors:
            s.stop()
        for c in world.get_actors(walker_ctrls):
            c.stop()
        client.apply_batch_sync([carla.command.DestroyActor(x) for x in walker_ctrls])
        ids = [s.id for s in sensors] + actors + ([ego.id] if ego else [])
        client.apply_batch_sync([carla.command.DestroyActor(x) for x in ids])
        tm.set_synchronous_mode(False)
        world.apply_settings(original)  # restore asynchronous mode, otherwise the server gets "stuck"


if __name__ == "__main__":
    main()
