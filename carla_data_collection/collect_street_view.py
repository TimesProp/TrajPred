"""
Fixed street-corner camera collection — simulates "a person standing on the sidewalk at a junction filming with a phone"

  - Picks junctions on the map automatically, places the camera on the sidewalk next to the junction, facing it
  - Height 1.4~1.7 m (handheld phone height), landscape 1920x1080, field of view 70° (phone main camera)
  - Slight handheld shake (smooth small sway, not random jumps)
  - Each site is filmed for 30 seconds (by default one frame every 0.5 s = 60 frames), then moves to the next junction
  - At each site traffic and pedestrians are respawned nearby and move as usual
  - Annotations are exactly the same as collect_dataset.py (2D boxes, distance, camera pose, occlusion...)
    Object ids stay the same within a site, so they can also be used for multi-object tracking

Usage (start CarlaUnreal.exe first):
  C:\\Carla-1.0-Win64-Shipping\\.venv\\Scripts\\python.exe collect_street_view.py --sites 10
Output:
  street/site_000/ images/ labels/ preview/ site_info.json
  street/site_001/ ...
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

import collect_dataset as cd


# ----------------------------------------------------------------------------
# Choosing the camera site
# ----------------------------------------------------------------------------
def find_junctions(cmap, min_size):
    """All junctions on the map (deduplicated), keeping only large enough ones (real crossroads/T-junctions)"""
    seen = {}
    for a, b in cmap.get_topology():
        for wp in (a, b):
            if wp.is_junction:
                j = wp.get_junction()
                if j.id not in seen:
                    seen[j.id] = j
    out = []
    for j in seen.values():
        e = j.bounding_box.extent
        if max(e.x, e.y) >= min_size:
            out.append(j)
    return out


def ground_z(world, loc, fallback):
    try:
        p = world.ground_projection(carla.Location(loc.x, loc.y, loc.z + 2.0), 6.0)
        if p is not None:
            return p.location.z
    except Exception:
        pass
    return fallback


def sidewalk_points_around(cmap, center, r_min, r_max, step_deg=8, rings=4):
    """Sample rings around the junction and project onto the nearest sidewalk"""
    pts = []
    for k in range(rings):
        r = r_min + (r_max - r_min) * k / max(1, rings - 1)
        for ang in range(0, 360, step_deg):
            a = math.radians(ang)
            p = carla.Location(center.x + r * math.cos(a), center.y + r * math.sin(a), center.z)
            wp = cmap.get_waypoint(p, project_to_road=True, lane_type=carla.LaneType.Sidewalk)
            if wp is None:
                continue
            loc = wp.transform.location
            d = math.hypot(loc.x - center.x, loc.y - center.y)
            if r_min - 2 <= d <= r_max + 2 and all(loc.distance(q) > 1.5 for q in pts):
                pts.append(loc)
    return pts


def camera_candidates(world, cmap, junction, args, rng):
    c = junction.bounding_box.location
    e = junction.bounding_box.extent
    size = max(e.x, e.y)
    pts = sidewalk_points_around(cmap, c, size + 1.0, size + 8.0)
    rng.shuffle(pts)
    cands = []
    for p in pts:
        z = ground_z(world, p, p.z) + rng.uniform(*args.cam_height)
        yaw = math.degrees(math.atan2(c.y - p.y, c.x - p.x)) + rng.uniform(-25, 25)
        cands.append(carla.Transform(carla.Location(p.x, p.y, z),
                                     carla.Rotation(pitch=rng.uniform(*args.pitch), yaw=yaw,
                                                    roll=rng.uniform(-1.5, 1.5))))
    return cands


# ----------------------------------------------------------------------------
# Handheld shake: each axis is a sum of a few low-frequency sines, smooth but irregular
# ----------------------------------------------------------------------------
class HandShake:
    def __init__(self, rng, amp_deg):
        self.amp = amp_deg
        self.axes = []
        for scale in (1.0, 1.0, 0.6, 0.012, 0.012, 0.018):  # pitch yaw roll (degrees)  x y z (metres, scaled by amp)
            comps = [(rng.uniform(0.5, 1.0), rng.uniform(0.08, 1.2), rng.uniform(0, 2 * math.pi)) for _ in range(3)]
            norm = sum(a for a, _, _ in comps)
            self.axes.append([(scale * a / norm, f, ph) for a, f, ph in comps])

    def offsets(self, t):
        k = self.amp / 0.5 if self.amp > 0 else 0.0
        vals = [sum(a * math.sin(2 * math.pi * f * t + ph) for a, f, ph in axis) for axis in self.axes]
        return [v * (self.amp if i < 3 else k) for i, v in enumerate(vals)]

    def apply(self, base, t):
        p, y, r, dx, dy, dz = self.offsets(t)
        return carla.Transform(
            carla.Location(base.location.x + dx, base.location.y + dy, base.location.z + dz),
            carla.Rotation(pitch=base.rotation.pitch + p, yaw=base.rotation.yaw + y, roll=base.rotation.roll + r))


# ----------------------------------------------------------------------------
# Traffic and pedestrians near the site
# ----------------------------------------------------------------------------
def vehicle_blueprints(world, args):
    bl = world.get_blueprint_library()
    if args.two_wheelers:
        return list(bl.filter("vehicle.*"))
    return [b for b in bl.filter("vehicle.*")
            if not b.has_attribute("number_of_wheels") or int(b.get_attribute("number_of_wheels")) == 4]


def spawn_vehicles(client, world, tm, vbps, spawn_points, args, rng):
    batch = []
    for sp in spawn_points:
        bp = rng.choice(vbps)
        if bp.has_attribute("color"):
            bp.set_attribute("color", rng.choice(bp.get_attribute("color").recommended_values))
        batch.append(carla.command.SpawnActor(bp, sp).then(
            carla.command.SetAutopilot(carla.command.FutureActor, True, tm.get_port())))
    ids = [r.actor_id for r in client.apply_batch_sync(batch, True) if not r.error]
    for v in world.get_actors(ids):
        if args.ignore_lights > 0:
            tm.ignore_lights_percentage(v, args.ignore_lights)
        tm.update_vehicle_lights(v, True)
    return ids


def refill_vehicles(client, world, tm, cmap, center, vehicles, args, rng):
    """When fewer than 70% of --vehicles cars are near the junction (within 60 m), add cars at free spawn points 30~120 m away (outside the image)."""
    actors = [a for a in world.get_actors(vehicles)]
    near = sum(a.get_location().distance(center) < 60 for a in actors)
    need = int(args.vehicles * 0.7) - near
    if need <= 0:
        return []
    locs = [a.get_location() for a in world.get_actors().filter("vehicle.*")]
    free = [sp for sp in cmap.get_spawn_points()
            if 30 < sp.location.distance(center) < 120 and all(sp.location.distance(l) > 10 for l in locs)]
    rng.shuffle(free)
    return spawn_vehicles(client, world, tm, vehicle_blueprints(world, args), free[:need], args, rng)


def set_junction_lights(world, junction, times):
    """Set the traffic lights of this junction to green/yellow/red seconds (red = all-red interval) and start a cycle from the beginning."""
    lights = world.get_traffic_lights_in_junction(junction.id)
    g, y, r = times
    for tl in lights:
        tl.set_green_time(g)
        tl.set_yellow_time(y)
        tl.set_red_time(r)
    if lights:
        lights[0].reset_group()
    return len(lights)


def spawn_around(client, world, tm, cmap, center, args, rng):
    bl = world.get_blueprint_library()
    vehicles, walkers, ctrls = [], [], []

    vbps = vehicle_blueprints(world, args)
    points = sorted(cmap.get_spawn_points(), key=lambda p: p.location.distance(center))
    near = points[:max(int(args.vehicles * 1.5), 1)]
    rng.shuffle(near)
    vehicles = spawn_vehicles(client, world, tm, vbps, near[:args.vehicles], args, rng)

    # Pedestrians: sidewalks within 60 m of the site
    side = sidewalk_points_around(cmap, center, 4.0, 60.0, step_deg=6, rings=8)
    rng.shuffle(side)
    wbps = list(bl.filter("walker.pedestrian.*"))
    batch = []
    for loc in side[:args.walkers]:
        bp = rng.choice(wbps)
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "false")
        batch.append(carla.command.SpawnActor(bp, carla.Transform(carla.Location(loc.x, loc.y, loc.z + 1.5),
                                                                  carla.Rotation(yaw=rng.uniform(0, 360)))))
    walkers = [r.actor_id for r in client.apply_batch_sync(batch, True) if not r.error]
    cbp = bl.find("controller.ai.walker")
    res = client.apply_batch_sync([carla.command.SpawnActor(cbp, carla.Transform(), w) for w in walkers], True)
    ctrls = [r.actor_id for r in res if not r.error]
    world.tick()
    world.set_pedestrians_cross_factor(args.cross_factor)
    for c in world.get_actors(ctrls):
        c.start()
        dest = rng.choice(side) if side else world.get_random_location_from_navigation()
        c.go_to_location(dest)
        c.set_max_speed(rng.uniform(0.9, 1.8))
    return vehicles, walkers, ctrls


def destroy_all(client, world, vehicles, walkers, ctrls):
    for c in world.get_actors(ctrls):
        c.stop()
    client.apply_batch_sync([carla.command.DestroyActor(x) for x in ctrls])
    client.apply_batch_sync([carla.command.DestroyActor(x) for x in vehicles + walkers])


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Fixed street-corner camera (pedestrian view) collection")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--tm-port", type=int, default=8000)
    ap.add_argument("--map", default=None, help="Town10HD_Opt / Town12 / Town15 (default: current map)")
    ap.add_argument("--out", default="street")
    ap.add_argument("--sites", type=int, default=10, help="number of junction sites to film")
    ap.add_argument("--seconds", type=float, default=30.0, help="seconds to film per site")
    ap.add_argument("--interval", type=float, default=0.5, help="save one frame every n seconds")
    ap.add_argument("--warmup", type=float, default=4.0, help="seconds to let cars and pedestrians move before filming each site")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--vehicles", type=int, default=35, help="number of vehicles near each site")
    ap.add_argument("--walkers", type=int, default=50, help="number of pedestrians near each site")
    ap.add_argument("--cross-factor", type=float, default=0.2, help="fraction of pedestrians crossing the road 0~1")
    ap.add_argument("--light-times", default=None,
                    help="junction traffic light green,yellow,red seconds, e.g. 8,2,1 (short cycle = cars moving most of the time); empty = map default")
    ap.add_argument("--ignore-lights", type=float, default=0.0, help="percentage of cars running red lights 0~100 (%%)")
    ap.add_argument("--refill", type=float, default=0.0,
                    help="check every n seconds and add cars far away when there are too few near the junction (0 = off)")
    ap.add_argument("--two-wheelers", action="store_true", help="also include motorcycles/bicycles among the vehicles")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1122, help="overridden by the computed value when --vfov is given")
    ap.add_argument("--fov", type=float, default=87.0, help="horizontal field of view (degrees)")
    ap.add_argument("--vfov", type=float, default=58.0, help="vertical field of view (degrees), 0 = use --height")
    ap.add_argument("--cam-height", default="1.4,1.7", help="camera height above the ground, range (metres)")
    ap.add_argument("--pitch", default="-8,0", help="pitch range (degrees)")
    ap.add_argument("--shake", type=float, default=0.4, help="handheld shake amplitude (degrees), 0 = completely still")
    ap.add_argument("--min-junction", type=float, default=6.0, help="minimum junction half-width (metres), filters out small forks")
    ap.add_argument("--weather", default=None, help="weather preset name or random (random per site), empty = map default")
    ap.add_argument("--max-dist", type=float, default=80.0, help="objects farther than this (raw distance) are not annotated")
    ap.add_argument("--distance-scale", type=float, default=1 / 3,
                    help="distances in the annotations are multiplied by this factor (default 1/3; 1 = raw simulator distance)")
    ap.add_argument("--min-px", type=int, default=8)
    ap.add_argument("--min-visible", type=float, default=0.10)
    ap.add_argument("--min-visible-px", type=int, default=40)
    ap.add_argument("--no-static", action="store_true", help="do not annotate the parked vehicles that come with the map")
    ap.add_argument("--format", choices=["png", "jpg"], default="jpg")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--save-depth", action="store_true", help="also save the depth image of each frame as depth/*.npz (metres, usable as depth estimation ground truth)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.cam_height = tuple(float(x) for x in args.cam_height.split(","))
    args.pitch = tuple(float(x) for x in args.pitch.split(","))
    args.light_times = tuple(float(x) for x in args.light_times.split(",")) if args.light_times else None
    cd.resolve_resolution(args)
    print(f"Camera: {args.width}x{args.height}, field of view {args.fov:.1f}° x {args.vfov_actual:.1f}° (horizontal x vertical)")
    rng = random.Random(args.seed)

    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    world = client.get_world()
    if args.map and args.map not in world.get_map().name:
        print(f"Loading map {args.map} ...")
        world = client.load_world(args.map)
    cmap = world.get_map()

    original = world.get_settings()
    tm = client.get_trafficmanager(args.tm_port)
    tm.set_random_device_seed(args.seed)
    tm.set_global_distance_to_leading_vehicle(2.5)
    s = world.get_settings()
    s.synchronous_mode = True
    s.fixed_delta_seconds = 1.0 / args.fps
    world.apply_settings(s)
    tm.set_synchronous_mode(True)

    junctions = find_junctions(cmap, args.min_junction)
    rng.shuffle(junctions)
    print(f"Map {cmap.name}: found {len(junctions)} junctions")

    bl = world.get_blueprint_library()
    sensors, vehicles, walkers, ctrls = [], [], [], []
    try:
        start = carla.Transform(carla.Location(0, 0, 50))
        for name in ("sensor.camera.rgb", "sensor.camera.depth", "sensor.camera.semantic_segmentation"):
            bp = bl.find(name)
            bp.set_attribute("image_size_x", str(args.width))
            bp.set_attribute("image_size_y", str(args.height))
            bp.set_attribute("fov", str(args.fov))
            bp.set_attribute("sensor_tick", "0.0")
            sensors.append(world.spawn_actor(bp, start))  # no attach_to, fixed in the world
        queues = [queue.Queue() for _ in sensors]
        for sn, q in zip(sensors, queues):
            sn.listen(q.put)
        K = cd.build_K(args.width, args.height, args.fov)
        spectator = world.get_spectator()

        def tick_get():
            frame = world.tick()
            out = []
            for q in queues:
                d = q.get(timeout=20.0)
                while d.frame < frame:
                    d = q.get(timeout=20.0)
                out.append(d)
            return frame, out

        def place(tf):
            for sn in sensors:
                sn.set_transform(tf)

        site_done, j_idx = 0, 0
        t_all = time.time()
        # With more sites than junctions, a junction is reused, but each time with a random different corner and direction
        while site_done < args.sites and junctions and j_idx < len(junctions) * 6:
            junction = junctions[j_idx % len(junctions)]
            j_idx += 1
            jc = junction.bounding_box.location

            # 1. Remove the cars and pedestrians of the previous site
            destroy_all(client, world, vehicles, walkers, ctrls)
            vehicles, walkers, ctrls = [], [], []
            spectator.set_transform(carla.Transform(jc + carla.Location(z=30), carla.Rotation(pitch=-90)))
            for _ in range(10):  # let the large map load this area
                tick_get()

            # 2. Pick a sidewalk site that is not blocked
            base = None
            for cand in camera_candidates(world, cmap, junction, args, rng)[:8]:
                place(cand)
                _, (_, dep, _) = tick_get()
                _, (_, dep, _) = tick_get()
                d = cd.decode_depth(dep)
                h, w = d.shape
                center = d[int(h * 0.3):int(h * 0.75), int(w * 0.3):int(w * 0.7)]
                blocked = float(np.mean(center < 3.0))
                far = float(np.mean(center > 12.0))
                if blocked < 0.1 and far > 0.3:  # no pole/wall right in front of the camera, and it sees far enough
                    base = cand
                    break
            if base is None:
                print(f"Junction {junction.id}: no suitable site found, skipped")
                continue

            # 3. Parked vehicles (must be read before spawning traffic), then spawn nearby traffic and pedestrians
            if not args.no_static:
                cd.STATIC_VEHICLE_BBS[:] = cd.load_static_vehicles(world)
            vehicles, walkers, ctrls = spawn_around(client, world, tm, cmap, jc, args, rng)
            n_lights = set_junction_lights(world, junction, args.light_times) if args.light_times else 0
            weather_name = cd.apply_weather(world, args.weather, rng)
            cd._PREV_WALKER.clear()
            spectator.set_transform(base)

            site_dir = os.path.join(args.out, f"site_{site_done:03d}")
            for sub in ("images", "labels", "preview") + (("depth",) if args.save_depth else ()):
                os.makedirs(os.path.join(site_dir, sub), exist_ok=True)
            print(f"\n[site {site_done + 1}/{args.sites}] junction {junction.id}  vehicles {len(vehicles)}  walkers {len(walkers)}  "
                  f"height {base.location.z - ground_z(world, base.location, base.location.z - 1.6):.2f}m  "
                  f"pitch {base.rotation.pitch:.1f}  weather {weather_name or 'default'}"
                  + (f"  traffic lights {n_lights} -> {args.light_times}" if args.light_times else ""))

            # 4. Warm up, then film
            shake = HandShake(rng, args.shake)
            n_warm = int(args.warmup * args.fps)
            n_total = int(args.seconds * args.fps)
            every = max(1, int(round(args.interval * args.fps)))
            saved = 0
            counts = []
            for k in range(-n_warm, n_total):
                t = (k + n_warm) / args.fps
                place(shake.apply(base, t) if args.shake > 0 else base)
                if args.refill > 0 and (k + n_warm) % max(1, int(args.refill * args.fps)) == 0:
                    vehicles += refill_vehicles(client, world, tm, cmap, jc, vehicles, args, rng)
                frame, (rgb, dep, seg) = tick_get()
                if k < 0 or k % every:
                    continue
                snapshot = world.get_snapshot()
                depth = cd.decode_depth(dep)
                sem = np.frombuffer(seg.raw_data, dtype=np.uint8).reshape(seg.height, seg.width, 4)[:, :, 2]
                label = cd.label_frame(world, sensors[0], None, depth, sem, K, args, snapshot)
                name = f"{saved:06d}"
                label.update({"site": site_done, "junction_id": junction.id, "seq_index": saved,
                              "time_in_site_s": round(k / args.fps, 2), "weather_name": weather_name,
                              "image": f"images/{name}.{args.format}"})
                bgr = np.frombuffer(rgb.raw_data, dtype=np.uint8).reshape(rgb.height, rgb.width, 4)[:, :, :3]
                if args.save_depth:
                    np.savez_compressed(os.path.join(site_dir, "depth", name + ".npz"), depth=depth.astype(np.float32))
                cv2.imwrite(os.path.join(site_dir, label["image"]), bgr,
                            [cv2.IMWRITE_JPEG_QUALITY, 95] if args.format == "jpg" else [])
                with open(os.path.join(site_dir, "labels", name + ".json"), "w", encoding="utf-8") as f:
                    json.dump(label, f, indent=1, ensure_ascii=False)
                if not args.no_preview:
                    cv2.imwrite(os.path.join(site_dir, "preview", name + ".jpg"), cd.draw_preview(bgr, label))
                counts.append((sum(o["class"] == "vehicle" for o in label["objects"]),
                               sum(o["class"] == "pedestrian" for o in label["objects"])))
                saved += 1

            nv = sum(c[0] for c in counts) / max(1, len(counts))
            nw = sum(c[1] for c in counts) / max(1, len(counts))
            with open(os.path.join(site_dir, "site_info.json"), "w", encoding="utf-8") as f:
                json.dump({"junction_id": junction.id, "camera_base": cd.tf_dict(base), "frames": saved,
                           "avg_vehicles_per_frame": round(nv, 2), "avg_pedestrians_per_frame": round(nw, 2),
                           "weather_name": weather_name, "args": {k: v for k, v in vars(args).items()}},
                          f, indent=1, ensure_ascii=False)
            print(f"  saved {saved} frames, per frame on average vehicles {nv:.1f} walkers {nw:.1f}   total time {time.time() - t_all:.0f}s")
            site_done += 1
        print(f"\nFinished {site_done} sites, data is in {os.path.abspath(args.out)}")
    finally:
        print("Cleaning up ...")
        for sn in sensors:
            sn.stop()
        destroy_all(client, world, vehicles, walkers, ctrls)
        client.apply_batch_sync([carla.command.DestroyActor(sn.id) for sn in sensors])
        tm.set_synchronous_mode(False)
        world.apply_settings(original)


if __name__ == "__main__":
    main()
