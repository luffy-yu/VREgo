# -*- coding: utf-8 -*-
"""
Scene layouts: where the camera and the objects are, relative to the table and the robot.

The useful layouts are not invented -- they are the recordings'. For every recording,
preprocess/camtriangulator_results.json holds the first camera of the object-centric window
(cam0, the frame the policy works in) and every object's triangulated keypoints in it.
`layout_from_demo` rebuilds that geometry in simulation: the camera goes where the
demonstrator's head was RELATIVE TO THE OBJECTS, so the objects appear at the same camera-frame
positions the policy saw in that recording. Layouts no take recorded come from a layout sheet
(below).

The robot base is not part of the human recording, so its position is the one free choice. It
is tied to one object (sim.layout.reference), which stands at a fixed nominal spot in front of
the arm (see sim/scene.py for why the arm faces the camera's left); the camera and the other
objects are placed around it.

Frames
------
A layout is written in the TABLE frame: the robot base frame moved straight down onto the table
top (same x, y and axes; z = 0 is the table surface). sim/scene.py lifts the arm by
`sim.base_height` when it builds the model, so layouts do not depend on how the arm is mounted.

Layout dict
-----------
    T_cam_in_table : (4,4) OpenCV optical frame of the head camera in the table frame
    objects        : {key: {"xy": [x, y], "yaw": rad}}     on the table
    source         : free-text provenance
"""
from __future__ import annotations

import glob
import json
import os
from typing import Dict, List

import numpy as np

from sim.objects import shape_of


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-12)


def load_demo_meta(session_or_json: str) -> dict:
    """Read one recording's camtriangulator_results.json (path to it or to the session)."""
    p = session_or_json
    if os.path.isdir(p):
        p = os.path.join(p, "preprocess", "camtriangulator_results.json")
    t = json.load(open(p))
    c0 = np.array(t["cam0_c2w"], dtype=np.float64)
    out = {"path": p, "gravity_cam": c0[:3, :3].T @ np.array([0.0, 0.0, -1.0]),   # MPS world is Z-up
           "objects": {}}
    for k, o in t["objects"].items():
        out["objects"][k] = {"T_in_cam": np.array(o["object_to_cam0_matrix"], dtype=np.float64),
                             "points_cam": np.array(o["points_3d_cam0"], dtype=np.float64),
                             "method": o.get("info", {}).get("method", "?")}
    return out


def find_demo_metas(root: str) -> List[str]:
    """All camtriangulator_results.json below a dataset root, sorted by recording."""
    return sorted(glob.glob(os.path.join(root, "*", "preprocess", "camtriangulator_results.json")))


def _footprint_yaw(Q: np.ndarray, square: bool) -> float:
    """Heading of an object from its keypoints seen from above (N,2): the long side of the
    smallest rectangle around them. Seen from above, the outline of a box IS its footprint
    (the far edges of its top lie over the far edges of its base). `square`: every side is as
    good as another, so the answer is taken in (-45, 45] degrees instead of (-90, 90]."""
    import cv2
    (_, _), (a, b), ang = cv2.minAreaRect((1000.0 * Q).astype(np.float32))      # mm; angle of side `a`, degrees
    yaw = np.radians(ang if a >= b else ang + 90.0)
    period = np.pi / 2.0 if square else np.pi
    return float((yaw + period / 2.0) % period - period / 2.0)


def default_centroid_height(o: dict) -> float:
    """Height of an object's keypoint centroid above the table, when its config does not give
    one: keypoints are sampled on the outline, which runs from where the object meets the table
    (near side) to its top edge (far side) -- half its height."""
    return float(o["centroid_height"]) if "centroid_height" in o else shape_of(o).height / 2.0


def _layout_from_demo_objects(meta: dict, cfg: dict) -> dict:
    """`layout_from_demo` for a scene described by sim.objects.

    The table frame has +z up (against the recording's gravity) and +x along the camera's left.
    It is placed so that
      - the table top is where the objects' keypoint centroids say it is: each centroid lies
        `centroid_height` above it, averaged over the objects;
      - the object named by sim.layout.reference stands at sim.layout.nominal_xy.
    """
    sim = cfg["sim"]
    objs = sim["objects"]
    missing = sorted(set(objs) - set(meta["objects"]))
    if missing:
        raise KeyError(f"{meta['path']} has no {missing}: was it preprocessed with this task's object list?")
    up = -_unit(meta["gravity_cam"])
    ex = -np.array([1.0, 0.0, 0.0])
    ex = _unit(ex - (ex @ up) * up)
    R = np.stack([ex, np.cross(up, ex), up], axis=1)                     # table axes in camera coordinates
    pts = {k: meta["objects"][k]["points_cam"] @ R for k in objs}        # keypoints in leveled camera axes
    cen = {k: p.mean(axis=0) for k, p in pts.items()}
    z_table = float(np.mean([cen[k][2] - default_centroid_height(o) for k, o in objs.items()]))
    ref = sim["layout"].get("reference", sorted(objs)[0])
    nominal = np.asarray(sim["layout"]["nominal_xy"], dtype=np.float64)
    origin = np.array([cen[ref][0] - nominal[0], cen[ref][1] - nominal[1], z_table])   # table origin, leveled axes
    T_table_in_cam = np.eye(4)
    T_table_in_cam[:3, :3], T_table_in_cam[:3, 3] = R, R @ origin
    out = {"T_cam_in_table": np.linalg.inv(T_table_in_cam), "objects": {},
           "source": os.path.basename(os.path.dirname(os.path.dirname(meta["path"])))}
    for k, o in sorted(objs.items()):
        shp = shape_of(o)
        square = abs(shp.footprint[0] - shp.footprint[1]) < 0.15 * shp.footprint.max()
        yaw = _footprint_yaw(pts[k][:, :2], square)
        out["objects"][k] = {"xy": (cen[k][:2] - origin[:2]).tolist(), "yaw": yaw, "yaw_from_keypoints": yaw,
                             # the recording's own numbers, to compare the built scene against
                             "centroid_height": float(cen[k][2] - z_table)}
    for k, o in objs.items():                               # an object too small to read a heading from
        if o.get("yaw_from"):
            out["objects"][k]["yaw"] = out["objects"][o["yaw_from"]]["yaw_from_keypoints"]
    return out


def refine_layout(cfg: dict, meta: dict, layout: dict, rounds: int = 3, tol: float = 5e-4) -> dict:
    """Shift the objects until sim/perception.py sees them where the recording had them.

    `_layout_from_demo_objects` stands each body at its recorded keypoint centroid. But a
    keypoint centroid is not an object's center: keypoints are spread evenly along the outline
    IN THE IMAGE, where the near side of a large object is longer than its far side, so the
    centroid of a 26 cm tray lies 7-9 mm nearer to the camera than its middle (measured, in
    the recordings and here alike). A body put AT the centroid is then seen that much nearer
    again. What has to match the recording is what the policy is given -- the perceived
    position -- so the bodies are moved by the difference, and that is repeated until it is
    below `tol`. Heights are left alone: the objects stand on the table.
    """
    from sim.camera import SimCamera                     # here, not at the top: these import the model stack
    from sim.perception import SimPerception
    from sim.world import SimWorld
    worst = float("inf")
    for _ in range(rounds):
        world = SimWorld(cfg, layout)
        try:
            perception = SimPerception(world, cfg["perception"], np.array(cfg["robot"]["T_align"], dtype=np.float64))
            cam = SimCamera(world)
            est = perception.estimate_objects([cam.get_frame() for _ in range(int(cfg["perception"].get("n_init_frames", 5)))])
            R_cb = world.T_cam_in_base[:3, :3]
            moved, worst = {k: dict(v) for k, v in layout["objects"].items()}, 0.0
            for k, o in est.items():
                d = R_cb @ (meta["objects"][k]["points_cam"].mean(axis=0) - np.asarray(o.T_in_cam, dtype=np.float64)[:3, 3])
                moved[k]["xy"] = (np.asarray(layout["objects"][k]["xy"], dtype=np.float64) + d[:2]).tolist()
                worst = max(worst, float(np.linalg.norm(d[:2])))
        finally:
            world.close()
        if worst < tol:
            break
        layout = {**layout, "objects": moved}
    # the largest shift the last round asked for: what is left is no more than this
    return {**layout, "refine_last_shift_m": worst}


def layout_from_demo(meta: dict, cfg: dict, refine: bool = True) -> dict:
    """Rebuild a recording's camera/object geometry around the robot. `refine`: see refine_layout."""
    layout = _layout_from_demo_objects(meta, cfg)
    return refine_layout(cfg, meta, layout) if refine else layout


def nominal_layout(cfg: dict) -> dict:
    """A layout from explicit numbers in the config (sim.camera.pos/pitch_deg, each object's nominal_xy)."""
    from sim.scene import camera_pose
    sim = cfg["sim"]
    cam = sim["camera"]
    T_cam = camera_pose(cam["pos"], cam["pitch_deg"], cam.get("yaw_deg", 0.0), cam.get("roll_deg", 0.0))
    return {"T_cam_in_table": T_cam, "source": "nominal",
            "objects": {k: {"xy": list(o["nominal_xy"]), "yaw": float(np.radians(o.get("yaw_deg", 0.0)))}
                        for k, o in sorted(sim["objects"].items())}}


def jitter_layout(layout: dict, rng: np.random.Generator, pos_sd: float = 0.0, yaw_sd_deg: float = 0.0) -> dict:
    """Perturb object placement (not the camera): Gaussian position and yaw noise per object."""
    out = {**layout, "objects": {k: dict(v) for k, v in layout["objects"].items()}}
    for v in out["objects"].values():
        if pos_sd > 0:
            v["xy"] = (np.array(v["xy"]) + rng.normal(0, pos_sd, 2)).tolist()
        if yaw_sd_deg > 0:
            v["yaw"] = float(v.get("yaw", 0.0) + np.radians(rng.normal(0, yaw_sd_deg)))
    return out


# ---- Layouts from a layout sheet: the shared layouts, which no take recorded ---------------------
#
# A layout sheet (scripts/make_layouts.py) gives each object's center in meters here (cm in the
# file) from the sheet's bottom-left corner: X to the wearer's right along the table edge, Y away
# from the wearer, every object square to the edge. The table frame of the layouts has +x to the
# camera's left and +y towards the wearer (_layout_from_demo_objects), so with the sheet square
# to the table edge the two differ by a half turn: x = -X, y = -Y.
#
# A sheet names no camera. Where the wearer's head is belongs to the device, and is taken from
# that device's recorded takes of the sheet (sheet_camera_from_takes): each take's cam0, the
# camera the demo layouts use, relative to the sheet's mark O, in S, a frame at O with the table
# frame's axes. Its median over the takes is that device's camera for every sheet layout: the
# objects stand where the sheet puts them, the reference object at sim.layout.nominal_xy as in
# the demo layouts, and the camera at the median place relative to O.


def read_sheet(path: str) -> Dict[int, Dict[str, np.ndarray]]:
    """{layout: {key: center in meters, sheet coordinates}} from a layout sheet CSV."""
    import csv
    out: Dict[int, Dict[str, np.ndarray]] = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault(int(r["layout"]), {})[r["key"]] = 0.01 * np.array(
                [float(r["centre_x_cm"]), float(r["centre_y_cm"])])
    return out


def sheet_mark_O(path: str) -> np.ndarray:
    """The sheet's mark O in meters, sheet coordinates, from the JSON written beside its CSV."""
    meta = json.load(open(os.path.splitext(path)[0] + ".json"))
    return 0.01 * np.asarray(meta["O_cm"], dtype=np.float64)


def _Rz(a: float) -> np.ndarray:
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])


def camera_angles(R: np.ndarray) -> tuple:
    """(pitch, yaw, roll) in degrees such that sim.scene.camera_pose(pos, pitch, yaw, roll) has
    the rotation R."""
    from sim.scene import camera_pose
    z, x = R[:, 2], R[:, 0]
    pitch = float(np.degrees(np.arcsin(np.clip(-z[2], -1.0, 1.0))))
    yaw = float(np.degrees(np.arctan2(z[0], -z[1])))
    R0 = camera_pose([0.0, 0.0, 0.0], pitch, yaw, 0.0)[:3, :3]
    return pitch, yaw, float(np.degrees(np.arctan2(x @ R0[:, 1], x @ R0[:, 0])))


def fit_sheet(layout: dict, sheet_objects: Dict[str, np.ndarray]) -> tuple:
    """2-D rigid fit of the sheet to a rebuilt scene by the objects' centers: (R 2x2, t, rms in m)
    with table xy = R @ sheet XY + t."""
    keys = sorted(sheet_objects)
    P = np.array([layout["objects"][k]["xy"] for k in keys], dtype=np.float64)
    Q = np.array([sheet_objects[k] for k in keys], dtype=np.float64)
    U, _, Vt = np.linalg.svd((Q - Q.mean(0)).T @ (P - P.mean(0)))
    D = np.diag([1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    t = P.mean(0) - R @ Q.mean(0)
    return R, t, float(np.sqrt(np.mean(np.sum((P - (Q @ R.T + t)) ** 2, axis=1))))


def camera_in_sheet_frame(layout: dict, sheet_objects: Dict[str, np.ndarray], O: np.ndarray) -> dict:
    """A rebuilt take's camera in S (at O, the table frame's axes): position, angles, and how
    the sheet is turned in the take's table frame."""
    R, t, rms = fit_sheet(layout, sheet_objects)
    phi = float(np.arctan2(R[1, 0], R[0, 0]))
    T = np.asarray(layout["T_cam_in_table"], dtype=np.float64)
    X = R.T @ (T[:2, 3] - t)                                     # the camera over the sheet
    pitch, yaw, roll = camera_angles(_Rz(np.pi - phi) @ T[:3, :3])
    return {"pos_m": [float(-(X - O)[0]), float(-(X - O)[1]), float(T[2, 3])], "pitch_deg": pitch,
            "yaw_deg": yaw, "roll_deg": roll, "sheet_turn_deg": float(np.degrees(phi)), "fit_rms_cm": 100.0 * rms}


def sheet_camera_from_takes(layouts: List[dict], sheet_path: str) -> dict:
    """A device's camera for sheet layouts: the median, over its takes' rebuilt scenes
    (layout_from_demo; each take's layout is its session's index), of camera_in_sheet_frame."""
    sheet, O = read_sheet(sheet_path), sheet_mark_O(sheet_path)
    rows = []
    for lay in layouts:
        k = int(lay["source"].split("_")[-2])                    # mps_<task>_<NNN>_vrs
        if k in sheet:
            rows.append({"take": lay["source"], "layout": k, **camera_in_sheet_frame(lay, sheet[k], O)})
    if not rows:
        raise ValueError(f"none of the takes is a layout of {sheet_path}")
    keys = ("pitch_deg", "yaw_deg", "roll_deg")
    pos = np.array([r["pos_m"] for r in rows])
    sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else None
    return {"pos_m": np.median(pos, axis=0).tolist(), **{k: float(np.median([r[k] for r in rows])) for k in keys},
            "spread": {"pos_sd_m": [sd(pos[:, i]) for i in range(3)], **{k[:-4] + "_sd_deg": sd([r[k] for r in rows]) for k in keys},
                       "fit_rms_cm_max": float(max(r["fit_rms_cm"] for r in rows))},
            "sheet": sheet_path, "takes": rows}


def layout_from_sheet(sheet_objects: Dict[str, np.ndarray], O: np.ndarray, camera: dict, cfg: dict,
                      source: str = "sheet") -> dict:
    """A layout from a sheet's object centers and a device's camera (sheet_camera_from_takes)."""
    from sim.scene import camera_pose
    sim = cfg["sim"]
    ref = sim["layout"].get("reference", sorted(sim["objects"])[0])
    n = np.asarray(sim["layout"]["nominal_xy"], dtype=np.float64)
    C = sheet_objects[ref]
    objects = {k: {"xy": (n - (sheet_objects[k] - C)).tolist(), "yaw": 0.0} for k in sorted(sim["objects"])}
    p = np.asarray(camera["pos_m"], dtype=np.float64)
    xy = p[:2] + (C - O) + n                                     # O lies at n + (C - O) in the table frame
    T = camera_pose([float(xy[0]), float(xy[1]), float(p[2])], camera["pitch_deg"], camera["yaw_deg"], camera["roll_deg"])
    return {"T_cam_in_table": T, "objects": objects, "source": source}
