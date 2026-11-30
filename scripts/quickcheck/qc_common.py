# -*- coding: utf-8 -*-
"""Shared by the stages of the quick check of raw PICO takes (README.md in this folder)."""
from __future__ import annotations

import collections.abc
import csv
import json
import os
import sys
from datetime import datetime

import numpy as np
import yaml

FORK = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (os.path.join(FORK, "scripts"), FORK):
    if _p not in sys.path:
        sys.path.insert(0, _p)

GREEN_HSV = ((35, 80, 40), (90, 255, 255))   # the green cube, OpenCV HSV (H 0-180)
# The red LEGO block, in two hue bands (red wraps round H = 0). Its pixels are saturated
# 160-225 (5th-95th percentile, task-2 take 000); the operator's skin, also red-ish in
# hue, at most about 110, so S >= 130 keeps the hand out.
RED_HSV = (((0, 130, 40), (8, 255, 255)), ((168, 130, 40), (180, 255, 255)))
CUBE_EDGE_CM = 5.0
TRAY_CM = (26.0, 18.0)                         # outside, long side along the tape
TRAY_FLOOR_HALF_CM = (12.5, 8.25)              # floor 25 x 16.5
CUBE_TO_TABLE_CM = 2.75                        # the cube's triangulated point (center of the faces seen) above the table
TRAY_PLANE_CM = 0.6                            # the tray outline: rim bottom on the near side, rim top on the far side
# The block: a black plate 6.3 x 6.3 x 0.6 cm, on it the red body 4.7 x 4.7 x 3.3 cm with four
# studs 0.6 cm high. Only the red is found by color.
BLOCK_PLATE_CM = 6.3
BLOCK_BODY_CM = 4.7
BLOCK_RED_Z_CM = (0.6, 4.5)                    # the red part, bottom and stud tops, above the table
BLOCK_TOP_CM = 4.5                             # what a cube set on the studs stands on

# What the check needs to know of a task: the tray (found by SAM 2.1, never by color), the
# objects found by color (key: (name, color)), and the moves in order, (object, target).
TASKS = {
    "cube_tray": {"tray": "obj2", "colour": {"obj1": ("cube", "green")}, "moves": [("obj1", "obj2")]},
    "cube_stack": {"tray": "obj1", "colour": {"obj2": ("block", "red"), "obj3": ("cube", "green")},
                   "moves": [("obj2", "obj1"), ("obj3", "obj2")]},
}


def task_profile(task: str) -> dict:
    """TASKS[task]; for a task file that extends one of them, its base."""
    name = task
    while name not in TASKS:
        p = os.path.join(FORK, "cfg", "preprocess", "tasks", f"{name}.yaml")
        if not os.path.exists(p):
            raise KeyError(f"the quick check knows tasks {sorted(TASKS)}, not {task}")
        with open(p, encoding="utf-8") as f:
            name = (yaml.safe_load(f) or {}).get("extends")
        if not name:
            raise KeyError(f"the quick check knows tasks {sorted(TASKS)}, not {task}")
    return TASKS[name]


def colour_mask(hsv: np.ndarray, colour: str) -> np.ndarray:
    """uint8 mask (0/255) of the pixels of one of the objects' colors in an OpenCV HSV image."""
    import cv2
    bands = [GREEN_HSV] if colour == "green" else list(RED_HSV) if colour == "red" else None
    if bands is None:
        raise KeyError(colour)
    m = cv2.inRange(hsv, *bands[0])
    for lo, hi in bands[1:]:
        m = cv2.bitwise_or(m, cv2.inRange(hsv, lo, hi))
    return m


def load(work: str, name: str):
    with open(os.path.join(work, name)) as f:
        return json.load(f)


def save(work: str, name: str, obj) -> None:
    with open(os.path.join(work, name), "w") as f:
        json.dump(obj, f, indent=1)


def load_objects(work: str) -> dict:
    """{recording: {key: {"start": [x, y, z] cm, "end": ...}}} of the objects found by color, as
    stage 3 writes it (objects.json; a work directory from before it existed has only cube.json,
    of cube_tray, whose cube is obj1)."""
    if os.path.exists(os.path.join(work, "objects.json")):
        return load(work, "objects.json")
    return {rec: {"obj1": c, "table_z_cm": c.get("table_z_cm")} for rec, c in load(work, "cube.json").items()}


def load_sheet(path: str) -> dict:
    """{layout: {key: center (x, y) in cm}} from a layout sheet (scripts/make_layouts.py)."""
    lay = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            lay.setdefault(int(row["layout"]), {})[row["key"]] = np.array(
                [float(row["centre_x_cm"]), float(row["centre_y_cm"])])
    return lay


def rigid2d(A: np.ndarray, B: np.ndarray):
    """(R, t), a proper rotation and a translation with B ~ A @ R.T + t, least squares."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def rotation_deg(R) -> float:
    R = np.asarray(R)
    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))


def runs(mask) -> list:
    """[start, stop) of every run of True."""
    out, start = [], None
    for i, x in enumerate(mask):
        if x and start is None:
            start = i
        if not x and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def recording_time(name: str) -> datetime:
    """episode_YYYYMMDD_HHMMSS -> when recording started (the headset's clock)."""
    return datetime.strptime(name[len("episode_"):], "%Y%m%d_%H%M%S")


def project(K: np.ndarray, w2c: np.ndarray, P: np.ndarray) -> np.ndarray:
    """World points (N, 3) in meters -> (N, 3): u, v in pixels and depth in meters."""
    q = (w2c[:3, :3] @ np.atleast_2d(P).T).T + w2c[:3, 3]
    z = q[:, 2]
    return np.c_[K[0, 0] * q[:, 0] / z + K[0, 2], K[1, 1] * q[:, 1] / z + K[1, 2], z]


# --- the grasp label, as preprocess/AriaHands.py derives it ---------------------------------------
def two_state(x, min_frames=15, min_gap=0.02):
    """AriaHandsGenerator._two_state_threshold: (threshold, holding, open) or None."""
    xs = np.sort(np.asarray(x, dtype=np.float64))
    n = len(xs)
    if n < 2 * min_frames:
        return None
    k = np.arange(min_frames, n - min_frames + 1)
    csum = np.cumsum(xs)
    m_lo, m_hi = csum[k - 1] / k, (csum[-1] - csum[k - 1]) / (n - k)
    kb = int(k[np.argmax(k * (n - k) * (m_lo - m_hi) ** 2)])
    lo, hi = float(np.median(xs[:kb])), float(np.median(xs[kb:]))
    if hi - lo < min_gap:
        return None
    return 0.5 * (lo + hi), lo, hi


def suppress_flicker(x, max_len):
    x = x.copy().astype(np.int32)
    start = 0
    while start < len(x):
        val, end = x[start], start + 1
        while end < len(x) and x[end] == val:
            end += 1
        if (end - start) <= max_len and start > 0 and end < len(x) and x[start - 1] == x[end]:
            x[start:end] = x[start - 1]
        start = end
    return x


def enforce_min_run(g, tracked, min_run):
    g = np.asarray(g, dtype=np.int32).copy()
    idx = np.where(tracked)[0]
    if len(idx) == 0:
        return g
    g[:idx[0]] = 0
    g[idx[-1] + 1:] = 0
    for a, b in runs(g == 0):
        if 0 < a and b < len(g) and (b - a) < min_run:
            g[a:b] = 1
    for a, b in runs(g == 1):
        if (b - a) < min_run:
            g[a:b] = 0
    return g


def pipeline_tracked(raw, interp_gap, min_frames):
    """Tracked after the hand cleaning: gaps of up to interp_gap frames filled, runs shorter
    than min_frames dropped."""
    t = np.asarray(raw, dtype=bool).copy()
    for a, b in runs(~t):
        if a > 0 and b < len(t) and (b - a) <= interp_gap:
            t[a:b] = True
    for a, b in runs(t):
        if (b - a) < min_frames:
            t[a:b] = False
    return t


def grasp_label(dist, raw, in_view, ch: dict):
    """The grasp label AriaHands derives with the task file's rules (per-take threshold, open
    until the fingertips are in view, minimum run length). dist: fingertip distance per frame
    (NaN where the hand is not tracked), raw: tracked per frame, in_view: both fingertips in
    the image. -> ([(first, last) of each closure], rule, first frame in view, tracked)."""
    from scipy.ndimage import uniform_filter1d
    n = len(dist)
    tracked = pipeline_tracked(raw, int(ch["hand_interp_max_gap"]), int(ch["hand_min_frames"]))
    v = ~np.isnan(dist)
    d_s = uniform_filter1d(np.interp(np.arange(n), np.where(v)[0], dist[v]), size=int(ch["grasp_smooth_win"]), mode="nearest")
    first_iv = int(np.argmax(in_view)) if (ch.get("grasp_open_until_in_view") and in_view.any()) else 0
    thr = float(ch["grasp_threshold"])
    rule = {"threshold_cm": 100 * thr, "per_take": False}
    if ch.get("grasp_threshold_per_take"):
        found = two_state(d_s[tracked & in_view] if in_view.any() else d_s[tracked])
        if found is not None:
            thr = found[0]
            rule = {"threshold_cm": 100 * thr, "holding_cm": 100 * found[1], "open_cm": 100 * found[2], "per_take": True}
    g = suppress_flicker((d_s < thr).astype(np.int32), int(ch["grasp_flicker_max_len"]))
    g[:first_iv] = 0
    if int(ch.get("grasp_min_run_frames", 0) or 0) > 0:
        g = enforce_min_run(g, tracked, int(ch["grasp_min_run_frames"]))
    return [(a, b - 1) for a, b in runs(g == 1)], rule, first_iv, tracked


# --- phases, as preprocess/AriaPhases.py segments them -------------------------------------------
def phases(c2w: list, fps: float, cp: dict):
    """Per-frame modes (0 stop, 1 forward, 2 rotate, 3 transition) of a camera trajectory, with
    AriaSlam's speeds and AriaPhasesOps' rules, before the hand-speed refinement; and the stop
    runs before the mode smoothing. c2w: camera-to-world 4x4 per frame, the camera the
    pipeline uses (its yaw is the heading of the image's x axis about world z)."""
    from types import SimpleNamespace
    from preprocess.AriaPhasesOps import AriaPhasesOps
    dt = 1.0 / fps
    t = np.array([c[:3, 3] for c in c2w])
    yaw_u = np.unwrap([np.arctan2(c[1, 0], c[0, 0]) for c in c2w])
    v = np.r_[0.0, np.linalg.norm(np.diff(t, axis=0), axis=1) / dt]
    w = np.r_[0.0, np.abs(np.diff(yaw_u)) / dt]
    stop = AriaPhasesOps.compute_stop_mask_from_vw(v, w, cp["v_stop_thresh"], cp["w_stop_thresh"],
                                                    cp["stop_hold_frames"], cp["stop_debounce_frames"])
    # a column: OpenCV 4.11 (the pipeline's pin) reads a 1-D array as one; OpenCV 5 as a row
    stop = AriaPhasesOps.close_binary_mask(stop.reshape(-1, 1), kernel_size=cp["stop_debounce_frames"]).ravel()
    stop = AriaPhasesOps.postprocess_stop_mask(stop, np.degrees(yaw_u), cp["stop_min_on_frames"], cp["stop_yaw_veto_deg"])
    stop = AriaPhasesOps.apply_stop_offset(stop, cp["stop_offset_frames"])
    mode, _, _ = AriaPhasesOps.compute_mode_from_stop_vw(
        stop, v, w, np.degrees(yaw_u), cp["w_rot_thresh"], cp["v_rot_max"],
        SimpleNamespace(mode_min_run_frames=cp["mode_min_run_frames"],
                        transition_offset_frames=cp["transition_offset_frames"]))
    return np.asarray(mode), [(a, b) for a, b in runs(np.ravel(stop) > 0)], v


# --- the framing square ------------------------------------------------------------------------------
def dark_arm_pixels(img, scale: float = 1.0, exclude_green: bool = False):
    """(N, 2) pixels of the largest dark, thin, colourless thing in a BGR image: the black
    carpenter's square on the white counter. Kernel sizes are for a 1280 px wide image times
    `scale`; the black-hat kernel must be wider than the square's arm. exclude_green: leave out
    the cube (and a margin round it), whose shaded faces pass for dark in a dim image and join
    the arm when the cube stands at its end."""
    import cv2
    odd = lambda x: max(3, int(round(x)) | 1)          # noqa: E731
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(91 * scale),) * 2))
    m = ((bh > 70) & (s < 90)).astype(np.uint8)
    if exclude_green:
        green = cv2.inRange(hsv, (35, 40, 15), (90, 255, 255))
        green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((odd(15 * scale),) * 2, np.uint8))
        n_g, lab_g, st_g, _ = cv2.connectedComponentsWithStats(green)
        if n_g > 1:
            j = 1 + int(np.argmax(st_g[1:, 4]))
            cube = cv2.dilate((lab_g == j).astype(np.uint8), np.ones((odd(25 * scale),) * 2, np.uint8))
            m[cube > 0] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((odd(15 * scale),) * 2, np.uint8))   # the ruler's white marks split it
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None
    j = 1 + int(np.argmax(st[1:, 4]))
    ys, xs = np.where(lab == j)
    return np.c_[xs, ys].astype(np.float64)


def ransac_line(P, rng, tol=2.5, iters=600, perp_to=None):
    """(point, direction, inliers) of the line through most of the points P (N, 2), within
    tol; with perp_to, only lines within ~15 deg of square to that direction."""
    best, bi = None, None
    for _ in range(iters):
        a, b = P[rng.choice(len(P), 2, replace=False)]
        dvec = b - a
        nrm = np.linalg.norm(dvec)
        if nrm < 5:
            continue
        dvec /= nrm
        if perp_to is not None and abs(dvec @ perp_to) > 0.25:
            continue
        inl = np.abs((P - a) @ np.array([-dvec[1], dvec[0]])) < tol
        if best is None or inl.sum() > best:
            best, bi = inl.sum(), inl
    if bi is None:
        return None
    Q = P[bi]
    c = Q.mean(0)
    return c, np.linalg.svd(Q - c)[2][0], bi


def square_frame(P, rng):
    """The square from its arm points on the table plane (N, 2), cm: corner, the long and the
    short arm's directions (pointing along each arm from the corner), their lengths, and how
    far from square the two lines are; None if two arms are not found."""
    l1 = ransac_line(P, rng)
    if l1 is None:
        return None
    c1, d1, in1 = l1
    rest = P[~in1]
    l2 = ransac_line(rest, rng, perp_to=d1) if len(rest) > 20 else None
    if l2 is None:
        return None
    c2, d2, in2 = l2
    P1, P2 = P[in1], rest[in2]
    if len(P2) > len(P1):                                   # line 1 is the longer arm
        c1, d1, c2, d2, P1, P2 = c2, d2, c1, d1, P2, P1
    s, _ = np.linalg.solve(np.array([d1, -d2]).T, c2 - c1)
    corner = c1 + s * d1
    if (P1.mean(0) - corner) @ d1 < 0:
        d1 = -d1
    if (P2.mean(0) - corner) @ d2 < 0:
        d2 = -d2
    return {"corner": corner, "long_dir": d1, "short_dir": d2, "long_cm": float(np.max((P1 - corner) @ d1)),
            "short_cm": float(np.max((P2 - corner) @ d2)),
            "squareness_deg": float(90.0 - np.degrees(np.arccos(abs(d1 @ d2))))}


def _deep_update(src: dict, over: dict) -> dict:
    for k, v in over.items():
        if isinstance(v, collections.abc.Mapping) and isinstance(src.get(k), collections.abc.Mapping):
            src[k] = _deep_update(dict(src[k]), v)
        else:
            src[k] = v
    return src


def load_task_cfg(task: str, base: str = "cfg/preprocess/pico/Preprocess.yaml") -> dict:
    """The configuration PicoPreprocess runs a task with, read-only: the base file with its
    `<Stage>_path` sub-files, then the task file and the files it `extends:` (as
    utils/utils_io.load_cfg_dynamic_task merges them, without writing anything)."""
    def read(path):
        with open(path, encoding="utf-8") as f:
            d = yaml.safe_load(f) or {}
        out = dict(d)
        for k, v in d.items():
            if isinstance(v, str) and k.endswith("_path"):
                p = os.path.join(FORK, v) if not os.path.isabs(v) else v
                if not os.path.exists(p):
                    p = os.path.normpath(os.path.join(os.path.dirname(path), v))
                if os.path.exists(p):
                    out[k[:-len("_path")]] = read(p)
        return out

    cfg = read(os.path.join(FORK, base))
    chain, name = [], task
    while name:
        p = os.path.join(FORK, "cfg", "preprocess", "tasks", f"{name}.yaml")
        if not os.path.exists(p) or name in [n for n, _ in chain]:
            break
        with open(p, encoding="utf-8") as f:
            over = yaml.safe_load(f) or {}
        chain.append((name, over))
        name = over.pop("extends", None)
    for _, over in reversed(chain):
        cfg = _deep_update(cfg, over)
    return cfg
