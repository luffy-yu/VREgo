# -*- coding: utf-8 -*-
"""
What a preprocessed take contains, in numbers -- and the quality gates every take is checked against.

    python scripts/check_take.py <session> [<session> ...] [--distance-cm D [D ...]] [--json out.json]
    python scripts/check_take.py data/cube_stack/pico/mps_cube_stack_00{0,1}_vrs --pair obj2 obj1 --grasps 2
    python scripts/check_take.py data/cube_tray/aria/mps_cube_tray_0{05..09}_vrs --layout-sheet cfg/layouts/cube_tray.csv

    <session>       a preprocessed session, e.g. data/cube_tray/pico/mps_cube_tray_000_vrs
    --distance-cm   center-to-center distance between obj1 and obj2 as laid out on the table,
                    one value per session (or one value for all); the report then shows how
                    far the pipeline's own distance is from it
    --layout-sheet  the same, read from the task's layout sheet (scripts/make_layouts.py) by
                    each session's index, for the pair given by --pair

It only reads the files preprocessing wrote, for either source (Aria or PICO), so it costs
seconds. Per take it reports

    frames        how many, how many became training frames, how many are labeled "finished"
    phases        approach / stop / transition frames, and the pipeline's own window check (a task
                  recorded standing at the table, AriaPhases.walk_up: false, has no approach and
                  no approach gate)
    objects       keypoints located (PICO: and how -- by stereo, on the plane or edge of the
                  stereo-located ones, or from head motion alone), size in the reference image
                  (px) and in space (cm), and distance from the camera in the reference image
                  (an Aria take's is the object window's first frame, two seconds back in the
                  walk-up: further than the wearer works from; see "line of sight")
    drawn         whether the keypoints drawn in the training images sit on their objects:
                  share of training frames in which their center is more than 25 px from the
                  center of the object's own detection mask in that frame, frames in which
                  the object is out of view, and, for an object that was carried, how far
                  its record is from where the camera sees it once it has been put down
    separation    horizontal distance obj1 - obj2 and their height difference
    stereo        PICO only: how many other-eye views were matched
    hand          frames tracked, and the share tracked between hand entry and release
    grasp label   how often it closes once the wearer has stopped; fingertip distance open /
                  holding; the threshold the label was derived with, and whether it is this
                  take's own
    pinch         where the thumb-index midpoint is when the grasp closes, relative to obj1
    line of sight the same offset split along the line of sight from that frame's camera to
                  obj1 (+ = the hand further from the camera than the object) and across it,
                  and how far obj1 is from the camera then. The image fixes the part across
                  the line of sight for both devices; the part along it is depth, which each
                  device estimates its own way
    release       ... and when it opens again, relative to obj2

The hand is judged only from the moment the wearer stops, because only those frames become
training frames. If the label closes more than once, the grasp reported is the one that
starts nearest to obj1.

and ends with a line saying which gates it would not pass. With several takes it adds the
spread of the separation error and of the pinch and release points across them: the first is
a gate (1 cm), the others are what the simulated gripper is calibrated from.

Directions are in a leveled camera frame: "right" is the camera's right, "away" is away from
the wearer, "up" is against gravity -- the axes of the `upright` pose method.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np
import yaml

UP = np.array([0.0, 0.0, 1.0])                       # the world is Z-up for both sources
GATE_KPTS = 15                                       # of the 20 outline keypoints per object
GATE_HAND_COVERAGE = 0.95
GATE_APPROACH_FRAMES = 30
GATE_SEPARATION_SD_CM = 1.0
RANGE_M = (0.2, 2.5)                                 # a table-top object is this far from the camera ...
MAX_EXTENT_M = 0.6                                   # ... and no bigger than this
DRAWN_OFF_PX = 25.0                                  # drawn keypoints further than this from their object are "off" it
GATE_DRAWN_OFF = 0.10                                # share of training frames in which they may be
MASK_MIN_PX = 30                                     # a detection mask smaller than this is no detection
GATE_PUT_DOWN_CM = 3.0                               # record against camera once an object is put down, see drawn_keypoints()


def drawn_keypoints(pre: str, training_files: list) -> dict:
    """Do the keypoints drawn in the training images sit on their objects, and does each
    object's record end where the camera sees the object?

    Where an object is in a frame is known independently of how its keypoints got there:
    stage 3 detects and segments every object in every frame (mask_<key>.png). Per training
    frame this compares the center of the keypoints AS DRAWN with the center of that mask.
    "As drawn" is the object's record projected into the frame for the objects the task file
    lists under VisualKpts.objects_from_record, and its point tracks for the others. Tracks
    are lost when an object nears the image border or is covered for long, and do not come
    back; a record is wrong from the moment a grasp is labeled at the wrong time or at the
    wrong object. Both kinds of error stay once they are made, so the comparison is made in
    the frames where it can be trusted: the object detected, and no part of the arm on it.

    The second number is about the record itself, which is also what the policy's object
    tokens are made of: for an object that was carried, how far its record is from the mask
    center once it has been put down -- from its last release until the hand closes again
    (the next thing may be put on top of it) or the take ends -- in centimeters at the
    object's distance. A record ends beside its object when the recorded pinch point is not
    in the same place relative to the object at the frame the grasp label closes as at the
    frame it opens: the label switched before the hand had arrived, or after it had begun
    to leave.

    Neither number is exact. The keypoints were picked on the object's outline as the
    reference frame showed it; seen from another side later, the center of the mask is a
    different point of the object. On the pilot's 5 cm objects that is up to about 1 cm
    (0.4-0.8 cm before anything is touched). Hence 25 px, about 4 cm, for "off", and a gate
    of 3 cm for the put-down distance.
    """
    tri_p, pp = os.path.join(pre, "camtriangulator_results.json"), os.path.join(pre, "aria_phases_results.json")
    if not (os.path.exists(tri_p) and os.path.exists(pp) and training_files):
        return {}
    import cv2                                        # only this check reads images

    tri = _load(tri_p)
    tp = os.path.join(pre, "cotracker_results.json")
    tracks = _load(tp) if os.path.exists(tp) else {}
    vk = os.path.join(pre, "cfg", "VisualKpts.yaml")
    from_record = (yaml.safe_load(open(vk)) or {}).get("objects_from_record", False) if os.path.exists(vk) else False
    windows = _load(pp).get("stage_window_check", {}).get("windows", {})
    raw = sorted({i for key in ("0", "3", "4") for a, b in windows.get(key, []) for i in range(min(a, b), max(a, b) + 1)
                  if os.path.exists(os.path.join(pre, "all_data", f"{i:05d}", "rgb.png"))})
    pos = {i: n for n, i in enumerate(raw)}           # tracks cover the window, then these frames
    local = {}
    for k, o in tri.get("objects", {}).items():       # keypoints in the object's own frame, as DatasetGen has them
        T = np.linalg.inv(np.array(o["object_to_cam0_matrix"], dtype=float))
        local[k] = (T[:3, :3] @ np.array(o["points_3d_cam0"], dtype=float).T + T[:3, 3][:, None]).T
    source = {k: "record" if (from_record is True or (from_record and k in from_record)) else "tracks" for k in local}
    kernel = np.ones((9, 9), np.uint8)
    rows, grasp = {k: [] for k in local}, []
    for n, t in enumerate(training_files):
        d = os.path.dirname(t)
        idx = int(os.path.basename(d))
        td, cam = _load(t), _load(os.path.join(d, "aria_cam_rgb.json"))
        grasp.append(any(float(h.get("grasp", 0.0)) > 0.5 for h in td["entities"]["hands"].values() if h))
        w2c, K = np.linalg.inv(np.array(cam["c2w"], dtype=float)), np.array(cam["k"], dtype=float)
        arm = cv2.imread(os.path.join(d, "mask_arm.png"), cv2.IMREAD_GRAYSCALE)
        arm = cv2.dilate((arm > 127).astype(np.uint8), kernel) if arm is not None else None
        masks = {}
        for k in rows:
            m = cv2.imread(os.path.join(d, f"mask_{k}.png"), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                masks[k] = m > 127
        area = {k: int(m.sum()) for k, m in masks.items()}
        for k in rows:
            o = td["entities"]["objects"].get(k)
            if o is None:
                continue
            T = np.array(o["T_obj_to_world"], dtype=float)
            pc = (w2c[:3, :3] @ (T[:3, :3] @ local[k].T + T[:3, 3][:, None])).T + w2c[:3, 3]
            c_rec = ((K @ pc.T).T[:, :2] / pc[:, 2:3]).mean(axis=0) if (pc[:, 2] > 1e-6).all() else np.array([np.nan, np.nan])
            inside = bool(np.isfinite(c_rec).all() and 0 <= c_rec[0] < cam["w"] and 0 <= c_rec[1] < cam["h"])
            c_drawn = c_rec
            if source[k] == "tracks":
                n_tr = len(tracks.get(k, {}).get("tracks", []))
                j = n_tr - len(raw) + pos.get(idx, -10 ** 9)
                if not (0 <= j < n_tr):
                    continue
                tr, vis = np.array(tracks[k]["tracks"][j], dtype=float), np.array(tracks[k]["visibility"][j]) > 0
                c_drawn = tr[vis].mean(axis=0) if vis.sum() >= 3 else tr.mean(axis=0)
            # The mask, less what belongs to a smaller object: of two objects standing on or
            # against each other the detector can return both for one prompt.
            m = masks.get(k)
            if m is not None:
                for other, mo in masks.items():
                    if other != k and MASK_MIN_PX <= area[other] < area[k]:
                        m = m & ~mo
            held = bool(o.get("is_dynamic", False))
            if m is None or m.sum() < MASK_MIN_PX:
                rows[k].append((n, np.nan, np.nan, inside, False, held))
                continue
            ys, xs = np.nonzero(m)
            c_m = np.array([xs.mean(), ys.mean()])
            free = bool(arm is None or not (arm[m] > 0).any())
            rows[k].append((n, float(np.linalg.norm(c_drawn - c_m)),
                            float(np.linalg.norm(c_rec - c_m) * pc[:, 2].mean() / K[0, 0]), inside, free, held))
    closed = [n for n, g in enumerate(grasp) if g]
    out = {}
    for k, r in rows.items():
        if not r:
            continue
        a = np.array(r, dtype=float)
        # judged where the object is detected and nothing of the arm is on it: under the hand
        # the mask is part object, part fingers, and its center says little
        seen = ~np.isnan(a[:, 1]) & (a[:, 4] == 1)
        rec = {"source": source[k], "frames": int(seen.sum()), "frames_not_judged": int((~seen).sum()),
               "off_share": float(np.mean(a[seen, 1] > DRAWN_OFF_PX)) if seen.any() else None,
               "median_px": float(np.median(a[seen, 1])) if seen.any() else None,
               "out_of_view_frames": int((a[:, 3] == 0).sum()), "record_put_down_cm": None}
        if (a[:, 5] == 1).any():                      # from its last release to the next grasp, or to the end
            last = a[a[:, 5] == 1, 0].max()
            nxt = min([n for n in closed if n > last], default=len(training_files))
            sel = seen & (a[:, 0] > last) & (a[:, 0] < nxt)
            if sel.sum() >= 5:
                rec["record_put_down_cm"], rec["record_put_down_frames"] = float(100 * np.median(a[sel, 2])), int(sel.sum())
        out[k] = rec
    return out


def _load(path: str):
    with open(path, "r") as f:
        return json.load(f)


def _sheet_distances(path: str, picked: str, target: str) -> dict:
    """{layout index: laid-out center distance between picked and target, cm} from a layout sheet."""
    lay = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            lay.setdefault(int(r["layout"]), {})[r["key"]] = (float(r["centre_x_cm"]), float(r["centre_y_cm"]))
    return {i: float(np.hypot(o[picked][0] - o[target][0], o[picked][1] - o[target][1]))
            for i, o in lay.items() if picked in o and target in o}


def _axes(cam0_c2w: np.ndarray):
    """(right, away, up) of the leveled camera, as unit vectors in the world."""
    right = cam0_c2w[:3, 0] - (cam0_c2w[:3, 0] @ UP) * UP
    right = right / (np.linalg.norm(right) + 1e-12)
    return right, np.cross(UP, right), UP


def _in_axes(v: np.ndarray, axes) -> list:
    return [float(v @ a) for a in axes]


def _line_of_sight(frame_dir: str, point: np.ndarray, obj: np.ndarray) -> dict | None:
    """point - obj (world) split along the line of sight from this frame's camera to obj and
    across it, in cm, with obj's distance from the camera in m."""
    p = os.path.join(frame_dir, "aria_cam_rgb.json")
    if not os.path.exists(p) or not np.isfinite(point).all():
        return None
    w2c = np.linalg.inv(np.array(_load(p)["c2w"], dtype=float))
    d = w2c[:3, :3] @ (point - obj)
    ray = w2c[:3, :3] @ obj + w2c[:3, 3]
    dist = float(np.linalg.norm(ray))
    along = float(d @ ray) / dist
    return {"along_cm": 100 * along, "across_cm": 100 * float(np.linalg.norm(d - along * ray / dist)),
            "object_from_camera_m": dist}


def check_session(session: str, expected_cm: float | None = None,
                  picked: str = "obj1", target: str = "obj2", expected_grasps: int = 1) -> dict:
    pre = os.path.join(session, "preprocess")
    out = {"session": session, "problems": [], "picked": picked, "target": target}
    if not os.path.isdir(pre):
        out["problems"].append("no preprocess/ directory")
        return out

    frame_dirs = sorted(glob.glob(os.path.join(pre, "all_data", "*")))
    out["frames"] = len(frame_dirs)

    # ---- configuration this take was processed with
    grasp_thr, side, per_take = 0.105, "right", False
    hands_cfg = os.path.join(pre, "cfg", "AriaHands.yaml")
    if os.path.exists(hands_cfg):
        c = yaml.safe_load(open(hands_cfg)) or {}
        grasp_thr = float(c.get("grasp_threshold", grasp_thr))
        side = str(c.get("hand_selection", side)).lower()
        per_take = bool(c.get("grasp_threshold_per_take", False))
    out["grasp_threshold_cm"] = 100 * grasp_thr
    # What the label on disk was derived with (the device stage writes it). The configuration
    # above is rewritten by every later stage, so by itself it does not say that.
    gj = os.path.join(pre, "aria_hands_grasp.json")
    gi = (_load(gj).get({"right": "hand_r", "left": "hand_l"}.get(side, "hand_r")) or {}) if os.path.exists(gj) else {}
    if "threshold_m" in gi:
        out["grasp_threshold_cm"] = 100 * float(gi["threshold_m"])
        out["grasp_rule"] = {"per_take": bool(gi.get("per_take", False)), "first_frame_in_view": gi.get("first_frame_in_view"),
                             "holding_cm": 100 * gi["holding_m"] if "holding_m" in gi else None,
                             "open_cm": 100 * gi["open_m"] if "open_m" in gi else None}
    if per_take and not gi:
        out["problems"].append("the grasp label on disk is older than the task file's per-take threshold: "
                               "run the device stage again")
    elif per_take and not gi.get("per_take", False):
        out["problems"].append("fingertip distance without two clear states in this take: the fixed grasp threshold was used")

    # ---- phases
    # [VREgo] A task recorded standing at the table (AriaPhases.walk_up: false; cube_stack)
    # has no approach by design: its objects are located in the take's first
    # second instead (Preprocess.preprocess_indices), so the approach gate is not applied.
    phases_cfg = os.path.join(pre, "cfg", "AriaPhases.yaml")
    walk_up = bool((yaml.safe_load(open(phases_cfg)) or {}).get("walk_up", True)) if os.path.exists(phases_cfg) else True
    p = os.path.join(pre, "aria_phases_results.json")
    if os.path.exists(p):
        ph = _load(p)
        ms = ph.get("mode_stats_opt", {})
        out["duration_s"] = float(ph.get("duration_s", 0.0))
        out["phases"] = {"approach": int(ms.get("forward_frames", 0)), "stop": int(ms.get("stop_frames", 0)),
                         "rotate": int(ms.get("rotate_frames", 0)), "transition": int(ms.get("transition_frames", 0)),
                         "window_check": bool(ph.get("stage_window_check", {}).get("passed", False)),
                         "walk_up": walk_up}
        if walk_up and out["phases"]["approach"] < GATE_APPROACH_FRAMES:
            out["problems"].append(f"approach of only {out['phases']['approach']} frames")
        if not out["phases"]["window_check"]:
            out["problems"].append("the pipeline's stage-window check did not pass")
    else:
        out["problems"].append("no phase result (stage 1 incomplete)")

    # ---- per-frame hand records
    hand_key = {"right": "hand_r", "left": "hand_l"}.get(side)
    tracked, grasp, tip_dist, mid, stop = [], [], [], [], []
    for d in frame_dirs:
        hp = os.path.join(d, "aria_hands.json")
        h = None
        if os.path.exists(hp):
            rec = _load(hp)
            if hand_key is None:                     # "none"/"auto": take whichever hand is there
                h = rec.get("hand_r") or rec.get("hand_l")
            else:
                h = rec.get(hand_key)
        tracked.append(h is not None)
        if h is None:
            grasp.append(-1)
            tip_dist.append(np.nan)
            mid.append([np.nan] * 3)
        else:
            a = np.array(h.get("index_translation_raw_world", [np.nan] * 3), dtype=float)
            b = np.array(h.get("thumb_translation_raw_world", [np.nan] * 3), dtype=float)
            grasp.append(int(h.get("grasp_state", 0)))
            tip_dist.append(float(np.linalg.norm(a - b)))
            mid.append(h.get("midpoint_translation_opt_world", (0.5 * (a + b)).tolist()))
        pp = os.path.join(d, "aria_phases.json")
        stop.append(int(_load(pp).get("stop", 0)) if os.path.exists(pp) else 0)
    tracked, grasp, tip_dist = np.array(tracked, dtype=bool), np.array(grasp), np.array(tip_dist)
    mid, stop = np.array(mid, dtype=float), np.array(stop)

    # ---- training frames
    tf = [os.path.join(d, "training_data.json") for d in frame_dirs]
    tf = [t for t in tf if os.path.exists(t)]
    out["training_frames"] = len(tf)
    if tf:
        out["finished_frames"] = int(sum(1 for t in tf if _load(t)["metadata"].get("is_finished", 0) > 0.5))
        if out["finished_frames"] == 0:
            out["problems"].append("no frame is labeled finished")

    # ---- objects
    cent, axes = {}, None
    p = os.path.join(pre, "camtriangulator_results.json")
    if os.path.exists(p):
        ct = _load(p)
        axes = _axes(np.array(ct["cam0_c2w"], dtype=float))
        kp = _load(os.path.join(pre, "kptsselector_results.json")).get("objects", {}) \
            if os.path.exists(os.path.join(pre, "kptsselector_results.json")) else {}
        out["objects"] = {}
        for k, o in sorted(ct["objects"].items()):
            Pw = np.array(o["points_3d_world"], dtype=float)
            Pc = np.array(o["points_3d_cam0"], dtype=float)
            ext = float(np.max(np.linalg.norm(Pw[:, None, :] - Pw[None, :, :], axis=-1)))
            rec = {"keypoints": int(len(Pw)), "extent_cm": 100 * ext, "range_m": float(np.linalg.norm(Pc.mean(axis=0))),
                   "method": o.get("info", {}).get("method", "?")}
            if k in kp:
                uv = np.array(kp[k], dtype=float)
                rec["px"] = [float(np.ptp(uv[:, 0])), float(np.ptp(uv[:, 1]))]
            out["objects"][k] = rec
            if rec["keypoints"] < GATE_KPTS:
                out["problems"].append(f"{k}: only {rec['keypoints']} of 20 keypoints located")
            # The object's position is the MEAN of its keypoints, so one point triangulated to
            # nowhere moves it. Nothing in the pipeline objects to that; this does.
            if (Pc[:, 2] <= 0).any() or not (RANGE_M[0] <= rec["range_m"] <= RANGE_M[1]) or ext > MAX_EXTENT_M:
                rec["implausible"] = True
                out["problems"].append(f"{k}: not located plausibly ({rec['range_m']:.2f} m from the camera, "
                                       f"{100 * ext:.0f} cm across)")
            else:
                cent[k] = Pw.mean(axis=0)
        if "stereo" in ct:
            out["stereo"] = ct["stereo"]
            # PICO: how each keypoint was located. One located from head motion alone is as
            # good as the wearer's walk-up was long -- on the pilot takes, up to 14 cm off.
            for k, c in (ct["stereo"].get("keypoints") or {}).items():
                if k in out["objects"]:
                    out["objects"][k]["located_by"] = c
                    if c.get("by_motion", 0) > 0:
                        out["problems"].append(f"{k}: {c['by_motion']} keypoints located from head motion alone")
        out["drawn"] = drawn_keypoints(pre, tf)
        for k, c in out["drawn"].items():
            if c["off_share"] is not None and c["off_share"] > GATE_DRAWN_OFF:
                out["problems"].append(f"{k}: the keypoints drawn in the training images (from its {c['source']}) are off "
                                       f"it in {100 * c['off_share']:.0f} % of {c['frames']} frames")
            if c["out_of_view_frames"] > 0:
                out["problems"].append(f"{k}: out of the camera's view in {c['out_of_view_frames']} training frames")
            if c["record_put_down_cm"] is not None and c["record_put_down_cm"] > GATE_PUT_DOWN_CM:
                out["problems"].append(f"{k}: once put down, its record is {c['record_put_down_cm']:.1f} cm from where the "
                                       f"camera sees it")
        # Objects drawn from their record: the images must be younger than the record they show.
        if tf and any(c["source"] == "record" for c in out["drawn"].values()):
            img = os.path.join(os.path.dirname(tf[0]), "rgb_WoArm_WArmObjKpts.png")
            if os.path.exists(img) and os.path.getmtime(img) < os.path.getmtime(tf[0]):
                out["problems"].append("the training images were drawn before the training files were written: "
                                       "draw them again (stage visualkpts)")
        if picked in cent and target in cent:
            d = cent[picked] - cent[target]
            horiz = float(np.linalg.norm(d - (d @ UP) * UP))
            out["separation"] = {"horizontal_cm": 100 * horiz, "obj1_higher_cm": 100 * float(d @ UP)}
            if expected_cm is not None:
                out["separation"]["expected_cm"] = float(expected_cm)
                out["separation"]["error_cm"] = 100 * horiz - float(expected_cm)
    else:
        out["problems"].append("objects not located (stage 6 not run)")

    # ---- hand and grasp label, from the moment the wearer stops: only those frames are
    # training frames, and a relaxed hand at the wearer's side during the walk-up reads as
    # "closed" without mattering.
    out["hand"] = {"side": side, "tracked_frames": int(tracked.sum())}
    first_stop = int(np.where(stop == 1)[0][0]) if (stop == 1).any() else 0
    idx = np.where(tracked & (np.arange(len(tracked)) >= first_stop))[0]
    if len(idx) == 0:
        out["problems"].append("no hand tracked after the wearer stops")
        return out
    seq = grasp[idx]
    closed, start = [], None                          # [first, last] frame of every closed interval
    for i, s in enumerate(seq):
        if s == 1 and start is None:
            start = int(idx[i])
        if s != 1 and start is not None:
            closed.append([start, int(idx[i - 1])])
            start = None
    if start is not None:
        closed.append([start, int(idx[-1])])
    ends_closed = bool(seq[-1] == 1)
    sel = np.zeros(len(tracked), dtype=bool)
    sel[idx] = True
    out["grasp"] = {"closed_intervals": closed, "ends_closed": ends_closed,
                    "tip_cm_open": float(100 * np.nanmedian(tip_dist[sel & (grasp == 0)])) if (sel & (grasp == 0)).any() else None,
                    "tip_cm_holding": float(100 * np.nanmedian(tip_dist[sel & (grasp == 1)])) if (sel & (grasp == 1)).any() else None}
    if not closed:
        out["problems"].append("the hand never closes after the wearer stops: no grasp in this take")
        return out
    if len(closed) != expected_grasps:
        out["problems"].append(f"the grasp label closes {len(closed)} times after the wearer stops "
                               f"(expected {expected_grasps})")
    if ends_closed:
        out["problems"].append("the take ends with the hand labeled closed: keep the fingers spread to the end")

    # the grasp that matters is the one that starts at the picked object; without objects, the longest
    if picked in cent:
        j = int(np.argmin([np.linalg.norm(mid[a] - cent[picked]) for a, _ in closed]))
    else:
        j = int(np.argmax([b - a for a, b in closed]))
    f_on, f_off = closed[j]
    cov = float(tracked[int(idx[0]):f_off + 1].mean())
    out["hand"].update({"entry": int(idx[0]), "grasp": f_on, "release": f_off, "coverage": cov})
    if cov < GATE_HAND_COVERAGE:
        out["problems"].append(f"hand tracked in only {100 * cov:.0f} % of the frames between entry and release")
    if picked in cent:
        out["pinch_cm"] = [100 * v for v in _in_axes(mid[f_on] - cent[picked], axes)]
        sight = _line_of_sight(frame_dirs[f_on], mid[f_on], cent[picked])
        if sight is not None:
            out["pinch_sight"] = sight
    if target in cent:
        out["release_cm"] = [100 * v for v in _in_axes(mid[f_off] - cent[target], axes)]
    return out


def _dir3(v) -> str:
    r, a, u = v
    return (f"{abs(r):.1f} cm {'right' if r >= 0 else 'left'}, {abs(a):.1f} cm {'away' if a >= 0 else 'nearer'}, "
            f"{abs(u):.1f} cm {'above' if u >= 0 else 'below'}")


def print_report(r: dict) -> None:
    print(r["session"])
    if "frames" not in r:
        print("  " + "; ".join(r["problems"]))
        return
    line = f"  frames        {r['frames']}"
    if "duration_s" in r:
        line += f" ({r['duration_s']:.1f} s)"
    line += f", {r.get('training_frames', 0)} training frames"
    if "finished_frames" in r:
        line += f", {r['finished_frames']} labeled finished"
    print(line)
    if "phases" in r:
        p = r["phases"]
        print(f"  phases        approach {p['approach']} frames"
              + ("" if p.get("walk_up", True) else " (none expected: recorded standing at the table)")
              + f", stop {p['stop']}, transition {p['transition']}, "
              f"rotate {p['rotate']}; window check {'passed' if p['window_check'] else 'FAILED'}")
    for k, o in r.get("objects", {}).items():
        px = f"{o['px'][0]:.0f} x {o['px'][1]:.0f} px in the reference image, " if "px" in o else ""
        where = "NOT LOCATED PLAUSIBLY" if o.get("implausible") else \
            f"{o['extent_cm']:.1f} cm across, {o['range_m']:.2f} m from the camera"
        how = ""
        if "located_by" in o:
            c = o["located_by"]
            parts = [f"{c[key]} {label}" for key, label in (("stereo", "by stereo"), ("on_plane", "on their plane"),
                                                             ("on_edge", "on an edge"), ("by_motion", "BY HEAD MOTION"),
                                                             ("dropped", "dropped")) if c.get(key)]
            how = "; " + ", ".join(parts)
        print(f"  {k:13s} {o['keypoints']} of 20 keypoints located, {px}{where} ({o['method']}{how})")
    for k, c in r.get("drawn", {}).items():
        if c["off_share"] is None:
            print(f"  drawn {k:7s} from its {c['source']}: no training frame shows the object detected and uncovered")
            continue
        line = (f"  drawn {k:7s} from its {c['source']}: off the object in {100 * c['off_share']:.0f} % of the {c['frames']} "
                f"frames that show it uncovered, median {c['median_px']:.0f} px from the center of its mask"
                f"; out of view in {c['out_of_view_frames']} frames")
        if c["record_put_down_cm"] is not None:
            line += f"; once put down, its record is {c['record_put_down_cm']:.1f} cm from where the camera sees it"
        print(line)
    if "separation" in r:
        s = r["separation"]
        line = (f"  separation    {r['picked']} - {r['target']}: {s['horizontal_cm']:.1f} cm horizontally, "
                f"{r['picked']} {abs(s['obj1_higher_cm']):.1f} cm "
                f"{'higher' if s['obj1_higher_cm'] >= 0 else 'lower'}")
        if "error_cm" in s:
            line += f"   [laid out at {s['expected_cm']:.1f} cm: {s['error_cm']:+.1f} cm]"
        print(line)
    if "stereo" in r:
        s = r["stereo"]
        print(f"  stereo        {s.get('views_matched')} of {s.get('views_tried')} other-eye views matched "
              f"({100 * s.get('match_rate', 0):.0f} %), NCC median {s.get('ncc_median', float('nan')):.2f}")
    h = r.get("hand", {})
    line = f"  hand ({h.get('side', '?')})".ljust(16) + f"tracked in {h.get('tracked_frames', 0)} of {r['frames']} frames"
    if "coverage" in h:
        line += (f"; {100 * h['coverage']:.1f} % of the {h['release'] - h['entry'] + 1} frames between entry "
                 f"({h['entry']}) and release ({h['release']})")
    print(line)
    if "grasp" in r:
        g = r["grasp"]
        o = "-" if g["tip_cm_open"] is None else f"{g['tip_cm_open']:.1f}"
        c = "-" if g["tip_cm_holding"] is None else f"{g['tip_cm_holding']:.1f}"
        rule = r.get("grasp_rule", {})
        how = "this take's own" if rule.get("per_take") else "fixed"
        if rule.get("first_frame_in_view") is not None:
            how += f"; open until the hand is in the image, frame {rule['first_frame_in_view']}"
        print(f"  grasp label   closed {len(g['closed_intervals'])}x after the stop {g['closed_intervals']}; fingertips "
              f"{o} cm apart open, {c} cm holding; threshold {r['grasp_threshold_cm']:.1f} cm ({how})")
    if "pinch_cm" in r:
        print(f"  pinch         {_dir3(r['pinch_cm'])} {r['picked']}'s keypoint centroid (frame {h['grasp']})")
    if "pinch_sight" in r:
        s = r["pinch_sight"]
        print(f"  line of sight the pinch point {abs(s['along_cm']):.1f} cm {'further from' if s['along_cm'] >= 0 else 'nearer to'} "
              f"the camera than that centroid, {s['across_cm']:.1f} cm across; {r['picked']} {s['object_from_camera_m']:.2f} m "
              f"from the camera at the grasp")
    if "release_cm" in r:
        print(f"  release       {_dir3(r['release_cm'])} {r['target']}'s keypoint centroid (frame {h['release']})")
    print("  gates         " + ("OK" if not r["problems"] else "CHECK: " + "; ".join(r["problems"])))


def print_summary(reports: list) -> None:
    ok = [r for r in reports if "objects" in r]
    if len(ok) < 2:
        return
    print(f"\nacross {len(ok)} takes")
    err = [r["separation"]["error_cm"] for r in ok if "error_cm" in r.get("separation", {})]
    if len(err) >= 2:
        sd = float(np.std(err, ddof=1))
        print(f"  separation error   mean {np.mean(err):+.2f} cm, spread (sd) {sd:.2f} cm over {len(err)} takes"
              f"   [gate: {GATE_SEPARATION_SD_CM:.0f} cm -> {'OK' if sd <= GATE_SEPARATION_SD_CM else 'CHECK'}]")
    for key, label in (("pinch_cm", "pinch vs picked"), ("release_cm", "release vs target")):
        v = np.array([r[key] for r in ok if key in r])
        if len(v) >= 2:
            m, s = v.mean(axis=0), v.std(axis=0, ddof=1)
            print(f"  {label:18s} right {m[0]:+.1f} +- {s[0]:.1f}, away {m[1]:+.1f} +- {s[1]:.1f}, "
                  f"up {m[2]:+.1f} +- {s[2]:.1f} cm")
    v = np.array([[r["pinch_sight"][k] for k in ("along_cm", "across_cm", "object_from_camera_m")]
                  for r in ok if "pinch_sight" in r])
    if len(v) >= 2:
        print(f"  {'line of sight':18s} pinch along it median {np.median(v[:, 0]):+.1f} cm ({v[:, 0].min():+.1f} to "
              f"{v[:, 0].max():+.1f}; + = further from the camera), across it {np.median(v[:, 1]):.1f} "
              f"({v[:, 1].min():.1f}-{v[:, 1].max():.1f}); object {v[:, 2].min():.2f}-{v[:, 2].max():.2f} m from the camera")
    tips = [(r["grasp"]["tip_cm_open"], r["grasp"]["tip_cm_holding"]) for r in ok
            if r.get("grasp", {}).get("tip_cm_open") is not None and r["grasp"].get("tip_cm_holding") is not None]
    if tips:
        t = np.array(tips)
        print(f"  fingertips         open {t[:, 0].mean():.1f} cm, holding {t[:, 1].mean():.1f} cm "
              f"(narrowest open {t[:, 0].min():.1f}, widest holding {t[:, 1].max():.1f})")
    thr = [r["grasp_threshold_cm"] for r in ok if r.get("grasp_rule", {}).get("per_take")]
    if thr:
        print(f"  grasp threshold    set per take in {len(thr)} of {len(ok)}: {min(thr):.1f} to {max(thr):.1f} cm")
    v = np.array([c["record_put_down_cm"] for r in ok for c in r.get("drawn", {}).values()
                  if c.get("record_put_down_cm") is not None])
    if len(v):
        print(f"  record, put down   {np.median(v):.1f} cm from where the camera sees the object (median of {len(v)} "
              f"carried objects; largest {v.max():.1f})   [gate: {GATE_PUT_DOWN_CM:.0f} cm]")
    bad = ["/".join(r["session"].rstrip("/").split("/")[-2:]) for r in reports if r["problems"]]
    print(f"  takes to look at   {', '.join(bad) if bad else 'none'}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+", help="preprocessed session directories")
    ap.add_argument("--distance-cm", type=float, nargs="+", default=None,
                    help="laid-out center distance between the pair: one value per session, or one for all")
    ap.add_argument("--pair", nargs=2, default=["obj1", "obj2"], metavar=("PICKED", "TARGET"),
                    help="the object that is picked up and the one it is put on (default: obj1 obj2)")
    ap.add_argument("--grasps", type=int, default=1,
                    help="how many times the hand should close in one take (2 for a two-move task; default 1)")
    ap.add_argument("--layout-sheet", default=None,
                    help="layout sheet (cfg/layouts/<task>.csv): the laid-out distance of the pair, by session index")
    ap.add_argument("--json", default=None, help="write the numbers here")
    args = ap.parse_args()

    dist = args.distance_cm
    if dist is not None and len(dist) not in (1, len(args.sessions)):
        print(f"--distance-cm takes 1 value or {len(args.sessions)} (one per session), got {len(dist)}")
        return 2
    if dist is not None and args.layout_sheet:
        print("give --distance-cm or --layout-sheet, not both")
        return 2
    sheet = _sheet_distances(args.layout_sheet, *args.pair) if args.layout_sheet else None

    reports = []
    for i, s in enumerate(args.sessions):
        exp = None if dist is None else (dist[0] if len(dist) == 1 else dist[i])
        if sheet is not None:
            m = re.search(r"_(\d+)_vrs$", s.rstrip("/"))
            exp = sheet.get(int(m.group(1))) if m else None
            if exp is None:
                print(f"{s}: no layout of this index on {args.layout_sheet}")
        r = check_session(s.rstrip("/"), exp, picked=args.pair[0], target=args.pair[1], expected_grasps=args.grasps)
        print_report(r)
        reports.append(r)
    print_summary(reports)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(reports, f, indent=1)
    return 0 if all(not r["problems"] for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
