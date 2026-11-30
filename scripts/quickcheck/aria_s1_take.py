# -*- coding: utf-8 -*-
"""
Quick check of raw Aria takes, stage 1: in the container, which has projectaria_tools.

    VREGO_GPU=none VREGO_SCRATCH=<folder with the recordings> bash docker/run.sh \
        python scripts/quickcheck/aria_s1_take.py --aria-dir /scratch --work /outputs/quickcheck/<run> \
        --task cube_tray_aria --takes <work>/takes.json [--jobs 8]

Reads the recordings named in takes.json (written by run_aria_quickcheck.py: <uuid>.vrs with its
MPS output mps_<uuid>_vrs/ beside it, and the layout each was recorded on) and, per take:

  mps      what MPS reports: SLAM, hand tracking and eye gaze status, recording time and
           trajectory length, the right and left hand valid fractions; the health checks; frames
           the glasses dropped
  frames   the pipeline's pairing (hand result j <-> RGB frame n_rgb - n_hands + j, as
           Preprocess.init_preprocess does) and the trim of scripts/aria_frames_auto.py: from 15
           frames before the last walk-up before the hand appears to 30 frames before the end of
           the longest stretch in which the right hand is tracked
  phases   the pipeline's stop detection and modes on the kept frames (the task file's thresholds)
  grasp    the label of AriaHands' rules from MPS's thumb and index tips (confidence at least the
           task's hand_conf_threshold); "in view" is both tips inside the pipeline's 640 x 480 view.
           The move is the closure that starts nearest the cube (as check_take.py picks it); any
           other closure is listed, and so is what follows the release: frames, a new closure,
           how far the head turns and moves, whether the cube is still in the last second
  cube     every kept frame undistorted into the pipeline's view (a 90 deg pinhole, f 320 px, the
           camera AriaCam builds); the green blob's center is cast onto the table plane, found in
           MPS's semidense points, at CUBE_TO_TABLE_CM: start, end (in the five seconds after the
           release), moves, in view
  stills   ref (the object window's first frame, the CoTracker reference of Aria takes), pre,
           grasp, release, after (two seconds after the release), end (the last kept frame), and
           left (the left hand most in view), upright 640 x 480 PNGs
  prompts  for the tray (stage 2, SAM 2) in 'pre' and 'after': four points on the tray floor
           around where the cube was set down, one negative point on the cube

Writes <work>/aria/<uuid>.json and _frames.npz, the stills in <work>/video/ and the prompts in
<work>/prompts/<uuid>.json. Takes already written are skipped unless --force.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from multiprocessing import Pool

import cv2
import numpy as np

import qc_common as qc
from projectaria_tools.core import calibration, data_provider, mps  # noqa: E402
from projectaria_tools.core.image import InterpolationMethod  # noqa: E402
from projectaria_tools.core.mps import MpsDataPathsProvider, MpsDataProvider  # noqa: E402
from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions  # noqa: E402

HL = mps.hand_tracking.HandLandmark
THUMB, INDEX, WRIST = int(HL.THUMB_FINGERTIP), int(HL.INDEX_FINGERTIP), int(HL.WRIST)
WALK_SPEED_MPS, LEAD_FRAMES, TAIL_FRAMES, GAP_FRAMES = 0.10, 15, 30, 15     # scripts/aria_frames_auto.py
MIN_AREA = 120               # px; a smaller green blob is no detection
FLOOR_POINTS_CM = 5.5        # tray prompts this far from where the cube ends (floor half-width 8.25)
TURN_AWAY_DEG = 30.0         # the head turned this far from where it looked at the release: looking away


def mps_status(mpsd: str) -> dict:
    out = {}
    p = os.path.join(mpsd, "slam", "summary.json")
    if os.path.exists(p):
        s = json.load(open(p))
        steps = {k: v for k, v in s.items() if isinstance(v, dict) and "status" in v}
        out["slam_failed_steps"] = {k: v["status"] for k, v in steps.items() if v["status"] not in ("SUCCESS", "WARNING")}
        out["slam_warning_steps"] = [k for k, v in steps.items() if v["status"] == "WARNING"]
        out["slam_info"] = [x for x in (s.get("SLAM") or {}).get("info", []) if "Recording total time" in x]
        out["slam_warnings"] = sum([v.get("warnings", []) for v in steps.values()], [])
        out["slam_errors"] = sum([v.get("errors", []) for v in steps.values()], [])
    p = os.path.join(mpsd, "hand_tracking", "summary.json")
    if os.path.exists(p):
        out["hand_tracking"] = json.load(open(p))
    p = os.path.join(mpsd, "eye_gaze", "summary.json")
    if os.path.exists(p):
        out["eye_gaze_status"] = (json.load(open(p)).get("GazeInference") or {}).get("status")
    p = os.path.join(mpsd, "vrs_health_check_slam.json")
    if os.path.exists(p):
        h = json.load(open(p))
        out["health_warnings"], out["health_errors"] = h.get("warnings", []), h.get("errors", [])
    p = os.path.join(mpsd, "vrs_health_check.json")
    if os.path.exists(p):
        h = json.load(open(p))
        out["stream_drops"] = {k: v.get("dropped", 0) for k, v in h.items()
                               if isinstance(v, dict) and k.startswith(("Camera", "RGB")) and " - " not in k}
    return out


def table_height(points, cam: np.ndarray):
    """The counter's height (world z, m): the densest level among MPS's well-placed semidense
    points within 1.2 m of the camera and 0.25-1.0 m below it (the floor is ~1.5 m below)."""
    P = np.array([p.position_world for p in points if p.distance_std < 0.01])
    near = P[(np.hypot(P[:, 0] - cam[0], P[:, 1] - cam[1]) < 1.2) & (P[:, 2] < cam[2] - 0.25) & (P[:, 2] > cam[2] - 1.0)]
    if len(near) < 200:
        return None, len(near)
    hist, edges = np.histogram(near[:, 2], bins=np.arange(near[:, 2].min(), near[:, 2].max() + 0.005, 0.005))
    mode = 0.5 * (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1])
    level = near[np.abs(near[:, 2] - mode) < 0.015, 2]
    return float(np.median(level)), int(len(level))


def green_blob(img_rgb):
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, *qc.GREEN_HSV)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None
    j = 1 + int(np.argmax(st[1:, 4]))
    if st[j, 4] < MIN_AREA:
        return None
    x, y, w, h, a = st[j]
    H, W = m.shape
    return [float(cen[j][0]), float(cen[j][1]), float(a), float(x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1)]


def landscape(img_p):
    """The pipeline's upright image from its portrait pinhole view (AriaCam._rotate_img)."""
    return np.ascontiguousarray(np.rot90(img_p, k=3))


def to_landscape_px(u, v, h_p):
    """portrait (u, v) -> landscape (x, y): landscape = rot90(portrait, k=3)."""
    return h_p - 1 - v, u


def process(job) -> str:
    take, aria_dir, work, cfg, force = job
    rec = take["recording"]
    out_json = os.path.join(work, "aria", f"{rec}.json")
    if os.path.exists(out_json) and not force:
        return f"{take['layout']:03d} {rec}: already done"
    ch, cp, cc = cfg["AriaHands"], cfg["AriaPhases"], cfg["AriaCam"]["cam_size"]["rgb"]
    mpsd = os.path.join(aria_dir, f"mps_{rec}_vrs")
    r = {"recording": rec, "layout": take["layout"], "start_time": take["start_time"], "notes": []}
    r["mps"] = mps_status(mpsd)
    try:
        vrs_json = json.load(open(os.path.join(aria_dir, f"{rec}.vrs.json")))
        q = vrs_json.get("data_quality_stats", {})
        r["device_drops"] = {k: v.get("dropped", 0) for k, v in q.items() if isinstance(v, dict) and "dropped" in v}
    except Exception:
        r["device_drops"] = {}

    # ---- the pipeline's frames and cameras ---------------------------------------------------------
    vp = data_provider.create_vrs_data_provider(os.path.join(aria_dir, f"{rec}.vrs"))
    sid = vp.get_stream_id_from_label("camera-rgb")
    rgb_ts = vp.get_timestamps_ns(sid, TimeDomain.DEVICE_TIME)
    hands = mps.hand_tracking.read_hand_tracking_results(os.path.join(mpsd, "hand_tracking", "hand_tracking_results.csv"))
    mprov = MpsDataProvider(MpsDataPathsProvider(mpsd).get_data_paths())
    fish = vp.get_device_calibration().get_camera_calib("camera-rgb")
    f = cc["w"] / (2 * math.tan(math.radians(cc["fov"] / 2)))
    pin = calibration.rotate_camera_calib_cw90deg(calibration.get_linear_camera_calibration(
        cc["w"], cc["h"], f, "camera-rgb", fish.get_transform_device_camera()))
    W_P, H_P = (int(x) for x in pin.get_image_size())                   # portrait: 480 x 640
    fx, fy = pin.get_focal_lengths()
    cx, cy = pin.get_principal_point()
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    # distort_by_calibration renders pin's intrinsics but keeps the fisheye's orientation (it
    # ignores the 90 deg turn in pin's extrinsics): the portrait image is the fisheye camera's
    # view, and only after AriaCam's np.rot90 does pin's own frame fit (that pairing is the
    # pipeline's c2w). So the portrait image's geometry uses the fisheye frame, and pin's frame
    # serves the phases, whose yaw is the heading of the upright image's x axis.
    T_dc = pin.get_transform_device_camera().to_matrix()
    T_dc_img = fish.get_transform_device_camera().to_matrix()
    start_idx, n_all = len(rgb_ts) - len(hands), len(hands)
    r["rgb_frames"], r["hand_results"], r["start_idx"] = len(rgb_ts), n_all, start_idx
    fps = float(round((len(rgb_ts) - 1) / ((rgb_ts[-1] - rgb_ts[0]) / 1e9)))
    d2w = np.zeros((n_all, 4, 4))
    pose_ok = np.zeros(n_all, bool)
    for k in range(n_all):
        ts = mprov.get_rgb_corrected_timestamp_ns(rgb_ts[start_idx + k], TimeQueryOptions.CLOSEST)
        pose = mprov.get_interpolated_closed_loop_pose(ts) or mprov.get_closed_loop_pose(ts, TimeQueryOptions.CLOSEST)
        if pose is not None:
            d2w[k], pose_ok[k] = pose.transform_world_device.to_matrix(), True
        else:
            d2w[k] = np.eye(4)
    r["frames_without_pose"] = int((~pose_ok).sum())
    c2w = d2w @ T_dc                       # the pipeline's camera (phases, head motion)
    c2w_img = d2w @ T_dc_img               # the portrait image's camera (rays, projections)
    conf_min = float(ch.get("hand_conf_threshold", 0.8))

    def hand_world(k, side):
        h = getattr(hands[k], f"{side}_hand")
        if h is None or not h.confidence or h.confidence <= 0.1 or h.confidence < conf_min:
            return None
        L = np.array(h.landmark_positions_device, dtype=float)                     # (21, 3)
        return (d2w[k][:3, :3] @ L.T).T + d2w[k][:3, 3]

    def in_view(k, P):
        w2c = np.linalg.inv(c2w_img[k])
        q = (w2c[:3, :3] @ np.atleast_2d(P).T).T + w2c[:3, 3]
        uv = (K @ (q / q[:, 2:3]).T).T[:, :2]
        return (q[:, 2] > 0.01) & (uv[:, 0] >= 0) & (uv[:, 0] < W_P) & (uv[:, 1] >= 0) & (uv[:, 1] < H_P)

    right = [hand_world(k, "right") for k in range(n_all)]
    raw_all = np.array([h is not None for h in right])

    # ---- the trim of scripts/aria_frames_auto.py ------------------------------------------------------
    t_all = c2w[:, :3, 3]
    speed = np.convolve(np.r_[0.0, np.linalg.norm(np.diff(t_all, axis=0), axis=1) * fps], np.ones(15) / 15.0, mode="same")
    tracked_all = qc.pipeline_tracked(raw_all, int(ch["hand_interp_max_gap"]), int(ch["hand_min_frames"]))

    def gap_runs(mask):
        idx = np.where(mask)[0]
        out = []
        for i in idx:
            if out and i - out[-1][1] <= GAP_FRAMES:
                out[-1][1] = int(i)
            else:
                out.append([int(i), int(i)])
        return out

    hand_runs = gap_runs(tracked_all)
    if not hand_runs:
        r["fatal"] = "the right hand is tracked nowhere"
        json.dump(r, open(out_json, "w"), indent=1)
        return f"{take['layout']:03d} {rec}: {r['fatal']}"
    h0, h1 = max(hand_runs, key=lambda x: x[1] - x[0])
    walks = [x for x in gap_runs(speed > WALK_SPEED_MPS) if x[0] < h0]
    first = max(0, walks[-1][0] - LEAD_FRAMES) if walks else 0
    last = max(first, h1 - TAIL_FRAMES)
    r["auto_range"] = [first, last]
    r["auto_why"] = (f"walk-up at frames {walks[-1][0]}..{walks[-1][1]}" if walks else "no walk-up before the hand") + \
        f"; right hand tracked {h0}..{h1}"
    if take.get("frames"):                 # trimmed by hand (frames.json at import), instead of the auto range
        first, last = (int(v) for v in take["frames"])
        r["auto_range"], r["auto_why"] = [first, last], f"trimmed by hand: frames {first}..{last} (auto: {r['auto_why']})"
        r["trimmed"] = True
    if not walks:
        r["notes"].append("no walk-up before the hand appears")
    idx = np.arange(first, last + 1)                     # pipeline frames kept; local index i <-> idx[i]
    n = len(idx)
    r["kept_frames"], r["fps"] = n, fps

    # ---- phases ----------------------------------------------------------------------------------------
    mode, stops, _ = qc.phases(list(c2w[idx]), fps, cp)
    segs = qc.runs(mode == 0)
    r["stop_segments"] = [[a, b - 1] for a, b in segs]
    r["stop_runs_before_smoothing"] = [[a, b - 1] for a, b in stops]
    r["approach_frames"] = int(np.sum(mode == 1))
    s0 = segs[0][0] if segs else None
    r["first_stop"] = s0

    # ---- the grasp label ---------------------------------------------------------------------------------
    raw = raw_all[idx]
    dist = np.full(n, np.nan)
    tips_in = np.zeros(n, bool)
    pinch = np.full((n, 3), np.nan)
    for i, k in enumerate(idx):
        P = right[k]
        if P is not None:
            dist[i] = np.linalg.norm(P[INDEX] - P[THUMB])
            pinch[i] = 0.5 * (P[INDEX] + P[THUMB])
            tips_in[i] = bool(in_view(k, P[[THUMB, INDEX]]).all())
    r["right_coverage"] = float(raw.mean())
    r["closures"] = []
    if raw.sum() >= 3:
        closures, rule, first_iv, _ = qc.grasp_label(dist, raw, tips_in, ch)
        r["grasp_rule"], r["first_tips_in_view"] = rule, first_iv
        r["closures"] = [[int(a), int(b)] for a, b in closures]

    # ---- left hand, timing ------------------------------------------------------------------------------
    lf, lin, lwith, lgap, lz, best = 0, 0, 0, [], [], (0, None)
    for i, k in enumerate(idx):
        L = hand_world(k, "left")
        if L is None:
            continue
        lf += 1
        inside = int(in_view(k, L).sum())
        lin += inside > 0
        if inside > best[0]:
            best = (inside, i)
        lz.append(float(L[:, 2].mean()))
        if right[k] is not None:
            lwith += 1
            lgap.append(100 * float(np.linalg.norm(L[WRIST] - right[k][WRIST])))
    r["left_hand"] = {"frames": lf, "frames_in_image": int(lin), "frames_with_right": lwith,
                      "wrist_to_right_wrist_cm": float(np.median(lgap)) if lgap else None,
                      "z_median_m": float(np.median(lz)) if lz else None, "frame_most_in_image": best[1]}
    tk = c2w[idx]
    r["head_step_max_cm"] = float(max(100 * np.linalg.norm(tk[i][:3, 3] - tk[i - 1][:3, 3]) for i in range(1, n)))
    r["head_turn_step_max_deg"] = float(max(np.degrees(np.arccos(np.clip((np.trace(tk[i - 1][:3, :3].T @ tk[i][:3, :3]) - 1) / 2, -1, 1)))
                                            for i in range(1, n)))
    wr = [right[k][WRIST] if right[k] is not None else None for k in idx]
    steps = [100 * np.linalg.norm(wr[i] - wr[i - 1]) for i in range(1, n) if wr[i] is not None and wr[i - 1] is not None]
    r["wrist_step_max_cm"] = float(max(steps)) if steps else None

    # ---- the table plane ----------------------------------------------------------------------------------
    cam0 = c2w[idx[s0 if s0 is not None else 0]][:3, 3]
    z_table, n_pts = table_height(mps.read_global_point_cloud(os.path.join(mpsd, "slam", "semidense_points.csv.gz")), cam0)
    r["table_z_m"], r["table_points"] = z_table, n_pts

    # ---- video, pass 1: the cube in every kept frame --------------------------------------------------
    if not r["closures"] or s0 is None:
        r["notes"].append("no grasp or no stop: video not examined")
        json.dump(r, open(out_json, "w"), indent=1)
        return f"{take['layout']:03d} {rec}: closes {len(r['closures'])}x (video skipped)"
    tiv = r["first_tips_in_view"]

    def undistorted(i):
        img = vp.get_image_data_by_index(sid, int(start_idx + idx[i]))[0].to_numpy_array()
        return calibration.distort_by_calibration(img, pin, fish, InterpolationMethod.BILINEAR)

    det = np.full((n, 4), np.nan)                       # u, v (portrait px), area, cut
    for i in range(n):
        b = green_blob(undistorted(i))
        if b is not None:
            det[i] = b
    P = np.full((n, 3), np.nan)                         # the cube on the table plane, frame by frame
    if z_table is not None:
        zc = z_table + qc.CUBE_TO_TABLE_CM / 100.0
        for i, k in enumerate(idx):
            if np.isnan(det[i, 0]):
                continue
            d = c2w_img[k][:3, :3] @ np.array([(det[i, 0] - cx) / fx, (det[i, 1] - cy) / fy, 1.0])
            o = c2w_img[k][:3, 3]
            if d[2] < -1e-6:
                P[i] = o + (zc - o[2]) / d[2] * d
    np.savez_compressed(os.path.join(work, "aria", f"{rec}_frames.npz"), det=det, P=P, c2w=c2w_img[idx], idx=idx)
    fin = np.isfinite(P[:, 0]) & (det[:, 3] == 0)
    area0 = np.nanmedian(det[s0:max(tiv - 5, s0 + 1), 2]) if tiv > s0 else np.nanmedian(det[:, 2])

    def med(lo, hi, whole=False):
        sel = [i for i in range(max(lo, 0), min(hi, n)) if fin[i] and (whole or det[i, 2] >= 0.8 * area0)]
        return (np.median(P[sel], axis=0), len(sel)) if sel else (None, 0)

    start, n_start = med(s0, tiv - 5, True)
    if start is None or n_start < 10:
        start, n_start = med(max(s0 - 30, 0), r["closures"][0][0] - 30, True)

    # ---- the move: of the closures, the one that starts nearest the cube (as check_take.py) -----------
    closures = r["closures"]
    if start is not None:
        mv = int(np.argmin([np.hypot(*(pinch[a_][:2] - start[:2])) if np.isfinite(pinch[a_]).all() else 1e9
                            for a_, _ in closures]))
    else:
        mv = 0
    gr, rl = closures[mv]
    r["move_closure"] = mv
    r["extra_closures"] = [[a_, b_] for j, (a_, b_) in enumerate(closures) if j != mv]
    nxt = min([a_ for a_, _ in closures if a_ > rl], default=n)
    span = raw[r["first_tips_in_view"]:rl + 1]
    r["coverage_entry_to_release"] = float(span.mean()) if len(span) else None
    r["frames_after_release"] = int(n - 1 - rl)
    r["grasp_frame"], r["release_frame"] = int(gr), int(rl)
    r["pinch_grasp_world"], r["pinch_release_world"] = pinch[gr].tolist(), pinch[rl].tolist()
    r["cam_grasp_world"] = c2w[idx[gr]][:3, 3].tolist()
    r["cam_to_pinch_at_grasp_m"] = float(np.linalg.norm(pinch[gr] - c2w[idx[gr]][:3, 3]))
    r["manipulation_in_one_stop"] = any(a_ <= gr and rl < b_ for a_, b_ in segs)
    if gr < s0:
        r["notes"].append(f"the label closes at {gr}, before the first stop at {s0}")
    # after the release: what the take ends with (its last second is labeled "finished")
    yaw = np.unwrap([np.arctan2(c_[1, 0], c_[0, 0]) for c_ in c2w[idx]])
    seen_ = ~np.isnan(det[:, 0])
    turn_at = next((i for i in range(rl, n) if abs(yaw[i] - yaw[rl]) > np.radians(TURN_AWAY_DEG)), n)
    r["after_release"] = {"frames": int(n - 1 - rl),
                          "closes_again_at": int(nxt) if nxt < n else None,
                          "turns_away_at": int(turn_at) if turn_at < n else None,
                          "head_turn_deg": float(np.degrees(np.max(np.abs(yaw[rl:] - yaw[rl])))),
                          "head_moves_cm": float(100 * np.max(np.linalg.norm(c2w[idx[rl:], :3, 3] - c2w[idx[rl], :3, 3], axis=1))),
                          "cube_seen_last_second": float(seen_[max(n - 30, 0):].mean())}
    # a take that only goes wrong after the release keeps its good part with frames.json "last" (in
    # the pipeline's frame numbers, as scripts/aria_frames_auto.py writes them): two seconds after
    # the release, before the hand closes again or the head turns away
    if nxt < n or turn_at < n:
        r["rescue_last"] = int(first + min(nxt - 1, turn_at - 1, rl + 60))
    r["rotate_frames_before_stop"] = int(np.sum(mode[:s0] == 2))

    end, n_end = med(rl + 30, min(nxt, rl + 150), True)
    c = {"n_start": n_start, "n_end": n_end, "start": start.tolist() if start is not None else None,
         "end": end.tolist() if end is not None else None}
    # moves on a 9-frame running median: a blob that flickers for a frame or two (the hand
    # passing, the exposure) is not the cube moving
    Ps = P.copy()
    for i in range(n):
        w_ = [j for j in range(max(i - 4, 0), min(i + 5, n)) if fin[j]]
        Ps[i] = np.median(P[w_], axis=0) if len(w_) >= 3 else np.nan
    okm = np.isfinite(Ps[:, 0])
    if start is not None:
        win, _ = med(max(s0 - 60, 0), s0, True)
        c["window_minus_start_cm"] = float(100 * np.linalg.norm(win - start)) if win is not None else None
        pre = [i for i in range(tiv, gr - 5) if okm[i]]
        if pre:
            c["pre_grasp_move_cm"] = float(100 * np.percentile(np.linalg.norm(Ps[pre] - start, axis=1), 95))
    if end is not None:
        post = [i for i in range(rl + 15, min(nxt, n)) if okm[i]]
        if post:
            c["post_release_move_cm"] = float(100 * np.percentile(np.linalg.norm(Ps[post] - end, axis=1), 95))
    if start is not None and end is not None:
        c["carry_cm"] = float(100 * np.hypot(*(end - start)[:2]))
    # in view as the gate means it: where the cube is (on the table, in the hand, on the tray)
    # projected into the pipeline's view; a hand covering it is not "out of view"
    where = np.full((n, 3), np.nan)
    if start is not None:
        last_p = start
        for i in range(n):
            if i < gr:
                where[i] = start
            elif i <= rl:
                last_p = pinch[i] if np.isfinite(pinch[i]).all() else last_p
                where[i] = last_p
            else:
                where[i] = end if end is not None else last_p
    inside = np.zeros(n, bool)
    for i, k in enumerate(idx):
        if np.isfinite(where[i]).all():
            inside[i] = bool(in_view(k, where[i]).all())
    stop_at = min(nxt, n)
    c["in_view"] = float(inside[:stop_at].mean())
    c["in_view_window"] = float(inside[max(s0 - 60, 0):s0].mean()) if s0 > 0 else 1.0
    c["out_of_view_frames"] = [int(i) for i in range(n) if not inside[i]]
    c["blob_seen"] = float(seen_[:stop_at].mean())
    if start is not None:
        cam, pg = np.array(r["cam_grasp_world"]), np.array(r["pinch_grasp_world"])
        los = start - cam
        dist_c = float(np.linalg.norm(los))
        los /= dist_c
        dlt = pg - start
        along = float(dlt @ los)
        c["grasp_along_cm"], c["grasp_across_cm"] = 100 * along, 100 * float(np.linalg.norm(dlt - along * los))
        c["cube_from_camera_at_grasp_m"] = dist_c
    r["cube"] = c

    # ---- video, pass 2: the stills -----------------------------------------------------------------------
    stills = {"ref": max(s0 - 60, 0), "pre": max(s0 + 5, tiv - 10), "grasp": gr, "release": rl,
              "after": min(rl + 60, nxt - 1, n - 1), "end": n - 1}
    if r["left_hand"]["frame_most_in_image"] is not None:
        stills["left"] = r["left_hand"]["frame_most_in_image"]
    for tag, i in stills.items():
        cv2.imwrite(os.path.join(work, "video", f"{rec}_{tag}.png"), cv2.cvtColor(landscape(undistorted(int(i))), cv2.COLOR_RGB2BGR))
    r["camera"] = {"K_portrait": K.tolist(), "size_portrait": [W_P, H_P], "T_device_camera": T_dc_img.tolist(),
                   "note": "portrait = the pipeline's view before np.rot90(k=3); landscape (x, y) = (h - 1 - v, u)"}
    r["stills"] = {tag: {"frame": int(i), "file": f"{rec}_{tag}.png", "c2w": c2w_img[idx[int(i)]].tolist()}
                   for tag, i in stills.items()}

    # ---- prompts for the tray: around where the cube was set down -----------------------------------------
    centre = end if end is not None else (pinch[rl] if np.isfinite(pinch[rl]).all() else None)
    if centre is not None and z_table is not None:
        zt = z_table + qc.TRAY_PLANE_CM / 100.0
        pos_w = np.array([[centre[0] + dx, centre[1] + dy, zt] for dx, dy in
                          ((FLOOR_POINTS_CM / 100, 0), (-FLOOR_POINTS_CM / 100, 0), (0, FLOOR_POINTS_CM / 100), (0, -FLOOR_POINTS_CM / 100))])
        prompts = {}
        for tag in ("pre", "after"):
            k = idx[stills[tag]]
            neg_w = start if (tag == "pre" and start is not None) else centre
            w2c = np.linalg.inv(c2w_img[k])

            def px(Pw):
                q = (w2c[:3, :3] @ np.atleast_2d(Pw).T).T + w2c[:3, 3]
                uv = (K @ (q / q[:, 2:3]).T).T[:, :2]
                return [list(to_landscape_px(u, v, H_P)) for u, v in uv]
            prompts[tag] = {"frame": int(stills[tag]), "file": f"{rec}_{tag}.png", "pos": px(pos_w), "neg": px(neg_w)}
        json.dump(prompts, open(os.path.join(work, "prompts", f"{rec}.json"), "w"), indent=1)
    json.dump(r, open(out_json, "w"), indent=1)
    return (f"{take['layout']:03d} {rec}: closes {len(r['closures'])}x, table z {z_table if z_table is None else round(z_table, 3)}, "
            f"cube start {np.round(start, 3).tolist() if start is not None else None}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aria-dir", required=True, help="the recordings and their MPS folders, as the container sees them")
    ap.add_argument("--work", required=True, help="work directory, as the container sees it")
    ap.add_argument("--takes", required=True, help="takes.json from run_aria_quickcheck.py")
    ap.add_argument("--task", default="cube_tray_aria", help="preprocessing task file the takes will be processed with")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for d in ("aria", "video", "prompts"):
        os.makedirs(os.path.join(a.work, d), exist_ok=True)
    cfg = qc.load_task_cfg(a.task, base="cfg/preprocess/base/Preprocess.yaml")
    takes = [t for t in json.load(open(a.takes)) if t.get("mps_state") == "complete"]
    jobs = [(t, a.aria_dir, a.work, cfg, a.force) for t in takes]
    with Pool(a.jobs) as pool:
        for line in pool.imap_unordered(process, jobs):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
