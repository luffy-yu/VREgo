# -*- coding: utf-8 -*-
"""
Quick check, stage 1: the streams of each raw take; no video is decoded.

    python scripts/quickcheck/s1_streams.py --work <dir> --task cube_tray --device pico \
        --takes <takes.csv> --episodes-root <folder of EgoKit episodes> [--recordings-like 20261017]
    python scripts/quickcheck/s1_streams.py --work <dir> --task cube_tray --episodes <episode> ... --first-layout 0

Per take:
  files     each file against its SHA-256 in metadata.json; frame counts of the log, the video,
            the head pose and the hands
  import    the import's own check (scripts/import_egokit_episode.py with --frames auto), the
            one the recording guide (docs/RECORDING.md) runs after each block, on the frames it would keep
  phases    the pipeline's own stop detection and mode classification (preprocess/AriaPhasesOps,
            the task file's thresholds) on the kept frames: frames of approach, the stop segments,
            and whether one stop holds the whole manipulation
  grasp     the label preprocess/AriaHands.py will derive with the task file's rules (per-take
            threshold, open until the fingertips are in view, minimum run length): how many
            times it closes, the holding and open fingertip distances, and the right hand's
            coverage from its entry into the view to the release
  trim      a label that closes more often than the task has moves, all of the extra closures
            after the last release: the --frames range that ends the take before them, with the
            label derived again on it
  pinch     the thumb-index midpoint where the label closes and opens, and the camera's distance
  timing    the frame interval; the largest head and wrist steps between two frames (a tracking
            jump shows here)
  left hand where the runtime reports one: frames, frames in the image, distance to the right hand

Takes recorded without taking the headset off share its world frame, which is recentered when
it goes back on. They are grouped into world frames here: a new group starts after a break of
more than --gap-min minutes, or where the wearer stands more than 30 cm from the previous take's
spot. --world-frames gives the groups instead ("0-9,10-19,..." by position in this run). The
later stages fit the layout sheet once per world frame.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import re
from contextlib import redirect_stdout

import h5py
import numpy as np

import qc_common as qc
import import_egokit_episode as imp  # noqa: E402  (path set by qc_common)
from preprocess.PicoSource import PicoEpisode  # noqa: E402

THUMB_TIP, INDEX_TIP, WRIST = 5, 10, 1       # OpenXR joint slots
STAND_JUMP_M = 0.30                          # wearer's spot moved this much -> another world frame
FINISHED_FRAMES = 30                         # the last second, labeled "finished"


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def check(take: dict, ch: dict, cp: dict, grasps: int) -> dict:
    ep_dir = take["episode_dir"]
    head = os.path.join(ep_dir, "headset")
    r = {"notes": []}

    # ---- files ----------------------------------------------------------------------------
    try:
        meta = qc.load(ep_dir, "metadata.json")
        bad = []
        for name, want in meta.get("hashes", {}).get("files", {}).items():
            p = os.path.join(head, name)
            if not os.path.exists(p):
                bad.append(f"{name} missing")
            elif "sha256:" + sha256(p) != want:
                bad.append(f"{name} differs from its hash")
        r["file_problems"] = bad
    except Exception as e:
        r["file_problems"] = [f"metadata.json unreadable ({e})"]
    log = open(os.path.join(head, "headset.log"), errors="ignore").read()
    m = re.search(r"cam_stereo\.mp4.*?frames=(\d+).*?durationMs=(\d+)", log)
    r["log_video_frames"], r["log_video_ms"] = (int(m.group(1)), int(m.group(2))) if m else (None, None)
    m = re.search(r"headset_data\.hdf5.*?frames=(\d+)", log)
    r["log_hdf5_frames"] = int(m.group(1)) if m else None
    m = re.search(r"hand overlay burn-in: (\S+)", log)
    r["overlay"] = m.group(1) if m else None
    with h5py.File(os.path.join(head, "headset_data.hdf5"), "r") as h:
        T = h["transforms"]
        idx = T["camera_frame_index"][:].astype(np.int64)
        r["head_rows"], r["head_index_gaps"] = int(len(idx)), int(np.sum(np.diff(idx) != 1))
        r["hand_index_not_increasing"] = [
            side for side in ("left", "right")
            for key in [n for n in T if n.startswith(side + "_") and n.endswith("_frame_index")][:1]
            if np.any(np.diff(T[key][:].astype(np.int64)) <= 0)]

    # ---- the import's own check, on the frames --frames auto keeps -------------------------
    try:
        full = PicoEpisode(ep_dir, use_frames_file=False)
        r["video_frames"], r["frames_with_pose"] = full.n_video_frames, full.n_recorded_frames
        first, last, why = imp.auto_range(full, bool(cp.get("walk_up", True)))
        r["auto_range"], r["auto_why"] = [first, last], why
        ep = PicoEpisode(ep_dir, frame_range=(first, last))
    except Exception as e:          # what the import would stop on: nothing further can be judged
        r["fatal"] = f"the import cannot use this episode: {e}"
        return r
    with redirect_stdout(io.StringIO()):
        r["import_warnings"] = imp.check_episode(ep, bool(cp.get("walk_up", True)))
    n = ep.n_frames
    r["kept_frames"], r["fps"] = n, ep.fps

    # ---- phases ----------------------------------------------------------------------------
    mode, stops, _ = qc.phases([ep.T_world_device(i) @ ep.T_device_camera() for i in range(ep.n_frames)], ep.fps, cp)
    segs = [(a, b) for a, b in qc.runs(mode == 0)]
    r["stop_segments"] = [[a, b - 1] for a, b in segs]
    r["stop_runs_before_smoothing"] = [[a, b - 1] for a, b in stops]
    r["approach_frames"] = int(np.sum(mode == 1))
    s0 = segs[0][0] if segs else None
    r["first_stop"] = s0
    r["stand_world"] = (ep.T_world_device(s0 or 0) @ ep.T_device_camera())[:3, 3].tolist()

    # ---- right hand: the grasp label ----------------------------------------------------------
    K, W, H = ep.K_native, ep.w_native, ep.h_native
    c2d = ep.T_device_camera()
    raw, in_view, any_in_view = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
    dist, pinch, wrist = np.full(n, np.nan), np.full((n, 3), np.nan), np.full((n, 3), np.nan)
    cam_pos = np.zeros((n, 3))
    left = {"frames": 0, "in_image": 0, "with_right": 0, "wrist_gap_cm": [], "z_m": [], "best": (0, None)}
    for i in range(n):
        c2w = ep.T_world_device(i) @ c2d
        w2c = np.linalg.inv(c2w)
        cam_pos[i] = c2w[:3, 3]
        hs = ep.hand("right", i)
        if hs is not None:
            raw[i] = True
            J = hs.joints_world
            dist[i] = np.linalg.norm(J[INDEX_TIP] - J[THUMB_TIP])
            pinch[i], wrist[i] = 0.5 * (J[INDEX_TIP] + J[THUMB_TIP]), J[WRIST]
            q = qc.project(K, w2c, J[[THUMB_TIP, INDEX_TIP]])
            in_view[i] = bool(np.all((q[:, 2] > 0.01) & (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)))
            q = qc.project(K, w2c, J)
            any_in_view[i] = bool(np.any((q[:, 2] > 0.01) & (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)))
        hl = ep.hand("left", i)
        if hl is not None:
            left["frames"] += 1
            q = qc.project(K, w2c, hl.joints_world)
            inside = int(np.sum((q[:, 2] > 0) & (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)))
            left["in_image"] += inside > 0
            if inside > left["best"][0]:
                left["best"] = (inside, i)
            left["z_m"].append(float(hl.joints_world[:, 2].mean()))
            if hs is not None:
                left["with_right"] += 1
                left["wrist_gap_cm"].append(100 * float(np.linalg.norm(hl.joints_world[WRIST] - hs.joints_world[WRIST])))
    r["right_coverage"] = float(raw.mean())
    # The first frame with any joint of the right hand in the image: what still shows every
    # object uncovered is before it (a take without a walk-up has no stop to start from).
    r["first_joint_in_view"] = int(np.argmax(any_in_view)) if any_in_view.any() else None
    r["closures"] = []
    if raw.sum() >= 3:
        grasp_label(r, ch, n, raw, in_view, dist, pinch, cam_pos, segs, s0)
        trim_suggestion(r, ch, grasps, raw, in_view, any_in_view, dist)
    timing_and_left(r, ep, n, raw, wrist, left)
    r["expected_grasps"] = grasps
    return r


def trim_suggestion(r, ch, grasps, raw, in_view, any_in_view, dist) -> None:
    """A take whose label closes more often than the task has moves, all the extra closures
    after the last move's release: the hand withdrawn out of the image while the headset still
    tracks it (a hand hanging relaxed reads as closed). Ending the take a second before the
    hand is last in the image keeps it, as --frames auto does with the hand's last tracked
    frame; the label is derived again on the shortened take to see that it then closes once
    per move. Written as frames to import with --frames FIRST LAST."""
    cl = r["closures"]
    if len(cl) <= grasps:
        return
    last_release, extra = cl[grasps - 1][1], cl[grasps][0]
    seen = np.where(any_in_view[last_release:extra])[0]
    if not len(seen):
        return
    last = last_release + int(seen[-1]) - imp.TAIL_FRAMES
    first = r["auto_range"][0]
    sug = {"first": first, "last": first + last, "frames_after_release": int(last - last_release)}
    if last > last_release:
        closures, _, _, _ = qc.grasp_label(dist[:last + 1], raw[:last + 1], in_view[:last + 1], ch)
        sug["closures"] = len(closures)
    sug["possible"] = bool(sug.get("closures") == grasps and sug["frames_after_release"] >= FINISHED_FRAMES)
    r["trim_suggestion"] = sug


def grasp_label(r, ch, n, raw, in_view, dist, pinch, cam_pos, segs, s0) -> None:
    closures, rule, first_iv, _ = qc.grasp_label(dist, raw, in_view, ch)
    r["grasp_rule"] = rule
    r["closures"] = [[int(a), int(b)] for a, b in closures]
    r["first_tips_in_view"] = first_iv
    if closures:
        gr, rl = closures[0][0], closures[-1][1]
        span = raw[first_iv:rl + 1]
        r["coverage_entry_to_release"] = float(span.mean()) if len(span) else None
        r["frames_after_release"] = int(n - 1 - rl)
        r["grasp_frame"], r["release_frame"] = int(gr), int(rl)
        r["pinch_grasp_world"] = pinch[gr].tolist()
        r["pinch_release_world"] = pinch[rl].tolist()
        r["cam_grasp_world"] = cam_pos[gr].tolist()
        r["cam_to_pinch_at_grasp_m"] = float(np.linalg.norm(pinch[gr] - cam_pos[gr]))
        d = pinch[rl] - pinch[gr]
        r["carry_horizontal_cm"], r["carry_dz_cm"] = float(100 * np.hypot(d[0], d[1])), float(100 * d[2])
        r["manipulation_in_one_stop"] = any(a <= gr and rl < b for a, b in segs)
        if s0 is not None and gr < s0:
            r["notes"].append(f"the label closes at {gr}, before the first stop at {s0}")


def timing_and_left(r, ep, n, raw, wrist, left) -> None:
    if r["log_video_frames"] and r["log_video_frames"] > 1:
        r["frame_interval_ms"] = r["log_video_ms"] / (r["log_video_frames"] - 1)
    Tw = [ep.T_world_device(i) for i in range(n)]
    r["head_step_max_cm"] = float(max(100 * np.linalg.norm(Tw[i][:3, 3] - Tw[i - 1][:3, 3]) for i in range(1, n)))
    r["head_turn_step_max_deg"] = float(max(np.degrees(np.arccos(np.clip((np.trace(Tw[i - 1][:3, :3].T @ Tw[i][:3, :3]) - 1) / 2, -1, 1)))
                                            for i in range(1, n)))
    steps = [100 * np.linalg.norm(wrist[i] - wrist[i - 1]) for i in range(1, n) if raw[i] and raw[i - 1]]
    r["wrist_step_max_cm"] = float(max(steps)) if steps else None
    r["left_hand"] = {"frames": left["frames"], "frames_in_image": int(left["in_image"]),
                      "frames_with_right": left["with_right"],
                      "wrist_to_right_wrist_cm": float(np.median(left["wrist_gap_cm"])) if left["wrist_gap_cm"] else None,
                      "z_median_m": float(np.median(left["z_m"])) if left["z_m"] else None,
                      "frame_most_in_image": left["best"][1]}


def take_list(a) -> list:
    takes = []
    if a.takes:
        with open(a.takes, newline="") as f:
            for row in csv.DictReader(f):
                if row["task"] != a.task or row["device"] != a.device:
                    continue
                if a.recordings_like and a.recordings_like not in row["recording"]:
                    continue
                if a.status and row["status"] not in a.status:
                    continue
                takes.append({"layout": int(row["layout"]), "attempt": int(row["attempt"] or 1),
                              "recording": row["recording"], "session": row["session"],
                              "episode_dir": os.path.join(a.episodes_root, row["recording"])})
    else:
        for j, d in enumerate(a.episodes):
            d = os.path.normpath(d)
            takes.append({"layout": a.first_layout + j, "attempt": 1, "recording": os.path.basename(d),
                          "session": "", "episode_dir": d})
    takes.sort(key=lambda t: qc.recording_time(t["recording"]))
    for i, t in enumerate(takes):
        t["i"] = i
        t["time"] = f"{qc.recording_time(t['recording']):%H:%M:%S}"
    return takes


def group_world_frames(takes, results, gap_min, given):
    if given:
        groups = []
        for part in given.split(","):
            a, _, b = part.partition("-")
            groups.append(list(range(int(a), int(b or a) + 1)))
        return groups
    groups = [[0]]
    for i in range(1, len(takes)):
        gap = (qc.recording_time(takes[i]["recording"]) - qc.recording_time(takes[i - 1]["recording"])).total_seconds() / 60
        a, b = results[i].get("stand_world"), results[i - 1].get("stand_world")
        moved = np.linalg.norm(np.array(a[:2]) - np.array(b[:2])) if (a and b) else 0.0
        if gap > gap_min or moved > STAND_JUMP_M:
            groups.append([i])
        else:
            groups[-1].append(i)
    return groups


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, help="work directory of this check")
    ap.add_argument("--task", required=True)
    ap.add_argument("--device", default="pico")
    ap.add_argument("--takes", help="the recording log, takes.csv; the takes of --task and --device are checked")
    ap.add_argument("--episodes-root", help="where the episodes named in takes.csv are")
    ap.add_argument("--recordings-like", help="only recordings whose name contains this, e.g. 20261017")
    ap.add_argument("--status", nargs="*", help="only rows with this status, e.g. recorded")
    ap.add_argument("--episodes", nargs="*", help="episode directories instead of --takes, in layout order")
    ap.add_argument("--first-layout", type=int, default=0, help="the layout of the first of --episodes")
    ap.add_argument("--layout-sheet", help="default: cfg/layouts/<task>.csv")
    ap.add_argument("--grasps", type=int, default=1, help="moves in the task (cube_tray 1, cube_stack 2)")
    ap.add_argument("--gap-min", type=float, default=10.0)
    ap.add_argument("--world-frames", help='groups by position in this run, e.g. "0-9,10-19,20"')
    a = ap.parse_args()
    if bool(a.takes) == bool(a.episodes) or (a.takes and not a.episodes_root):
        ap.error("give --takes with --episodes-root, or --episodes")
    os.makedirs(a.work, exist_ok=True)

    cfg = qc.load_task_cfg(a.task)
    ch, cp = cfg["AriaHands"], cfg["AriaPhases"]
    sheet = a.layout_sheet or os.path.join(qc.FORK, "cfg", "layouts", f"{a.task}.csv")
    takes = take_list(a)
    if not takes:
        ap.error("no takes selected")
    results = []
    for t in takes:
        r = check(t, ch, cp, a.grasps)
        results.append(r)
        print(f"{t['layout']:03d} {t['recording']}: " + (r["fatal"] if "fatal" in r else
              f"closes {len(r.get('closures', []))}x, {len(r['import_warnings'])} import warning(s)"), flush=True)
    groups = group_world_frames(takes, results, a.gap_min, a.world_frames)
    for g, members in enumerate(groups):
        for i in members:
            takes[i]["world_frame"] = g
    window = {k: cfg.get("CoTracker", {}).get(k) for k in ("object_centric_max_frames", "object_centric_min_frames", "ref_idx")}
    qc.save(a.work, "run.json", {"task": a.task, "device": a.device, "layout_sheet": os.path.abspath(sheet),
                                 "grasps": a.grasps, "takes_csv": a.takes,
                                 "task_cfg": {"AriaHands": ch, "AriaPhases": cp, "CoTracker": window}})
    qc.save(a.work, "takes.json", takes)
    qc.save(a.work, "streams.json", results)
    print("world frames: " + "; ".join(f"{takes[m[0]]['layout']:03d}-{takes[m[-1]]['layout']:03d}" for m in groups))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
