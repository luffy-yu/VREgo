#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Import an EgoKit (PICO 4 Ultra) episode as a session of the pipeline.

    python scripts/import_egokit_episode.py <episode_dir> --task <task> [--index N] [--frames auto]

creates

    data/<task>/pico/mps_<task>_<NNN>_vrs/egokit/      <- the episode, copied verbatim

ready for

    python -m preprocess.PicoPreprocess --mps_path data/<task>/pico/mps_<task>_<NNN>_vrs --task <task>

The episode is COPIED, not linked: in the Docker setup the episodes are a read-only bind
mount and data/ is a named volume, so a link would dangle.

Before copying, the episode is opened with the same reader preprocessing uses and checked
against what the pipeline assumes. Problems that would make preprocessing fail
outright are errors. Things that would make it SUCCEED WITH A POOR RESULT are warnings --
those are the ones worth reading, because nothing else will tell you.

--frames keeps only part of the recording. The pipeline reads a take literally: the frames
before its FIRST standstill are where it locates the objects, and its LAST second is the
"finished" state the policy's done signal is trained on. A recording made by pressing a key on
the headset has neither: the wearer stands before walking up, and the hand leaves the view to
stop the recorder. `--frames auto` keeps the part from just before the walk-up to one second
before the hand is last tracked (in a take recorded standing at the mark, with no walk-up,
from 1.5 s before the hand first comes into the image); `--frames FIRST LAST` keeps exactly
those frames. The choice
is written next to the copied episode (egokit/frames.json); the episode itself is untouched.
"""
import argparse
import json
import os
import re
import shutil
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocess.PicoSource import FRAMES_FILE, PicoEpisode  # noqa: E402

# Files that make up an EgoKit episode. mic.m4a is not used by the pipeline.
REQUIRED = [os.path.join("headset", "headset_data.hdf5"), os.path.join("headset", "cam_stereo.mp4")]
OPTIONAL = ["metadata.json", os.path.join("headset", "headset.log")]

# With a walk-up (task 1), the pipeline locates the objects over the frames just before
# manipulation starts (CoTracker.object_centric_max_frames = 60), which a single camera needs
# head motion for. These thresholds turn "is there enough motion to do that" into something
# checkable at import time.
APPROACH_FRAMES = 60
MIN_APPROACH_TRAVEL_M = 0.15

# What the EgoKit recorder writes into headset.log, followed by "ON (...)" or "OFF (...)".
OVERLAY_LOG_KEY = "hand overlay burn-in:"

# --frames auto
WALK_SPEED_MPS = 0.10       # head faster than this, averaged over half a second, is walking
LEAD_FRAMES = 15            # kept before the walk-up begins
LEAD_STILL_FRAMES = 45      # no walk-up: kept before the hand first comes into the image
TAIL_FRAMES = 30            # dropped before the hand is last tracked: the withdrawal
GAP_FRAMES = 15             # shorter interruptions do not split a walk or a hand run


def next_index(source_dir: str, task: str) -> int:
    pat = re.compile(rf"^mps_{re.escape(task)}_(\d+)_vrs$")
    used = [int(m.group(1)) for d in (os.listdir(source_dir) if os.path.isdir(source_dir) else [])
            if (m := pat.match(d))]
    return max(used) + 1 if used else 0


def _head_speed(ep: PicoEpisode) -> np.ndarray:
    """Head speed per frame in m/s, averaged over half a second."""
    pos = np.stack([ep.T_world_device(i)[:3, 3] for i in range(ep.n_frames)])
    speed = np.r_[0.0, np.linalg.norm(np.diff(pos, axis=0), axis=1) * ep.fps]
    return np.convolve(speed, np.ones(15) / 15.0, mode="same")


def _runs(mask: np.ndarray, gap: int) -> list:
    """[first, last] of every run of True, runs closer than `gap` frames merged."""
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return []
    out = [[int(idx[0]), int(idx[0])]]
    for i in idx[1:]:
        if i - out[-1][1] <= gap:
            out[-1][1] = int(i)
        else:
            out.append([int(i), int(i)])
    return out


def _main_hand_run(ep: PicoEpisode):
    """(side, first, last) of the longest stretch in which the busier hand is tracked."""
    side = max(("right", "left"), key=ep.hand_coverage)
    tracked = np.array([ep.hand(side, i) is not None for i in range(ep.n_frames)])
    runs = _runs(tracked, GAP_FRAMES)
    if not runs:
        return side, None, None
    first, last = max(runs, key=lambda r: r[1] - r[0])
    return side, first, last


def _first_in_image(ep: PicoEpisode, side: str, h0: int, h1: int):
    """The first frame of h0..h1 in which a joint of the hand projects into the image, or None."""
    K, w, h = ep.K_native, ep.w_native, ep.h_native
    for i in range(h0, h1 + 1):
        hs = ep.hand(side, i)
        if hs is None:
            continue
        w2c = np.linalg.inv(ep.T_world_device(i) @ ep.T_device_camera())
        q = (w2c[:3, :3] @ hs.joints_world.T).T + w2c[:3, 3]
        q = q[q[:, 2] > 0.01]
        u, v = K[0, 0] * q[:, 0] / q[:, 2] + K[0, 2], K[1, 1] * q[:, 1] / q[:, 2] + K[1, 2]
        if np.any((u >= 0) & (u < w) & (v >= 0) & (v < h)):
            return i
    return None


def task_walk_up(task: str) -> bool:
    """Whether the task is recorded with a walk-up: its task file's AriaPhases.walk_up, true
    unless it says otherwise. cube_stack is recorded standing at the floor mark
    (docs/RECORDING.md); a task without a task file has a walk-up."""
    tasks_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cfg", "preprocess", "tasks")
    seen, name = [], task
    while name and name not in seen:
        p = os.path.join(tasks_dir, f"{name}.yaml")
        if not os.path.exists(p):
            break
        seen.append(name)
        with open(p, encoding="utf-8") as f:
            d = yaml.safe_load(f) or {}
        if "walk_up" in (d.get("AriaPhases") or {}):
            return bool(d["AriaPhases"]["walk_up"])
        name = d.get("extends")
    return True


def auto_range(ep: PicoEpisode, walk_up: bool = True):
    """(first, last, explanation): from just before the walk-up to shortly before the hand leaves.
    walk_up=False (a task recorded standing at the mark): from 1.5 s before the hand first comes
    into the image, whatever the head did before."""
    side, h0, h1 = _main_hand_run(ep)
    if h0 is None:
        raise ValueError("no hand is tracked anywhere in this episode; there is nothing to trim to")
    last = max(h0 + 1, h1 - TAIL_FRAMES)
    walks = [r for r in _runs(_head_speed(ep) > WALK_SPEED_MPS, GAP_FRAMES) if r[0] < h0] if walk_up else []
    if walks:
        first = max(0, walks[-1][0] - LEAD_FRAMES)
        why = f"walk-up at frames {walks[-1][0]}..{walks[-1][1]}"
    else:
        # Recorded standing at the mark (task 2, docs/RECORDING.md): the pipeline then locates the
        # objects in the first second kept, so keep from LEAD_STILL_FRAMES before the hand first
        # comes into the image, and that second ends half a second before it does. From frame
        # 0 it would be the second after the key press, while the head is still turning down
        # onto the objects: 5.5 deg (median; up to 12) from where it ends up, in the 41 task-2
        # takes, with the tray cut by the image's edge in some.
        hi = _first_in_image(ep, side, h0, h1)
        first = max(0, hi - LEAD_STILL_FRAMES) if hi is not None else 0
        why = (f"no walk-up; the {side} hand comes into the image at frame {hi}" if hi is not None
               else "no walk-up found before the hand appears")
    return first, last, f"{why}; {side} hand tracked {h0}..{h1}"


def check_episode(ep: PicoEpisode, walk_up: bool = True) -> list:
    """Warnings about how well this recording fits the recording protocol. walk_up=False: the task
    is recorded standing at the mark, so a missing approach and a still head are not warned about."""
    warns = []
    fps = ep.fps
    pos = np.stack([ep.T_world_device(i)[:3, 3] for i in range(ep.n_frames)])

    # The walk-up need not start at frame 0 (people press record, wait, then walk), so look for
    # it anywhere in the first half of the take: the largest net head travel over any window of
    # APPROACH_FRAMES. The second half is left out because a walk AWAY at the end is not one.
    n0 = min(APPROACH_FRAMES, ep.n_frames - 1)
    half = max(ep.n_frames // 2, n0 + 1)
    travel0 = float(np.linalg.norm(pos[n0:half] - pos[:half - n0], axis=1).max())
    if walk_up and travel0 < MIN_APPROACH_TRAVEL_M:
        warns.append(
            f"NO APPROACH: in the first half of the take the head never moves more than "
            f"{travel0 * 1000:.0f} mm within {n0} frames (< {MIN_APPROACH_TRAVEL_M * 1000:.0f} mm). "
            f"With a walk-up the pipeline triangulates object poses from camera motion BEFORE manipulation; "
            f"the take walks up to the table. Recorded standing still, object poses rest on head sway "
            f"alone and may be poor. Re-record starting 1-2 steps back and walking in, with the "
            f"objects in view.")

    speed = np.r_[0.0, np.linalg.norm(np.diff(pos, axis=0), axis=1) * fps]
    still = float(np.mean(speed < 0.03))
    if walk_up and still > 0.95:
        warns.append(
            f"HEAD NEARLY STATIC THROUGHOUT ({100 * still:.0f}% of frames below 0.03 m/s): phase "
            f"segmentation will see one long 'manipulation' phase and no navigation.")

    # The two ends of the take, which the pipeline takes literally (see --frames above).
    side, h0, h1 = _main_hand_run(ep)
    if h0 is not None:
        walks = [r for r in _runs(_head_speed(ep) > WALK_SPEED_MPS, GAP_FRAMES) if r[0] < h0]
        if walk_up and walks and walks[-1][0] > 2 * LEAD_FRAMES:
            warns.append(
                f"STARTS BEFORE THE WALK-UP: the wearer only starts walking at frame {walks[-1][0]}. "
                f"The pipeline locates the objects in the frames before the FIRST standstill, which "
                f"here is the wait at the starting position. Import with --frames auto, or start "
                f"walking as soon as the recorder runs.")
        if h1 < ep.n_frames - 1 - GAP_FRAMES:
            warns.append(
                f"ENDS WITHOUT THE HAND: the {side} hand is last tracked at frame {h1} of "
                f"{ep.n_frames}. The pipeline labels the last second of a take 'finished' and trains "
                f"the done signal on it, hand at rest in view. Import with --frames auto, or stop "
                f"the recorder while the hand is still over the table.")

    for side in ("left", "right"):
        cov = ep.hand_coverage(side)
        if 0 < cov < 0.5:
            warns.append(f"{side.upper()} HAND tracked on only {100 * cov:.0f}% of frames.")
    if ep.hand_coverage("left") == 0 and ep.hand_coverage("right") == 0:
        warns.append("NO HAND TRACKING in this episode: there is nothing to learn a policy from.")

    # Only when the kept frames run up to the last one with a head pose: a take trimmed short of
    # it loses nothing. (A take without a walk-up is kept from frame 0 with its end cut, and was
    # warned about here for 10-15 % of "missing" poses that were all there.)
    if ep.n_recorded_frames < ep.n_video_frames and ep.first_frame + ep.n_frames >= ep.n_recorded_frames:
        warns.append(
            f"only {ep.n_recorded_frames} of {ep.n_video_frames} video frames have a head pose; the "
            f"remainder cannot be placed in the world and will be dropped.")

    dur = ep.n_frames / max(fps, 1)
    if dur < 8:
        warns.append(f"only {dur:.1f} s long. Phase segmentation needs a stop of at least "
                     f"2.5 s (stop_min_on_frames = 75) to recognize manipulation at all.")

    # The recorder can composite the tracked hand skeleton into the video. It sits exactly on
    # the hands, so segmentation, tracking and inpainting all see it instead of the hand. The
    # recorder writes its choice into the episode's own log; builds from before that flag
    # existed always burned the skeleton in and wrote no such line.
    overlay = None
    if os.path.exists(ep.log_path):
        with open(ep.log_path, "r", errors="ignore") as f:
            for line in f:
                if OVERLAY_LOG_KEY in line:
                    overlay = line.split(OVERLAY_LOG_KEY, 1)[1].strip()
    if overlay is None:
        warns.append(
            f"HAND OVERLAY UNKNOWN: headset.log has no '{OVERLAY_LOG_KEY}' line, so this was "
            f"recorded by a build that always drew the hand skeleton into the video. Re-record "
            f"with --no-burn-in (or egokit/burn_in_hand_overlay=false).")
    elif not overlay.upper().startswith("OFF"):
        warns.append(
            f"HAND OVERLAY BURNED IN ({overlay}): the video has a hand skeleton drawn over the "
            f"hands. Re-record with --no-burn-in (or egokit/burn_in_hand_overlay=false).")
    return warns


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episode", help="EgoKit episode directory (contains headset/)")
    ap.add_argument("--task", required=True, help="task name, e.g. cube_tray")
    ap.add_argument("--index", type=int, default=None,
                    help="session index (default: next free). Index 0 is the eval session.")
    ap.add_argument("--frames", nargs="+", default=None, metavar="auto|FIRST LAST",
                    help="keep only part of the recording (see above)")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--source", default="pico",
                    help="source-type directory under data/<task>/ (default: pico)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing session")
    ap.add_argument("--check-only", action="store_true", help="validate, do not copy")
    args = ap.parse_args()

    for rel in REQUIRED:
        if not os.path.exists(os.path.join(args.episode, rel)):
            print(f"ERROR: {args.episode} is not an EgoKit episode (missing {rel})")
            return 1

    walk_up = task_walk_up(args.task)
    if not walk_up:
        print(f"  {args.task} is recorded standing at the mark, without a walk-up (its task file's AriaPhases.walk_up)")
    try:
        ep = PicoEpisode(args.episode, use_frames_file=False)
        frame_range = None
        if args.frames is not None:
            if len(args.frames) == 1 and args.frames[0].lower() == "auto":
                first, last, why = auto_range(ep, walk_up)
            elif len(args.frames) == 2:
                first, last, why = int(args.frames[0]), int(args.frames[1]), "as given"
            else:
                print("ERROR: --frames takes 'auto' or two frame numbers")
                return 1
            frame_range = (first, last)
            print(f"  keeping frames {first}..{last} of {ep.n_frames} ({why})")
            ep = PicoEpisode(args.episode, frame_range=frame_range)
    except Exception as e:  # unsupported basis, missing calibration, bad range, ...
        print(f"ERROR: cannot use this episode: {e}")
        return 1

    for line in ep.describe():
        print("  " + line)
    warns = check_episode(ep, walk_up)
    print()
    if warns:
        print(f"{len(warns)} WARNING(S) -- preprocessing will run, but read these first:")
        for w in warns:
            print(f"  ! {w}")
    else:
        print("fits the recording protocol (" + ("approach present" if walk_up else "no walk-up, as the task is")
              + ", hands tracked).")

    if args.check_only:
        return 0

    source_dir = os.path.join(args.data_root, args.task, args.source)
    idx = next_index(source_dir, args.task) if args.index is None else args.index
    session = os.path.join(source_dir, f"mps_{args.task}_{idx:03d}_vrs")
    dst = os.path.join(session, "egokit")
    if os.path.exists(dst):
        if not args.force:
            print(f"\nERROR: {dst} already exists (use --force to replace it)")
            return 1
        shutil.rmtree(dst)

    os.makedirs(os.path.join(dst, "headset"), exist_ok=True)
    for rel in REQUIRED + OPTIONAL:
        src = os.path.join(args.episode, rel)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dst, rel))
    if frame_range is not None:
        with open(os.path.join(dst, FRAMES_FILE), "w") as f:
            json.dump({"first": frame_range[0], "last": frame_range[1], "of": ep.n_recorded_frames}, f)

    print(f"\nimported -> {session}")
    print(f"next:  python -m preprocess.PicoPreprocess --mps_path {session} --task {args.task}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
