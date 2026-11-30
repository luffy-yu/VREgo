# -*- coding: utf-8 -*-
"""
One Aria recording and its MPS output into a session: the Aria counterpart of
scripts/import_egokit_episode.py.

    python scripts/import_aria_take.py /scratch/cube_tray_007_1.vrs --task cube_tray --index 7 --frames auto

<recording>.vrs must have its MPS output beside it, as MPS writes it: mps_<recording>_vrs/ with
slam/ and hand_tracking/ (eye_gaze/ and the health-check files are copied when present; the
pipeline does not read them). The session becomes <data-root>/<task>/aria/mps_<task>_<NNN>_vrs/,
with the recording as sample.vrs. Inside the container the recordings have to be visible:
VREGO_SCRATCH=<folder> bash docker/run.sh ... mounts that folder at /scratch.

--frames auto   what the PICO import's --frames auto does, for an Aria take: run the device
                stage once on the whole take, write frames.json by the rule of
                scripts/aria_frames_auto.py (from 15 frames before the last walk-up to 30
                frames before the end of the longest stretch in which the right hand is
                tracked), and clear preprocess/ again, so that the nine stages then run on the
                trimmed take (python -m preprocess.Preprocess). About two minutes.
--frames FIRST LAST
                keep exactly frames FIRST..LAST, numbered as frames.json numbers them (the hand
                tracking results, from 0). For a take whose auto range keeps something after
                the task: the quick check (scripts/quickcheck/aria_s4_report.py) gives the
                values for a take it marks TRIM.
--check-only    report what would be imported, and what is missing, without copying
--force         replace an existing session (a take recorded again)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REQUIRED = [os.path.join("slam", "closed_loop_trajectory.csv"), os.path.join("hand_tracking", "hand_tracking_results.csv")]
LOW_HAND_FRACTION = 0.4        # right hand valid in less of the take than this: worth a look


def mps_summary(mps: str) -> list:
    """What MPS says about the take, as lines to print."""
    out = []
    p = os.path.join(mps, "slam", "summary.json")
    if os.path.exists(p):
        info = (json.load(open(p)).get("SLAM") or {}).get("info", [])
        out += [s for s in info if isinstance(s, str) and "Recording total time" in s]
    p = os.path.join(mps, "hand_tracking", "summary.json")
    if os.path.exists(p):
        h = json.load(open(p))
        out.append(f"hand tracking: right hand valid in {100 * float(h.get('valid_pose_frame_fraction_right_hand', 0.0)):.0f} % "
                   f"of {h.get('total_frames', '?')} frames, left in "
                   f"{100 * float(h.get('valid_pose_frame_fraction_left_hand', 0.0)):.0f} %")
    return out


def frames_auto(session: str, task_file: str) -> str:
    """Device stage on the whole take, frames.json, preprocess/ cleared again."""
    sys.path.insert(0, REPO)
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    from preprocess.Preprocess import Preprocess        # noqa: E402
    from aria_frames_auto import auto_range             # noqa: E402

    fj = os.path.join(session, "frames.json")
    if os.path.exists(fj):
        os.remove(fj)                                    # the first pass must see the whole take
    p = Preprocess(mps_path=session, cfg_path="./cfg/preprocess/base/Preprocess.yaml", task=task_file,
                   export_video=False, export_gif=False)
    p.init_preprocess()
    p.preprocess_aria()
    p.preprocess_indices()
    first, last, n, why = auto_range(session)
    with open(fj, "w") as f:
        json.dump({"first": first, "last": last, "of": n, "why": why}, f)
    shutil.rmtree(os.path.join(session, "preprocess"))
    return f"keeping frames {first}..{last} of {n} ({why})"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", help="<name>.vrs, with mps_<name>_vrs/ beside it")
    ap.add_argument("--task", required=True, help="task folder name, e.g. cube_tray")
    ap.add_argument("--index", type=int, required=True, help="the layout index of the take (session number)")
    ap.add_argument("--frames", nargs="+", default=None, metavar="auto|FIRST LAST", help="trim the take (see above)")
    ap.add_argument("--task-file", default=None,
                    help="preprocessing task file for --frames auto (default: <task>_aria if it exists, else <task>)")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--force", action="store_true", help="replace an existing session")
    ap.add_argument("--check-only", action="store_true", help="report, do not copy")
    args = ap.parse_args()
    if args.frames and not (args.frames == ["auto"] or (len(args.frames) == 2 and all(f.isdigit() for f in args.frames))):
        ap.error("--frames takes 'auto' or two frame numbers")

    vrs = os.path.abspath(args.recording)
    name = os.path.splitext(os.path.basename(vrs))[0]
    mps = os.path.join(os.path.dirname(vrs), f"mps_{name}_vrs")
    problems = [f"no recording {vrs}"] if not os.path.isfile(vrs) else []
    if not os.path.isdir(mps):
        problems.append(f"no MPS output beside it ({mps})")
    else:
        problems += [f"MPS output without {r}" for r in REQUIRED if not os.path.isfile(os.path.join(mps, r))]
    print(f"{name}: {os.path.getsize(vrs) / 1e6:.0f} MB" if os.path.isfile(vrs) else name)
    if os.path.isdir(mps):
        for line in mps_summary(mps):
            print(f"  {line.strip().rstrip(',')}")
        p = os.path.join(mps, "hand_tracking", "summary.json")
        if os.path.exists(p):
            frac = float(json.load(open(p)).get("valid_pose_frame_fraction_right_hand", 0.0))
            if frac < LOW_HAND_FRACTION:
                print(f"  WARNING: the right hand is tracked in only {100 * frac:.0f} % of the take")
    session = os.path.join(args.data_root, args.task, "aria", f"mps_{args.task}_{args.index:03d}_vrs")
    if os.path.exists(session) and not args.force:
        problems.append(f"{session} exists (a take recorded again? use --force)")
    n_frames = None
    if args.frames and args.frames != ["auto"] and os.path.isfile(os.path.join(mps, REQUIRED[1])):
        with open(os.path.join(mps, REQUIRED[1])) as f:
            n_frames = sum(1 for _ in f) - 1                # one row per hand tracking result, after the header
        first, last = (int(v) for v in args.frames)
        if not 0 <= first <= last < n_frames:
            problems.append(f"--frames {first} {last} outside 0..{n_frames - 1}")
    if problems:
        for p in problems:
            print(f"  ERROR: {p}")
        return 1
    if args.check_only:
        print(f"  would become {session}")
        return 0

    t0 = time.time()
    if os.path.exists(session):
        shutil.rmtree(session)
    os.makedirs(session)
    shutil.copyfile(vrs, os.path.join(session, "sample.vrs"))
    for d in ("slam", "hand_tracking", "eye_gaze"):
        if os.path.isdir(os.path.join(mps, d)):
            shutil.copytree(os.path.join(mps, d), os.path.join(session, d))
    for f in glob.glob(os.path.join(mps, "vrs_health_check*.json")):
        shutil.copy2(f, session)
    cut = os.path.join(os.path.dirname(vrs), f"{name}.cleaning.json")     # a cleaned take (scripts/clean_takes.py)
    if os.path.isfile(cut):
        shutil.copy2(cut, os.path.join(session, "cleaning.json"))
    with open(os.path.join(session, "import.json"), "w") as f:
        json.dump({"recording": vrs, "mps": mps, "task": args.task, "index": args.index,
                   "imported": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
    print(f"  -> {session} ({time.time() - t0:.0f} s)")
    if args.frames == ["auto"]:
        task_file = args.task_file or (f"{args.task}_aria" if os.path.exists(
            os.path.join(REPO, "cfg", "preprocess", "tasks", f"{args.task}_aria.yaml")) else args.task)
        print(f"  frames.json: {frames_auto(session, task_file)}")
    elif args.frames:
        first, last = (int(v) for v in args.frames)
        with open(os.path.join(session, "frames.json"), "w") as f:
            json.dump({"first": first, "last": last, "of": n_frames, "why": "as given (--frames FIRST LAST)"}, f)
        print(f"  frames.json: keeping frames {first}..{last} of {n_frames} (as given)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
