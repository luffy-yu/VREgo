# -*- coding: utf-8 -*-
"""
Quick check of raw PICO takes, every stage in order (README.md in this folder).

    python scripts/quickcheck/run_quickcheck.py --task cube_tray --device pico \
        --takes <takes.csv> --episodes-root <folder of EgoKit episodes> --recordings-like 20261017 \
        --work <work folder> --out <report folder> --sam2-python <python with sam2> --sam2-repo <sam2 checkout>

Stages 1-3 and 5-7 run with this interpreter; stage 4 (SAM 2.1) with --sam2-python.
--from-stage N runs again from stage N on an existing work directory. Stages 3 and 7 depend on
the task: s3_cube.py and s7_report.py for cube_tray, s3_stack.py and s7_stack_report.py for
cube_stack (two moves).
"""
import argparse
import os
import subprocess
import sys
import time

import qc_common as qc

HERE = os.path.dirname(os.path.abspath(__file__))
SAM2_PYTHON = os.environ.get("SAM2_PYTHON")       # an interpreter with the sam2 package (stage 4)
SAM2_REPO = os.environ.get("SAM2_REPO")           # a checkout of facebookresearch/sam2, for its configs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--device", default="pico")
    ap.add_argument("--takes", help="the recording log, takes.csv")
    ap.add_argument("--episodes-root", help="where the episodes named in takes.csv are")
    ap.add_argument("--recordings-like", help="only recordings whose name contains this, e.g. 20261017")
    ap.add_argument("--status", nargs="*", help="only takes.csv rows with this status")
    ap.add_argument("--episodes", nargs="*", help="episode directories instead of --takes, in layout order")
    ap.add_argument("--first-layout", type=int, default=0)
    ap.add_argument("--layout-sheet")
    ap.add_argument("--grasps", type=int, default=None, help="moves in the task (default: the task's own)")
    ap.add_argument("--gap-min", type=float, default=10.0)
    ap.add_argument("--world-frames")
    ap.add_argument("--work", required=True, help="intermediate files (stills, masks, tracks: ~8 MB a take)")
    ap.add_argument("--out", required=True, help="report.txt, quickcheck.json, sheets/")
    ap.add_argument("--jobs", type=int, default=8, help="parallel video decoders in stage 2")
    ap.add_argument("--sam2-python", default=SAM2_PYTHON, help="stage 4's interpreter (default: $SAM2_PYTHON)")
    ap.add_argument("--sam2-repo", default=SAM2_REPO, help="a facebookresearch/sam2 checkout (default: $SAM2_REPO)")
    ap.add_argument("--from-stage", type=int, default=1)
    a = ap.parse_args()
    if a.from_stage <= 4 and not (a.sam2_python and a.sam2_repo):
        ap.error("stage 4 needs SAM 2.1: --sam2-python and --sam2-repo (or $SAM2_PYTHON, $SAM2_REPO)")
    moves = len(qc.task_profile(a.task)["moves"])
    if a.grasps is None:
        a.grasps = moves
    s3, s7 = ("s3_stack.py", "s7_stack_report.py") if moves > 1 else ("s3_cube.py", "s7_report.py")

    s1 = ["--work", a.work, "--task", a.task, "--device", a.device, "--first-layout", str(a.first_layout),
          "--grasps", str(a.grasps), "--gap-min", str(a.gap_min)]
    for flag, val in (("--takes", a.takes), ("--episodes-root", a.episodes_root), ("--recordings-like", a.recordings_like),
                      ("--layout-sheet", a.layout_sheet), ("--world-frames", a.world_frames)):
        if val:
            s1 += [flag, val]
    if a.status:
        s1 += ["--status"] + a.status
    if a.episodes:
        s1 += ["--episodes"] + a.episodes
    work = ["--work", a.work]
    stages = [(1, sys.executable, "s1_streams.py", s1),
              (2, sys.executable, "s2_video.py", work + ["--jobs", str(a.jobs)]),
              (3, sys.executable, s3, work),
              (4, a.sam2_python, "s4_tray_sam2.py", work + ["--sam2-repo", a.sam2_repo]),
              (5, sys.executable, "s5_tray.py", work),
              (6, sys.executable, "s6_order.py", work),
              (7, sys.executable, s7, work + ["--out", a.out])]
    t_all = time.time()
    for n, py, script, args in stages:
        if n < a.from_stage:
            continue
        t0 = time.time()
        print(f"=== stage {n}: {script}", flush=True)
        rc = subprocess.call([py, os.path.join(HERE, script)] + args)
        if rc:
            print(f"=== stage {n} failed (exit {rc}); run again with --from-stage {n} once fixed")
            return rc
        print(f"=== stage {n} done in {time.time() - t0:.0f} s", flush=True)
    print(f"=== all done in {(time.time() - t_all) / 60:.1f} min; report: {os.path.join(a.out, 'report.txt')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
