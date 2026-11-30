# -*- coding: utf-8 -*-
"""
Quick check of raw Aria takes (README.md in this folder), every stage in order.

    python scripts/quickcheck/run_aria_quickcheck.py --aria-dir <folder of Aria recordings> --task cube_tray \
        --work outputs/quickcheck/cube_tray_aria --out <report folder> \
        --sam2-python <python with sam2> --sam2-repo <sam2 checkout>

The takes are the recordings in --aria-dir (<uuid>.vrs with its <uuid>.vrs.json), in the order
they were recorded (start_time in the .vrs.json), on layouts --first-layout, +1, ... A take is
checked once its MPS output is complete; the others are listed as pending, and running this
again checks the ones that have finished since (stages 1 and 2 skip what is done).

  1  aria_s1_take.py    in the container (projectaria_tools reads the VRS and MPS)
  2  s4_tray_sam2.py    the tray in the 'pre' and 'end' stills, with --sam2-python
  3  aria_s3_layout.py  the tray, the framing square, the layout across takes
  4  aria_s4_report.py  verdict per take, report, contact sheets

--work must lie under the outputs folder docker/run.sh mounts as /outputs ($VREGO_OUTPUTS, by
default <repo>/outputs). --status prints
each take's MPS state and stops.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
FORK = os.path.dirname(os.path.dirname(HERE))
OUTPUTS = os.path.normpath(os.environ.get("VREGO_OUTPUTS") or os.path.join(FORK, "outputs"))    # as docker/run.sh
# On Windows, Git Bash, not WSL's bash.exe, which PATH finds first
GIT_BASH = r"C:\Program Files\Git\bin\bash.exe" if os.name == "nt" else "bash"
SAM2_PYTHON = os.environ.get("SAM2_PYTHON")       # an interpreter with the sam2 package (stage 2)
SAM2_REPO = os.environ.get("SAM2_REPO")           # a checkout of facebookresearch/sam2, for its configs
NEED = [os.path.join("slam", "summary.json"), os.path.join("slam", "closed_loop_trajectory.csv"),
        os.path.join("slam", "semidense_points.csv.gz"), os.path.join("hand_tracking", "summary.json"),
        os.path.join("hand_tracking", "hand_tracking_results.csv")]
SETTLE_S = 60                     # an MPS folder untouched this long has finished downloading


def mps_state(mpsd: str) -> str:
    """complete | failed: <steps> | writing | uploading | processing | no MPS folder"""
    if not os.path.isdir(mpsd):
        return "no MPS folder"
    p = os.path.join(mpsd, "slam", "summary.json")
    if os.path.exists(p):
        try:
            s = json.load(open(p))
            bad = [k for k, v in s.items() if isinstance(v, dict) and v.get("status") not in (None, "SUCCESS", "WARNING")]
            if bad:
                return "failed: " + ", ".join(bad)
        except ValueError:
            return "writing"
    if all(os.path.exists(os.path.join(mpsd, n)) for n in NEED):
        newest = max(os.path.getmtime(os.path.join(root, f)) for root, _, fs in os.walk(mpsd) for f in fs)
        return "complete" if time.time() - newest > SETTLE_S else "writing"
    if any(f.endswith(".vrs.enc") for f in os.listdir(mpsd)):
        return "uploading"
    return "processing"


def scan(aria_dir: str, first_layout: int, layouts=None) -> list:
    takes = []
    for f in os.listdir(aria_dir):
        if f.endswith(".vrs") and os.path.exists(os.path.join(aria_dir, f + ".json")):
            meta = json.load(open(os.path.join(aria_dir, f + ".json")))
            takes.append({"recording": f[:-4], "start_time": int(meta["start_time"]), "end_time": int(meta["end_time"])})
    takes.sort(key=lambda t: t["start_time"])
    if layouts and len(layouts) != len(takes):
        raise SystemExit(f"--layouts gives {len(layouts)} layouts for {len(takes)} recordings")
    for i, t in enumerate(takes):
        t["layout"] = layouts[i] if layouts else first_layout + i
        t["time"] = datetime.fromtimestamp(t["start_time"]).strftime("%H:%M:%S")
        t["mps_state"] = mps_state(os.path.join(aria_dir, f"mps_{t['recording']}_vrs"))
    return takes


def container_path(host: str) -> str:
    rel = os.path.relpath(os.path.abspath(host), OUTPUTS)
    if rel.startswith(".."):
        raise SystemExit(f"--work must lie under {OUTPUTS} (the container's /outputs)")
    return "/outputs/" + rel.replace("\\", "/")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aria-dir", required=True, help="the recordings and their mps_<uuid>_vrs folders")
    ap.add_argument("--task", default="cube_tray", help="the layout sheet's task (cfg/layouts/<task>.csv)")
    ap.add_argument("--task-file", default=None, help="preprocessing task file (default <task>_aria)")
    ap.add_argument("--first-layout", type=int, default=0)
    ap.add_argument("--layouts", type=int, nargs="+", help="the layout of each recording, in recording order (takes recorded again)")
    ap.add_argument("--reference-work", help="an earlier run's work directory: its takes help fit the framing square to the sheet")
    ap.add_argument("--only", type=int, nargs="+", help="check only these layouts")
    ap.add_argument("--trim", type=int, nargs=3, action="append", metavar=("LAYOUT", "FIRST", "LAST"),
                    help="check this layout on frames FIRST..LAST (pipeline numbering, as frames.json), not the auto range")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--bash", default=GIT_BASH)
    ap.add_argument("--sam2-python", default=SAM2_PYTHON)
    ap.add_argument("--sam2-repo", default=SAM2_REPO)
    ap.add_argument("--status", action="store_true", help="print each take's MPS state and stop")
    ap.add_argument("--from-stage", type=int, default=1)
    ap.add_argument("--until-stage", type=int, default=4)
    a = ap.parse_args()
    takes = scan(a.aria_dir, a.first_layout, a.layouts)
    if a.only:
        takes = [t for t in takes if t["layout"] in a.only]
    for lyt, first, last in a.trim or []:
        for t in takes:
            if t["layout"] == lyt:
                t["frames"] = [first, last]
    if a.status:
        for t in takes:
            print(f"{t['layout']:03d} {t['time']} {t['recording']}  {t['mps_state']}")
        return 0
    os.makedirs(a.work, exist_ok=True)
    with open(os.path.join(a.work, "takes.json"), "w") as f:
        json.dump(takes, f, indent=1)
    task_file = a.task_file or f"{a.task}_aria"
    with open(os.path.join(a.work, "run.json"), "w") as f:
        json.dump({"task": a.task, "task_file": task_file, "aria_dir": os.path.abspath(a.aria_dir),
                   "layout_sheet": os.path.join(FORK, "cfg", "layouts", f"{a.task}.csv")}, f, indent=1)
    work_c = container_path(a.work)
    env = dict(os.environ, VREGO_GPU="none", VREGO_SCRATCH=os.path.abspath(a.aria_dir).replace("\\", "/"))
    stages = [
        (1, [a.bash, os.path.join(FORK, "docker", "run.sh"), "python", "scripts/quickcheck/aria_s1_take.py",
             "--aria-dir", "/scratch", "--work", work_c, "--takes", work_c + "/takes.json", "--task", task_file,
             "--jobs", str(a.jobs)], env),
        (2, [a.sam2_python, os.path.join(HERE, "s4_tray_sam2.py"), "--work", a.work, "--sam2-repo", a.sam2_repo,
             "--only-missing"], None),
        (3, [sys.executable, os.path.join(HERE, "aria_s3_layout.py"), "--work", a.work]
         + (["--reference-work", a.reference_work] if a.reference_work else []), None),
        (4, [sys.executable, os.path.join(HERE, "aria_s4_report.py"), "--work", a.work, "--out", a.out], None),
    ]
    n_done = sum(t["mps_state"] == "complete" for t in takes)
    print(f"{len(takes)} recordings, MPS complete for {n_done}; pending: "
          + (", ".join(f"{t['layout']:03d} ({t['mps_state']})" for t in takes if t["mps_state"] != "complete") or "none"), flush=True)
    t_all = time.time()
    for n, cmd, e in stages:
        if not a.from_stage <= n <= a.until_stage:
            continue
        if n == 2:                          # the prompts of every take checked so far, in one file
            pdir = os.path.join(a.work, "prompts")
            merged = {}
            for f in sorted(os.listdir(pdir)) if os.path.isdir(pdir) else []:
                merged[f[:-5]] = json.load(open(os.path.join(pdir, f)))
            with open(os.path.join(a.work, "tray_prompts.json"), "w") as f:
                json.dump(merged, f, indent=1)
        t0 = time.time()
        print(f"=== stage {n}: {os.path.basename(cmd[3] if n == 1 else cmd[1])}", flush=True)
        rc = subprocess.call(cmd, env=e, cwd=FORK if n == 1 else None)
        if rc:
            print(f"=== stage {n} failed (exit {rc}); run again with --from-stage {n} once fixed")
            return rc
        print(f"=== stage {n} done in {time.time() - t0:.0f} s", flush=True)
    print(f"=== all done in {(time.time() - t_all) / 60:.1f} min; report: {os.path.join(a.out, 'report.txt')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
