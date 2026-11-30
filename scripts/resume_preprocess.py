# -*- coding: utf-8 -*-
"""
Run selected stages of the preprocessing pipeline on a session whose earlier stages are done.

preprocess/Preprocess.py always starts from stage 1, which costs several minutes per take
(segmentation most of it). When a late stage failed, or its configuration changed, the earlier
outputs are still valid on disk -- every stage reads its inputs from files -- so only the tail
needs to run.

    # object poses + training JSONs again (e.g. after changing CamTriangulator's settings)
    python scripts/resume_preprocess.py --mps_path ./data/bulk/cube_tray/aria/mps_cube_tray_001_vrs \
        --task cube_tray_aria --stages camtriangulator datasetgen

    # everything from the inpainting stage on
    python scripts/resume_preprocess.py --mps_path ... --task ... --from lama

    # an EgoKit (PICO) session
    python scripts/resume_preprocess.py --source pico --mps_path ... --task ... --from cotracker

Stage order: dinosam kptsselector cotracker camtriangulator lama visualkpts datasetgen
(datasetgen before visualkpts when the task sets VisualKpts.objects_from_record).
Stage 2 (object-centric window) is recomputed from files every time (it only builds frame
lists). Stage 1 is where a real re-run starts; its cheap device part can be repeated alone
with `python -m preprocess.PicoPreprocess --stage1-only` (PICO), e.g. after changing how the
grasp label is derived, followed by `--stages visualkpts datasetgen` here.
"""
from __future__ import annotations

import argparse
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

STAGES = ["dinosam", "kptsselector", "cotracker", "camtriangulator", "lama", "visualkpts", "datasetgen"]
# what each stage needs to find on disk before it can run
REQUIRES = {
    "dinosam": ["aria_phases_results.json"],
    "kptsselector": ["aria_phases_results.json"],
    "cotracker": ["kptsselector_results.json"],
    "camtriangulator": ["cotracker_results.json"],
    "lama": ["aria_phases_results.json"],
    "visualkpts": ["cotracker_results.json"],
    "datasetgen": ["camtriangulator_results.json"],
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mps_path", required=True, help="ONE session directory")
    ap.add_argument("--task", default=None)
    ap.add_argument("--cfg_path", default=None, help="default: the source's Preprocess.yaml")
    ap.add_argument("--source", choices=["aria", "pico"], default="aria")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--from", dest="start", choices=STAGES, help="run this stage and every later one")
    g.add_argument("--stages", nargs="+", choices=STAGES, help="run exactly these, in pipeline order")
    ap.add_argument("--no-video", action="store_false", dest="export_video")
    ap.add_argument("--no-gif", action="store_false", dest="export_gif")
    args = ap.parse_args()

    todo = STAGES[STAGES.index(args.start):] if args.start else [s for s in STAGES if s in args.stages]
    pre = os.path.join(args.mps_path, "preprocess")
    produced = {"kptsselector": "kptsselector_results.json", "cotracker": "cotracker_results.json",
                "camtriangulator": "camtriangulator_results.json"}
    will_exist = set()
    for st in todo:                                  # fail before loading any model, not 20 minutes in
        for f in REQUIRES[st]:
            if f not in will_exist and not os.path.exists(os.path.join(pre, f)):
                print(f"[resume] stage '{st}' needs preprocess/{f}, which is missing and is not produced by "
                      f"an earlier requested stage. Start further back.")
                return 2
        if st in produced:
            will_exist.add(produced[st])

    if args.source == "pico":
        from preprocess.PicoPreprocess import DEFAULT_CFG, PicoPreprocess as Engine
        cfg_path = args.cfg_path or DEFAULT_CFG
    else:
        from preprocess.Preprocess import Preprocess as Engine
        cfg_path = args.cfg_path or "./cfg/preprocess/base/Preprocess.yaml"

    engine = Engine(mps_path=args.mps_path, cfg_path=cfg_path, task=args.task,
                    export_video=args.export_video, export_gif=args.export_gif)
    if engine.draws_objects_from_record() and "visualkpts" in todo and "datasetgen" in todo:
        # objects are drawn where training_data.json has them: write that first (Preprocess.run does the same)
        todo.remove("datasetgen")
        todo.insert(todo.index("visualkpts"), "datasetgen")
    print(f"[resume] {os.path.basename(args.mps_path.rstrip('/'))}: running {todo}")
    engine.init_preprocess()                         # frame range (+ providers / episode)
    engine.preprocess_indices()                      # frame lists, rebuilt from aria_phases_results.json
    for st in todo:
        getattr(engine, f"preprocess_{st}")()
    print(f"[resume] done: {todo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
