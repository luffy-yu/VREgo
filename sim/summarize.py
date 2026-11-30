# -*- coding: utf-8 -*-
"""
Turn a directory of sim/run_sim.py results into tables.

    python -m sim.summarize /outputs/bulk/sim_cube_tray_pico
    python -m sim.summarize /outputs/bulk/sim_cube_stack_pico --episodes pico40_shared   # one line per episode

Columns (a task is a list of moves, cfg task.steps; an episode counts only if every move does)
    grasped     every picked object left where it stood while the gripper was commanded closed
    placed      at the end -- the arm withdrawn, things at rest -- every object rests on its target
    set down    ... and it was already there when the policy's loop ended, i.e. the policy's own
                motion put it there (the loop's clean-up opens the gripper, which would also
                drop an object held above its target)
    by policy   ... and the policy had itself opened the gripper
    done        the policy's done head ended the episode
    false done  done was reported with the task NOT done
    FULL        grasped + placed + done

Outcome classes (mutually exclusive, in the order checked)
    success        placed and done
    placed, no done  placed, but the policy never reported done within the iteration budget
    dropped        grasped, lost on the way
    no grasp       closed on nothing
    never closed   the gripper was never commanded closed
    error          the episode could not run

For a two-move task (cube_stack) the episodes are also classified by how far they got, as in the
paper's table of episode outcomes (episode_class).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

TWO_MOVE_CLASSES = ["block not picked up", "block picked up, not set down", "block set down, gripper never opens",
                    "opens, never closes again", "closes again, cube not picked up", "cube picked up, not on the block",
                    "both moves"]


def outcome(r: dict) -> str:
    if "error" in r:
        return "error"
    if r["placed"] and r["done"]:
        return "success"
    if r["placed"]:
        return "placed, no done"
    if r["grasped"]:
        return "dropped"
    if r.get("first_close_iter") is None:
        return "never closed"
    return "no grasp"


def set_down(r: dict) -> bool:
    """On the target when the policy's loop ended, before its clean-up opened the gripper."""
    return "error" not in r and bool((r.get("at_loop_exit") or {}).get("placed"))


def episode_class(r: dict) -> str:
    """How far a two-move episode (block onto the tray, cube onto the block) got. An object
    counts as picked up once the closed gripper has lifted it more than 2 cm (run_sim)."""
    if "error" in r:
        return "error"
    s1, s2 = r["task_steps"]
    g = [float(s["gripper"]) > 0.5 for s in r["steps"]]
    runs, start = [], None                       # stretches with the gripper closed
    for i, x in enumerate(g + [False]):
        if x and start is None:
            start = i
        if not x and start is not None:
            runs.append((start, i))
            start = None
    if not s1["grasped"]:
        return TWO_MOVE_CLASSES[0]
    if not s1["at_loop_exit"]["placed"]:
        return TWO_MOVE_CLASSES[1]
    if s2["at_loop_exit"]["placed"]:
        return TWO_MOVE_CLASSES[6]
    if len(runs) < 2:
        return TWO_MOVE_CLASSES[2] if runs and runs[0][1] == len(g) else TWO_MOVE_CLASSES[3]
    if not s2["grasped"]:
        return TWO_MOVE_CLASSES[4]
    return TWO_MOVE_CLASSES[5]


def load_runs(out_dir: str) -> dict:
    """{tag: run} of every run_sim result in a directory; the chunks of one run (tag_<i>of<n>)
    are joined."""
    runs = {}
    for f in sorted(glob.glob(os.path.join(out_dir, "*.json"))):
        d = json.load(open(f))
        if not (isinstance(d, dict) and "episodes" in d and "summary" in d):
            continue
        tag = d["summary"]["tag"]
        base, _, chunk = tag.rpartition("_")
        if base and "of" in chunk and chunk.replace("of", "").isdigit():
            tag = base
        if tag in runs:
            runs[tag]["episodes"] += d["episodes"]
        else:
            runs[tag] = {"summary": {**d["summary"], "tag": tag}, "episodes": list(d["episodes"])}
    return runs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--episodes", default=None, help="tag to list episode by episode")
    args = ap.parse_args()

    runs = load_runs(args.out_dir)
    if not runs:
        print(f"no run_sim results in {args.out_dir}")
        return 1

    if args.episodes:
        d = runs[args.episodes]
        print(f"{args.episodes}: {d['summary']['config']} overrides {d['summary'].get('overrides')}")
        print(f"{'layout':26s} outcome          iters  first close  ik-miss  z-clamp  per step: grasped/placed, lift cm, "
              f"offset from the target's center cm, height above its surface mm, tilt deg")
        for r in d["episodes"]:
            if "error" in r:
                print(f"{r['layout']:26s} error: {r['error'][:90]}")
                continue
            steps = "  |  ".join(
                f"{s['pick']}->{s['onto']} {int(s['grasped'])}/{int(s['placed'])} {100 * s['max_lift_m']:4.1f} "
                f"({100 * s['final']['offset_xy'][0]:+5.1f},{100 * s['final']['offset_xy'][1]:+5.1f}) "
                f"{1000 * s['final']['gap']:+4.0f} {s['final']['tilt_deg']:3.0f}" for s in r["task_steps"])
            print(f"{r['layout']:26s} {outcome(r):15s}  {r['iters']:4d}     {str(r.get('first_close_iter')):>6s}     "
                  f"{r['ik_failures']:5d}   {r['z_clamps']:5d}  {steps}")
        return 0

    order = sorted(runs)
    print(f"{'run':24s} {'n':>3s}  {'grasped':>8s} {'placed':>8s} {'set down':>9s} {'by policy':>10s} {'done':>5s} {'false done':>10s} "
          f"{'FULL':>8s}   {'iters':>5s}  overrides")
    for tag in order:
        d = runs[tag]
        eps = d["episodes"]
        n = len(eps)
        full = sum(1 for r in eps if outcome(r) == "success" and r["grasped"])
        it = [r["iters"] for r in eps if "error" not in r]
        sd = sum(set_down(r) for r in eps)
        fd = sum(1 for r in eps if r["done"] and not r["placed"])
        print(f"{tag:24s} {n:3d}  {sum(r['grasped'] for r in eps):3d} {100 * np.mean([r['grasped'] for r in eps]):3.0f}%"
              f" {sum(r['placed'] for r in eps):3d} {100 * np.mean([r['placed'] for r in eps]):3.0f}%"
              f" {sd:4d} {100 * sd / n:3.0f}%"
              f" {sum(r['released_by_policy'] for r in eps):5d} {100 * np.mean([r['released_by_policy'] for r in eps]):3.0f}%"
              f" {sum(r['done'] for r in eps):4d} {fd:10d} {full:5d} {100 * full / n:3.0f}%   {np.median(it) if it else float('nan'):5.0f}"
              f"  {' '.join(d['summary'].get('overrides') or []) or '-'}")

    classes = ["success", "placed, no done", "dropped", "no grasp", "never closed", "error"]
    print("\noutcomes, and how many of the task's single moves ended placed")
    print(f"{'run':24s} {'n':>3s}  " + "  ".join(f"{c:>15s}" for c in classes) + "   moves placed")
    for tag in order:
        eps = runs[tag]["episodes"]
        counts = [sum(1 for r in eps if outcome(r) == c) for c in classes]
        n_steps = sum(r.get("n_task_steps", 0) for r in eps)
        print(f"{tag:24s} {len(eps):3d}  " + "  ".join(f"{c:15d}" for c in counts)
              + f"   {sum(r.get('steps_placed', 0) for r in eps)}/{n_steps}")

    two = [t for t in order if all(len(r.get("task_steps", [])) == 2 for r in runs[t]["episodes"] if "error" not in r)]
    if two:
        print("\ntwo-move episodes, by how far they got (the paper's episode outcomes)")
        print(f"{'':36s}" + "".join(f"{t[:22]:>24s}" for t in two))
        for c in TWO_MOVE_CLASSES + ["error"]:
            print(f"{c:36s}" + "".join(f"{sum(episode_class(r) == c for r in runs[t]['episodes']):24d}" for t in two))
    return 0


if __name__ == "__main__":
    sys.exit(main())
