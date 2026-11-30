# -*- coding: utf-8 -*-
"""
Can the simulated arm follow the demonstrators' hands from where it is mounted?

The policy outputs hand poses in the camera frame, imitating what people did. Whether a
6-DoF arm can realize them depends entirely on where its base is relative to the scene -- a
choice the human data does not make for us. This replays recorded hand trajectories through
the arm's inverse kinematics for a given mounting and reports how much of each demonstration
is reachable, how close the tool comes to the table, and how hard the joints are pushed.

    python -m sim.check_reach --cfg cfg/sim/cube_tray.yaml \
        --sessions data/bulk/cube_tray/pico/mps_cube_tray_00{0,2}_vrs
    python -m sim.check_reach ... --scan          # sweep object distance x base height

Each session needs preprocess/camtriangulator_results.json and per-frame training_data.json.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import sys

import numpy as np
import yaml

from sim import layouts as L
from sim.arm import DRIVER_CORRECTION, effective_T_align
from sim.world import SimWorld

SEEDS = ([0.0, 0.6, 0.6, 0.0, 0.0, 0.0], [0.0, 1.0, 1.2, 0.2, 0.0, 0.0],
         [0.0, 0.3, 0.3, 0.0, 0.0, 0.0], [0.0, 1.4, 1.0, -0.4, 0.0, 0.0])


def load_hand_trajectory(session: str, side: str = "right", stride: int = 3):
    """Hand poses in cam0 (N,4,4), grasp flags (N,) for the training frames of a session."""
    files = sorted(glob.glob(os.path.join(session, "preprocess", "all_data", "*", "training_data.json")))[::stride]
    T, g = [], []
    for f in files:
        d = json.load(open(f))
        h = d["entities"]["hands"].get(side)
        if h is None:
            continue
        w2c0 = np.linalg.inv(np.array(d["metadata"]["world_transforms"]["cam0"], dtype=np.float64))
        T.append(w2c0 @ np.array(h["T_hand_to_world"], dtype=np.float64))
        g.append(float(h["grasp"]) > 0.5)
    return np.array(T), np.array(g)


def check_session(cfg: dict, session: str, stride: int = 3, restarts: int = 30) -> dict:
    meta = L.load_demo_meta(session)
    world = SimWorld(cfg, L.layout_from_demo(meta, cfg))
    T_align = effective_T_align(cfg["robot"])
    hands, grasp = load_hand_trajectory(session, cfg["robot"]["sides"][0], stride)
    # hand (camera frame) -> EE (camera frame) -> tool point in the driver's raw convention (base frame)
    to_raw = lambda T_h: world.T_cam_in_base @ T_h @ np.linalg.inv(T_align) @ np.linalg.inv(DRIVER_CORRECTION)  # noqa: E731
    targets = np.array([to_raw(T) for T in hands])
    # what SimArm.move_ee_in_cam does before solving: keep the tool point clear of the table
    z_floor = world.z_table + float(cfg["robot"].get("safe_z_above_table", 0.0))
    n_clamped = int((targets[:, 2, 3] < z_floor).sum())
    lowest = float(targets[:, 2, 3].min() - world.z_table)
    targets[:, 2, 3] = np.maximum(targets[:, 2, 3], z_floor)

    rng = np.random.default_rng(0)
    best = None
    for seed in SEEDS:                                   # first pose: no history, so try a few seeds
        cand = world.ik(targets[0], np.array(seed), max_iters=300, restarts=min(20, restarts), rng=rng)
        if best is None or (cand[1], -cand[2][0]) > (best[1], -best[2][0]):
            best = cand
    q = best[0]
    ok_flags, pos_err, rot_err, qs = [], [], [], []
    hits = {"table": 0, "self": 0, "object": 0}
    for T in targets:
        # continuous solution first (what the servo would do); if that fails, ask whether ANY
        # posture reaches it, so "unreachable" means unreachable and not "the solver got stuck"
        q_new, ok, err = world.ik(T, q)
        if not ok:
            q_new, ok, err = world.ik(T, q, restarts=restarts, rng=rng)
        ok_flags.append(ok); pos_err.append(err[0]); rot_err.append(err[1]); qs.append(q_new)
        if ok:
            q = q_new
            for k, v in world.posture_collisions(q).items():
                hits[k] += int(v)
    ok_flags, qs = np.array(ok_flags), np.array(qs)
    margin = np.minimum(qs - world.arm_lo, world.arm_hi - qs)          # rad from the nearest limit, per joint
    on = int(np.argmax(grasp)) if grasp.any() else 0
    pre = max(0, on - int(round(30 / stride)))                         # 1 s before the grasp closes
    z_table = targets[:, 2, 3] - world.z_table
    world.close()
    return {"session": os.path.basename(session), "n": len(targets), "reachable": float(ok_flags.mean()),
            "reach_from_pregrasp": float(ok_flags[pre:].mean()), "pregrasp_tool_pos": np.round(targets[pre, :3, 3], 3).tolist(),
            "reach_first_second": float(ok_flags[:max(1, int(round(30 / stride)))].mean()),
            "reach_open": float(ok_flags[~grasp].mean()) if (~grasp).any() else float("nan"),
            "reach_closed": float(ok_flags[grasp].mean()) if grasp.any() else float("nan"),
            "pos_err_max_mm": float(1000 * np.max(pos_err)), "rot_err_max_deg": float(np.degrees(np.max(rot_err))),
            "tool_height_min_mm": float(1000 * lowest), "tool_height_max_mm": float(1000 * z_table.max()),
            "n_clamped": n_clamped,
            "tool_x_range": [float(targets[:, 0, 3].min()), float(targets[:, 0, 3].max())],
            "tool_y_range": [float(targets[:, 1, 3].min()), float(targets[:, 1, 3].max())],
            "first_ok": bool(best[1]), "first_q": np.round(best[0], 3).tolist(), "collisions": hits,
            "start_tool_pos": np.round(targets[0, :3, 3], 3).tolist(),
            "joint_margin_min_deg": np.degrees(margin[ok_flags].min(axis=0)).round(1).tolist() if ok_flags.any() else None,
            "q_min": np.round(qs[ok_flags].min(axis=0), 2).tolist() if ok_flags.any() else None,
            "q_max": np.round(qs[ok_flags].max(axis=0), 2).tolist() if ok_flags.any() else None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default="cfg/sim/cube_tray.yaml")
    ap.add_argument("--sessions", nargs="+", required=True)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--scan", action="store_true", help="sweep sim.layout.nominal_xy[0] x sim.base_height")
    ap.add_argument("--scan-x", nargs="+", default=[0.30, 0.34, 0.38, 0.42, 0.46, 0.50],
                    help="distances of the reference object from the base to try, m")
    ap.add_argument("--scan-h", nargs="+", default=[0.0, 0.05, 0.10, 0.15, 0.20],
                    help="base heights above the table to try, m (negative: base below the table top)")
    ap.add_argument("--scan-pitch", nargs="+", default=[0.0], help="tool pitches to try, deg")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.cfg))

    if args.scan:
        xs = [float(v) for v in args.scan_x]
        hs = [float(v) for v in args.scan_h]
        for pitch in [float(v) for v in args.scan_pitch]:
            print(f"\ntool pitch {pitch:.0f} deg -- reachable % over sessions: whole demo / from 1 s before the grasp onward")
            print("(rows: reference object's distance from the base, m; cols: base height above the table, m)")
            print("          " + "".join(f"{h:9.2f}" for h in hs))
            for x in xs:
                row = []
                for h in hs:
                    c = copy.deepcopy(cfg)
                    # the object that is stood in front of the arm: sim.layout.reference
                    c["sim"]["layout"]["nominal_xy"][0] = x
                    c["sim"]["base_height"] = h
                    c["robot"]["tool_pitch_deg"] = pitch
                    rs = [check_session(c, s, args.stride * 3, restarts=4) for s in args.sessions]
                    row.append((np.mean([r["reachable"] for r in rs]), np.mean([r["reach_from_pregrasp"] for r in rs])))
                print(f"  x={x:5.2f}  " + "".join(f"  {100 * a:3.0f}/{100 * b:3.0f}" for a, b in row), flush=True)
        return 0

    where = f"{cfg['sim']['layout'].get('reference')} at {cfg['sim']['layout']['nominal_xy']}"
    print(f"mounting: {where} in front of the base, "
          f"base {cfg['sim'].get('base_height', 0.0)} m above the table, "
          f"tool pitched {cfg['robot'].get('tool_pitch_deg', 0.0)} deg")
    allr = []
    for s in args.sessions:
        r = check_session(cfg, s, args.stride)
        allr.append(r)
        print(f"\n{r['session']}: {r['n']} poses | reachable {100 * r['reachable']:.1f}% "
              f"(open {100 * r['reach_open']:.1f}%, closed {100 * r['reach_closed']:.1f}%) | "
              f"worst miss {r['pos_err_max_mm']:.1f} mm / {r['rot_err_max_deg']:.1f} deg")
        print(f"   tool height above the table {r['tool_height_min_mm']:.0f}..{r['tool_height_max_mm']:.0f} mm "
              f"({r['n_clamped']} poses below the clearance floor, raised to it) | "
              f"x {r['tool_x_range'][0]:.3f}..{r['tool_x_range'][1]:.3f} | y {r['tool_y_range'][0]:.3f}..{r['tool_y_range'][1]:.3f}")
        print(f"   first pose: tool at {r['start_tool_pos']} reachable={r['first_ok']} q={r['first_q']}")
        print(f"   first second reachable {100 * r['reach_first_second']:.0f}% | from 1 s before the grasp onward "
              f"{100 * r['reach_from_pregrasp']:.1f}% (tool then at {r['pregrasp_tool_pos']})")
        print(f"   joints used: min {r['q_min']} max {r['q_max']} | closest approach to a limit (deg) {r['joint_margin_min_deg']}")
        print(f"   reachable postures in contact with: table {r['collisions']['table']}, the arm itself "
              f"{r['collisions']['self']}, an object {r['collisions']['object']}  (an object is expected at the grasp)")
    print(f"\nOVERALL reachable: {100 * np.mean([r['reachable'] for r in allr]):.1f}% (mean over {len(allr)} sessions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
