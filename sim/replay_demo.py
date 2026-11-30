# -*- coding: utf-8 -*-
"""
Replay a demonstration through the simulated arm, in the scene rebuilt from that demonstration.

No policy is involved. The recorded hand poses (the training data's own, camera frame) are
handed to the arm one after the other, exactly as the control loop hands it a policy's
output: hand -> end effector (robot.T_align, with the tool pitch) -> inverse kinematics ->
position servos; the gripper follows the recording's grasp label. Then the episode is scored
like a policy's (sim/run_sim.py).

It answers the question that comes before any policy result: IF the hand trajectory were
reproduced perfectly, would this rig, in this rebuilt scene, do the task? A replay that fails
shows a problem in the rebuilt scene (objects not where the hand goes), in the mapping from
hand to gripper, or in the recording itself -- and a policy trained on that recording cannot
be expected to do better.

    python -m sim.replay_demo --cfg cfg/sim/cube_tray.yaml --sessions data/cube_tray/pico/mps_cube_tray_00{0,1,2,3,4}_vrs
    python -m sim.replay_demo --cfg ... --sessions ... --video --out /outputs/sim_cube_tray --tag replay
    python -m sim.replay_demo --cfg cfg/sim/cube_stack.yaml --sessions ... --retarget

--retarget is the check for a task whose later move is aimed at an earlier move's result
(cube_stack). A plain replay re-enacts the hand path: the block lands where the simulated
gripper puts it, while the take's second move is aimed at where the real block was. A policy
does not re-enact a path; it reads where the objects are. With --retarget each move is shifted
onto its target's position in the simulation, by how far that is from the record's.

--video writes three panes per take: an observer's side view, the simulated head camera, and
the take's own training image for the frame being replayed, so the two can be watched side by
side.

Each session needs preprocess/camtriangulator_results.json and the per-frame training_data.json.
The recording runs at 30 frames a second; one frame is given --frame-time seconds of
simulated time (default 0.1: a third of the recorded speed, which is the pace the control loop
executes a policy's 30 Hz plan at).
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import yaml

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "inference")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sim import layouts as L                                  # noqa: E402
from sim.arm import SimArm, effective_T_align                 # noqa: E402
from sim.check_reach import SEEDS, load_hand_trajectory       # noqa: E402
from sim.objects import shape_of                              # noqa: E402
from sim.perception import SimPerception                      # noqa: E402
from sim.run_sim import EpisodeLog                           # noqa: E402
from sim.world import SimWorld                                # noqa: E402

START_STEP = 5            # frames between tries for a reachable first pose (see replay())


def _training_images(session: str, side: str) -> list:
    """The policy image of every training frame that has the hand, in load_hand_trajectory's order."""
    out = []
    for f in sorted(glob.glob(os.path.join(session, "preprocess", "all_data", "*", "training_data.json"))):
        if json.load(open(f))["entities"]["hands"].get(side) is not None:
            out.append(os.path.join(os.path.dirname(f), "rgb_WoArm_WArmObjKpts.png"))
    return out


def _object_positions(session: str, side: str) -> list:
    """Every object's recorded position (cam0 frame) for the frames load_hand_trajectory keeps."""
    out = []
    for f in sorted(glob.glob(os.path.join(session, "preprocess", "all_data", "*", "training_data.json"))):
        d = json.load(open(f))
        if d["entities"]["hands"].get(side) is None:
            continue
        w2c0 = np.linalg.inv(np.array(d["metadata"]["world_transforms"]["cam0"], dtype=np.float64))
        out.append({k: (w2c0 @ np.array(o["T_obj_to_world"], dtype=np.float64))[:3, 3]
                    for k, o in d["entities"]["objects"].items()})
    return out


def _closures(grasp: np.ndarray) -> list:
    """[first closed frame, first open frame after it) of every closed stretch of the label."""
    out, start = [], None
    for n, g in enumerate(list(grasp) + [False]):
        if g and start is None:
            start = n
        if not g and start is not None:
            out.append((start, n))
            start = None
    return out


def replay(cfg: dict, session: str, frame_time: float, video_path: str = None, hold_s: float = 1.0,
           retarget: bool = False, center_holds: bool = False, center_ramp: int = 15,
           center_max_m: float = 0.03) -> dict:
    cfg = copy.deepcopy(cfg)
    meta = L.load_demo_meta(session)
    layout = L.layout_from_demo(meta, cfg)
    side = cfg["robot"]["sides"][0]
    hands, grasp = load_hand_trajectory(session, side, stride=1)
    records = _object_positions(session, side) if (retarget or center_holds) else []
    if len(hands) == 0:
        raise RuntimeError(f"{session}: no hand in the training frames")
    T_align_draw = np.array(cfg["robot"]["T_align"], dtype=np.float64)
    T_align = effective_T_align(cfg["robot"])
    cfg["robot"]["T_align"] = T_align.tolist()
    inv_align = np.linalg.inv(T_align)

    world = SimWorld(cfg, layout)
    try:
        arm = SimArm(world, cfg["robot"])

        def first_posture(T_hand):
            """No history, so try a few seeds and random restarts (as sim/check_reach.py)."""
            T0 = arm.raw_from_ee_in_cam(T_hand @ inv_align)
            T0[2, 3] = max(T0[2, 3], arm.safe_z_min if arm.safe_z_min is not None else -np.inf)
            rng, best = np.random.default_rng(0), None
            for seed in SEEDS:
                cand = world.ik(T0, np.array(seed), max_iters=300, restarts=20, rng=rng)
                if best is None or (cand[1], -cand[2][0]) > (best[1], -best[2][0]):
                    best = cand
                if cand[1] and not world.posture_collisions(cand[0])["table"]:
                    return cand
            return best

        # Start where the arm can first follow the hand. A take can open with the hand outside
        # the arm's reach (coming in from the far side, or still hanging at the wearer's side);
        # started there, the arm settles in a posture from which it follows nothing, and the
        # replay fails for that reason alone. Frames before the start are skipped, not the
        # task: no label has closed by then (checked below).
        start, best = 0, first_posture(hands[0])
        while not best[1] and start + START_STEP < len(hands) and not grasp[start + START_STEP]:
            start += START_STEP
            best = first_posture(hands[start])
        if not best[1] or any(grasp[:start]):
            start, best = 0, first_posture(hands[0])         # nothing better: as before
        hands, grasp, records = hands[start:], grasp[start:], records[start:]
        arm.start_q = best[0]
        world.reset(q_arm=arm.start_q)
        perception = SimPerception(world, cfg["perception"], T_align_draw)
        log = EpisodeLog(world, arm, perception, cfg, video_path)
        log.arm_ready()

        objs = cfg["sim"]["objects"]

        def centre(key):                                      # an object's geometric center, base frame
            T = world.object_pose(key)
            return T[:3, 3] + T[:3, :3] @ np.array([0.0, 0.0, shape_of(objs[key]).height / 2.0])

        # the video's third pane: the take's own training image for the frame being replayed
        images = _training_images(session, side)[start:] if video_path else []
        log.third_pane = "the take (training image)"
        events, prev = [], False

        # --retarget: each move is aimed at where its target IS in the simulation, as a policy
        # reading the object tokens would aim it. When a move's grasp closes on its object,
        # its target's displacement since the start is compared in the two worlds -- in the
        # simulation (where the arm really left it) and in the record (where the take says it
        # is) -- and the hand path is shifted by the horizontal difference: ramped in over the
        # carry, held at the release, ramped out again on the way to the next object.
        closures = _closures(grasp)
        R_b2c = world.T_cam_in_base[:3, :3].T
        sim0 = {k: centre(k) for k in objs} if retarget else {}
        shifts, k_next = [], 0                 # (close frame, open frame, shift in cam0, next closure or None)

        def shift_at(n):
            cur = None
            for entry in shifts:
                if n >= entry[0]:
                    cur = entry
            if cur is None:
                return np.zeros(3)
            c, o, s, nxt = cur
            if n < o:
                return s * (n - c) / max(1, o - c)
            return s if nxt is None else s * max(0.0, 1.0 - (n - o) / max(1, nxt - o))

        # --center-holds: the gripper follows the held object, not the fingers. A person pinches
        # an object wherever the fingertips meet it, often a centimeter or two from its center;
        # a gripper closing where the fingertips closed holds the object off-center, and the
        # recorded hand path then sets it down off its target by about as much. With this option
        # the tool point is moved, horizontally, onto the held object's center, which travels with
        # the hand from the grasp to the release; the move is ramped in over the center_ramp
        # frames before the grasp and out over those after the release. An object's record is the
        # centroid of keypoints on its visible outline, not its center (a cube standing behind
        # the block shows only its upper part); the rebuilt scene puts each body where that
        # centroid is seen, so the record's offset from the body's center at the start is the
        # take's bias, and it is taken off. A hold whose pinch is over center_max_m from the
        # center is off the object, its record wrong: it is left as recorded. Measured on the 41
        # task-2 takes, this alone does not help (7 cubes on the block, 8 as
        # recorded): the open jaws knock the cube on the person's low approach, before the grasp.
        center = np.zeros((len(hands), 3))
        center_info = []
        if center_holds:
            R_c2b = world.T_cam_in_base[:3, :3]
            t_cb = world.T_cam_in_base[:3, 3]
            bias = {k: records[0][k] - R_c2b.T @ (centre(k) - t_cb) for k in objs if k in records[0]}
            for i, (c, o) in enumerate(closures[:len(cfg["task"]["steps"])]):
                key = cfg["task"]["steps"][i]["pick"]
                o = min(o, len(hands))

                def horizontal(n, key=key):
                    d = R_c2b @ (records[n][key] - bias[key] - hands[n][:3, 3])
                    d[2] = 0.0
                    return R_c2b.T @ d
                b_base = R_c2b @ bias[key]
                center_info.append({"pick": key, "bias_cm": (100 * b_base).round(2).tolist(),
                                    "offset_at_grasp_cm": round(100 * float(np.linalg.norm(horizontal(c))), 2)})
                if np.linalg.norm(horizontal(c)) > center_max_m:
                    center_info[-1]["left_as_recorded"] = True
                    continue
                for n in range(c, o):
                    center[n] = horizontal(n)
                for n in range(max(0, c - center_ramp), c):
                    center[n] = horizontal(c) * (n - (c - center_ramp)) / center_ramp
                for n in range(o, min(o + center_ramp, len(hands))):
                    center[n] = horizontal(o - 1) * (1.0 - (n - o) / center_ramp)

        for n, (T_hand, g) in enumerate(zip(hands, grasp)):
            if center_holds:
                T_hand = T_hand.copy()
                T_hand[:3, 3] += center[n]
            if retarget and k_next < len(cfg["task"]["steps"]) and any(c == n for c, _ in closures):
                step = cfg["task"]["steps"][k_next]
                tool = world.tcp_pose()[:3, 3]
                if min(objs, key=lambda k: float(np.linalg.norm(centre(k) - tool))) == step["pick"]:
                    tgt = step["onto"]
                    d_sim = centre(tgt) - sim0[tgt]
                    d_rec = world.T_cam_in_base[:3, :3] @ (records[n][tgt] - records[0][tgt])
                    s_base = np.array([d_sim[0] - d_rec[0], d_sim[1] - d_rec[1], 0.0])
                    o = next(oo for cc, oo in closures if cc == n)
                    nxt = next((cc for cc, _ in closures if cc >= o), None)
                    shifts.append((n, o, R_b2c @ s_base, nxt))
                    events.append({"retarget": step["pick"] + " onto " + tgt, "frame": n,
                                   "shift_cm": (100 * s_base).tolist()})
                    k_next += 1
            if retarget and shifts:
                T_hand = T_hand.copy()
                T_hand[:3, 3] += shift_at(n)
            if n < len(images):
                img = cv2.imread(images[n])
                if img is not None:
                    log._last_clean = cv2.resize(img, (world.w, world.h))
            if bool(g) != prev:                               # the label changes: where is the tool, really?
                tool = world.tcp_pose()[:3, 3]
                near = min(objs, key=lambda k: float(np.linalg.norm(centre(k) - tool)))
                d = tool - centre(near)
                events.append({"closes": bool(g), "t": world.time, "nearest": near,
                               # where every move's object is relative to its target at this moment
                               "moves": [{"pick": s["pick"], "onto": s["onto"], "offset_xy": p["offset_xy"], "gap": p["gap"]}
                                         for s, p in zip(cfg["task"]["steps"], log._placements())],
                               "tool_minus_centre": d.tolist(), "tool_height": float(tool[2] - world.z_table),
                               "target_minus_centre": (arm.raw_from_ee_in_cam(T_hand @ inv_align)[:3, 3] - centre(near)).tolist()})
                prev = bool(g)
            arm.set_gripper(1.0 if g else 0.0)
            arm.move_ee_in_cam(T_hand @ inv_align, duration=frame_time)
            world.advance(frame_time)
        world.advance(hold_s)
        log.on_end()
        arm.set_gripper(0.0, blocking=True)                   # the control loop's clean-up
        arm.go_home(blocking=True)
        out = log.finish({"done": False, "iters": len(hands), "done_prob": 0.0})
        out.update({"layout": layout["source"], "events": events, "n_frames": int(len(hands)), "center_holds": center_info,
                    "first_pose_reachable": bool(best[1]), "frames_skipped_at_start": int(start),
                    "layout_last_shift_mm": 1000.0 * float(layout.get("refine_last_shift_m", 0.0)),
                    "objects_yaw_deg": {k: float(np.degrees(v.get("yaw", 0.0))) for k, v in layout["objects"].items()}})
        return out
    finally:
        world.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--sessions", nargs="+", required=True)
    ap.add_argument("--frame-time", type=float, default=0.1, help="simulated seconds per recorded frame")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="replay")
    ap.add_argument("--retarget", action="store_true",
                    help="aim each move at where its target is in the simulation, as a policy reading the "
                         "object tokens would (see replay())")
    ap.add_argument("--center-holds", action="store_true",
                    help="during each hold, put the tool point on the held object's center (its record "
                         "less the take's bias) instead of the pinch point (see replay())")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.cfg))
    if "task" not in cfg:
        print("replay needs a scene described by sim.objects and a task given as steps")
        return 2
    for kv in args.set:
        key, val = kv.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = yaml.safe_load(val)
    if args.out:
        os.makedirs(args.out, exist_ok=True)

    rows = []
    for n, s in enumerate(args.sessions):
        name = os.path.basename(s.rstrip("/")).replace("mps_", "").replace("_vrs", "")
        t0 = time.time()
        r = replay(cfg, s, args.frame_time,
                   os.path.join(args.out, f"{args.tag}_{name}.mp4") if (args.video and args.out) else None,
                   retarget=args.retarget, center_holds=args.center_holds)
        r["wall_seconds"] = time.time() - t0
        rows.append(r)
        print(f"[{n + 1}/{len(args.sessions)}] {name}: steps placed {r['steps_placed']}/{r['n_task_steps']} | "
              f"{r['n_frames']} frames, ik_fail={r['ik_failures']} z_clamp={r['z_clamps']} "
              f"first pose reachable={int(r['first_pose_reachable'])}"
              + (f" after skipping {r['frames_skipped_at_start']}" if r.get("frames_skipped_at_start") else "")
              + f" ({r['wall_seconds']:.0f}s)")
        for st in r["task_steps"]:
            f = st["final"]
            print(f"      {st['pick']} -> {st['onto']}: grasped={int(st['grasped'])} placed={int(st['placed'])} "
                  f"(level={int(f['level'])} at_height={int(f['at_height'])} inside={int(f['inside'])}) lift {100 * st['max_lift_m']:.1f} cm, "
                  f"ends {100 * f['offset_xy'][0]:+.1f}, {100 * f['offset_xy'][1]:+.1f} cm from the target's center, "
                  f"{1000 * f['gap']:+.0f} mm above its surface, tilted {f['tilt_deg']:.0f} deg")
        for e in r["events"]:
            if "retarget" in e:
                s = e["shift_cm"]
                print(f"      frame {e['frame']}: {e['retarget']} -- target is {s[0]:+.1f}, {s[1]:+.1f} cm from where "
                      f"the record has it; the hand path is shifted by that")
                continue
            d, c = e["tool_minus_centre"], e["target_minus_centre"]
            print(f"      t={e['t']:5.1f}s gripper {'closes' if e['closes'] else 'opens '} near {e['nearest']}: tool point "
                  f"{100 * d[0]:+5.1f} {100 * d[1]:+5.1f} {100 * d[2]:+5.1f} cm from its center (asked: "
                  f"{100 * c[0]:+5.1f} {100 * c[1]:+5.1f} {100 * c[2]:+5.1f}), {100 * e['tool_height']:.1f} cm above the table")
            if not e["closes"]:                               # letting go: how far is the object from where it should rest?
                m = next((m for m in e.get("moves", []) if m["pick"] == e["nearest"]), None)
                if m is not None:
                    print(f"             it lets go of {m['pick']} {100 * m['offset_xy'][0]:+.1f}, {100 * m['offset_xy'][1]:+.1f} cm "
                          f"from the center of {m['onto']}, {1000 * m['gap']:+.0f} mm above its surface")
        sys.stdout.flush()
    n_ok = sum(r["placed"] for r in rows)
    print(f"\n== {args.tag}: {len(rows)} demonstrations replayed | every step placed in {n_ok} | "
          f"single steps placed {sum(r['steps_placed'] for r in rows)}/{sum(r['n_task_steps'] for r in rows)}")
    if args.out:
        for r in rows:
            r.pop("steps", None)
        json.dump({"summary": {"tag": args.tag, "n": len(rows), "placed": n_ok, "overrides": args.set,
                               "frame_time": args.frame_time}, "replays": rows},
                  open(os.path.join(args.out, f"{args.tag}.json"), "w"))
        print(f"wrote {os.path.join(args.out, args.tag + '.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
