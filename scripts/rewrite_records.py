# -*- coding: utf-8 -*-
"""
Rewrite task-2 training records for a gripper (VREgo): copies of each session's
preprocess/all_data/*/training_data.json in which the hand (entities.hands.<side>.T_hand_to_world)
follows a path a parallel gripper can take. The images are not rewritten: the copies' image paths
still point at the original images, so the original sessions must stay where they are.

    python scripts/rewrite_records.py --sessions data/bulk/cube_stack/pico --out data/rewritten/cube_stack/pico

A person pinches an object wherever the fingertips meet it, often a centimeter or two from its
center, comes in low from the side and pauses before letting go. A gripper that closes where the
fingertips closed holds the object off-center; one that follows the fingers' low approach sweeps
its jaws, which reach below the pinch point, into the object first; and a policy that sees no
velocity re-plans a still chunk start forever. So, in this order:

  centered    during each hold the hand is moved horizontally onto the held object's center (the
             record travels with the hand from the grasp to the release), ramped in over
             --ramp frames before the grasp and out over --ramp frames after the release. The
             object's center is its record (the centroid of outline keypoints) less the take's
             bias: record minus the center of the body the rebuilt scene puts there (the
             simulator's view of the take, cfg/sim/cube_stack.yaml). A hold whose pinch is over
             --max-offset from that center is off the object and left as recorded.
  transit    outside holds the hand is kept --transit-clear above every object within
             --transit-r of it horizontally, the clearance fading to none at --transit-ramp.
  waypoint   in the last --pregrasp-frames frames before each grasp the hand first moves to
             --pregrasp above the grasp point, then straight down; after each release it goes
             straight up by --pregrasp, then back onto its path.
  rate       outside holds, the lift is raised where needed so that it changes by at most
             --max-dz per frame (it is never lowered).
  warp       a minimum-progress time warp, last: a frame is kept only if the rewritten hand is
             at least --min-step from the hand of the last frame kept, or within
             --keep-near-grip frames of a change of the grasp label, or the take is marked
             finished there. The frames kept are renumbered consecutively (the trainer finds a
             frame's future by folder number), so no target chunk holds still and then moves.

The defaults are the records VREgo's task-2 policy was trained on (cfg/training/cube_stack/
rewritten/pico40.yaml): replayed through the simulated gripper, records with the first three
changes complete both moves in 20 of the 41 takes instead of 8; 74 % of the frames remain after
the warp.

The bias needs the simulator (run this in the container); --bias-json reads it from a file
instead (--write-bias writes it).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def holds(grasp):
    out, start = [], None
    for n, g in enumerate(list(grasp) + [False]):
        if g and start is None:
            start = n
        if not g and start is not None:
            out.append((start, n))
            start = None
    return out


def transit_need(objs, cur, clear, r_in, r_out):
    """How far to raise the hand at `cur` to keep `clear` above the objects near it: in full within
    r_in of an object (horizontally), fading to nothing at r_out (a step at r_in if r_out <= r_in)."""
    need = 0.0
    for ob in objs.values():
        p = np.array(ob["T_obj_to_world"], float)[:3, 3]
        r = float(np.linalg.norm(p[:2] - cur[:2]))
        if r_out > r_in:
            s = float(np.clip((r_out - r) / (r_out - r_in), 0.0, 1.0))
            s = s * s * (3.0 - 2.0 * s)
        else:
            s = 1.0 if r < r_in else 0.0
        need = max(need, s * (p[2] + clear - cur[2]))
    return need


def scene_bias(session: str, cfg: dict, side: str = "right") -> dict:
    """{object key: record minus the rebuilt scene's body center, world frame} at the first frame
    with the hand tracked. Rebuilds the take's scene as sim/replay_demo.py does."""
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    from sim import layouts as L
    from sim.objects import shape_of
    from sim.world import SimWorld

    objs = cfg["sim"]["objects"]
    files = sorted(glob.glob(os.path.join(session, "preprocess", "all_data", "*", "training_data.json")))
    first = next(json.load(open(f)) for f in files if json.load(open(f))["entities"]["hands"].get(side) is not None)
    c2w0 = np.array(first["metadata"]["world_transforms"]["cam0"], dtype=np.float64)
    w2c0 = np.linalg.inv(c2w0)
    world = SimWorld(cfg, L.layout_from_demo(L.load_demo_meta(session), cfg))
    try:
        T_cb = world.T_cam_in_base
        b = {}
        for k in objs:
            if k not in first["entities"]["objects"]:
                continue
            T = world.object_pose(k)
            c_base = T[:3, 3] + T[:3, :3] @ np.array([0.0, 0.0, shape_of(objs[k]).height / 2.0])
            c_cam = np.linalg.inv(T_cb) @ np.r_[c_base, 1.0]
            rec_cam = (w2c0 @ np.array(first["entities"]["objects"][k]["T_obj_to_world"], dtype=np.float64))[:3, 3]
            bias_world = c2w0[:3, :3] @ (rec_cam - c_cam[:3])
            b[k] = bias_world.tolist()
        return b
    finally:
        world.close()


def rewrite(sess: str, out_root: str, bias: dict, a) -> str:
    """Write the rewritten copy of one session under out_root; returns a one-line report."""
    files = sorted(glob.glob(os.path.join(sess, "preprocess", "all_data", "*", "training_data.json")))
    name = os.path.basename(sess)
    bias = {k: np.array(v) for k, v in bias.items()}
    docs = [json.load(open(f)) for f in files]
    hand_ok = [d["entities"]["hands"].get(a.side) is not None for d in docs]
    T = [np.array(d["entities"]["hands"][a.side]["T_hand_to_world"], float) if ok else None
         for d, ok in zip(docs, hand_ok)]
    grasp = [bool(ok and float(d["entities"]["hands"][a.side]["grasp"]) > 0.5) for d, ok in zip(docs, hand_ok)]
    shift = np.zeros((len(docs), 3))
    report = []
    hs = holds(grasp)

    # centered holds
    for c, o in hs:
        objs = docs[c]["entities"]["objects"]
        key = min(objs, key=lambda k: np.linalg.norm(np.array(objs[k]["T_obj_to_world"])[:2, 3] - T[c][:2, 3]))
        b = bias.get(key, np.zeros(3))

        def horizontal(n):
            p = np.array(docs[n]["entities"]["objects"][key]["T_obj_to_world"], float)[:3, 3] - b
            d = p - T[n][:3, 3]
            d[2] = 0.0
            return d
        if np.linalg.norm(horizontal(c)) > a.max_offset / 100.0:
            report.append(f"{key} {c}-{o}: {100 * np.linalg.norm(horizontal(c)):.1f} cm, left as recorded")
            continue
        for n in range(c, o):
            shift[n] = horizontal(n)
        for n in range(max(0, c - a.ramp), c):
            shift[n] = horizontal(c) * (n - (c - a.ramp)) / a.ramp
        for n in range(o, min(o + a.ramp, len(docs))):
            shift[n] = horizontal(o - 1) * (1.0 - (n - o) / a.ramp)
        report.append(f"{key} {c}-{o}: {100 * np.linalg.norm(horizontal(c)):.1f} cm")
    P = [None if t is None else t[:3, 3] + s for t, s in zip(T, shift)]
    lift = np.zeros(len(docs))
    held = np.zeros(len(docs), bool)
    for c, o in hs:
        held[c:o] = True

    # transit clearance, before the waypoint windows are built, so that they start and end on it
    if a.transit_clear > 0:
        raised = 0
        for n in range(len(docs)):
            if held[n] or P[n] is None:
                continue
            need = transit_need(docs[n]["entities"]["objects"], P[n] + np.array([0.0, 0.0, lift[n]]),
                                a.transit_clear, a.transit_r, a.transit_ramp)
            if need > 0:
                lift[n] += need
                raised += 1
        report.append(f"transit raised in {raised} frames")

    # pre-grasp waypoints and straight-up releases. Orientations stay the recorded ones.
    if a.pregrasp > 0:
        N, H = a.pregrasp_frames, a.pregrasp
        Q = [None if p is None else p + np.array([0.0, 0.0, l]) for p, l in zip(P, lift)]
        for c, o in hs:
            if Q[c] is None:
                continue
            g = Q[c]
            s0 = max(0, c - N)
            if Q[s0] is not None:
                start = Q[s0].copy()
                for n in range(s0, c):
                    if Q[n] is None:
                        continue
                    u = (n - s0) / max(1, c - s0)
                    if u < 0.5:                         # over to above the grasp point
                        w = u / 0.5
                        xy = (1 - w) * start[:2] + w * g[:2]
                        z = max((1 - w) * start[2] + w * (g[2] + H), g[2] + H * min(1.0, 2 * w))
                    else:                               # straight down
                        w = (u - 0.5) / 0.5
                        xy = g[:2]
                        z = (1 - w) * (g[2] + H) + w * g[2]
                    lift[n] += z - Q[n][2]
                    shift[n][:2] += xy - Q[n][:2]
            r = Q[o - 1]
            e = min(len(docs), o + N)
            if r is not None:
                for n in range(o, e):
                    if Q[n] is None:
                        continue
                    u = (n - o) / max(1, e - o)
                    if u < 0.5:                         # straight up
                        w = u / 0.5
                        xy, z = r[:2], r[2] + H * w
                    else:                               # back onto the recorded path
                        w = (u - 0.5) / 0.5
                        xy = (1 - w) * r[:2] + w * Q[n][:2]
                        z = (1 - w) * (r[2] + H) + w * max(Q[n][2], r[2] + H * (1 - w))
                    lift[n] += z - Q[n][2]
                    shift[n][:2] += xy - Q[n][:2]
        report.append(f"pre-grasp waypoints {N} frames, {100 * H:.0f} cm")

    # rate limit: an upper envelope of the lift with slopes of at most max_dz per frame, holds fixed
    if a.max_dz > 0:
        before = lift.copy()
        for n in range(1, len(lift)):
            if not held[n]:
                lift[n] = max(lift[n], lift[n - 1] - a.max_dz)
        for n in range(len(lift) - 2, -1, -1):
            if not held[n]:
                lift[n] = max(lift[n], lift[n + 1] - a.max_dz)
        report.append(f"rate limit raised {int((lift - before > 0.002).sum())} frames, "
                      f"by up to {100 * (lift - before).max():.1f} cm")

    # minimum-progress time warp
    keep = [True] * len(docs)
    if a.min_step > 0:
        g = [ok and float(d["entities"]["hands"][a.side]["grasp"]) > 0.5 for d, ok in zip(docs, hand_ok)]
        near = np.zeros(len(docs), bool)
        for n in range(len(g) - 1):
            if g[n] != g[n + 1]:
                near[max(0, n + 1 - a.keep_near_grip):n + 1 + a.keep_near_grip] = True
        pos = [T[n][:3, 3] + shift[n] + np.array([0.0, 0.0, lift[n]]) if hand_ok[n] else None for n in range(len(docs))]
        last = None
        for n in range(len(docs)):
            fin = float(docs[n]["metadata"].get("is_finished", 0.0)) > 0
            if pos[n] is not None and not near[n] and not fin and last is not None \
                    and np.linalg.norm(pos[n] - pos[last]) < a.min_step:
                keep[n] = False
            elif pos[n] is not None:
                last = n
        report.append(f"time warp kept {sum(keep)} of {len(keep)} frames")

    first = int(os.path.basename(os.path.dirname(files[0])))
    dst = os.path.join(out_root, name)
    os.makedirs(os.path.join(dst, "preprocess"), exist_ok=True)
    shutil.copy2(os.path.join(sess, "preprocess", "camtriangulator_results.json"),
                 os.path.join(dst, "preprocess", "camtriangulator_results.json"))
    rank = 0
    for f, d, ok, s, l, kp in zip(files, docs, hand_ok, shift, lift, keep):
        if not kp:
            continue
        if ok and (np.any(s) or l != 0):
            Tn = np.array(d["entities"]["hands"][a.side]["T_hand_to_world"], float)
            Tn[:3, 3] += s
            Tn[2, 3] += l
            d["entities"]["hands"][a.side]["T_hand_to_world"] = Tn.tolist()
        rel = os.path.relpath(f, sess)
        if a.min_step > 0:
            rel = os.path.join("preprocess", "all_data", f"{first + rank:05d}", os.path.basename(f))
        rank += 1
        os.makedirs(os.path.dirname(os.path.join(dst, rel)), exist_ok=True)
        with open(os.path.join(dst, rel), "w") as fh:
            json.dump(d, fh)
    return f"{name} | " + "; ".join(report)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", required=True, help="the task's sessions, e.g. data/bulk/cube_stack/pico")
    ap.add_argument("--out", required=True, help="where the rewritten copies go, e.g. data/rewritten/cube_stack/pico")
    ap.add_argument("--cfg", default="cfg/sim/cube_stack.yaml", help="the simulator config the bias is measured with")
    ap.add_argument("--bias-json", default=None, help="read each take's bias from this file instead of measuring it")
    ap.add_argument("--write-bias", default=None, help="write the biases measured to this file")
    ap.add_argument("--side", default="right")
    ap.add_argument("--ramp", type=int, default=15, help="frames over which the centering fades in and out")
    ap.add_argument("--max-offset", type=float, default=3.0, help="cm: a pinch further from the center is left as recorded")
    ap.add_argument("--transit-clear", type=float, default=0.06, help="m above an object's record, outside holds (0: none)")
    ap.add_argument("--transit-r", type=float, default=0.10, help="m: within this, the clearance in full")
    ap.add_argument("--transit-ramp", type=float, default=0.14, help="m: the clearance fades to none here")
    ap.add_argument("--pregrasp", type=float, default=0.06, help="m: height of the pre-grasp waypoint (0: none)")
    ap.add_argument("--pregrasp-frames", type=int, default=30)
    ap.add_argument("--max-dz", type=float, default=0.005, help="m per frame: rate limit on the lift outside holds (0: none)")
    ap.add_argument("--min-step", type=float, default=0.0015, help="m: time warp, least hand travel per frame kept (0: none)")
    ap.add_argument("--keep-near-grip", type=int, default=3, help="frames kept either side of a grasp-label change")
    a = ap.parse_args()

    sessions = [s for s in sorted(glob.glob(os.path.join(a.sessions, "*")))
                if glob.glob(os.path.join(s, "preprocess", "all_data", "*", "training_data.json"))]
    if not sessions:
        ap.error(f"no preprocessed sessions under {a.sessions}")
    if a.bias_json:
        biases = json.load(open(a.bias_json))
    else:
        import yaml
        cfg = yaml.safe_load(open(a.cfg))
        biases = {}
        for s in sessions:
            biases[os.path.basename(s)] = scene_bias(s, cfg, a.side)
            print(os.path.basename(s), "bias cm",
                  {k: [round(100 * x, 1) for x in v] for k, v in biases[os.path.basename(s)].items()}, flush=True)
        if a.write_bias:
            os.makedirs(os.path.dirname(os.path.abspath(a.write_bias)), exist_ok=True)
            json.dump(biases, open(a.write_bias, "w"), indent=1)
    for s in sessions:
        print(rewrite(s, a.out, biases.get(os.path.basename(s), {}), a), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
