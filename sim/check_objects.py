# -*- coding: utf-8 -*-
"""
Can the simulated gripper do the task at all, and how much placement error does it forgive?

No policy and no recording: a scripted pick-and-place that reads the objects' true poses. For
every step of the task (cfg["task"]["steps"]) the open gripper comes straight down around the
object, closes, lifts, carries it over its target, lowers it until its underside is 3 mm above
the surface it should rest on, and lets go. The result is scored exactly as a policy's is
(sim/objects.py: placement).

    python -m sim.check_objects --cfg cfg/sim/cube_tray.yaml
    python -m sim.check_objects --cfg cfg/sim/cube_stack.yaml --offsets-cm 0 1 1.5 2 2.5 3
    python -m sim.check_objects --cfg ... --layout demo:0 --demo-root data/cube_stack/pico --video --out /outputs/sim_cube_stack

--offsets-cm repeats the whole sequence with the LAST step set down that far off its target's
center (along the target's x axis, and once more along its diagonal), which measures the room
the task leaves: how far off a cube can be put on a block's studs and stay there.

This is the check to run after changing an object, the gripper's tool point or the table
friction: if the scripted sequence fails, no policy result in that scene means anything.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

import numpy as np
import yaml

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "inference")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sim import layouts as L                                  # noqa: E402
from sim.arm import SimArm                                    # noqa: E402
from sim.check_reach import SEEDS                             # noqa: E402
from sim.objects import shape_of                              # noqa: E402
from sim.perception import SimPerception                      # noqa: E402
from sim.run_sim import EpisodeLog                           # noqa: E402
from sim.world import SimWorld                                # noqa: E402

PAD_FROM_FLANGE = 0.148          # center of the gripper's pads ahead of the flange, m (Menagerie wxai)


def _rot(heading: float, pitch: float) -> np.ndarray:
    """Raw tool frame (x approach, y left finger, z up at rest): heading about the vertical,
    then pitched down."""
    ch, sh, cp, sp = np.cos(heading), np.sin(heading), np.cos(pitch), np.sin(pitch)
    return np.array([[ch, -sh, 0.0], [sh, ch, 0.0], [0.0, 0.0, 1.0]]) @ np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])


class Script:
    def __init__(self, cfg: dict, layout: dict, video_path: str = None, pitch_deg: float = 45.0):
        self.cfg = cfg
        self.world = SimWorld(cfg, layout)
        self.arm = SimArm(self.world, cfg["robot"])
        self.R = _rot(0.0, np.radians(pitch_deg))
        self.pad_ahead = PAD_FROM_FLANGE - float(cfg["robot"]["t_flange_tool"])
        self.objs = cfg["sim"]["objects"]
        self.q = None
        self.log = EpisodeLog(self.world, self.arm, SimPerception(self.world, cfg["perception"],
                               np.array(cfg["robot"]["T_align"], dtype=np.float64)), cfg, video_path)

    def tool_pose(self, pads_at: np.ndarray) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.R
        T[:3, 3] = np.asarray(pads_at, dtype=np.float64) - self.pad_ahead * self.R[:, 0]
        return T

    def goto(self, pads_at: np.ndarray, seconds: float) -> bool:
        """Move the pads' center in a straight line to `pads_at` (base frame)."""
        w = self.world
        start = w.tcp_pose()[:3, 3] + self.pad_ahead * self.R[:, 0] if self.q is not None else np.asarray(pads_at)
        n = max(1, int(round(seconds / 0.1)))
        ok_all = True
        for i in range(1, n + 1):
            T = self.tool_pose(start + (np.asarray(pads_at) - start) * i / n)
            q, ok, _ = w.ik(T, self.q)
            ok_all &= bool(ok)
            self.q = q
            w.set_arm_target(q, seconds / n)
            w.advance(seconds / n)
        return ok_all

    def start_at(self, pads_at: np.ndarray) -> bool:
        w, rng, best = self.world, np.random.default_rng(0), None
        for seed in SEEDS:
            cand = w.ik(self.tool_pose(pads_at), np.array(seed), max_iters=300, restarts=20, rng=rng)
            if cand[1] and not w.posture_collisions(cand[0])["table"]:
                best = cand
                break
            if best is None or cand[2][0] < best[2][0]:
                best = cand
        self.q = best[0]
        self.arm.start_q = self.q
        w.reset(q_arm=self.q)
        self.log.arm_ready()
        return bool(best[1])

    def centre(self, key: str) -> np.ndarray:
        T = self.world.object_pose(key)
        return T[:3, 3] + T[:3, :3] @ np.array([0.0, 0.0, shape_of(self.objs[key]).height / 2.0])

    def run(self, last_offset=(0.0, 0.0)) -> dict:
        w, z0 = self.world, self.world.z_table
        steps = self.cfg["task"]["steps"]
        first = self.centre(steps[0]["pick"])
        reach_ok = self.start_at(np.array([first[0], first[1], z0 + 0.16]))
        for n, st in enumerate(steps):
            pick, onto = st["pick"], st["onto"]
            shp = shape_of(self.objs[pick])
            c = self.centre(pick)
            grip_z = z0 + 0.6 * shp.height                      # pads on the upper half of the object
            self.arm.set_gripper(0.0)
            reach_ok &= self.goto(np.array([c[0], c[1], z0 + 0.16]), 2.0)
            reach_ok &= self.goto(np.array([c[0], c[1], grip_z]), 2.0)
            w.advance(0.3)
            self.arm.set_gripper(1.0)
            w.advance(1.0)
            reach_ok &= self.goto(np.array([c[0], c[1], z0 + 0.18]), 2.0)
            # where the object now sits in the grasp, and where its underside has to go
            under = w.object_pose(pick)[:3, 3]                  # origin = center of the underside
            pads = w.tcp_pose()[:3, 3] + self.pad_ahead * self.R[:, 0]
            T_on = w.object_pose(onto)
            sup = shape_of(self.objs[onto]).support
            off = np.asarray(last_offset if n == len(steps) - 1 else (0.0, 0.0), dtype=np.float64)
            goal = (T_on @ np.array([off[0], off[1], sup.z + 0.003, 1.0]))[:3]
            reach_ok &= self.goto(pads + np.array([goal[0] - under[0], goal[1] - under[1], 0.0]), 3.0)
            under = w.object_pose(pick)[:3, 3]                  # carried objects swing a little: measure again
            pads = w.tcp_pose()[:3, 3] + self.pad_ahead * self.R[:, 0]
            reach_ok &= self.goto(pads + (goal - under), 2.0)
            w.advance(0.5)
            self.arm.set_gripper(0.0)
            w.advance(1.0)
            pads = w.tcp_pose()[:3, 3] + self.pad_ahead * self.R[:, 0]
            reach_ok &= self.goto(pads + np.array([0.0, 0.0, 0.12]), 2.0)
        self.log.on_end()
        self.arm.go_home(blocking=True)
        out = self.log.finish({"done": False, "iters": 0, "done_prob": 0.0})
        out["reachable"] = bool(reach_ok)
        out.pop("steps", None)
        return out

    def close(self) -> None:
        self.world.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--layout", default="nominal", help="nominal | demo:N")
    ap.add_argument("--demo-root", default=None)
    ap.add_argument("--offsets-cm", type=float, nargs="*", default=[0.0])
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="scripted")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.cfg))
    for kv in args.set:
        key, val = kv.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = yaml.safe_load(val)
    if args.layout == "nominal":
        layout = L.nominal_layout(cfg)
    else:
        metas = L.find_demo_metas(args.demo_root)
        want = f"_{int(args.layout.split(':', 1)[1]):03d}_"
        layout = L.layout_from_demo(L.load_demo_meta(next(m for m in metas if want in m)), cfg)
    if args.out:
        os.makedirs(args.out, exist_ok=True)

    last = cfg["task"]["steps"][-1]
    print(f"layout {layout['source']} | last step {last['pick']} -> {last['onto']} set down off-center by the amounts below")
    rows = []
    cases = [(d, "x") for d in args.offsets_cm] + [(d, "diagonal") for d in args.offsets_cm if d > 0]
    for d, direction in cases:
        off = (d / 100.0, 0.0) if direction == "x" else (d / 100.0 / np.sqrt(2.0), d / 100.0 / np.sqrt(2.0))
        video = os.path.join(args.out, f"{args.tag}_{d:.1f}cm_{direction}.mp4") if (args.video and args.out) else None
        s = Script(copy.deepcopy(cfg), layout, video)
        try:
            r = s.run(off)
        finally:
            s.close()
        r.update({"offset_cm": d, "direction": direction})
        rows.append(r)
        per_step = " | ".join(
            f"{t['pick']}->{t['onto']}: grasped={int(t['grasped'])} placed={int(t['placed'])} "
            f"ends ({100 * t['final']['offset_xy'][0]:+.1f},{100 * t['final']['offset_xy'][1]:+.1f}) cm, "
            f"{1000 * t['final']['gap']:+.0f} mm, tilt {t['final']['tilt_deg']:.0f} deg" for t in r["task_steps"])
        print(f"   {d:4.1f} cm along {direction:8s}: steps placed {r['steps_placed']}/{r['n_task_steps']} "
              f"(every pose reachable: {int(r['reachable'])}) | {per_step}", flush=True)
    if args.out:
        json.dump({"layout": layout["source"], "runs": rows}, open(os.path.join(args.out, f"{args.tag}.json"), "w"))
    return 0 if all(r["placed"] for r in rows if r["offset_cm"] == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
