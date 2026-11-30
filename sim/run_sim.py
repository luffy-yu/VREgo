# -*- coding: utf-8 -*-
"""
Closed-loop policy episodes in simulation.

    python -m sim.run_sim --cfg cfg/sim/cube_tray.yaml --set policy.ckpt=./runs/cube_tray/bulk/pico40/latest.pt \
        --layout sheet:cfg/layouts/cube_tray_shared.csv --out /outputs/sim_cube_tray_pico --tag pico40_shared
    python -m sim.run_sim --cfg cfg/sim/cube_tray.yaml --layout demo:all --demo-root ./data/bulk/cube_tray/pico
    python -m sim.run_sim --cfg cfg/sim/cube_stack.yaml --layout sheet:cfg/layouts/cube_stack_shared.csv \
        --rules --seed 0            # task 2 with VREgo's execution rules (sim/execution_rules.py)

What runs is inference/control_loop.py's loop (run_loop) with inference/policy.py and
inference/controller.py, exactly as they would run on a robot. Only the three interface
implementations are simulated (sim/camera.py, sim/arm.py, sim/perception.py), and the
controller's time.sleep is replaced by stepping physics.

Layouts (sim/layouts.py)
    demo:N     the camera/object geometry of recorded take N (N = 0 is the held-out one)
    demo:all   every take that has a camtriangulator_results.json under --demo-root
    nominal    the numbers in the config file
    sheet:CSV  every layout of a layout sheet, e.g. the 100 shared layouts that no take recorded
               (cfg/layouts/cube_tray_shared.csv), the camera where this device's takes put it
               (sim.layout.sheet_camera, written once per device by python -m sim.sheet_camera)

Scoring, per episode (the task is a list of moves, cfg task.steps)
    grasped          every picked object left where it stood while the gripper was commanded closed
    placed           after the loop ends and the arm has retreated: every object rests on its target
    released_by_policy   ... and it was the POLICY that opened the gripper there (the loop's
                         clean-up also opens the gripper, which would drop an object held above
                         its target and count as "placed")
    done             the policy's done head ended the episode (vs running out of iterations)

--rules executes the policy's output with VREgo's rules for a two-move task (sim/execution_rules.py);
--seed draws the policy's fixed noise tensor, so a seed is a different deterministic policy.
"""
from __future__ import annotations

import argparse
import copy
import functools
import json
import os
import sys
import time
import traceback
from typing import Dict, List, Optional

import cv2
import numpy as np
import yaml

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "inference")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from controller import TrajectoryController                   # noqa: E402  (inference/)
from policy import ICTPolicy                                  # noqa: E402
from control_loop import latch_objects, run_loop              # noqa: E402

from sim import layouts as L                                  # noqa: E402
from sim import scene as S                                    # noqa: E402
from sim.arm import SimArm, effective_T_align                 # noqa: E402
from sim.camera import SimCamera                              # noqa: E402
from sim.latching import latch_objects_datasetgen             # noqa: E402
from sim.objects import placement, shape_of                   # noqa: E402
from sim.perception import SimPerception                      # noqa: E402
from sim.world import SimWorld                                # noqa: E402

LATCH = {"datasetgen": latch_objects_datasetgen, "template": latch_objects}


# ---------------------------------------------------------------------------------------
def start_joints(world: SimWorld, cfg: dict) -> np.ndarray:
    """Joint configuration that puts the tool where the demonstrators' hands start.

    `episode.start_tool` gives that pose relative to a named object (table-frame axes: +x is
    the camera's left, +y towards the camera, +z up), with a heading about the vertical; the
    hand need not be level -- pitch_deg tips its fingers down, roll_deg turns it about its own
    length.
    """
    ep = cfg["episode"]
    st = ep["start_tool"]
    yaw = np.radians(float(st.get("yaw_deg", 0.0)))
    T = np.eye(4)
    T[:3, :3] = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    off = np.asarray(st["offset"], dtype=np.float64)
    ref = world.object_pose(st["relative_to"])[:3, 3]
    T[:3, 3] = [ref[0] + off[0], ref[1] + off[1], world.z_table + off[2]]
    p, r = np.radians(float(st.get("pitch_deg", 0.0))), np.radians(float(st.get("roll_deg", 0.0)))
    T[:3, :3] = T[:3, :3] @ np.array([[np.cos(p), 0.0, np.sin(p)], [0.0, 1.0, 0.0], [-np.sin(p), 0.0, np.cos(p)]]) \
        @ np.array([[1.0, 0.0, 0.0], [0.0, np.cos(r), -np.sin(r)], [0.0, np.sin(r), np.cos(r)]])
    # that is the pose of a level HAND; the tool is pitched relative to it (sim/arm.py)
    phi = np.radians(float(cfg["robot"].get("tool_pitch_deg", 0.0)))
    T[:3, :3] = T[:3, :3] @ np.array([[np.cos(phi), 0.0, np.sin(phi)], [0.0, 1.0, 0.0], [-np.sin(phi), 0.0, np.cos(phi)]])
    best = None
    rng = np.random.default_rng(0)
    for seed in ([0.0, 0.6, 0.6, 0.0, 0.0, 0.0], [0.0, 1.0, 1.2, 0.2, 0.0, 0.0], [0.0, 0.3, 0.3, 0.0, 0.0, 0.0]):
        cand = world.ik(T, np.array(seed), max_iters=300, restarts=20, rng=rng)
        if cand[1] and not world.posture_collisions(cand[0])["table"]:
            return cand[0]
        if best is None or cand[2][0] < best[2][0]:
            best = cand
    raise RuntimeError(f"start pose unreachable (best miss {1000 * best[2][0]:.1f} mm): {T[:3, 3]}")


class EpisodeLog:
    """Collects what happened in one episode; scores it; optionally records video.

    The task is a list of moves (cfg["task"]["steps"]): pick one object, put it on another.

    Per move
        grasped   the picked object left where it stood while the gripper was commanded closed
        placed    at the end -- after every later move, the arm withdrawn, things at rest -- it
                  rests on its target (sim/objects.py: placement)
    The episode's `grasped` / `placed` are "every move"; `steps_placed` counts them.
    """

    TOLERANCE = {"tilt_deg": 10.0, "height": 0.004, "edge": 0.002}

    def __init__(self, world: SimWorld, arm: SimArm, perception: SimPerception, cfg: dict,
                 video_path: Optional[str] = None, fps: int = 10):
        self.task_steps = cfg["task"]["steps"]
        self.tol = {**self.TOLERANCE, **(cfg["task"].get("tolerance") or {})}
        self.rest_z: Optional[Dict[str, float]] = None
        self.lift = {s["pick"]: 0.0 for s in self.task_steps}
        self.lift_closed = dict(self.lift)
        self.first_placed: List[Optional[int]] = [None] * len(self.task_steps)
        self.world, self.arm, self.perception, self.cfg = world, arm, perception, cfg
        self.steps: List[dict] = []
        self.at_exit: Optional[dict] = None
        self.video_path, self.fps = video_path, fps
        self._writer, self._next_frame_t, self._last_clean = None, 0.0, None
        world.step_hooks.append(self._on_physics_step)

    # --- physics-rate bookkeeping ---
    def _on_physics_step(self, world: SimWorld) -> None:
        if self.rest_z is None:
            return
        for k, z0 in self.rest_z.items():
            lift = float(world.object_pose(k)[2, 3] - z0)
            self.lift[k] = max(self.lift[k], lift)
            if self.arm._closed_cmd:
                self.lift_closed[k] = max(self.lift_closed[k], lift)
        self._video_tick(world)

    def _video_tick(self, world: SimWorld) -> None:
        if self.video_path and world.time >= self._next_frame_t:
            self._next_frame_t = world.time + 1.0 / self.fps
            self._write_frame()

    def _write_frame(self) -> None:
        """Three panes: an observer's side view | the head camera | the image the policy is given."""
        side = self.world.render_bgr(with_robot=True, camera=S.SIDE_CAM)
        head = self.world.render_bgr(with_robot=True)
        clean = self._last_clean.copy() if self._last_clean is not None else np.zeros_like(head)
        state = "CLOSED" if self.arm._closed_cmd else "open"
        for img, text in ((side, f"observer  t={self.world.time:5.1f}s  gripper {state}"), (head, "head camera"),
                          (clean, getattr(self, "third_pane", "policy image"))):
            cv2.putText(img, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        frame = np.hstack([side, head, clean])
        if self._writer is None:
            os.makedirs(os.path.dirname(os.path.abspath(self.video_path)), exist_ok=True)
            self._writer = cv2.VideoWriter(self.video_path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps,
                                           (frame.shape[1], frame.shape[0]))
        self._writer.write(frame)

    # --- where things are ---
    def _centre(self, key: str) -> np.ndarray:
        """Geometric center of an object in the base frame (its body's origin is its underside)."""
        T = self.world.object_pose(key)
        return T[:3, 3] + T[:3, :3] @ np.array([0.0, 0.0, shape_of(self.cfg["sim"]["objects"][key]).height / 2.0])

    def _centre_in_cam(self, key: str) -> np.ndarray:
        T = np.linalg.inv(self.world.T_cam_in_base)
        return T[:3, :3] @ self._centre(key) + T[:3, 3]

    def _truth(self) -> dict:
        """Where the simulated objects really are at this step (the policy is not told)."""
        return {"objs_true_in_cam": {k: self._centre_in_cam(k).tolist() for k in self.world.objects}}

    def _tool_table(self, T_raw_base: np.ndarray) -> list:
        """[x, y, height above the table, pitch-down deg, roll deg, heading deg] of a raw tool pose."""
        R, p = T_raw_base[:3, :3], T_raw_base[:3, 3]
        return [float(p[0]), float(p[1]), float(p[2] - self.world.z_table),
                float(np.degrees(np.arcsin(np.clip(-R[2, 0], -1, 1)))),
                float(np.degrees(np.arctan2(R[2, 1], R[2, 2]))),
                float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))]

    def _placements(self) -> List[dict]:
        objs, w = self.cfg["sim"]["objects"], self.world
        return [placement(w.object_pose(s["pick"]), objs[s["pick"]], w.object_pose(s["onto"]), objs[s["onto"]], self.tol)
                for s in self.task_steps]

    # --- loop callbacks ---
    def arm_ready(self) -> None:
        self.rest_z = {k: float(self.world.object_pose(k)[2, 3]) for k in self.lift}
        self.obj_true0 = {k: self._centre_in_cam(k) for k in self.world.objects}

    def on_step(self, info: dict) -> None:
        side = next(iter(info["hands_in_cam"]))
        self._last_clean = info["clean"].copy()
        pos, _, grasp = info["traj"][side]
        self.steps.append({
            "iter": info["iter"], "t": self.world.time,
            "hand_in_cam": np.asarray(info["hands_in_cam"][side], dtype=np.float64)[:3, 3].tolist(),
            "gripper": float(info["grippers"][side]), "done_prob": float(info["done_prob"]),
            "grasp_pred_first": float(np.asarray(grasp).reshape(-1)[0]),
            "grasp_pred_mean": float(np.asarray(grasp).reshape(-1)[: self.cfg["control"]["exec_horizon"]].mean()),
            "target_first": info["ee_targets"][side][0][:3, 3].tolist(),
            "target_last_exec": info["ee_targets"][side][self.cfg["control"]["exec_horizon"] - 1][:3, 3].tolist(),
            "target_end": info["ee_targets"][side][-1][:3, 3].tolist(),
            "objs_in_cam": {k: np.asarray(v.T_in_cam)[:3, 3].tolist() for k, v in info["objs"].items()},
            **self._truth(),
            "latched": info["latches"].get(side)[0] if info["latches"].get(side) is not None else None,
            "ik_failures": int(self.arm.ik_failures), "z_clamps": int(self.arm.z_clamps),
            # tool point in the table frame after this chunk: where the arm actually is ...
            "tool_table": self._tool_table(self.world.tcp_pose()),
            # ... and where the last executed target of the chunk asked it to be (before smoothing)
            "tool_target_table": self._tool_table(self.arm.raw_from_ee_in_cam(
                info["ee_targets"][side][self.cfg["control"]["exec_horizon"] - 1])),
        })
        if not self.arm._closed_cmd:                         # set down and let go of, as far as the policy has got
            for i, p in enumerate(self._placements()):
                if p["placed"] and self.first_placed[i] is None:
                    self.first_placed[i] = int(info["iter"])

    def on_end(self) -> None:
        self.at_exit = {"gripper_closed": bool(self.arm._closed_cmd), "steps": self._placements()}

    def finish(self, loop_result: dict) -> dict:
        w = self.world
        w.advance(1.0)                                         # let things come to rest
        final = self._placements()
        ex = self.at_exit or {}
        ex_steps = ex.get("steps") or [None] * len(final)
        if self._writer is not None:
            self._writer.release()
        scored = [{"pick": s["pick"], "onto": s["onto"], "grasped": bool(self.lift_closed[s["pick"]] > 0.02),
                   "placed": bool(final[i]["placed"]), "max_lift_m": float(self.lift[s["pick"]]),
                   "first_placed_iter": self.first_placed[i], "final": final[i], "at_loop_exit": ex_steps[i]}
                  for i, s in enumerate(self.task_steps)]
        placed = all(s["placed"] for s in scored)
        placed_at_exit = all(p is not None and p["placed"] for p in ex_steps)
        return {
            "grasped": all(s["grasped"] for s in scored), "placed": placed,
            "released_by_policy": bool(placed and placed_at_exit and not ex.get("gripper_closed", True)),
            "done": bool(loop_result["done"]), "iters": int(loop_result["iters"]), "sim_seconds": float(w.time),
            "done_prob_last": float(loop_result["done_prob"]),
            "n_task_steps": len(scored), "steps_grasped": sum(s["grasped"] for s in scored),
            "steps_placed": sum(s["placed"] for s in scored), "task_steps": scored,
            "at_loop_exit": {"gripper_closed": ex.get("gripper_closed"), "placed": bool(placed_at_exit)},
            "ik_failures": int(self.arm.ik_failures), "z_clamps": int(self.arm.z_clamps),
            "ik_miss_max_mm_deg": [1000 * self.arm.ik_miss_max[0], float(np.degrees(self.arm.ik_miss_max[1]))],
            "first_close_iter": next((s["iter"] for s in self.steps if s["gripper"] > 0.5), None),
            "steps": self.steps,
        }


def _relocator(world, perception):
    """perception.relocate_after_release, the simulation's counterpart of DatasetGen's: when the
    gripper lets go of an object, its token is moved, on the table plane, to where the object's
    keypoints now are on the simulated body (its height and axes stay the token's)."""
    T_cb = world.T_cam_in_base

    def relocate(key, T_in_cam):
        o = perception.objects.get(key)
        if o is None:
            return T_in_cam
        c_body = np.mean(np.asarray(o["kpts_in_body"])[:, :3], axis=0)
        p_base = (world.object_pose(key) @ np.r_[c_body, 1.0])[:3]
        T_base = T_cb @ np.asarray(T_in_cam, dtype=np.float64)
        T_base[:2, 3] = p_base[:2]
        return np.linalg.inv(T_cb) @ T_base
    return relocate


def run_episode(cfg: dict, layout: dict, policy: ICTPolicy, video_path: Optional[str] = None) -> dict:
    world = SimWorld(cfg, layout)
    side = cfg["robot"]["sides"][0]
    # The policy image draws the gripper in the HAND frame, as the training images do, so the
    # renderer keeps the plain hand<->EE convention; the arm gets the pitched one (sim/arm.py).
    T_align_draw = np.array(cfg["robot"]["T_align"], dtype=np.float64)
    cfg["robot"]["T_align"] = effective_T_align(cfg["robot"]).tolist()      # what run_loop reads
    arm = SimArm(world, cfg["robot"])
    arm.start_q = start_joints(world, cfg)
    world.reset(q_arm=arm.start_q)                             # begin at the start posture, objects settled
    cam = SimCamera(world)
    perception = SimPerception(world, cfg["perception"], T_align_draw)
    controller = TrajectoryController({side: arm}, cfg["control"], sleep=world.advance)
    log = EpisodeLog(world, arm, perception, cfg, video_path)
    log.arm_ready()

    latch_fn = LATCH[cfg["perception"].get("latch_mode", "datasetgen")]
    if cfg["perception"].get("relocate_after_release") and latch_fn is latch_objects_datasetgen:
        latch_fn = functools.partial(latch_objects_datasetgen, relocate=_relocator(world, perception))
    result = run_loop(cfg, cam, {side: arm}, policy, controller, perception,
                      latch_fn=latch_fn,
                      on_step=log.on_step, on_end=log.on_end, max_iters=int(cfg["episode"]["max_iters"]))
    out = log.finish(result)
    out["layout"] = layout.get("source", "?")
    out["objects_estimated"] = {k: {"T_in_cam": np.asarray(v["T_in_cam"]).tolist(), "info": v["info"]}
                                for k, v in perception.objects.items()}
    # the estimated origin is the centroid of outline keypoints; how far is that from the body's center?
    out["perception_offset_mm"] = {k: float(1000 * np.linalg.norm(np.asarray(v["T_in_cam"])[:3, 3] - log.obj_true0[k]))
                                   for k, v in perception.objects.items()}
    world.close()
    return out


# ---------------------------------------------------------------------------------------
def resolve_layouts(spec: str, cfg: dict, demo_root: str, episodes: int, jitter: float, yaw_jitter: float,
                    seed: int) -> List[dict]:
    rng = np.random.default_rng(seed)
    if spec == "nominal":
        base = [L.nominal_layout(cfg)]
    elif spec.startswith("demo:"):
        metas = L.find_demo_metas(demo_root)
        if not metas:
            raise FileNotFoundError(f"no camtriangulator_results.json under {demo_root}")
        sel = spec.split(":", 1)[1]
        if sel != "all":
            want = {f"_{int(i):03d}_" for i in sel.split(",")}
            metas = [m for m in metas if any(w in m for w in want)]
        base = [L.layout_from_demo(L.load_demo_meta(m), cfg) for m in metas]
    elif spec.startswith("sheet:"):
        path = spec.split(":", 1)[1]
        cam_path = cfg["sim"]["layout"].get("sheet_camera")
        if not cam_path or not os.path.exists(cam_path):
            raise FileNotFoundError(f"sheet layouts need this device's camera, sim.layout.sheet_camera ({cam_path}): "
                                    f"write it with python -m sim.sheet_camera")
        camera, O = json.load(open(cam_path)), L.sheet_mark_O(path)
        name = os.path.splitext(os.path.basename(path))[0]
        base = [L.layout_from_sheet(objs, O, camera, cfg, source=f"{name}_{k:03d}")
                for k, objs in sorted(L.read_sheet(path).items())]
    else:
        raise ValueError(f"unknown layout '{spec}'")
    out = []
    for ep in range(episodes):
        for lay in base:
            lay = L.jitter_layout(lay, rng, jitter, yaw_jitter) if (jitter > 0 or yaw_jitter > 0) else lay
            out.append({**lay, "source": f"{lay['source']}" + (f"#{ep}" if episodes > 1 else "")})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default="cfg/sim/cube_tray.yaml")
    ap.add_argument("--layout", default="demo:0", help="demo:N[,M...] | demo:all | nominal | sheet:CSV")
    ap.add_argument("--demo-root", default="./data/bulk/cube_tray/pico")
    ap.add_argument("--episodes", type=int, default=1, help="repetitions of every layout (use with --jitter)")
    ap.add_argument("--jitter", type=float, default=0.0, help="object position noise, sd in m")
    ap.add_argument("--yaw-jitter", type=float, default=0.0, help="object yaw noise, sd in deg")
    ap.add_argument("--seed", type=int, default=0, help="torch seed: draws the policy's fixed noise tensor")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override config values, e.g. perception.latch_mode=template control.grasp_threshold=0.5")
    ap.add_argument("--video", action="store_true", help="write an mp4 per episode")
    ap.add_argument("--out", default="/outputs/sim")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--strict", action="store_true", help="re-raise episode errors instead of recording them")
    ap.add_argument("--rules", action="store_true",
                    help="execute the policy's output with VREgo's two-move rules (sim/execution_rules.py)")
    ap.add_argument("--chunk", default=None, help="i/n: only every n-th layout, from the i-th (to split a run)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.cfg))
    for kv in args.set:
        key, val = kv.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = yaml.safe_load(val)

    import torch
    torch.manual_seed(args.seed)
    policy = ICTPolicy(cfg["policy"], device=args.device)
    layouts = resolve_layouts(args.layout, cfg, args.demo_root, args.episodes, args.jitter, args.yaw_jitter, args.seed)
    if args.chunk:
        i, n = (int(x) for x in args.chunk.split("/"))
        layouts = layouts[i::n]
    rules = None
    if args.rules:
        if not args.layout.startswith("sheet:"):
            ap.error("--rules assumes the shared sheet layouts (--layout sheet:CSV), whose camera they use")
        from sim import execution_rules
        rules = execution_rules.install(sys.modules[__name__], cfg)
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for n, lay in enumerate(layouts):
        name = lay["source"].replace("mps_", "").replace("_vrs", "")
        t0 = time.time()
        try:
            r = run_episode(copy.deepcopy(cfg), lay, policy,
                            os.path.join(args.out, f"{args.tag}_{name}.mp4") if args.video else None)
        except Exception as exc:                               # a layout the rig cannot run is a result too
            if args.strict:
                raise
            r = {"layout": lay["source"], "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(),
                 "grasped": False, "placed": False, "released_by_policy": False, "done": False, "iters": 0, "steps": []}
        r["wall_seconds"] = time.time() - t0
        rows.append(r)
        if "error" in r:
            print(f"[{n + 1}/{len(layouts)}] {name}: ERROR {r['error']}", flush=True)
        else:
            per_step = " | ".join(
                f"{s['pick']}->{s['onto']}: grasped={int(s['grasped'])} placed={int(s['placed'])} "
                f"lift={100 * s['max_lift_m']:.1f}cm off=({100 * s['final']['offset_xy'][0]:+.1f},{100 * s['final']['offset_xy'][1]:+.1f})cm "
                f"gap={1000 * s['final']['gap']:+.0f}mm tilt={s['final']['tilt_deg']:.0f}deg" for s in r["task_steps"])
            print(f"[{n + 1}/{len(layouts)}] {name}: steps placed {r['steps_placed']}/{r['n_task_steps']} "
                  f"by_policy={int(r['released_by_policy'])} done={int(r['done'])} iters={r['iters']} | {per_step} | "
                  f"ik_fail={r['ik_failures']} z_clamp={r['z_clamps']} ({r['wall_seconds']:.0f}s)", flush=True)

    ok = [r for r in rows if "error" not in r]
    summary = {"tag": args.tag, "layout": args.layout, "n": len(rows), "errors": len(rows) - len(ok),
               "overrides": args.set,
               "grasped": sum(r["grasped"] for r in rows), "placed": sum(r["placed"] for r in rows),
               "released_by_policy": sum(r["released_by_policy"] for r in rows), "done": sum(r["done"] for r in rows),
               # how many single moves (pick and place) ended placed
               "task_steps": len(cfg["task"]["steps"]),
               "steps_placed": sum(r.get("steps_placed", 0) for r in rows),
               "rules": bool(args.rules), "seed": args.seed,
               "config": {"latch_mode": cfg["perception"].get("latch_mode"),
                          "ik_fallback": cfg["robot"].get("ik_fallback", "closest"),
                          "tool_pitch_deg": cfg["robot"].get("tool_pitch_deg", 0.0),
                          "base_height": cfg["sim"].get("base_height", 0.0),
                          "grasp_threshold": cfg["control"].get("grasp_threshold"),
                          "gripper_state": cfg["robot"].get("gripper_state"), "ckpt": cfg["policy"]["ckpt"]}}
    if rules is not None:
        summary["rules_params"], summary["rules_stats"] = rules, execution_rules.stats()
    steps = (f" | single steps placed {summary['steps_placed']}/{summary['task_steps'] * summary['n']}"
             if summary["task_steps"] and summary["task_steps"] > 1 else "")
    print(f"\n== {args.tag}: {summary['n']} episodes | grasped {summary['grasped']} | placed {summary['placed']}{steps} | "
          f"released by the policy {summary['released_by_policy']} | done reported {summary['done']} | errors {summary['errors']}")
    json.dump({"summary": summary, "episodes": rows}, open(os.path.join(args.out, f"{args.tag}.json"), "w"))
    print(f"wrote {os.path.join(args.out, args.tag + '.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
