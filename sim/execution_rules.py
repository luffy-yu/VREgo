# -*- coding: utf-8 -*-
"""
VREgo's rules for executing a policy's output on a two-move task (task 2: the block onto the
tray, then the cube onto the block's studs). The policy, the controller and the simulator are
unchanged; the rules sit around the controller's execute_chunk, the policy's token builder and
the simulated perception, and decide how much of each predicted chunk is executed and where.

    python -m sim.run_sim --cfg cfg/sim/cube_stack.yaml --set policy.ckpt=./runs/cube_stack/rewritten/pico40/latest.pt \\
        --layout sheet:cfg/layouts/cube_stack_shared.csv --rules --seed 0 --out /outputs/rules --tag rules_s0

Used with the policy retrained on rewritten records (scripts/rewrite_records.py), the rules took
the 40-take policy from 18.0 to 93.8 of 100 unseen layouts with both moves done (mean over four
noise seeds). Each group below is one row of that ladder, cumulative, and can be switched off in
the config's `rules` section (cfg/sim/cube_stack.yaml), e.g. --set rules.from_above=false:

  commitment   When the gripper is closed and the chunk opens it at step k, execute the chunk
               through step k instead of the configured exec_horizon (8 steps). The demonstrations
               pause between setting an object down and the label opening, so the policy plans
               the opening near the end of every chunk, and re-planning after 8 steps postponed it
               forever.
  grasp        Settled, snapped grasps. When the chunk closes the gripper at step k, the path is
               shifted sideways so that step k lands on the perceived center of the nearest object
               (not the anchor) if that is within `snap_radius`, the shift ramped in over steps
               0..k; and the arm runs to step k with the gripper open, holds that target until the
               tool is within `settle_tol` of it (at most `settle_max` steps), then closes and
               holds `settle_hold` steps more while the jaws shut. The controller's smoothing and
               the arm leave the tool about 1 cm behind a descending target.
  placement    While the gripper is closed on an object, the path is shifted sideways so that the
               held object, at the lowest point of the chunk's last descent before the opening, is
               centered over the nearest other object (not the anchor), if that is within
               `snap_radius` and the held object is at least `place_above` higher than it; the
               held object is kept `place_height` above resting on its target; and the chunk is
               run to the opening with the jaws shut, the opening point held until the tool is
               within `settle_tol` of it, then the gripper opens. Both objects are located where
               their outline keypoints are on the simulated bodies (the re-detection the simulator
               already performs after a release); a held object more than `place_held` from the
               tool has slipped out and is left alone. Also part of this row: a settled closing
               more than `grasp_height` above the perceived center of the nearest object is first
               taken straight down to that height.
  reach        A closing that stops between `snap_radius` and `reach_radius` short of the nearest
               object is taken on to it too, when that object is the next to pick: something has
               been let go of in the episode (with its tracked keypoints within `place_held` of
               the tool) and this object has not.
  from_above   Every snapped (or reached) approach to that next object stays `approach_above`
               above its top within `approach_radius` of it, the closing point too, and the chunk
               is executed through the closing; and when the tool has not moved (less than
               `stall_tol`) since the previous call with the gripper unchanged, `stall_extend`
               steps of the chunk are executed instead of exec_horizon.

The rules use the policy's own object estimates, except the placement and reach rules, which
locate objects by their keypoints on the simulated bodies. They assume the shared sheet layouts
(one camera, sim.layout.sheet_camera). State that the rules keep between policy calls is kept
per process, as in the evaluation that produced the reported numbers: run one evaluation per
process, as run_sim does.
"""
from __future__ import annotations

import json

import numpy as np

DEFAULTS = {
    "commitment": True, "grasp": True, "placement": True, "reach": True, "from_above": True,
    "snap_radius": 0.05, "settle_tol": 0.003, "settle_max": 5, "settle_hold": 2,
    "grasp_height": 0.03, "place_above": 0.01, "place_height": 0.003, "place_held": 0.06,
    "reach_radius": 0.12, "approach_above": 0.035, "approach_radius": 0.06,
    "stall_extend": 24, "stall_tol": 0.003,
}
STATE = {"objs": None, "hand": {}, "held": {}, "grip_prev": {}, "perception": None, "tracked": None,
         "released": set(), "ext_prev": {},
         "commits": 0, "settles": [], "lowers": [], "snaps": [], "reaches": [], "lifts": [], "acommits": 0,
         "psnaps": [], "raises": [], "rsettles": [], "extends": 0}


def table_up(cfg: dict) -> np.ndarray:
    """The table's z axis in the camera frame (the shared sheet's camera)."""
    from sim.scene import camera_pose
    cam = json.load(open(cfg["sim"]["layout"]["sheet_camera"]))
    return camera_pose([0.0, 0.0, 0.0], cam["pitch_deg"], cam["yaw_deg"], cam["roll_deg"])[2, :3]


def install(R, cfg: dict) -> dict:
    """Install the rules around sim.run_sim (the module R) for one evaluation; returns the
    parameters used (DEFAULTS updated with cfg["rules"])."""
    from sim.objects import shape_of
    P = {**DEFAULTS, **(cfg.get("rules") or {})}
    if (P["reach"] or P["from_above"]) and not (P["grasp"] and P["placement"]):
        raise ValueError("rules.reach and rules.from_above act inside the grasp rule and need the placement rule's "
                         "object tracking")
    if P["placement"] and not P["grasp"]:
        raise ValueError("rules.placement needs rules.grasp (its grasp height acts inside the settled closing)")
    Controller, ICTPolicy = R.TrajectoryController, R.ICTPolicy
    anchor = cfg["perception"].get("anchor_key", "obj1")
    OBJ_H = {k: round(shape_of(o).height, 6) for k, o in cfg["sim"]["objects"].items() if k != anchor}
    OBJ_HALF = {k: h / 2.0 for k, h in OBJ_H.items()}
    up = table_up(cfg)

    def flat(v):
        return v - up * float(v @ up)

    if P["commitment"]:
        orig_exec = Controller.execute_chunk

        def execute_chunk_commit(self, traj_per_arm, grasp_per_arm, dt, n_steps):
            for side, arm in self.arms.items():
                if side not in grasp_per_arm or arm.get_gripper() <= 0.5:
                    continue
                g = np.asarray(grasp_per_arm[side]).reshape(-1)
                below = np.nonzero(g <= self.grasp_threshold)[0]
                if len(below) and below[0] >= n_steps:
                    n_steps = int(below[0]) + 1
                    STATE["commits"] += 1
            return orig_exec(self, traj_per_arm, grasp_per_arm, dt, n_steps)
        Controller.execute_chunk = execute_chunk_commit

    if P["grasp"]:
        prev_exec_s = Controller.execute_chunk

        def execute_chunk_settle(self, traj_per_arm, grasp_per_arm, dt, n_steps):
            for side, arm in self.arms.items():
                if side not in grasp_per_arm or side not in traj_per_arm or arm.get_gripper() > 0.5:
                    continue
                g = np.asarray(grasp_per_arm[side]).reshape(-1)
                above = np.nonzero(g > self.grasp_threshold)[0]
                if not len(above) or above[0] >= n_steps:
                    continue
                k = int(above[0])
                traj = list(traj_per_arm[side])
                if k:
                    prev_exec_s(self, {side: traj[:k]}, {side: np.zeros((k, 1))}, dt, k)
                T = traj[k]

                def lag():
                    d = np.asarray(T)[:3, 3] - np.asarray(arm.get_T_ee_in_cam())[:3, 3]
                    return float(np.linalg.norm(d)), float(d @ up)
                lag0, d = lag(), 0
                while d < P["settle_max"]:
                    prev_exec_s(self, {side: [T]}, {side: np.zeros((1, 1))}, dt, 1)
                    d += 1
                    if lag()[0] < P["settle_tol"]:
                        break
                STATE["settles"].append((k, *lag0, *lag(), d))
                if P["placement"] and P["grasp_height"] > 0 and STATE["objs"]:
                    p = np.asarray(T, dtype=np.float64)[:3, 3]
                    key, obj = min(STATE["objs"].items(), key=lambda kv: np.linalg.norm(flat(kv[1] - p)))
                    excess = float((p - obj) @ up) - P["grasp_height"]
                    if np.linalg.norm(flat(obj - p)) <= P["snap_radius"] and excess > 0:
                        T = np.array(T, dtype=np.float64)       # straight down to the grasp height
                        T[:3, 3] -= up * excess
                        dd = 0
                        while dd < P["settle_max"] + 3:
                            prev_exec_s(self, {side: [T]}, {side: np.zeros((1, 1))}, dt, 1)
                            dd += 1
                            if lag()[0] < P["settle_tol"]:
                                break
                        STATE["lowers"].append((key, excess, lag()[0], float(lag()[1]), dd))
                n = 1 + P["settle_hold"]
                return prev_exec_s(self, {side: [T] * n}, {side: np.ones((n, 1))}, dt, n)
            return prev_exec_s(self, traj_per_arm, grasp_per_arm, dt, n_steps)
        Controller.execute_chunk = execute_chunk_settle

    if P["reach"] or P["from_above"]:
        orig_run_r = R.run_episode

        def run_episode_r(cfg_, layout, policy, video_path=None):
            STATE["released"] = set()
            return orig_run_r(cfg_, layout, policy, video_path)
        R.run_episode = run_episode_r

    if P["grasp"] or P["placement"]:
        orig_build = ICTPolicy.build_ict

        def build_ict(self, ee_poses_in_cam, grippers, obj_states, anchor_key="obj1"):
            STATE["objs"] = {k: np.asarray(v.T_in_cam, dtype=np.float64)[:3, 3] for k, v in obj_states.items() if k != anchor_key}
            STATE["hand"] = {s: (None if T is None else np.asarray(T, dtype=np.float64)[:3, 3]) for s, T in ee_poses_in_cam.items()}
            for s, h in STATE["hand"].items():                 # the held object: nearest the hand when it closed
                g = float(grippers.get(s, 0.0))
                if g > 0.5 and STATE["grip_prev"].get(s, 0.0) <= 0.5 and h is not None and STATE["objs"]:
                    STATE["held"][s] = min(STATE["objs"], key=lambda key: np.linalg.norm(STATE["objs"][key] - h))
                if g <= 0.5 and STATE["grip_prev"].get(s, 0.0) > 0.5 and h is not None and STATE.get("tracked") \
                        and STATE["held"].get(s) is not None:
                    c = STATE["tracked"](STATE["held"][s])          # let go of where the hand is: it was held
                    if c is not None and np.linalg.norm(c - h) <= P["place_held"]:
                        STATE["released"].add(STATE["held"][s])
                STATE["grip_prev"][s] = g
            return orig_build(self, ee_poses_in_cam, grippers, obj_states, anchor_key)
        ICTPolicy.build_ict = build_ict

    if P["grasp"]:
        prev_exec_g = Controller.execute_chunk

        def execute_chunk_snap(self, traj_per_arm, grasp_per_arm, dt, n_steps):
            for side, arm in self.arms.items():
                if side not in grasp_per_arm or side not in traj_per_arm or arm.get_gripper() > 0.5 or not STATE["objs"]:
                    continue
                g = np.asarray(grasp_per_arm[side]).reshape(-1)
                above = np.nonzero(g > self.grasp_threshold)[0]
                if not len(above):
                    continue
                k = int(above[0])
                traj = [np.array(T, dtype=np.float64) for T in traj_per_arm[side]]
                pk = traj[k][:3, 3]
                key, obj = min(STATE["objs"].items(), key=lambda kv: np.linalg.norm(flat(kv[1] - pk)))
                shift = flat(obj - pk)
                if np.linalg.norm(shift) > P["snap_radius"]:
                    # reach: a closing that stops short of the next object to pick (one not yet let
                    # go of, once something has been) is taken on to it
                    if not (P["reach"] and P["reach_radius"] > P["snap_radius"] and STATE["released"]
                            and key not in STATE["released"] and np.linalg.norm(shift) <= P["reach_radius"]):
                        continue
                    STATE["reaches"].append((k, key, float(np.linalg.norm(shift))))
                for j, T in enumerate(traj):
                    T[:3, 3] += min(1.0, (j + 1) / (k + 1)) * shift
                if P["from_above"] and P["approach_above"] > 0 and STATE["released"] and key not in STATE["released"]:
                    top = float(obj @ up) + OBJ_HALF.get(key, 0.025) + P["approach_above"]
                    lifted = 0.0
                    for T in traj[:k + 1]:
                        if np.linalg.norm(flat(T[:3, 3] - obj)) < P["approach_radius"]:
                            h = float(T[:3, 3] @ up)
                            if h < top:
                                T[:3, 3] += up * (top - h)
                                lifted = max(lifted, top - h)
                    STATE["lifts"].append(lifted)
                    if k >= n_steps:                         # and close in this call: the settled closing
                        n_steps = k + 1                      # then takes the tool straight down
                        STATE["acommits"] += 1
                traj_per_arm = {**traj_per_arm, side: traj}
                STATE["snaps"].append((k, key, float(np.linalg.norm(shift))))
            return prev_exec_g(self, traj_per_arm, grasp_per_arm, dt, n_steps)
        Controller.execute_chunk = execute_chunk_snap

    if P["placement"]:
        orig_est = R.SimPerception.estimate_objects

        def estimate_objects_p(self, frames):
            STATE["perception"] = self                      # once per episode, before the loop
            return orig_est(self, frames)
        R.SimPerception.estimate_objects = estimate_objects_p

        def tracked(key):
            """Where the object's outline keypoints are now on its simulated body, in the camera."""
            pr = STATE["perception"]
            o = pr.objects.get(key) if pr is not None else None
            if o is None:
                return None
            w = pr.world
            c_body = np.mean(np.asarray(o["kpts_in_body"])[:, :3], axis=0)
            p_base = (w.object_pose(key) @ np.r_[c_body, 1.0])[:3]
            return (np.linalg.inv(w.T_cam_in_base) @ np.r_[p_base, 1.0])[:3]
        STATE["tracked"] = tracked

        prev_exec_l = Controller.execute_chunk

        def execute_chunk_place(self, traj_per_arm, grasp_per_arm, dt, n_steps):
            for side, arm in self.arms.items():
                held = STATE["held"].get(side)
                if side not in traj_per_arm or side not in grasp_per_arm or arm.get_gripper() <= 0.5 \
                        or held is None or not STATE["objs"]:
                    continue
                opens = np.nonzero(np.asarray(grasp_per_arm[side]).reshape(-1) <= self.grasp_threshold)[0]
                r = int(opens[0]) if len(opens) else None
                c, hand = tracked(held), np.asarray(arm.get_T_ee_in_cam(), dtype=np.float64)[:3, 3]
                if c is None or np.linalg.norm(c - hand) > P["place_held"]:   # slipped out: nothing to place
                    continue
                others = {key: tracked(key) for key in STATE["objs"] if key != held}
                others = {key: p for key, p in others.items() if p is not None}
                if not others:
                    continue
                traj = [np.array(T, dtype=np.float64) for T in traj_per_arm[side]]
                P_held = np.array([T[:3, 3] for T in traj]) + (c - hand)    # the held object along the path
                hgt = P_held[:len(P_held) if r is None else r + 1] @ up
                apex = int(np.argmax(hgt))
                k = apex + int(np.argmin(hgt[apex:]))       # the lowest point of the last descent, by the opening
                target, p = min(others.items(), key=lambda kv: np.linalg.norm(flat(kv[1] - P_held[k])))
                shift = flat(p - P_held[k])
                above = float((P_held[k] - p) @ up)
                if np.linalg.norm(shift) > P["snap_radius"] or above < P["place_above"]:
                    continue
                for j, T in enumerate(traj):
                    T[:3, 3] += min(1.0, (j + 1) / (k + 1)) * shift
                floor_h = float(p @ up) + OBJ_H[target] / 2.0 + OBJ_H[held] / 2.0 + P["place_height"]
                raised = 0.0                                # no lower than resting on the target, plus a margin
                for j in range(apex, len(traj)):
                    h = float((traj[j][:3, 3] + (c - hand)) @ up)
                    if h < floor_h:
                        traj[j][:3, 3] += up * (floor_h - h)
                        raised = max(raised, floor_h - h)
                STATE["raises"].append(raised)
                STATE["psnaps"].append((k, held, target, float(np.linalg.norm(shift))))
                if r is None:
                    traj_per_arm = {**traj_per_arm, side: traj}
                    continue
                # carry it to the opening with the jaws shut, wait there for the tool, then open
                if r:
                    prev_exec_l(self, {side: traj[:r]}, {side: np.ones((r, 1))}, dt, r)
                T = traj[r]
                dd = 0
                while dd < P["settle_max"] and \
                        np.linalg.norm(T[:3, 3] - np.asarray(arm.get_T_ee_in_cam())[:3, 3]) >= P["settle_tol"]:
                    prev_exec_l(self, {side: [T]}, {side: np.ones((1, 1))}, dt, 1)
                    dd += 1
                c_now = tracked(held)
                STATE["rsettles"].append((dd, float(np.linalg.norm(flat(c_now - p))) if c_now is not None else np.nan))
                n = 1 + P["settle_hold"]
                return prev_exec_l(self, {side: [T] * n}, {side: np.zeros((n, 1))}, dt, n)
            return prev_exec_l(self, traj_per_arm, grasp_per_arm, dt, n_steps)
        Controller.execute_chunk = execute_chunk_place

    if P["from_above"] and P["stall_extend"] > 0:
        prev_exec_x = Controller.execute_chunk
        orig_run_x = R.run_episode

        def run_episode_x(cfg_, layout, policy, video_path=None):
            STATE["ext_prev"] = {}
            return orig_run_x(cfg_, layout, policy, video_path)
        R.run_episode = run_episode_x

        def execute_chunk_extend(self, traj_per_arm, grasp_per_arm, dt, n_steps):
            for side, arm in self.arms.items():
                if side not in traj_per_arm:
                    continue
                p, g = np.asarray(arm.get_T_ee_in_cam(), dtype=np.float64)[:3, 3], arm.get_gripper() > 0.5
                prev, STATE["ext_prev"][side] = STATE["ext_prev"].get(side), (p.copy(), g)
                if prev is None or prev[1] != g or np.linalg.norm(p - prev[0]) >= P["stall_tol"]:
                    continue
                n = min(P["stall_extend"], len(traj_per_arm[side]))
                if n > n_steps:                             # the tool came back to where it was: go further
                    n_steps = n
                    STATE["extends"] += 1
            return prev_exec_x(self, traj_per_arm, grasp_per_arm, dt, n_steps)
        Controller.execute_chunk = execute_chunk_extend
    return P


def stats() -> dict:
    """How often each rule acted in this process."""
    med = lambda v: float(np.median(v)) if len(v) else None          # noqa: E731
    return {"release_commits": STATE["commits"], "settled_closings": len(STATE["settles"]),
            "closings_lowered": len(STATE["lowers"]), "snapped_closings": len(STATE["snaps"]),
            "snap_shift_median_m": med([s[2] for s in STATE["snaps"]]), "reached_closings": len(STATE["reaches"]),
            "approaches_lifted": int(sum(1 for x in STATE["lifts"] if x > 0)),
            "executed_through_closing": STATE["acommits"], "place_snaps": len(STATE["psnaps"]),
            "place_shift_median_m": med([s[3] for s in STATE["psnaps"]]),
            "placed_paths_raised": int(sum(1 for x in STATE["raises"] if x > 0)),
            "settled_releases": len(STATE["rsettles"]), "stalls_extended": STATE["extends"]}
