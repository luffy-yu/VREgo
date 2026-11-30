# -*- coding: utf-8 -*-
# @FileName: control_loop.py
"""
The policy's closed control loop, on any camera / arm / perception stack (interfaces.py).

    camera ─▶ perception ─▶ ICT + clean image ─▶ policy ─▶ EE trajectory ─▶ robot
       ▲                                                                      │
       └──────────────────────── close the loop ◀────────────────────────────┘

This is the reference implementation's real-robot inference loop, split out so that another
stack can drive it unchanged: sim/run_sim.py builds one around MuJoCo (sim/camera.py,
sim/arm.py, sim/perception.py). A stack for a physical robot implements the same three
interfaces.

ONE-TIME (episode start):
    1. estimate object 6DoF poses from a few RGB-D frames  -> object-centric frame
    2. home the arms, open grippers

EVERY STEP (closed loop, ~5-10 Hz):
    3. grab RGB-D
    4. read each arm's EE pose (FK) + gripper state
    5. "latch" grasped objects so their pose tracks the gripper
    6. build the clean, embodiment-agnostic image (arm removed, gripper drawn)
    7. build the ICT from hand + object poses
    8. policy.infer -> future EE trajectory (+ done probability) for every hand
    9. decode trajectory to camera-frame EE targets, execute the first few steps
   10. stop when the policy reports "done"
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from interfaces import Camera, ObjectState, Perception, RobotArm
from policy import ICTPolicy
from controller import TrajectoryController


def latch_objects(
    static_objs: Dict[str, ObjectState],
    hands_in_cam: Dict[str, np.ndarray],
    grippers: Dict[str, float],
    latches: dict,
    anchor_key: str,
    grasp_threshold: float = 0.5,
    latch_dist_thresh: float = 0.20,
) -> Dict[str, ObjectState]:
    """Make a grasped object's pose follow the gripper (the reference template's rule).

    When an arm closes, we find the nearest object to the gripper and — only if it
    is within ``latch_dist_thresh`` meters (i.e. we actually grasped something
    nearby) — lock the relative transform gripper->object. While the arm stays
    closed, that object's pose is driven by the gripper, keeping its ICT token
    consistent with what is physically happening even when vision can't see the
    occluded object.

    The nearest search includes ALL objects, the anchor included. The training data
    never moves the anchor (preprocess/DatasetGen.py); sim/latching.py's
    latch_objects_datasetgen does what the training data does, and the simulator uses it
    (perception.latch_mode: datasetgen). ``anchor_key`` is kept for the shared signature.
    """
    dynamic = {k: ObjectState(v.T_in_cam.copy(), v.kpts_local) for k, v in static_objs.items()}
    if not static_objs:
        return dynamic
    for side, T_h in hands_in_cam.items():
        if T_h is None:
            continue
        closed = grippers.get(side, 0.0) > grasp_threshold
        if closed and latches.get(side) is None:
            # nearest object to the gripper at the moment of grasp (anchor included)
            best_key, best_dist = None, float("inf")
            for k, v in static_objs.items():
                d = float(np.linalg.norm(v.T_in_cam[:3, 3] - T_h[:3, 3]))
                if d < best_dist:
                    best_dist, best_key = d, k
            # only latch if we actually grasped something nearby (matches training's 0.20 m gate)
            if best_key is not None and best_dist < latch_dist_thresh:
                latches[side] = (best_key, np.linalg.inv(T_h) @ static_objs[best_key].T_in_cam)
            else:
                latches[side] = None
        elif not closed:
            latches[side] = None
        if latches.get(side) is not None:
            key, T_lock = latches[side]
            dynamic[key] = ObjectState(T_h @ T_lock, static_objs[key].kpts_local)
    return dynamic


def run_loop(cfg: dict, cam: Camera, arms: Dict[str, RobotArm], policy: ICTPolicy,
             controller: TrajectoryController, perception: Perception, *,
             latch_fn=None, on_step=None, on_end=None, max_iters=None) -> dict:
    """The closed loop itself, on an already-built stack.

    [VREgo] The reference's loop body, unchanged; the keyword arguments are the only
    additions, and all default to its behavior:

        latch_fn   replaces latch_objects (same signature)
        on_step    called with a dict of this iteration's observation, inputs and outputs
        on_end     called once when the loop exits, BEFORE the arms are homed
        max_iters  stop after this many policy calls even if the policy never reports done

    Returns {"iters", "done", "done_prob"}.
    """
    latch_fn = latch_fn or latch_objects
    T_align = np.array(cfg["robot"].get("T_align", np.eye(4).tolist()), dtype=np.float32)
    anchor_key = cfg["perception"].get("anchor_key", "obj1")
    latch_dist_thresh = cfg["perception"].get("latch_dist_thresh", 0.20)  # match DatasetGen's 0.20 m gate
    exec_horizon = cfg["control"].get("exec_horizon", 8)   # steps run before re-planning
    dt = 1.0 / cfg["control"].get("control_hz", 10.0)
    done_threshold = cfg["control"].get("done_threshold", 0.8)

    # The policy decides how many hands it drives (read from the checkpoint).
    sides = policy.sides                               # e.g. ["left","right"] or ["right"]
    missing = [s for s in sides if s not in arms]
    if missing:
        raise ValueError(f"checkpoint predicts {sides} but no robot arm configured for {missing}. "
                         f"Set robot.sides to include them.")

    # ---- one-time: object-centric setup + homing ----
    print("[run] estimating object poses...")
    n = cfg["perception"].get("n_init_frames", 10)
    static_objs = perception.estimate_objects([cam.get_frame() for _ in range(n)])
    anchor = static_objs.get(anchor_key)               # fixed object-centric reference for the episode
    for arm in arms.values():
        arm.set_gripper(0.0, blocking=True)            # open
        arm.go_home(blocking=True)

    latches: dict = {s: None for s in sides}
    done = {s: False for s in sides}
    n_iter, done_prob = 0, 0.0
    print("[run] entering closed-loop control. Ctrl-C to stop.")

    try:
        while not all(done.values()) and (max_iters is None or n_iter < max_iters):
            n_iter += 1
            frame = cam.get_frame()

            # read robot state -> HAND-frame poses (EE pose bridged by T_align)
            hands_in_cam = {s: arms[s].get_T_ee_in_cam() @ T_align for s in sides}
            grippers = {s: arms[s].get_gripper() for s in sides}

            # grasped objects follow the gripper, gated by latch_dist_thresh
            objs = latch_fn(static_objs, hands_in_cam, grippers, latches,
                            anchor_key, controller.grasp_threshold,
                            latch_dist_thresh=latch_dist_thresh)

            # build the policy inputs: clean image, ICT, and (if region-attn) anchor UV
            clean = perception.make_clean_image(frame, hands_in_cam, grippers)
            x_ict, ict_mask = policy.build_ict(hands_in_cam, grippers, objs, anchor_key)
            x_rgb = policy.prepare_image(clean)
            anchor_uv = policy.compute_anchor_uv(anchor, frame.K,
                                                 frame.rgb.shape[1], frame.rgb.shape[0])

            # predict the future trajectory for every hand the policy drives
            traj, done_prob = policy.infer(x_rgb, x_ict, ict_mask, anchor_uv)

            # decode reference-frame predictions -> camera-frame EE targets
            ee_targets: Dict[str, List[np.ndarray]] = {}
            grasp_cmds: Dict[str, np.ndarray] = {}
            for s in sides:
                pos, o6d, grasp = traj[s]
                ee_targets[s] = [policy.decode_ee_in_cam(pos[k], o6d[k], anchor, T_align)
                                 for k in range(len(pos))]
                grasp_cmds[s] = grasp

            # execute the first few steps, then re-plan (receding horizon)
            controller.execute_chunk(ee_targets, grasp_cmds, dt=dt, n_steps=exec_horizon)

            if on_step is not None:
                on_step({"iter": n_iter, "frame": frame, "hands_in_cam": hands_in_cam, "grippers": grippers,
                         "objs": objs, "clean": clean, "traj": traj, "done_prob": done_prob,
                         "ee_targets": ee_targets, "grasp_cmds": grasp_cmds, "latches": latches})

            if done_prob > done_threshold:
                print(f"[run] policy reports done (p={done_prob:.2f}).")
                done = {s: True for s in sides}

    except KeyboardInterrupt:
        print("\n[run] interrupted.")
    finally:
        if on_end is not None:
            on_end()
        controller.home()
        for arm in arms.values():
            arm.close()
        cam.close()
    return {"iters": n_iter, "done": all(done.values()), "done_prob": float(done_prob)}
