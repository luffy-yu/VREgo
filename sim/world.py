# -*- coding: utf-8 -*-
"""
SimWorld -- the MuJoCo model, its clock, and its renderer.

One object owns the physics so that the three interface adapters (camera, arm, perception)
share a single state and a single notion of time. Nothing here advances time except
`advance(dt)`: the control loop's `time.sleep(dt)` becomes `world.advance(dt)`.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from sim import scene as S


def pose(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.asarray(R, dtype=np.float64).reshape(3, 3), np.asarray(p, dtype=np.float64)
    return T


class SimWorld:
    def __init__(self, cfg: dict, layout: dict):
        self.cfg, self.layout = cfg, layout
        self.model, self.K = S.build_model(cfg, layout)
        self.z_table = -float(cfg["sim"].get("base_height", 0.0))
        # Menagerie's arm is driven by bare position servos (kp only), which sag under gravity by
        # several degrees -- the real arm's controller does not. Feeding the bias forces forward
        # removes the sag and leaves the servo's dynamics (lag, force limits) as modeled.
        self.gravity_comp = bool(cfg["sim"].get("gravity_compensation", True))
        self.data = mujoco.MjData(self.model)
        self._ik_data = mujoco.MjData(self.model)          # scratch state: IK never touches the sim
        cam = cfg["sim"]["camera"]
        self.w, self.h = int(cam["w"]), int(cam["h"])
        self.renderer = mujoco.Renderer(self.model, height=self.h, width=self.w)

        m = self.model
        name2id = lambda t, n: mujoco.mj_name2id(m, t, n)                       # noqa: E731
        self.tcp_site = name2id(mujoco.mjtObj.mjOBJ_SITE, S.TCP_SITE)
        self.arm_jids = [name2id(mujoco.mjtObj.mjOBJ_JOINT, n) for n in S.ARM_JOINTS]
        self.arm_qadr = np.array([m.jnt_qposadr[j] for j in self.arm_jids])
        self.arm_dadr = np.array([m.jnt_dofadr[j] for j in self.arm_jids])
        self.arm_lo = np.array([m.jnt_range[j, 0] for j in self.arm_jids])
        self.arm_hi = np.array([m.jnt_range[j, 1] for j in self.arm_jids])
        self.arm_act = np.array([name2id(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in S.ARM_JOINTS])
        self.grip_act = name2id(mujoco.mjtObj.mjOBJ_ACTUATOR, S.GRIPPER_JOINT)
        self.grip_qadr = m.jnt_qposadr[name2id(mujoco.mjtObj.mjOBJ_JOINT, S.GRIPPER_JOINT)]
        self.grip_open, self.grip_closed = 0.045, float(m.actuator_ctrlrange[self.grip_act, 0])
        cam_id = name2id(mujoco.mjtObj.mjOBJ_CAMERA, S.HEAD_CAM)
        # read the camera pose back from the compiled model rather than trusting the layout
        self.T_cam_in_base = pose(m.cam_mat0[cam_id].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0]), m.cam_pos0[cam_id])
        self.objects = S.object_bodies(cfg)                 # policy key (obj1, ...) -> body name
        self.body = {n: name2id(mujoco.mjtObj.mjOBJ_BODY, n) for n in self.objects.values()}
        self._free_qadr = {n: m.jnt_qposadr[m.body_jntadr[b]] for n, b in self.body.items()
                           if m.body_jntadr[b] >= 0}                    # bodies with their own (free) joint
        self.table_geom = name2id(mujoco.mjtObj.mjOBJ_GEOM, "table")
        # every body from base_link down the kinematic chain is "robot"
        base = name2id(mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self._robot_bodies = {b for b in range(m.nbody) if self._descends_from(b, base)}

        # render options: the whole scene, and the scene with the robot's meshes switched off
        self._opt_full = mujoco.MjvOption()
        self._opt_scene = mujoco.MjvOption()
        self._opt_scene.geomgroup[:] = 0
        self._opt_scene.geomgroup[S.GROUP_SCENE] = 1

        # arm command: a joint-space ramp from _q_from to _q_to over [_t0, _t0 + _T]
        self._q_from = np.zeros(6)
        self._q_to = np.zeros(6)
        self._t0, self._T = 0.0, 0.0
        self.step_hooks = []                              # callables(world), run after every physics step
        self.reset()

    def _descends_from(self, body: int, ancestor: int) -> bool:
        while body != 0:
            if body == ancestor:
                return True
            body = int(self.model.body_parentid[body])
        return False

    def posture_collisions(self, q: np.ndarray) -> Dict[str, bool]:
        """Would the arm at joints q (gripper open) touch the table, itself, or an object?
        Evaluated on scratch state with the objects where they currently are."""
        m, d = self.model, self._ik_data
        d.qpos[:] = self.data.qpos
        d.qpos[self.arm_qadr] = q
        d.qpos[self.grip_qadr] = d.qpos[self.grip_qadr + 1] = self.grip_open
        mujoco.mj_forward(m, d)
        hit = {"table": False, "self": False, "object": False}
        for c in d.contact[: d.ncon]:
            if c.dist > 0:
                continue
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            r1, r2 = b1 in self._robot_bodies, b2 in self._robot_bodies
            if r1 and r2:
                hit["self"] = True
            elif r1 or r2:
                other = c.geom2 if r1 else c.geom1
                hit["table" if other == self.table_geom else "object"] = True
        return hit

    # ------------------------------------------------------------------ state
    @property
    def time(self) -> float:
        return float(self.data.time)

    def reset(self, q_arm: Optional[np.ndarray] = None, objects: Optional[Dict[str, np.ndarray]] = None,
              settle_s: float = 0.5) -> None:
        """Reset physics to the layout the model was built for.
        `objects` optionally overrides body poses (name -> 4x4 in the base frame)."""
        mujoco.mj_resetData(self.model, self.data)
        q = np.zeros(6) if q_arm is None else np.asarray(q_arm, dtype=np.float64)
        self.data.qpos[self.arm_qadr] = q
        self.data.ctrl[self.arm_act] = q
        self.data.qpos[self.grip_qadr] = self.grip_open
        self.data.qpos[self.grip_qadr + 1] = self.grip_open       # left carriage follows by equality
        self.data.ctrl[self.grip_act] = self.grip_open
        for name, T in (objects or {}).items():
            if name not in self._free_qadr:
                raise ValueError(f"'{name}' is fixed in this scene and cannot be repositioned at reset")
            a = self._free_qadr[name]
            self.data.qpos[a:a + 3] = T[:3, 3]
            self.data.qpos[a + 3:a + 7] = Rotation.from_matrix(T[:3, :3]).as_quat()[[3, 0, 1, 2]]
        self._q_from, self._q_to = q.copy(), q.copy()
        self._t0, self._T = 0.0, 0.0
        mujoco.mj_forward(self.model, self.data)
        if settle_s > 0:
            self.advance(settle_s)

    def arm_q(self) -> np.ndarray:
        return self.data.qpos[self.arm_qadr].copy()

    def arm_target(self) -> np.ndarray:
        """Where the current command ramp ends."""
        return self._q_to.copy()

    def tcp_pose(self) -> np.ndarray:
        """Tool point in the base frame, in the Trossen driver's raw convention
        (+x approach, +y left finger, +z up at the zero pose)."""
        return pose(self.data.site_xmat[self.tcp_site], self.data.site_xpos[self.tcp_site])

    def body_pose(self, name: str) -> np.ndarray:
        b = self.body[name]
        return pose(self.data.xmat[b], self.data.xpos[b])

    def object_pose(self, key: str) -> np.ndarray:
        """Pose of the object the policy calls `key` (obj1, obj2, ...), in the base frame."""
        return self.body_pose(self.objects[key])

    def gripper_opening(self) -> float:
        """Finger travel in [0, 1]: 0 = fingers together, 1 = fully open."""
        return float(np.clip(self.data.qpos[self.grip_qadr] / self.grip_open, 0.0, 1.0))

    # ------------------------------------------------------------------ commands
    def set_arm_target(self, q: np.ndarray, duration: float) -> None:
        """Ramp the joint position command to q over `duration` seconds."""
        self._q_from = self.data.ctrl[self.arm_act].copy()
        self._q_to = np.clip(np.asarray(q, dtype=np.float64), self.arm_lo, self.arm_hi)
        self._t0, self._T = self.time, max(float(duration), 0.0)

    def set_gripper(self, closed: bool) -> None:
        self.data.ctrl[self.grip_act] = self.grip_closed if closed else self.grip_open

    def advance(self, dt: float) -> None:
        """Step physics for dt seconds of simulated time."""
        n = max(1, int(round(dt / self.model.opt.timestep)))
        for _ in range(n):
            a = 1.0 if self._T <= 0 else min(1.0, (self.time + self.model.opt.timestep - self._t0) / self._T)
            self.data.ctrl[self.arm_act] = (1.0 - a) * self._q_from + a * self._q_to
            if self.gravity_comp:
                self.data.qfrc_applied[self.arm_dadr] = self.data.qfrc_bias[self.arm_dadr]
            mujoco.mj_step(self.model, self.data)
            for hook in self.step_hooks:
                hook(self)

    # ------------------------------------------------------------------ kinematics
    def fk(self, q: np.ndarray) -> np.ndarray:
        d = self._ik_data
        d.qpos[:] = self.data.qpos
        d.qpos[self.arm_qadr] = q
        mujoco.mj_kinematics(self.model, d)
        return pose(d.site_xmat[self.tcp_site], d.site_xpos[self.tcp_site])

    def ik(self, T_target: np.ndarray, q_seed: Optional[np.ndarray] = None, max_iters: int = 200,
           tol_pos: float = 5e-4, tol_rot: float = 3e-3, restarts: int = 0,
           rng: Optional[np.random.Generator] = None) -> Tuple[np.ndarray, bool, Tuple[float, float]]:
        """Inverse kinematics for the tool point, joint limits enforced.

        Levenberg-Marquardt on the 6-D pose error from q_seed (default: the current joints).
        With restarts > 0 a failed solve is retried from random configurations, which is how
        reachability is surveyed; the servo loop uses restarts = 0 so that a solution is always
        the one continuous with the arm's current posture.

        Returns (q, ok, (position error [m], rotation error [rad])). ok = False is the
        equivalent of the real driver's "inverse kinematics failed", which the controller
        handles by skipping the step.
        """
        seed = self.arm_q() if q_seed is None else np.asarray(q_seed, dtype=np.float64)
        best = self._ik_once(T_target, seed, max_iters, tol_pos, tol_rot)
        if best[1] or restarts <= 0:
            return best
        rng = rng or np.random.default_rng(0)
        for _ in range(restarts):
            q0 = rng.uniform(self.arm_lo, self.arm_hi)
            cand = self._ik_once(T_target, q0, max_iters, tol_pos, tol_rot)
            if cand[1]:
                return cand
            if cand[2][0] + 0.1 * cand[2][1] < best[2][0] + 0.1 * best[2][1]:
                best = cand
        return best

    def _ik_once(self, T_target, q0, max_iters, tol_pos, tol_rot):
        m, d = self.model, self._ik_data
        d.qpos[:] = self.data.qpos
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        R_t, p_t = T_target[:3, :3], T_target[:3, 3]

        def error(q):
            d.qpos[self.arm_qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            R = d.site_xmat[self.tcp_site].reshape(3, 3)
            return p_t - d.site_xpos[self.tcp_site], Rotation.from_matrix(R_t @ R.T).as_rotvec()

        q = np.clip(np.asarray(q0, dtype=np.float64), self.arm_lo, self.arm_hi)
        e_p, e_r = error(q)
        lam = 1e-2
        for _ in range(max_iters):
            n_p, n_r = float(np.linalg.norm(e_p)), float(np.linalg.norm(e_r))
            if n_p < tol_pos and n_r < tol_rot:
                return q, True, (n_p, n_r)
            mujoco.mj_jacSite(m, d, jacp, jacr, self.tcp_site)
            J = np.vstack([jacp[:, self.arm_dadr], jacr[:, self.arm_dadr]])
            e = np.concatenate([e_p, e_r])
            cost = float(e @ e)
            improved = False
            for _ in range(6):                                   # raise damping until the step helps
                dq = np.linalg.solve(J.T @ J + lam * np.eye(6), J.T @ e)
                big = np.abs(dq).max()
                if big > 0.3:
                    dq *= 0.3 / big
                q_try = np.clip(q + dq, self.arm_lo, self.arm_hi)
                ep_try, er_try = error(q_try)
                if float(ep_try @ ep_try + er_try @ er_try) < cost:
                    q, e_p, e_r = q_try, ep_try, er_try
                    lam = max(lam * 0.3, 1e-6)
                    improved = True
                    break
                lam = min(lam * 10.0, 1e3)
            if not improved:                                      # stalled: at a limit or a local minimum
                error(q)                                          # leave the scratch state consistent with q
                break
        return q, False, (float(np.linalg.norm(e_p)), float(np.linalg.norm(e_r)))

    # ------------------------------------------------------------------ rendering
    def _update(self, with_robot: bool, camera: str = S.HEAD_CAM) -> None:
        self.renderer.update_scene(self.data, camera=camera,
                                   scene_option=self._opt_full if with_robot else self._opt_scene)

    def render_bgr(self, with_robot: bool = True, camera: str = S.HEAD_CAM) -> np.ndarray:
        self._update(with_robot, camera)
        return np.ascontiguousarray(self.renderer.render()[:, :, ::-1])

    def render_depth(self, with_robot: bool = True) -> np.ndarray:
        """Metric depth along the optical axis, meters (0 where nothing is hit within range)."""
        self.renderer.enable_depth_rendering()
        self._update(with_robot)
        depth = self.renderer.render().astype(np.float32)
        self.renderer.disable_depth_rendering()
        depth[depth > 0.98 * self.model.vis.map.zfar * self.model.stat.extent] = 0.0
        return depth

    def render_masks(self, with_robot: bool = True) -> Dict[str, np.ndarray]:
        """Ground-truth object masks (uint8 0/255), keyed like the policy's objects (obj1, ...)."""
        self.renderer.enable_segmentation_rendering()
        self._update(with_robot)
        seg = self.renderer.render()
        self.renderer.disable_segmentation_rendering()
        geom_id, obj_type = seg[:, :, 0], seg[:, :, 1]
        is_geom = (obj_type == int(mujoco.mjtObj.mjOBJ_GEOM)) & (geom_id >= 0)
        body_of = self.model.geom_bodyid[np.clip(geom_id, 0, self.model.ngeom - 1)]   # an object may be several geoms
        return {key: ((body_of == self.body[name]) & is_geom).astype(np.uint8) * 255
                for key, name in self.objects.items()}

    def close(self) -> None:
        self.renderer.close()
