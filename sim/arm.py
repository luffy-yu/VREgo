# -*- coding: utf-8 -*-
"""
SimArm -- the RobotArm interface (inference/interfaces.py) on the simulated WidowX AI.

It reproduces the conventions of the reference implementation's real stack (its Trossen
driver and the adapter around it) rather than inventing its own, so that the same
T_align, the same T_base_in_cam bookkeeping and the same gripper polarity apply:

    driver "raw" tool frame   +x approach, +y left finger, +z up at the zero pose, origin
                              t_flange_tool ahead of the flange           (sim: the `tcp` site)
    EE frame                  raw @ DRIVER_CORRECTION  ->  x = finger spread, y = up, z = approach
    hand frame                EE @ T_align             (done by the control loop, not here)
    gripper scalar            0 = open, 1 = closed
"""
from __future__ import annotations

import numpy as np

# The reference's Trossen driver (RobotArmTrossen._get_correction_matrix()): T_ee = T_raw @ this.
DRIVER_CORRECTION = np.array([[0.0, 0.0, 1.0, 0.0],
                              [1.0, 0.0, 0.0, 0.0],
                              [0.0, 1.0, 0.0, 0.0],
                              [0.0, 0.0, 0.0, 1.0]])


def effective_T_align(robot_cfg: dict) -> np.ndarray:
    """T_align with the gripper pitched down about its finger axis by robot.tool_pitch_deg.

    T_align says how the gripper sits relative to the demonstrator's HAND FRAME
    (hand = EE @ T_align). The hand frame's origin is the thumb-index pinch point and its
    y axis runs wrist -> knuckles, which in the reference's demonstrations (a loaf picked up from
    above) is HORIZONTAL: the hand hovers over the object, palm down, and the fingers curl down
    around it. Taken literally (the template's T_align) the gripper is therefore horizontal too,
    its body trailing behind the tool point at the same height -- exactly where the near half of
    the object is. The palm lands on it and the fingers never get down to it.

    A person's fingertips approach the object from above while the palm stays level. Pitching the
    gripper about its finger-spread axis reproduces that: the tool point is still the pinch
    point, the jaws still open along the same line, but the body rises behind it. Because the
    pitch is folded into T_align, the policy keeps seeing (and commanding) the hand frame it
    was trained on.

        EE'  = EE @ Rx(pitch)          (x = finger-spread axis; +pitch tips the approach axis down)
        hand = EE' @ T_align'   =>   T_align' = Rx(-pitch) @ T_align
    """
    T_align = np.array(robot_cfg["T_align"], dtype=np.float64)
    phi = np.radians(float(robot_cfg.get("tool_pitch_deg", 0.0)))
    Rx = np.array([[1.0, 0.0, 0.0, 0.0],
                   [0.0, np.cos(-phi), -np.sin(-phi), 0.0],
                   [0.0, np.sin(-phi), np.cos(-phi), 0.0],
                   [0.0, 0.0, 0.0, 1.0]])
    return Rx @ T_align


def level_jaws(T_raw: np.ndarray) -> np.ndarray:
    """The raw tool pose turned about its approach axis (x) so that the finger axis (y) is
    horizontal, on the side nearer the commanded one. Raw tool frame at the zero pose: x the
    approach, y towards the left finger, z up."""
    T = np.array(T_raw, dtype=np.float64)
    a = T[:3, 0] / np.linalg.norm(T[:3, 0])
    y = np.cross(np.array([0.0, 0.0, 1.0]), a)
    if np.linalg.norm(y) < 1e-6:                              # approaching straight down: any heading is level
        return T
    y /= np.linalg.norm(y)
    if y @ T[:3, 1] < 0:
        y = -y
    T[:3, 0], T[:3, 1], T[:3, 2] = a, y, np.cross(a, y)
    return T


class SimArm:
    def __init__(self, world, robot_cfg: dict, start_q=None):
        self.world = world
        self.cfg = robot_cfg
        self._T_base_in_cam = np.linalg.inv(world.T_cam_in_base)
        self._inv_corr = np.linalg.inv(DRIVER_CORRECTION)
        # the driver clamps the tool's base-frame height; expressed here above the table
        z = robot_cfg.get("safe_z_above_table", None)
        self.safe_z_min = None if z is None else world.z_table + float(z)
        self.gripper_state = robot_cfg.get("gripper_state", "commanded")
        self.start_q = np.zeros(6) if start_q is None else np.asarray(start_q, dtype=np.float64)
        # What to do with a target the arm cannot reach exactly:
        #   reject   refuse it, as the Trossen driver does ("inverse kinematics failed"). The
        #            controller then skips the step -- and since a deterministic policy asks for
        #            the same thing again, the arm stays put for the rest of the episode.
        #   closest  go to the nearest pose the solver found and keep going: the arm slides
        #            along the edge of its workspace instead of freezing.
        self.ik_fallback = str(robot_cfg.get("ik_fallback", "closest")).lower()
        self._closed_cmd = False
        self.ik_failures = 0          # targets with no exact solution
        self.ik_miss_max = (0.0, 0.0)  # worst (m, rad) accepted under "closest"
        self.z_clamps = 0
        # robot.level_jaws (off by default): the gripper takes the hand's approach direction but
        # not its roll about it -- the jaws close along a horizontal line. A hand pinching a
        # cube is rolled 20-35 deg in the pilot takes; a rigid gripper copying that holds the
        # cube tilted, and a cube let go tilted onto four studs tips off them.
        self.level_jaws = bool(robot_cfg.get("level_jaws", False))
        # The roll the leveling took off the last command, as a tool-frame rotation about the
        # approach axis. get_T_ee_in_cam puts it back: the policy is told the hand it asked
        # for, roll and all, and so sees (as its hand token and as the gripper drawn into its
        # image) what it saw in training, where the drawn gripper always has the hand's roll.
        # Told the leveled pose, a policy never predicts the grasp (seen in the first bulk evaluation).
        self._roll_back = np.eye(4)

    # ---------------------------------------------------------------- RobotArm interface
    @property
    def T_base_in_cam(self) -> np.ndarray:
        """Hand-eye extrinsic. Known exactly here; on a real rig it comes from calibration."""
        return self._T_base_in_cam

    def get_T_ee_in_cam(self) -> np.ndarray:
        """The tool as the policy is told it: where it is, with the roll it was asked for (above)."""
        return self._T_base_in_cam @ self.world.tcp_pose() @ self._roll_back @ DRIVER_CORRECTION

    def raw_from_ee_in_cam(self, T_ee_in_cam: np.ndarray) -> np.ndarray:
        """EE pose in the camera frame -> the driver's raw tool pose in the base frame."""
        T = np.linalg.inv(self._T_base_in_cam) @ np.asarray(T_ee_in_cam, dtype=np.float64) @ self._inv_corr
        if self.level_jaws:
            T = level_jaws(T)
        return T

    def move_ee_in_cam(self, T_ee_in_cam: np.ndarray, duration: float, blocking: bool = False) -> bool:
        T_raw = self.raw_from_ee_in_cam(T_ee_in_cam)
        if self.safe_z_min is not None and T_raw[2, 3] < self.safe_z_min:
            T_raw[2, 3] = self.safe_z_min
            self.z_clamps += 1
        q, ok, miss = self.world.ik(T_raw, q_seed=self.world.arm_target())
        if not ok:
            self.ik_failures += 1
            if self.ik_fallback != "closest":
                return False
            self.ik_miss_max = (max(self.ik_miss_max[0], miss[0]), max(self.ik_miss_max[1], miss[1]))
        if self.level_jaws:                                    # the roll leveling took off (see __init__)
            asked = np.linalg.inv(self._T_base_in_cam) @ np.asarray(T_ee_in_cam, dtype=np.float64) @ self._inv_corr
            self._roll_back = np.eye(4)
            self._roll_back[:3, :3] = T_raw[:3, :3].T @ asked[:3, :3]
        self.world.set_arm_target(q, duration)
        if blocking:
            self.world.advance(duration)
        return True

    def get_gripper(self) -> float:
        if self.gripper_state == "measured":
            return 1.0 - self.world.gripper_opening()
        return 1.0 if self._closed_cmd else 0.0

    def set_gripper(self, value: float, blocking: bool = False) -> None:
        self._closed_cmd = bool(value > 0.5)
        self.world.set_gripper(self._closed_cmd)
        if blocking:
            self.world.advance(1.0)

    def go_home(self, blocking: bool = True, duration: float = 3.0) -> None:
        self.world.set_arm_target(self.start_q, duration)
        if blocking:
            self.world.advance(duration)

    def close(self) -> None:
        pass
