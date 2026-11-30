# -*- coding: utf-8 -*-
"""
Builds the simulated scene around MuJoCo Menagerie's Trossen WidowX AI follower: the arm, the
table, the cameras, and the task's objects, which a config lists under `sim.objects` (built by
sim/objects.py).

Frames
------
WORLD is the robot BASE frame: +x forward (out of the arm), +y left, +z up, origin on the table
under the base. Everything else is placed relative to it.

The head camera is described by its OpenCV optical frame (+x right, +y down, +z forward), which
is the frame every pose of the pipeline is expressed in (see inference/interfaces.py).

Why the camera sits where it does
---------------------------------
In the reference's released demonstrations the right hand does not reach "forward" in the image.
Measured on that dataset (hand frame of preprocess/AriaHands: y = wrist->fingers, x = thumb->index):

    hand y (approach)  ~ (-0.98, +-0.1, +-0.2) in the camera frame   -> points to the camera's LEFT,
                                                                       horizontal (within ~3 deg)
    hand z             ~ straight up                                  -> palm down
    hand x (pinch)     ~ horizontal, away from the camera

The policy outputs that orientation in absolute camera coordinates, so the arm has to be able to
point its gripper to the camera's left with the jaws opening along the viewing direction, over a
half-meter sweep. A 6-DoF arm whose wrist yaws only +-90 deg can do that from one place: the
right-hand end of the workspace, facing across it, as the demonstrator's right forearm does. So:
base +x = camera left, and the camera looks along base -y from the base's left-hand side.
(Mounted like a shoulder -- beside the camera, facing the table -- the same arm would need more
than 90 deg of wrist yaw for the first half of every demonstration.)

Where the base stands along that line, how high, and how the gripper is pitched relative to the
hand are chosen together; see sim/arm.py:effective_T_align and sim/check_reach.py.
"""
from __future__ import annotations

import os
from typing import Dict, Tuple

import mujoco
import numpy as np

from sim.objects import add_object

HEAD_CAM = "head_cam"
SIDE_CAM = "side_cam"          # an observer's view for videos; the policy never sees it
TCP_SITE = "tcp"
ARM_JOINTS = [f"joint_{i}" for i in range(6)]
GRIPPER_JOINT = "right_carriage_joint"

# Geom groups. Menagerie puts the robot's visual meshes in group 1 and its collision meshes in
# 3/4; the scene goes in group 0, so "render without the robot" is "render group 0 only".
GROUP_SCENE, GROUP_ROBOT_VISUAL = 0, 1


def menagerie_arm_xml() -> str:
    root = os.environ.get("MUJOCO_MENAGERIE", "/opt/mujoco_menagerie")
    path = os.path.join(root, "trossen_wxai", "wxai_follower.xml")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Set MUJOCO_MENAGERIE to a mujoco_menagerie checkout.")
    return path


def camera_pose(pos, pitch_deg: float, yaw_deg: float = 0.0, roll_deg: float = 0.0) -> np.ndarray:
    """Pose of an OpenCV optical frame in a frame with the base's axes (+x forward, +y left, +z up).

    At yaw 0 the camera looks along base -y (see the module docstring), pitched `pitch_deg` below
    horizontal, image x pointing along base -x. `yaw_deg` turns it about the vertical,
    `roll_deg` about its own optical axis.
    """
    th = np.radians(pitch_deg)
    z = np.array([0.0, -np.cos(th), -np.sin(th)])        # optical axis
    x = np.array([-1.0, 0.0, 0.0])                       # image right
    y = np.cross(z, x)                                   # image down
    R = np.stack([x, y, z], axis=1)
    yaw, roll = np.radians(yaw_deg), np.radians(roll_deg)
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    Rr = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = Rz @ R @ Rr
    T[:3, 3] = np.asarray(pos, dtype=np.float64)
    return T


def intrinsics(w: int, h: int, f: float) -> np.ndarray:
    """Pinhole K with the principal point at the image center, in pixel-center coordinates
    (pixel (i, j) is centered on (i, j)) -- which is what MuJoCo's symmetric frustum renders."""
    return np.array([[f, 0.0, (w - 1) / 2.0], [0.0, f, (h - 1) / 2.0], [0.0, 0.0, 1.0]])


def _quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=np.float64).reshape(-1))
    return q


def build_model(cfg: dict, layout: dict) -> Tuple[mujoco.MjModel, np.ndarray]:
    """Compile the scene for one layout (see sim/layouts.py). Returns (model, K).

    The table top is z = -sim.base_height in the base frame: the arm stands on a riser of that
    height (0 = bolted to the table).
    """
    sim = cfg["sim"]
    cam = sim["camera"]
    w, h, f = int(cam["w"]), int(cam["h"]), float(cam["f"])
    z_table = -float(sim.get("base_height", 0.0))

    spec = mujoco.MjSpec.from_file(menagerie_arm_xml())
    spec.option.timestep = float(sim.get("timestep", 0.002))
    spec.visual.global_.offwidth = max(w, 640)
    spec.visual.global_.offheight = max(h, 480)
    # The model ships one keyframe sized for the bare arm; it stops being valid once bodies with
    # their own joints are added.
    for key in list(spec.keys):
        spec.delete(key)

    wb = spec.worldbody
    wb.add_light(pos=[0.4, 0.3, 1.5], dir=[0.0, 0.0, -1.0], diffuse=[0.7, 0.7, 0.7], castshadow=False)
    wb.add_light(pos=[0.4, 1.0, 0.8], dir=[0.0, -0.8, -0.6], diffuse=[0.35, 0.35, 0.35], castshadow=False)

    box, cyl, plane = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_PLANE
    t = sim["table"]
    half = [t["size"][0] / 2.0, t["size"][1] / 2.0, t["thickness"] / 2.0]
    wb.add_geom(name="table", type=box, size=half, pos=[t["center"][0], t["center"][1], z_table - half[2]],
                rgba=t.get("rgba", [0.62, 0.50, 0.38, 1.0]), friction=[1.0, 0.005, 0.0001], group=GROUP_SCENE)
    wb.add_geom(name="floor", type=plane, size=[3.0, 3.0, 0.05], pos=[0.0, 0.0, z_table - 0.75],
                rgba=[0.30, 0.31, 0.33, 1.0], group=GROUP_SCENE)
    if z_table < -1e-6:                                   # the riser the arm stands on
        wb.add_geom(name="riser", type=box, size=[0.07, 0.07, -z_table / 2.0], pos=[0.0, 0.0, z_table / 2.0],
                    rgba=[0.2, 0.2, 0.2, 1.0], group=GROUP_ROBOT_VISUAL, contype=0, conaffinity=0)

    # --- the task's objects, described object by object (sim/objects.py)
    names = object_bodies(cfg)
    xy = np.array([layout["objects"][k]["xy"] for k in sorted(sim["objects"])], dtype=np.float64)
    for k, o in sorted(sim["objects"].items()):
        add_object(wb, names[k], o, layout["objects"][k]["xy"], float(layout["objects"][k].get("yaw", 0.0)), z_table)
    mid = 0.5 * (xy.min(axis=0) + xy.max(axis=0))
    # far enough back for the observer to see every object (its view is ~64 deg wide)
    dist = max(0.62, (0.5 * float(np.ptp(xy[:, 0])) + 0.22) / 0.62)
    return _finish(spec, cfg, layout, z_table, mid_x=float(mid[0]), look_y=float(mid[1]), dist=dist)


def _finish(spec, cfg: dict, layout: dict, z_table: float, mid_x: float, look_y: float,
            dist: float) -> Tuple[mujoco.MjModel, np.ndarray]:
    """Tool point and cameras, then compile. `mid_x`, `look_y`: the middle of the work, which
    the observer camera looks at from `dist` beyond it."""
    cam = cfg["sim"]["camera"]
    w, h, f = int(cam["w"]), int(cam["h"]), float(cam["f"])
    wb = spec.worldbody

    # --- tool point. The Trossen driver reports the pose of the flange offset by t_flange_tool;
    # the example config sets 0.145 m (Menagerie's own `ee_gripper_link` site is the driver
    # default, 0.156 m). link_6's origin is the flange.
    link6 = spec.body("link_6")
    link6.add_site(name=TCP_SITE, pos=[float(cfg["robot"].get("t_flange_tool", 0.145)), 0.0, 0.0],
                   size=[0.004, 0.004, 0.004], rgba=[0.1, 0.9, 0.1, 1.0], group=5)

    # --- head camera. Layouts are in the table frame (z = 0 at the table top).
    T_cam = np.array(layout["T_cam_in_table"], dtype=np.float64).copy()
    T_cam[2, 3] += z_table
    R_mj = T_cam[:3, :3] @ np.diag([1.0, -1.0, -1.0])     # MuJoCo cameras look along -z, +y up
    wb.add_camera(name=HEAD_CAM, pos=T_cam[:3, 3], quat=_quat(R_mj),
                  fovy=float(np.degrees(2.0 * np.arctan(h / (2.0 * f)))))

    # --- observer camera: from the far side of the table, level with the work, looking back
    # towards the head camera -- the view in which heights and the grasp are easy to read.
    eye = np.array([mid_x + 0.05, look_y - dist, z_table + 0.22])
    look = np.array([mid_x, look_y, z_table + 0.08]) - eye
    look /= np.linalg.norm(look)
    right = np.cross(look, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    R_side = np.stack([right, np.cross(right, look), -look], axis=1)      # MuJoCo camera axes: x right, y up, -z view
    wb.add_camera(name=SIDE_CAM, pos=eye, quat=_quat(R_side), fovy=50.0)

    return spec.compile(), intrinsics(w, h, f)


def object_bodies(cfg: dict) -> Dict[str, str]:
    """The policy's object keys (obj1, obj2, ...) -> the names of their bodies in the model."""
    return {k: str(o.get("name", k)) for k, o in sorted(cfg["sim"]["objects"].items())}
