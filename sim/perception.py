# -*- coding: utf-8 -*-
"""
SimPerception -- the Perception interface (inference/interfaces.py) for the simulated rig.

The reference implementation leaves this part to the user ("plug in your detector + pose
estimator here"). It is filled in with the repository's own engines wherever one exists, so
that object poses and the policy image are produced by the code that produced the training data:

    object poses   KptsSelector.select_points          keypoints on the mask outline
                   DepthLifterEngine.unproject_pixel   lifted with depth, median over frames
                   ObjectFrame.estimate_frame_upright  the frame
                   -> the robot-side replacement for multi-view triangulation
    policy image   VisualKptsEngine.process_single_gripper / process_single_obj

Two things are simulator stand-ins, and only these two:

    object masks        MuJoCo's segmentation render, in place of GroundingDINO + SAM2.
    arm removal         a render with the robot's meshes switched off, in place of
                        "segment the arm, inpaint it with LaMa".

Both are the ideal version of the real step. The second barely matters for the released
checkpoint: scripts/eval_openloop.py measures that blanking the image entirely moves its
predictions by about 1 mm.
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "inference")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from interfaces import Frame, ObjectState                      # noqa: E402
from preprocess.DepthLifter import DepthLifterEngine           # noqa: E402
from preprocess.KptsSelector import KeypointsSelectorEngine    # noqa: E402
from preprocess.ObjectFrame import estimate_frame_upright      # noqa: E402
from preprocess.VisualKpts import VisualKptsEngine             # noqa: E402
from utils.utils_io import load_cfg                            # noqa: E402


class SimPerception:
    def __init__(self, world, cfg: dict, T_align: np.ndarray):
        self.world = world
        self.cfg = cfg
        self.anchor_key = cfg.get("anchor_key", "obj1")
        self.selector = KeypointsSelectorEngine(cfg["kptsselector_cfg_path"])
        # KptsSelector.yaml erodes the mask twice (5 px, then 5 px for the "inner edge") before
        # sampling keypoints on its outline -- a safety margin for SAM masks, whose borders are
        # soft. A simulator mask is exact, so the same margin pushes the keypoints ~5 px INSIDE
        # the true silhouette, onto the camera-facing surface: their centroid moves ~11 mm up
        # and 11-18 mm towards the camera, and they span 18 mm vertically where the real
        # recordings' keypoints span 31. With a 1 px margin the simulated keypoints match the
        # real ones (26-35 mm span; centroid 12-18 mm above the lowest point, real: 13-17).
        erode = cfg.get("mask_erosion_px", None)
        if erode is not None:
            self.selector.cfg.kpts_patch_erode = False
            self.selector.cfg.kpts_edge_erode_kernel = int(erode)
        self.lifter = DepthLifterEngine(load_cfg(cfg["depthlifter_cfg_path"]))
        self.vis = VisualKptsEngine(cfg["visualkpts_cfg_path"])
        # the control loop hands make_clean_image() HAND-frame poses; the renderer draws in the EE frame
        self._T_ee_from_hand = np.linalg.inv(np.asarray(T_align, dtype=np.float64))
        self.objects: Dict[str, dict] = {}

    # ------------------------------------------------------------------ one-time
    def estimate_objects(self, frames: List[Frame]) -> Dict[str, ObjectState]:
        masks = self.world.render_masks(with_robot=True)
        if bool(self.cfg.get("locate_without_robot", False)):
            # Locate the objects as they would be seen with the arm out of the way -- which is
            # when preprocessing locates them (before the hand arrives) and when a deployment
            # would. Needed where the arm's starting posture hides part of an object from the
            # head camera: a keypoint outline cut short by the arm moves the object's position.
            masks = self.world.render_masks(with_robot=False)
            depth = self.world.render_depth(with_robot=False)
            frames = [Frame(rgb=f.rgb, depth_m=depth, K=f.K) for f in frames]
        K = np.asarray(frames[0].K, dtype=np.float64)
        T_cam_in_base = self.world.T_cam_in_base
        out: Dict[str, ObjectState] = {}
        for key in sorted(masks):                           # DepthLifter: sorted keys, first is the anchor
            pts2d = self.selector.select_points(masks[key])
            if len(pts2d) < 3:
                raise RuntimeError(f"{key}: only {len(pts2d)} keypoints on its mask -- is it in view?")
            pts3d = []
            for (u, v) in pts2d:
                cands = [p for p in (self.lifter.unproject_pixel(u, v, f.depth_m, K)
                                     for f in frames[: max(1, self.lifter.depth_median_frames)]) if p is not None]
                if cands:
                    pts3d.append(np.median(np.array(cands), axis=0))
            if len(pts3d) < 3:
                raise RuntimeError(f"{key}: fewer than 3 keypoints could be lifted with depth")
            pts3d = np.array(pts3d, dtype=np.float64)
            # the upright frame, as preprocessing gives every object (preprocess/ObjectFrame.py).
            # Preprocessing takes gravity from the recording's world frame (z up); here the base
            # frame is the world, and the robot stands on a level table
            T, info = estimate_frame_upright(pts_cam=pts3d,
                                             gravity_cam=T_cam_in_base[:3, :3].T @ np.array([0.0, 0.0, -1.0]))
            kpts_local = (np.linalg.inv(T) @ np.c_[pts3d, np.ones(len(pts3d))].T).T[:, :3]
            # keypoints pinned to the simulated body, so they can be re-projected as it moves
            T_body = self.world.object_pose(key)
            p_base = (T_cam_in_base @ np.c_[pts3d, np.ones(len(pts3d))].T).T
            self.objects[key] = {"T_in_cam": T, "info": info, "kpts_cam0": pts3d,
                                 "kpts_in_body": (np.linalg.inv(T_body) @ p_base.T).T}
            out[key] = ObjectState(T_in_cam=T.astype(np.float32), kpts_local=kpts_local.astype(np.float32))
        return out

    # ------------------------------------------------------------------ per step
    def keypoints_2d(self, key: str, K: np.ndarray) -> np.ndarray:
        """Where the object's keypoints are in the image NOW.

        The training images draw CoTracker's 2-D tracks, which follow the real object as it is
        carried. The equivalent here is to move the keypoints with the simulated body.
        """
        o = self.objects[key]
        T = np.linalg.inv(self.world.T_cam_in_base) @ self.world.object_pose(key)
        p = (T @ o["kpts_in_body"].T).T[:, :3]
        z = np.where(p[:, 2] > 1e-6, p[:, 2], np.nan)
        return np.stack([K[0, 0] * p[:, 0] / z + K[0, 2], K[1, 1] * p[:, 1] / z + K[1, 2]], axis=1)

    def make_clean_image(self, frame: Frame, ee_poses_in_cam: Dict[str, np.ndarray],
                         grippers: Dict[str, float]) -> np.ndarray:
        K = np.asarray(frame.K, dtype=np.float64)
        img = self.world.render_bgr(with_robot=False)
        for side, T_hand in ee_poses_in_cam.items():        # the loop passes hand-frame poses here
            if T_hand is None:
                continue
            T_ee = np.asarray(T_hand, dtype=np.float64) @ self._T_ee_from_hand
            img = self.vis.process_single_gripper(img, T_ee, bool(grippers.get(side, 0.0) > 0.5), K)
        self.vis.reset_obj_counter()                        # palette order: obj1, obj2, ... as in training
        for key in sorted(self.objects):
            img = self.vis.process_single_obj(img, self.keypoints_2d(key, K))
        return img
