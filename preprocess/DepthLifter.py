# -*- coding: utf-8 -*-
# @FileName: DepthLifter.py

"""
====================================================================================================
Single-view depth lifting (DepthLifter.py)
====================================================================================================

Description:
    How the robot side locates an object it sees: a keypoint on the object's mask outline is
    lifted into 3D with the camera's depth at that pixel (the median over a few frames), where
    the recordings triangulate keypoints over many views (CamTriangulator). The simulated robot
    (sim/perception.py) uses it with the depth the simulator renders.

Config Keys (DepthLifter.yaml):
    - depth_median_frames   : int   (number of frames to median-filter, default: 5)
    - min_valid_depth_m     : float (minimum acceptable depth in meters, default: 0.1)
    - max_valid_depth_m     : float (maximum acceptable depth in meters, default: 3.0)
====================================================================================================
"""

from typing import Optional

import numpy as np


class DepthLifterEngine:
    """Low-level depth lifting: unprojecting a pixel with its depth."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.depth_median_frames = getattr(cfg, "depth_median_frames", 5)
        self.min_valid_depth_m = getattr(cfg, "min_valid_depth_m", 0.1)
        self.max_valid_depth_m = getattr(cfg, "max_valid_depth_m", 3.0)

    def _is_valid_depth(self, z: float) -> bool:
        """Check whether a depth reading is within the acceptable range."""
        return self.min_valid_depth_m <= z <= self.max_valid_depth_m

    def unproject_pixel(self, u: float, v: float, depth_m: np.ndarray, K: np.ndarray) -> Optional[np.ndarray]:
        """
        Lift a single (u, v) pixel to 3D using the corresponding depth map.

        Args:
            u: Horizontal pixel coordinate.
            v: Vertical pixel coordinate.
            depth_m: (H, W) depth map in meters.
            K: (3, 3) camera intrinsic matrix.

        Returns:
            (3,) numpy array [X, Y, Z] in camera frame, or None if depth is invalid.
        """
        H, W = depth_m.shape[:2]
        vi, ui = int(round(v)), int(round(u))

        # Bounds check
        if vi < 0 or vi >= H or ui < 0 or ui >= W:
            return None

        Z = depth_m[vi, ui]
        if Z <= 0 or not self._is_valid_depth(Z):
            return None

        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        X = (u - cx) * Z / fx
        Y = (v - cy) * Z / fy
        return np.array([X, Y, Z], dtype=np.float64)
