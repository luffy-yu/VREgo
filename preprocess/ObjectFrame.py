# -*- coding: utf-8 -*-
# @FileName: ObjectFrame.py

"""
====================================================================================================
Object frames from located keypoints (ObjectFrame.py)
====================================================================================================

[VREgo] One frame for every object of the cube tasks: `upright`. A cube, a tray seen from above
or a block about as wide as it is tall has no axes that the spread of its keypoints could
decide (noise would), so the frame takes nothing from the object but its position, and gravity
and the camera give the axes. CamTriangulator uses it for the recorded objects, and
sim/perception.py for the objects the simulated robot sees.

The reference pipeline also offers PCA-based frames and one from Orient-Anything V2; neither is
used for these tasks, so neither is included.
====================================================================================================
"""

from typing import Tuple

import numpy as np


def estimate_frame_upright(
    pts_cam: np.ndarray,
    gravity_cam: np.ndarray,
) -> Tuple[np.ndarray, dict]:
    """
    Frame for objects whose outline has no usable axes: a cube, a ball, a block about as wide
    as it is tall. It takes nothing from the object but its position:

        - Origin: keypoint centroid.
        - Y-Axis: gravity (down).
        - X-Axis: camera-right, made horizontal.
        - Z-Axis: cross(X, Y), i.e. the camera's forward direction, made horizontal.

    The result is the camera's own frame, leveled. It carries where the object is and which
    way is down, and nothing about how the object is turned -- so the recordings have to
    place the object the same way every time.

    Args:
        pts_cam:     (N, 3) 3D keypoints in camera frame.
        gravity_cam: (3,) direction of gravity in the same camera frame (need not be unit).

    Returns:
        T_o2c: (4, 4) Object-to-Camera transformation matrix.
        info:  Dict with 'method' for diagnostics.
    """
    assert pts_cam.ndim == 2 and pts_cam.shape[1] == 3
    t = pts_cam.mean(axis=0)

    y_axis = np.asarray(gravity_cam, dtype=np.float64).reshape(3)
    y_axis = y_axis / (np.linalg.norm(y_axis) + 1e-12)

    cam_right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_proj = cam_right - np.dot(cam_right, y_axis) * y_axis
    if np.linalg.norm(x_proj) < 1e-3:
        raise ValueError("camera-right is parallel to gravity; the upright frame is undefined")
    x_axis = x_proj / np.linalg.norm(x_proj)
    z_axis = np.cross(x_axis, y_axis)

    T_o2c = np.eye(4, dtype=np.float64)
    T_o2c[:3, :3] = np.stack([x_axis, y_axis, z_axis], axis=1)
    T_o2c[:3, 3] = t

    info = {
        "method": "upright"
    }
    return T_o2c, info
