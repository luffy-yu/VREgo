# -*- coding: utf-8 -*-
"""SimCamera -- the Camera interface (inference/interfaces.py) on the simulated head camera."""
from __future__ import annotations

import os
import sys

_INFERENCE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "inference")
if _INFERENCE not in sys.path:                 # inference/ uses flat imports (see control_loop.py)
    sys.path.insert(0, _INFERENCE)

from interfaces import Frame  # noqa: E402


class SimCamera:
    """RGB-D from the head camera: what a RealSense would deliver, robot included."""

    def __init__(self, world):
        self.world = world

    def get_frame(self) -> Frame:
        return Frame(rgb=self.world.render_bgr(with_robot=True),
                     depth_m=self.world.render_depth(with_robot=True),
                     K=self.world.K.copy())

    def close(self) -> None:
        pass
