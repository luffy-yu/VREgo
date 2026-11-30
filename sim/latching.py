# -*- coding: utf-8 -*-
"""
Object latching as the TRAINING DATA has it.

"Latching" decides what an object's token does once the hand closes: stay at the pose that
was estimated at the start, or ride along with the hand. Two pieces of the repository answer
differently:

    preprocess/DatasetGen.py  (wrote every training_data.json)
        - the anchor object is never latched ("skip the virtual static anchor");
        - on an open -> closed transition, the nearest OTHER object is latched if it is within
          0.20 m of the hand, and then follows the hand;
        - a latched object stays where it was when the hand opens again.

    inference/control_loop.py: latch_objects()  (the reference's deployment template)
        - latches the nearest object INCLUDING the anchor, and snaps it back to its initial
          pose on release. Its docstring says this mirrors DatasetGen.

The reference's released data follows the first: in its bread-serving task the anchor IS the
object being carried (the bread), and its T_obj_to_world is identical in all 864 training frames of a recording
while the hand moves it 28 cm. scripts/eval_openloop.py measures the cost of the template's
version on held-out data (predictions shift by ~1 cm on average, ~1.8 cm at the end of the
horizon).

`latch_objects_datasetgen` has latch_objects()'s signature and DatasetGen's behavior, so it
can be passed straight to control_loop.run_loop(latch_fn=...).
"""
from __future__ import annotations

import os
import sys
from typing import Dict

import numpy as np

_INFERENCE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "inference")
if _INFERENCE not in sys.path:
    sys.path.insert(0, _INFERENCE)

from interfaces import ObjectState  # noqa: E402

_STATE = "_datasetgen"


def latch_objects_datasetgen(
    static_objs: Dict[str, ObjectState],
    hands_in_cam: Dict[str, np.ndarray],
    grippers: Dict[str, float],
    latches: dict,
    anchor_key: str,
    grasp_threshold: float = 0.5,
    latch_dist_thresh: float = 0.20,
    relocate=None,
) -> Dict[str, ObjectState]:
    """`relocate(key, T_in_cam) -> T_in_cam`, if given, is applied to an object's token when the
    hand lets go of it -- the simulation's counterpart of DatasetGen's relocate_after_release."""
    st = latches.setdefault(_STATE, {"dynamic": {k: np.array(v.T_in_cam, dtype=np.float64) for k, v in static_objs.items()},
                                     "sides": {}})
    dyn = st["dynamic"]
    for side, T_h in hands_in_cam.items():
        s = st["sides"].setdefault(side, {"is_grasping": False, "latched": None, "T_lock": None, "has_released": False})
        is_grasp = grippers.get(side, 0.0) > grasp_threshold
        if not is_grasp:
            s["has_released"] = True

        if is_grasp and not s["is_grasping"] and s["has_released"] and T_h is not None:
            s["is_grasping"] = True
            best, best_d = None, float("inf")
            for k in static_objs:
                if k == anchor_key:                       # DatasetGen: the anchor is the fixed reference
                    continue
                d = float(np.linalg.norm(T_h[:3, 3] - dyn[k][:3, 3]))
                if d < best_d:
                    best, best_d = k, d
            if best is not None and best_d < latch_dist_thresh:
                s["latched"], s["T_lock"] = best, np.linalg.inv(T_h) @ dyn[best]
            else:
                s["latched"], s["T_lock"] = None, None
        elif not is_grasp and s["is_grasping"]:
            if relocate is not None and s["latched"] is not None:
                dyn[s["latched"]] = np.asarray(relocate(s["latched"], dyn[s["latched"]]), dtype=np.float64)
            s["is_grasping"], s["latched"], s["T_lock"] = False, None, None

        if s["is_grasping"] and s["latched"] is not None and T_h is not None:
            dyn[s["latched"]] = np.asarray(T_h, dtype=np.float64) @ s["T_lock"]
        latches[side] = (s["latched"], s["T_lock"]) if s["latched"] is not None else None

    return {k: ObjectState(dyn[k].astype(np.float32), static_objs[k].kpts_local) for k in static_objs}
