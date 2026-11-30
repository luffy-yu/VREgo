# -*- coding: utf-8 -*-
# @FileName: PicoHands.py

"""
====================================================================================================
PICO Hand Tracking -> MPS-shaped Hand Records (PicoHands.py)
====================================================================================================

Description:
    Re-expresses OpenXR hand tracking (26 joints per hand, from the PICO runtime) as the records
    Project Aria's MPS hand tracking would have produced, so that the UNMODIFIED
    preprocess.AriaHands.AriaHandsGenerator can consume them. Nothing about grasp detection,
    hand selection, temporal cleaning, the pinch-frame construction or trajectory smoothing is
    reimplemented here -- all of that stays upstream code, which is what makes a policy's
    "hand" mean the same thing whichever device recorded it.

    AriaHandsGenerator reads exactly these fields from each MPS frame:

        frame.right_hand / frame.left_hand            -> hand record, or None
        hand.confidence                               -> float
        hand.landmark_positions_device                -> 21 x (3,)   in the device frame
        hand.wrist_and_palm_normal_device.palm_normal_device
        hand.wrist_and_palm_normal_device.wrist_normal_device

    so those are the fields the small dataclasses below provide.

The three things that cannot simply be copied across:

    1. JOINT SET. MPS has 21 landmarks, OpenXR 26. The 20 non-palm landmarks correspond
       one-to-one (verified anatomically: on both trackers the index finger's segments are
       ~38/24/22 mm). OpenXR's four finger metacarpal joints and the thumb metacarpal have no
       MPS counterpart and are dropped.

    2. PALM CENTER. Not the same point. OpenXR puts its palm joint at the center of the middle
       metacarpal (measured on PICO: 64% of the way from wrist to middle knuckle); MPS puts
       PALM_CENTER near its distal end (79%). Copying it across would be ~3 cm off, so it is
       re-synthesized from the wrist and knuckles instead.

    3. NORMALS. OpenXR provides joint orientations, MPS provides two normal vectors. Rather
       than trust a runtime's orientation convention, both normals are rebuilt from joint
       POSITIONS (which are verified against the image by reprojection) using constants fitted
       to real MPS output.

Calibration (fitted to the MPS output of two of the reference method's released recordings):
    Everything is expressed in a local palm frame built from three landmarks,
        e1 = unit(index_knuckle - wrist)
        e3 = unit(cross(index_knuckle - wrist, pinky_knuckle - wrist))
        e2 = cross(e3, e1)
    in which MPS's quantities turn out to be constants:
        wrist normal   residual 0.00 deg (exactly rigid)
        palm normal    residual 0.5-1.8 deg   (11.2-11.5 deg if the bare e3 is used instead)
        palm center    residual 0.2-0.7 mm
    A left hand is the mirror image of a right hand, so its constants are the right hand's
    with the e3 component negated. The fit did not assume this; it came out that way to
    0.00 deg (wrist normal), 2.2 deg (palm normal) and 0.9% of the palm span (palm center),
    and the symmetric average is what is stored below.

What is NOT available from the PICO runtime:
    A confidence value. MPS reports one per hand and the pipeline thresholds on it (0.8). OpenXR
    reports only "tracked" or "not tracked", so a tracked hand is given confidence 1.0. The
    consequence is real and worth knowing: with Aria, low-confidence frames are dropped; with
    PICO they are kept, and the runtime reports "tracked" even on frames where it is visibly
    struggling under occlusion.
====================================================================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from preprocess.PicoSource import PicoEpisode, PicoHandSample

# MPS landmark index -> OpenXR joint slot (XR_HAND_JOINT_*_EXT).
#   OpenXR: 0 Palm, 1 Wrist, then per finger [Metacarpal, Proximal, Intermediate, Distal, Tip]
#           (the thumb has no Intermediate): thumb 2-5, index 6-10, middle 11-15,
#           ring 16-20, little 21-25.
#   MPS's "PROXIMAL" is the knuckle (MCP) and its thumb "INTERMEDIATE" is the thumb MCP.
OPENXR_SLOT_FOR_MPS_LANDMARK = np.array([
    5,    #  0 THUMB_FINGERTIP      <- ThumbTip
    10,   #  1 INDEX_FINGERTIP      <- IndexTip
    15,   #  2 MIDDLE_FINGERTIP     <- MiddleTip
    20,   #  3 RING_FINGERTIP       <- RingTip
    25,   #  4 PINKY_FINGERTIP      <- LittleTip
    1,    #  5 WRIST                <- Wrist
    3,    #  6 THUMB_INTERMEDIATE   <- ThumbProximal   (thumb MCP)
    4,    #  7 THUMB_DISTAL         <- ThumbDistal     (thumb IP)
    7,    #  8 INDEX_PROXIMAL       <- IndexProximal   (knuckle)
    8,    #  9 INDEX_INTERMEDIATE   <- IndexIntermediate
    9,    # 10 INDEX_DISTAL         <- IndexDistal
    12,   # 11 MIDDLE_PROXIMAL      <- MiddleProximal
    13,   # 12 MIDDLE_INTERMEDIATE  <- MiddleIntermediate
    14,   # 13 MIDDLE_DISTAL        <- MiddleDistal
    17,   # 14 RING_PROXIMAL        <- RingProximal
    18,   # 15 RING_INTERMEDIATE    <- RingIntermediate
    19,   # 16 RING_DISTAL          <- RingDistal
    22,   # 17 PINKY_PROXIMAL       <- LittleProximal
    23,   # 18 PINKY_INTERMEDIATE   <- LittleIntermediate
    24,   # 19 PINKY_DISTAL         <- LittleDistal
    0,    # 20 PALM_CENTER          <- (placeholder; re-synthesized, see module docstring)
], dtype=np.int64)

MPS_WRIST, MPS_INDEX_MCP, MPS_MIDDLE_MCP, MPS_PINKY_MCP, MPS_PALM = 5, 8, 11, 17, 20

# Constants in the local palm frame, RIGHT hand. Symmetric average of the per-side fits
# (module docstring, "Calibration"); the left hand negates the e3 component.
_PALM_NORMAL_LOCAL_RIGHT = np.array([-0.08027, 0.17685, 0.98078])
_WRIST_NORMAL_LOCAL_RIGHT = np.array([0.07382, 0.16247, 0.98395])
_PALM_CENTER_LOCAL_RIGHT = np.array([0.84666, 0.17906, 0.11156])   # x wrist->middle-knuckle span
_MIRROR = np.array([1.0, 1.0, -1.0])


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-12)


def local_palm_frame(L: np.ndarray) -> np.ndarray:
    """Columns (e1, e2, e3) of the local palm frame for a (21, 3) MPS-ordered landmark array.
    PALM_CENTER (row 20) is not used, so this is valid before the palm is synthesized."""
    a = L[MPS_INDEX_MCP] - L[MPS_WRIST]
    b = L[MPS_PINKY_MCP] - L[MPS_WRIST]
    e1 = _unit(a)
    e3 = _unit(np.cross(a, b))
    e2 = np.cross(e3, e1)
    return np.column_stack([e1, e2, e3])


@dataclass
class WristAndPalmNormals:
    """Mirror of projectaria_tools' WristAndPalmNormals, device frame."""
    palm_normal_device: np.ndarray
    wrist_normal_device: np.ndarray


@dataclass
class MpsLikeHand:
    """Mirror of one MPS hand record, restricted to what AriaHandsGenerator reads."""
    confidence: float
    landmark_positions_device: List[np.ndarray]          # 21 x (3,)
    wrist_and_palm_normal_device: WristAndPalmNormals


@dataclass
class MpsLikeHandFrame:
    """Mirror of one MPS HandTrackingResult (one video frame)."""
    left_hand: Optional[MpsLikeHand] = None
    right_hand: Optional[MpsLikeHand] = None


def mps_hand_from_openxr(joints_device: np.ndarray, side: str,
                         confidence: float = 1.0) -> MpsLikeHand:
    """Build one MPS-shaped hand from 26 OpenXR joint positions in the device frame.

    Args:
        joints_device: (26, 3) OpenXR joints in the head ("device") frame, meters.
        side: "left" or "right" -- selects the mirrored constants.
        confidence: MPS-style confidence. OpenXR has no equivalent; see module docstring.
    """
    if joints_device.shape != (26, 3):
        raise ValueError(f"expected (26, 3) OpenXR joints, got {joints_device.shape}")
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    mirror = _MIRROR if side == "left" else np.ones(3)

    L = joints_device[OPENXR_SLOT_FOR_MPS_LANDMARK].astype(np.float64).copy()   # (21, 3)
    R = local_palm_frame(L)
    span = float(np.linalg.norm(L[MPS_MIDDLE_MCP] - L[MPS_WRIST]))

    # PALM_CENTER: re-synthesized at MPS's location rather than copied from OpenXR's.
    L[MPS_PALM] = L[MPS_WRIST] + R @ (_PALM_CENTER_LOCAL_RIGHT * mirror * span)

    normals = WristAndPalmNormals(
        palm_normal_device=_unit(R @ (_PALM_NORMAL_LOCAL_RIGHT * mirror)),
        wrist_normal_device=_unit(R @ (_WRIST_NORMAL_LOCAL_RIGHT * mirror)),
    )
    return MpsLikeHand(
        confidence=float(confidence),
        landmark_positions_device=[L[i].copy() for i in range(21)],
        wrist_and_palm_normal_device=normals,
    )


def build_mps_like_hands(episode: PicoEpisode, start_idx: int, end_idx: int) -> List[MpsLikeHandFrame]:
    """One MpsLikeHandFrame per video frame in [start_idx, end_idx].

    A frame with no runtime sample for a hand yields None for that hand, which is exactly how
    MPS represents an undetected hand and how AriaHandsGenerator expects it.
    """
    frames: List[MpsLikeHandFrame] = []
    for idx in range(start_idx, end_idx + 1):
        rec = MpsLikeHandFrame()
        for side in ("left", "right"):
            sample: Optional[PicoHandSample] = episode.hand(side, idx)
            if sample is None:
                continue
            hand = mps_hand_from_openxr(sample.joints_device, side)
            if side == "left":
                rec.left_hand = hand
            else:
                rec.right_hand = hand
        frames.append(rec)
    return frames
