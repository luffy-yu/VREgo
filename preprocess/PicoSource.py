# -*- coding: utf-8 -*-
# @FileName: PicoSource.py

"""
====================================================================================================
EgoKit / PICO 4 Ultra Episode Reader (PicoSource.py)
====================================================================================================

Description:
    Read-only access to one EgoKit episode recorded on a PICO 4 Ultra headset, expressed in the
    conventions the rest of the pipeline assumes. It is the PICO counterpart of the VRS + MPS
    providers used for Project Aria, and it is the ONLY module that knows how EgoKit stores
    things. Everything above it (PicoCam, PicoHands, PicoPreprocess) works in the pipeline's terms.

What an EgoKit episode contains:
    <episode>/metadata.json
    <episode>/headset/cam_stereo.mp4        side-by-side stereo, left eye = camera0
    <episode>/headset/headset_data.hdf5
        camera0/, camera1/                  intrinsic (3x3), extrinsic (4x4, camera -> head)
        transforms/camera                   head pose per video frame   [px py pz qx qy qz qw]
        transforms/{left,right}_NN_<Joint>  26 OpenXR hand joints, same layout
        transforms/*_frame_index            video frame each row belongs to
    <episode>/headset/headset.log           wall-clock of the first/last video frame

How this maps onto what Aria + MPS provide:
    Aria RGB stream (rectified)        <-  left eye of cam_stereo.mp4 (already rectified)
    MPS closed-loop trajectory         <-  transforms/camera     (headset inside-out tracking)
    device calibration (T_device_cam)  <-  camera0/extrinsic     (camera -> head)
    MPS hand tracking                  <-  transforms/{left,right}_*  (runtime hand tracking)
    MPS semidense point cloud          <-  not available, and not used by the pipeline

Three conventions are converted here, each of which fails silently if skipped:

    1. WORLD UP AXIS. EgoKit records in the OpenXR play space (+Y up, -Z forward). MPS's world
       is gravity-aligned with +Z up, and AriaSlam.py measures head yaw as rotation about
       world Z. Feeding it a Y-up world makes "yaw rate" measure head roll instead, which
       corrupts phase segmentation without raising anything. All world-frame outputs here are
       re-expressed Z-up via the fixed rotation WORLD_ZUP_FROM_OPENXR.

    2. EXTRINSIC Z SIGN. The raw xrGetCameraExtrinsicsPICO translation has the opposite Z sign
       to physical reality (a see-through camera cannot sit behind the eyes). It is decided
       from the geometry, not from the recorder name: the optical axis must map to head -Z,
       and the camera must then lie at head -Z too.

    3. HANDEDNESS OF THE RECORDER. Episodes from the older Unity recorder store LEFT-handed
       poses and need a basis change, not a sign flip. Only right-handed OpenXR episodes are
       supported; anything else is rejected rather than converted on a guess.

Frame association is exact: a hand sample belongs to a video frame only if its frame_index
equals that frame. There is no nearest-row fallback, because that pairs a frame with a stale
pose and looks completely plausible.
====================================================================================================
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import cv2
import h5py
import numpy as np

# OpenXR play space (x right, y up, z back)  ->  MPS-like world (x right, y forward, z up).
# A proper rotation (+90 deg about X): det = +1, so handedness is preserved.
WORLD_ZUP_FROM_OPENXR = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0],
    [0.0, 1.0, 0.0],
], dtype=np.float64)

N_OPENXR_JOINTS = 26
SIDES = ("left", "right")

# Optional file in the episode directory: {"first": a, "last": b} keeps frames a..b only.
FRAMES_FILE = "frames.json"


def quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Unit quaternion (x, y, z, w) -> 3x3 rotation matrix."""
    x, y, z, w = (float(v) for v in q)
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ], dtype=np.float64)


def _attr_str(attrs, key: str) -> Optional[str]:
    if key not in attrs:
        return None
    v = attrs[key]
    return v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v)


@dataclass
class PicoHandSample:
    """One hand at one video frame. Positions only: joint orientations are not used, because
    the hand frame the policy trains on is built from landmark positions."""
    joints_device: np.ndarray   # (26, 3) in the head ("device") frame, OpenXR joint order
    joints_world: np.ndarray    # (26, 3) in the Z-up world frame


class PicoEpisode:
    """Read-only view of one EgoKit episode, in the pipeline's conventions."""

    def __init__(self, episode_dir: str, eye: str = "left", allow_unverified_basis: bool = False,
                 frame_range: Optional[Tuple[int, int]] = None, use_frames_file: bool = True):
        if eye not in SIDES:
            raise ValueError(f"eye must be 'left' or 'right', got {eye!r}")
        self.episode_dir = episode_dir
        self.eye = eye

        headset = os.path.join(episode_dir, "headset")
        self.h5_path = os.path.join(headset, "headset_data.hdf5")
        self.video_path = os.path.join(headset, "cam_stereo.mp4")
        self.log_path = os.path.join(headset, "headset.log")
        for p in (self.h5_path, self.video_path):
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"Not an EgoKit episode: missing {p}. Expected "
                    f"<episode>/headset/{{headset_data.hdf5, cam_stereo.mp4}}.")

        with h5py.File(self.h5_path, "r") as h:
            self._check_basis(h, allow_unverified_basis)
            cam = "camera0" if eye == "left" else "camera1"
            if cam not in h or "intrinsic" not in h[cam] or "extrinsic" not in h[cam]:
                raise KeyError(
                    f"{self.h5_path} has no {cam}/{{intrinsic, extrinsic}}. World-space hand "
                    f"recovery needs both; episodes recorded before calibration was captured "
                    f"cannot be used.")
            self.K_native = h[cam]["intrinsic"][:].astype(np.float64)
            self.T_head_cam, self.extrinsic_note = self._normalise_extrinsic(
                h[cam]["extrinsic"][:].astype(np.float64))

            T = h["transforms"]
            head = T["camera"][:].astype(np.float64)                      # (rows, 7)
            head_idx = (T["camera_frame_index"][:].astype(np.int64)
                        if "camera_frame_index" in T else np.arange(len(head)))
            self._hands_raw: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            for side in SIDES:
                self._hands_raw[side] = self._read_hand(T, side)

        # --- video geometry -------------------------------------------------------------
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise IOError(f"cannot open {self.video_path}")
        self.n_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.stereo_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h_native = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps_container = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        cap.release()
        self.w_native = self.stereo_w // 2
        self._x0 = 0 if eye == "left" else self.w_native

        # --- head pose per video frame ---------------------------------------------------
        # Only frames that have a head sample can be placed in the world, so the usable
        # range is the contiguous run of frames 0..N-1 that all have one.
        by_frame = {int(f): head[r] for r, f in enumerate(head_idx)}
        n = 0
        while n in by_frame and n < self.n_video_frames:
            n += 1
        if n == 0:
            raise ValueError(f"{self.h5_path}: no head pose for video frame 0")
        self._head = np.stack([by_frame[i] for i in range(n)])             # (n, 7)

        # --- optional sub-range of the recording -----------------------------------------
        # A take rarely starts and ends where the demonstration does: the wearer stands for a
        # moment before walking up, and looks away to stop the recorder. The pipeline reads
        # both literally (its object window is the frames before the FIRST standstill, and
        # "finished" is the LAST second of the take). <episode>/frames.json, written by
        # scripts/import_egokit_episode.py --frames, keeps frames first..last only. From here
        # on every frame index this class takes or returns is relative to `first`.
        self.first_frame = 0
        self.n_recorded_frames = n
        if frame_range is None and use_frames_file:
            p = os.path.join(episode_dir, FRAMES_FILE)
            if os.path.exists(p):
                with open(p, "r") as f:
                    d = json.load(f)
                frame_range = (int(d["first"]), int(d["last"]))
        if frame_range is not None:
            first, last = int(frame_range[0]), int(frame_range[1])
            if not 0 <= first <= last < n:
                raise ValueError(f"frame range {first}..{last} is outside the usable frames "
                                 f"0..{n - 1} of {episode_dir}")
            self.first_frame = first
            self._head = self._head[first:last + 1]
            n = last - first + 1
        self.n_frames = n

        self.first_ts_ns, self.frame_dt_ns = self._frame_timing()

    # ------------------------------------------------------------------------------------
    # validation / normalization
    # ------------------------------------------------------------------------------------
    def _check_basis(self, h: h5py.File, allow_unverified: bool) -> None:
        """Refuse episodes whose pose basis is not known to be right-handed OpenXR."""
        attrs = h["transforms"].attrs
        space = _attr_str(attrs, "coordinate_space")
        layout = _attr_str(attrs, "pose_layout")
        problems = []
        if space is None:
            problems.append("transforms has no 'coordinate_space' attribute")
        elif space != "openxr_play_space":
            problems.append(f"coordinate_space is {space!r}, expected 'openxr_play_space'")
        if layout is not None and layout != "pos_xyz_quat_xyzw":
            problems.append(f"pose_layout is {layout!r}, expected 'pos_xyz_quat_xyzw'")
        if problems and not allow_unverified:
            raise NotImplementedError(
                "Unsupported EgoKit episode: " + "; ".join(problems) + ". Episodes written by "
                "the Unity recorder store LEFT-handed poses, which need a basis change "
                "(p -> (px, py, -pz), q -> (-qx, -qy, qz, qw)) that is not applied here. "
                "Re-record with the Godot/OpenXR recorder, or pass allow_unverified_basis=True "
                "only if you have verified the episode is right-handed OpenXR.")

    @staticmethod
    def _normalise_extrinsic(E: np.ndarray) -> Tuple[np.ndarray, str]:
        """Return camera->head with the camera physically in front of the eyes.

        The camera frame is OpenCV-style (+x right, +y down, +z forward). Its rotation into
        the OpenXR head frame (+x right, +y up, -z forward) is therefore ~diag(+1, -1, -1).
        """
        R, t = E[:3, :3], E[:3, 3]
        axis = R @ np.array([0.0, 0.0, 1.0])            # optical axis expressed in the head
        if axis[2] > 0:
            raise ValueError(
                f"camera extrinsic maps the optical axis to head +Z ({np.round(axis, 3)}); a "
                f"forward-facing see-through camera must map it to head -Z. This is not the "
                f"camera->head convention this reader assumes, so it is not guessed at.")
        E = E.copy()
        if t[2] > 0:
            E[2, 3] = -t[2]
            note = (f"z flipped ({t[2]:+.4f} -> {-t[2]:+.4f} m): raw xrGetCameraExtrinsicsPICO "
                    f"reports the camera behind the eyes")
        else:
            note = "used as recorded"
        return E, note

    @staticmethod
    def _read_hand(T: h5py.Group, side: str) -> Tuple[np.ndarray, np.ndarray]:
        """-> (positions (rows, 26, 3), frame_index (rows,)). Empty arrays if absent."""
        names = sorted(n for n in T if n.startswith(side + "_") and not n.endswith("_frame_index"))
        if not names:
            return np.zeros((0, N_OPENXR_JOINTS, 3)), np.zeros((0,), np.int64)
        if len(names) != N_OPENXR_JOINTS:
            raise ValueError(f"{side} hand has {len(names)} joint streams, expected "
                             f"{N_OPENXR_JOINTS} (OpenXR XR_EXT_hand_tracking)")
        slots = [int(n.split("_")[1]) for n in names]
        if slots != list(range(N_OPENXR_JOINTS)):
            raise ValueError(f"{side} hand joint slots are {slots}, expected 0..25 in order")
        rows = {T[n].shape[0] for n in names}
        if len(rows) != 1:
            raise ValueError(f"{side} hand joint streams have differing row counts {sorted(rows)}")
        pos = np.stack([T[n][:, :3] for n in names], axis=1).astype(np.float64)
        key = names[0] + "_frame_index"
        if key not in T:
            raise KeyError(
                f"{side} hand has no frame_index. Without it a hand row cannot be tied to a "
                f"video frame (rows are NOT one-per-frame: the hand is not always tracked).")
        return pos, T[key][:].astype(np.int64)

    def _frame_timing(self) -> Tuple[int, int]:
        """(first frame timestamp, frame interval), both in nanoseconds.

        EgoKit stores no per-frame timestamps, only the wall-clock of the first and last
        video frame in headset.log. Frames are spaced uniformly between them; if the log is
        unreadable the container frame rate is used and time starts at zero. Only DIFFERENCES
        of these timestamps matter downstream (velocities), never their absolute value.
        """
        dt = int(round(1e9 / self.fps_container))
        first = 0
        try:
            with open(self.log_path, "r", encoding="utf-8", errors="replace") as f:
                txt = f.read()
            m = re.search(r"cam_stereo\.mp4.*?frames=(\d+), firstFrameUnixMs=(\d+), "
                          r"lastFrameUnixMs=(\d+)", txt)
            if m:
                n, t0, t1 = int(m.group(1)), int(m.group(2)), int(m.group(3))
                first = t0 * 1_000_000
                if n > 1 and t1 > t0:
                    dt = int(round((t1 - t0) * 1e6 / (n - 1)))
        except OSError:
            pass
        return first, dt

    # ------------------------------------------------------------------------------------
    # public accessors
    # ------------------------------------------------------------------------------------
    @property
    def fps(self) -> int:
        """Frame rate implied by the frame interval, rounded the way AriaCam rounds it."""
        return max(1, int(round(1e9 / self.frame_dt_ns)))

    def ts_ns(self, idx: int) -> int:
        return int(self.first_ts_ns + (idx + self.first_frame) * self.frame_dt_ns)

    def T_openxr_head(self, idx: int) -> np.ndarray:
        """Head pose (head -> OpenXR play space), exactly as recorded."""
        row = self._head[idx]
        T = np.eye(4)
        T[:3, :3] = quat_xyzw_to_rotmat(row[3:7])
        T[:3, 3] = row[:3]
        return T

    def T_world_device(self, idx: int) -> np.ndarray:
        """d2w: head ("device") -> Z-up world. The analog of MPS's T_world_device."""
        T = self.T_openxr_head(idx)
        out = np.eye(4)
        out[:3, :3] = WORLD_ZUP_FROM_OPENXR @ T[:3, :3]
        out[:3, 3] = WORLD_ZUP_FROM_OPENXR @ T[:3, 3]
        return out

    def T_device_camera(self) -> np.ndarray:
        """c2d: camera (OpenCV axes) -> head ("device"). Constant over the episode."""
        return self.T_head_cam.copy()

    def K_for_size(self, out_w: int, out_h: int) -> np.ndarray:
        """Intrinsics after resizing the native eye image to (out_w, out_h).

        Uses the pixel-center convention of cv2.resize: u' = (u + 0.5) * s - 0.5.
        """
        sx, sy = out_w / self.w_native, out_h / self.h_native
        K = self.K_native.copy()
        K[0, 0] *= sx
        K[1, 1] *= sy
        K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
        K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
        return K

    def hand(self, side: str, idx: int) -> Optional[PicoHandSample]:
        """Hand joints at video frame idx, or None if the runtime had no sample for it."""
        pos, fidx = self._hands_raw[side]
        if len(fidx) == 0:
            return None
        hit = np.where(fidx == idx + self.first_frame)[0]
        if len(hit) == 0:
            return None
        P = pos[int(hit[0])]                               # (26, 3), OpenXR play space
        # The older recorder wrote identity poses for untracked joints; a hand whose joints
        # all sit at the origin is "not tracked", not a hand at the origin.
        if not np.isfinite(P).all() or np.abs(P).sum() < 1e-9:
            return None
        T_oh = self.T_openxr_head(idx)
        P_dev = (P - T_oh[:3, 3]) @ T_oh[:3, :3]            # R^T (P - p)
        P_world = P @ WORLD_ZUP_FROM_OPENXR.T
        return PicoHandSample(joints_device=P_dev, joints_world=P_world)

    def hand_coverage(self, side: str) -> float:
        """Fraction of usable frames that have a sample for this hand."""
        _, fidx = self._hands_raw[side]
        if self.n_frames == 0 or len(fidx) == 0:
            return 0.0
        rel = fidx - self.first_frame
        return float(np.sum((rel >= 0) & (rel < self.n_frames))) / self.n_frames

    def frames(self, out_w: Optional[int] = None, out_h: Optional[int] = None,
               start: int = 0, end: Optional[int] = None) -> Iterator[Tuple[int, np.ndarray]]:
        """Yield (idx, BGR image of the selected eye), decoding sequentially.

        Sequential decode on purpose: random seeks into H.264 are slow and, with some
        builds, land on the wrong frame.
        """
        end = self.n_frames - 1 if end is None else min(end, self.n_frames - 1)
        cap = cv2.VideoCapture(self.video_path)
        try:
            idx = -self.first_frame                       # frames before the range are decoded and dropped
            while idx <= end:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx >= max(start, 0):
                    img = frame[:, self._x0:self._x0 + self.w_native]
                    if out_w and out_h and (out_w != self.w_native or out_h != self.h_native):
                        img = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)
                    yield idx, np.ascontiguousarray(img)
                idx += 1
        finally:
            cap.release()

    def describe(self) -> List[str]:
        t = self.T_head_cam[:3, 3]
        return [
            f"episode   : {self.episode_dir}",
            f"video     : {self.stereo_w}x{self.h_native} stereo, {self.n_video_frames} frames, "
            f"container {self.fps_container:.2f} fps",
            f"eye       : {self.eye} -> {self.w_native}x{self.h_native}, "
            f"fx={self.K_native[0, 0]:.2f} fy={self.K_native[1, 1]:.2f} "
            f"cx={self.K_native[0, 2]:.1f} cy={self.K_native[1, 2]:.1f}",
            f"extrinsic : camera->head t=({t[0]:+.4f}, {t[1]:+.4f}, {t[2]:+.4f}) "
            f"[{self.extrinsic_note}]",
            f"frames    : {self.n_frames} with head pose, dt={self.frame_dt_ns / 1e6:.3f} ms "
            f"(fps {self.fps})"
            + ("" if self.n_frames == self.n_recorded_frames else
               f"; frames {self.first_frame}..{self.first_frame + self.n_frames - 1} of the "
               f"{self.n_recorded_frames} recorded"),
            f"hands     : left on {100 * self.hand_coverage('left'):.1f}% of frames, "
            f"right on {100 * self.hand_coverage('right'):.1f}%",
            "world     : OpenXR play space (Y-up) re-expressed Z-up for MPS compatibility",
        ]
