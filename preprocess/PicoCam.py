# -*- coding: utf-8 -*-
# @FileName: PicoCam.py

"""
====================================================================================================
PICO 4 Ultra Camera Generator (PicoCam.py)
====================================================================================================

Description:
    The PICO counterpart of AriaCamGenerator. It produces the same AriaCam container -- per
    frame: a pinhole image, intrinsics K, zero distortion, and the three extrinsics c2w / c2d /
    d2w -- from an EgoKit episode instead of a VRS file plus MPS output.

    The container type is deliberately reused rather than paralleled. Every later stage reads
    what AriaCam.save_aria_cam_json() writes (all_data/<idx>/rgb.png + aria_cam_rgb.json), so
    producing that same object is what lets stages 2-9 and training run unmodified.

How the Aria steps map onto PICO:

    Aria (AriaCam.py)                         PICO (here)
    ----------------------------------------  --------------------------------------------------
    fisheye -> pinhole rectification          not needed: the see-through image is delivered
                                              already rectified by the runtime
    devignetting                              not needed / not available
    90 deg sensor rotation + K adjustment     not needed: the image is upright
    virtual pinhole of chosen size and FOV    native eye image resized to cam_size.rgb (w, h);
                                              K is scaled, so the FOV is the camera's own
                                              (76.4 x 61.1 deg) rather than a chosen 90 deg
    T_d2w from the MPS closed-loop trajectory headset pose, re-expressed in a Z-up world
    T_c2d from device calibration             camera0/extrinsic (camera -> head)
    T_c2w = T_d2w @ T_c2d                     identical

Output frame conventions (identical to AriaCam's):
    camera 'c'  OpenCV: +x right, +y down, +z forward
    device 'd'  the headset ("head") frame: +x right, +y up, -z forward
    world  'w'  gravity-aligned, +Z up

Note on resolution: the pipeline works on 640x480 images (the reference's released data). PICO's eye image is 1280x960 --
the same 4:3 aspect -- so the default output is an exact 2x area downsample to 640x480.
====================================================================================================
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from tqdm import tqdm

from utils.utils_io import load_cfg
from preprocess.AriaCamTypes import AriaCam, AriaCamData
from preprocess.PicoSource import PicoEpisode


class PicoCamGenerator:
    """Builds an AriaCam from an EgoKit episode. Drop-in for AriaCamGenerator.get_aria_cam()."""

    def __init__(self, mps_path: str, cfg_path: str, episode: PicoEpisode, label: str = "rgb"):
        """
        Args:
            mps_path: session directory (where preprocess/ is written).
            cfg_path: PicoCam.yaml -- needs cam_size.<label>.{w,h}.
            episode:  an opened PicoEpisode; its `eye` selects which camera is 'rgb'.
            label:    camera label, 'rgb' (the only stream the pipeline consumes).
        """
        self.mps_path = mps_path
        self.cfg = load_cfg(cfg_path)
        self.episode = episode
        self.label = label

        size = self.cfg.cam_size[label]
        self.w, self.h = int(size.w), int(size.h)
        src_aspect = episode.w_native / episode.h_native
        if abs(self.w / self.h - src_aspect) > 1e-3:
            raise ValueError(
                f"cam_size.{label} is {self.w}x{self.h} (aspect {self.w / self.h:.4f}) but the "
                f"PICO eye image is {episode.w_native}x{episode.h_native} (aspect "
                f"{src_aspect:.4f}). Resizing would stretch the image, which a single K "
                f"cannot describe consistently with the recorded calibration. Use a size "
                f"with the same aspect ratio.")

        self.k = episode.K_for_size(self.w, self.h)
        self.d = np.zeros(5)                      # already rectified -> pure pinhole
        self.c2d = episode.T_device_camera()
        # AriaCamData.fov is the HORIZONTAL field of view (AriaCam derives f from it as
        # w / (2 tan(fov/2))). For PICO it is a property of the camera, not a setting.
        self.fov = math.degrees(2.0 * math.atan(self.w / (2.0 * self.k[0, 0])))

    def get_aria_cam(self, start_idx: int, end_idx: int) -> Optional[AriaCam]:
        """Decode frames [start_idx, end_idx] and attach calibration + pose to each."""
        ep = self.episode
        end_idx = min(end_idx, ep.n_frames - 1)
        aria_cam = AriaCam()

        frames = ep.frames(out_w=self.w, out_h=self.h, start=start_idx, end=end_idx)
        for idx, img in tqdm(frames, total=end_idx - start_idx + 1,
                             desc=f"Processing PICO Cam [{self.label}]"):
            d2w = ep.T_world_device(idx)
            data = AriaCamData(
                idx=idx - start_idx,              # re-indexed from 0, as AriaCam does
                ts=ep.ts_ns(idx),
                img=img,
                fov=self.fov,
                h=self.h, w=self.w,
                k=self.k.copy(), d=self.d.copy(),
                c2w=d2w @ self.c2d, c2d=self.c2d.copy(), d2w=d2w,
            )
            aria_cam.tss.append(data.ts)
            aria_cam.cam.append(data)

        if not aria_cam.cam:
            raise ValueError(f"no frames decoded from {ep.video_path} in "
                             f"[{start_idx}, {end_idx}]")
        if len(aria_cam.cam) != end_idx - start_idx + 1:
            raise ValueError(
                f"decoded {len(aria_cam.cam)} frames but expected {end_idx - start_idx + 1}: "
                f"the video is shorter than the pose stream claims, so frames and poses "
                f"would be misaligned from here on.")

        aria_cam.fps = ep.fps
        aria_cam.fov = self.fov
        aria_cam.h, aria_cam.w = self.h, self.w
        aria_cam.k, aria_cam.d = self.k.copy(), self.d.copy()
        aria_cam.c2d = self.c2d.copy()
        aria_cam.first_ts = aria_cam.cam[0].ts
        aria_cam.mps_path = self.mps_path
        return aria_cam
