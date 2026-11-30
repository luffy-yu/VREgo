# -*- coding: utf-8 -*-
"""
[VREgo] The segmentation stage: Grounding DINO + SAM 2 on keyframes and SAM 2's own video
predictor between them (the Grounded-SAM-2 pattern), in place of Grounding DINO + SAM 2 on every
frame, which the reference pipeline runs and which takes 60-77 % of its processing time.
Preprocess.preprocess_dinosam calls run_sam2_video(). Models: Grounding DINO tiny and SAM 2
hiera-tiny (preprocess/DINOSAM.py). Files out: mask_<key>.png per frame and prompt, and
mask_arm_and_obj.png.

  keyframes  every frame of the window the objects are located in (the first frames of the list,
             as many as Preprocess passes), every DINOSAM.video_step frames (default 15), and the
             last frame. There each prompt's mask is made from Grounding DINO's boxes and SAM 2's
             image predictor (one box for DINOSAM.single_box_keys), exactly as per-frame
             segmentation makes it.
  window     where the objects are located turns on single pixels of the window's masks: the
             keypoints are picked along the reference frame's mask outline, and PICO stereo
             compares only the object's own pixels (preprocess/PicoStereo.py). Carried there,
             masks up to 2.5 % larger moved an object by 1.4-11 cm in 8 of 32 PICO takes and
             failed two of them. Segmented frame by frame, with nothing carried, the window gets
             the per-frame masks, and on 13 of those takes every object was then located as with
             per-frame segmentation, to 0.0 cm.
  between    the video predictor carries every prompt's mask from a keyframe to the next. An
             object (every prompt but the arm) that the detector finds nothing for on a
             keyframe after the window keeps the mask carried there from the one before, so it
             stays tracked while the hand covers it. The arm does not: it comes and goes, and
             carrying it kept a false "arm" (Grounding DINO's reading of a white counter during
             the walk-up) alive into the frames after the stop. A prompt never found stays empty
             until a keyframe finds it (an arm coming in is picked up at the next keyframe: up to
             video_step - 1 frames late).

Each stretch between keyframes gets its own short video state, so memory does not grow with the
take (a whole take at SAM 2's input size would be about 12 GB). Runs in its own process, so its
models are freed when it ends. Writes <out json>: the keyframes, per prompt how many keyframes
found it, and the seconds spent.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def run_sam2_video(dinosam_cfg_path: str, image_list: list, out_json: str, window: int = 0) -> None:
    """The stage, pipeline side: the frames to a list file, the backend in its own process. The first `window` frames
    of the list are the window the objects are located in."""
    paths = [p for p in image_list if os.path.exists(p)]
    n_win = sum(1 for p in image_list[:window] if os.path.exists(p))
    fd, list_path = tempfile.mkstemp(suffix=".txt")
    with os.fdopen(fd, "w") as f:
        f.write("\n".join(paths) + "\n")
    try:
        r = subprocess.run([sys.executable, "-m", "preprocess.Sam2VideoBackend", "--cfg", dinosam_cfg_path,
                            "--frames", list_path, "--window", str(n_win), "--out", out_json], cwd=REPO)
        if r.returncode != 0:
            raise RuntimeError(f"segmentation (preprocess.Sam2VideoBackend) failed with return code {r.returncode}")
    finally:
        os.remove(list_path)


def main() -> int:
    import torch
    from huggingface_hub import hf_hub_download
    from sam2.build_sam import build_sam2_video_predictor

    from preprocess.DINOSAM import DINOSAMEngine
    from utils.utils_io import load_cfg

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", required=True, help="the session's DINOSAM.yaml")
    ap.add_argument("--frames", required=True, help="a file listing the frames' rgb.png, in order")
    ap.add_argument("--window", type=int, default=0, help="how many of the first frames are the window the objects "
                                                          "are located in (each a keyframe)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = load_cfg(a.cfg)
    paths = [line.strip() for line in open(a.frames) if line.strip()]
    n = len(paths)
    nw = min(max(0, a.window), n)
    step = max(1, int(getattr(cfg, "video_step", 15) or 15))
    prompts = {k: str(v) for k, v in dict(cfg.dinosam_prompt).items() if str(v).strip()}
    keys = list(prompts)
    single = set(getattr(cfg, "single_box_keys", None) or [])
    t0 = time.perf_counter()
    eng = DINOSAMEngine(cfg)
    vp = build_sam2_video_predictor(cfg.sam2_config, hf_hub_download(repo_id=cfg.sam2_repo_id,
                                                                     filename=cfg.sam2_checkpoint_name), device=eng.device)
    t_models = time.perf_counter() - t0

    h, w = cv2.imread(paths[0]).shape[:2]
    carried = {k: None for k in keys}          # each prompt's mask carried to the current keyframe
    found = {k: 0 for k in keys}
    kfs = sorted(set(range(nw)) | set(range(0, n, step)) | {n - 1})
    tmp = tempfile.mkdtemp(prefix="sam2video_")
    t_detect = t_track = 0.0
    try:
        for j, c in enumerate(kfs):
            end = kfs[j + 1] if j + 1 < len(kfs) else c
            img = cv2.imread(paths[c])
            t = time.perf_counter()
            eng.predictor.set_image(img)
            seeds, at_key = {}, {}
            for k in keys:
                m, _, _, _ = eng.predict_frame_internal(img, prompts[k], best_only=k in single)
                if m is not None and m.any():
                    found[k] += 1
                    seeds[k] = at_key[k] = m > 127
                elif k != "arm" and c >= nw and carried[k] is not None and carried[k].any():
                    seeds[k] = at_key[k] = carried[k]
            t_detect += time.perf_counter() - t
            out = {k: [None] * (end - c + 1) for k in keys}
            for k, m in at_key.items():
                out[k][0] = m
            if seeds and end > c + 1:
                t = time.perf_counter()
                for f in os.listdir(tmp):
                    os.remove(os.path.join(tmp, f))
                for i in range(c, end + 1):
                    cv2.imwrite(os.path.join(tmp, f"{i - c:05d}.jpg"), cv2.imread(paths[i]), [cv2.IMWRITE_JPEG_QUALITY, 95])
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=eng.device == "cuda"):
                    state = vp.init_state(video_path=tmp)
                    ids = {}
                    for i, (k, m) in enumerate(seeds.items()):
                        ids[i + 1] = k
                        vp.add_new_mask(state, frame_idx=0, obj_id=i + 1, mask=m)
                    for f_idx, obj_ids, logits in vp.propagate_in_video(state, start_frame_idx=0,
                                                                        max_frame_num_to_track=end - c):
                        if f_idx == 0:
                            continue                     # the keyframe keeps the detector's mask
                        for oid, lg in zip(obj_ids, logits):
                            out[ids[int(oid)]][f_idx] = (lg[0] > 0.0).cpu().numpy()
                    vp.reset_state(state)
                    del state
                t_track += time.perf_counter() - t
            for k in keys:                           # what reaches the next keyframe
                if end > c + 1:
                    carried[k] = out[k][-1]
                elif end == c + 1 and out[k][0] is not None:
                    carried[k] = out[k][0]           # the next frame is a keyframe: nothing tracked in between
            last = end if j + 1 == len(kfs) else end - 1  # the next keyframe writes its own
            for i in range(c, last + 1):
                d = os.path.dirname(paths[i])
                union = np.zeros((h, w), dtype=np.uint8)
                for k in keys:
                    m = out[k][i - c]
                    mk = (m.astype(np.uint8) * 255) if m is not None else np.zeros((h, w), dtype=np.uint8)
                    cv2.imwrite(os.path.join(d, f"mask_{k}.png"), mk)
                    union = cv2.bitwise_or(union, mk)
                cv2.imwrite(os.path.join(d, "mask_arm_and_obj.png"), union)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    secs = time.perf_counter() - t0
    rep = {"backend": "sam2_video", "frames": n, "window": nw, "video_step": step, "keyframes": len(kfs),
           "keyframes_found": found, "seconds": round(secs, 1), "seconds_models": round(t_models, 1),
           "seconds_detect": round(t_detect, 1), "seconds_track": round(t_track, 1)}
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1)
    print(f"║ [SAM2 video] {n} frames, {len(kfs)} keyframes (the {nw}-frame window, then every {step}), found {found}; "
          f"{secs:.0f} s (detection {t_detect:.0f}, tracking {t_track:.0f})")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, REPO)
    sys.exit(main())
