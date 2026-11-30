# -*- coding: utf-8 -*-
"""
Quick check, stage 4: the tray in each take's 'pre' and 'end' stills, both eyes, with SAM 2.1.

    <sam2 python> scripts/quickcheck/s4_tray_sam2.py --work <dir> --sam2-repo <sam2 checkout> \
        [--checkpoint <repo>/checkpoints/sam2.1_hiera_large.pt] [--config configs/sam2.1/sam2.1_hiera_l.yaml]

Runs in an environment with SAM 2 (the sam2 package and a facebookresearch/sam2 checkout for
its configs), not the one the other stages use. Prompts come from stage 3: two points on the tray
floor where the layout sheet puts the tray, one negative point on the cube. The tray is white
on a white counter, which is why a color test cannot find it; SAM 2 does, and stage 5 checks
every mask against the tray's real size. Writes <still>_tray.png (mask) and _tray_ov.jpg (to look
at) next to the stills. About a minute for 164 stills on the RTX 3090.

This script imports nothing from this repository, so it needs neither qc_common nor its packages.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--sam2-repo", required=True, help="a checkout of facebookresearch/sam2 (the package and its configs)")
    ap.add_argument("--checkpoint", help="default: <sam2-repo>/checkpoints/sam2.1_hiera_large.pt")
    ap.add_argument("--config", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--only-missing", action="store_true", help="skip stills that already have a mask")
    a = ap.parse_args()
    sys.path.insert(0, a.sam2_repo)
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    vdir = os.path.join(a.work, "video")
    with open(os.path.join(a.work, "tray_prompts.json")) as f:
        prompts = json.load(f)
    ckpt = a.checkpoint or os.path.join(a.sam2_repo, "checkpoints", "sam2.1_hiera_large.pt")
    res_path = os.path.join(a.work, "tray_sam2.json")
    res = json.load(open(res_path)) if (a.only_missing and os.path.exists(res_path)) else {}
    todo = {rec: {key: st for key, st in stills.items()
                  if not (a.only_missing and os.path.exists(os.path.join(vdir, st["file"][:-4] + "_tray.png")))}
            for rec, stills in prompts.items()}
    todo = {rec: s for rec, s in todo.items() if s}
    if not todo:
        print("every still already has a tray mask")
        return 0
    pred = SAM2ImagePredictor(build_sam2(a.config, ckpt, device="cuda"))
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for rec, stills in todo.items():
            for key, st in stills.items():
                img = cv2.imread(os.path.join(vdir, st["file"]))
                pred.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                pts = np.array(st["pos"] + st["neg"], dtype=np.float32)
                lab = np.array([1] * len(st["pos"]) + [0] * len(st["neg"]), dtype=np.int32)
                masks, scores, _ = pred.predict(point_coords=pts, point_labels=lab, multimask_output=True)
                j = int(np.argmax(scores))
                m = masks[j].astype(np.uint8)
                base = st["file"][:-4]
                cv2.imwrite(os.path.join(vdir, base + "_tray.png"), m * 255)
                ov = img.copy()
                ov[m > 0] = (0.5 * ov[m > 0] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
                for p in st["pos"]:
                    cv2.circle(ov, (int(p[0]), int(p[1])), 8, (0, 255, 255), -1)
                for p in st["neg"]:
                    cv2.circle(ov, (int(p[0]), int(p[1])), 8, (0, 0, 255), -1)
                cv2.imwrite(os.path.join(vdir, base + "_tray_ov.jpg"), cv2.resize(ov, (640, 480)), [cv2.IMWRITE_JPEG_QUALITY, 80])
                res[f"{rec}:{key}"] = {"score": float(scores[j]), "area_px": int(m.sum())}
            print(rec, flush=True)
    with open(res_path, "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
