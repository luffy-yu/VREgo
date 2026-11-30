# -*- coding: utf-8 -*-
"""
Quick check, stage 5: the tray, from the stage 4 masks.

    python scripts/quickcheck/s5_tray.py --work <dir>

Each mask's outline is cast onto the table plane (stage 3's table height, plus TRAY_PLANE_CM
for the rim) and boxed: center, long-axis direction and size. The size is the check on the
mask: the tray is 26 x 18 cm. In the sheet's frame (stage 3's fit of the world frame) that
gives the tray's placement error and its rotation against the tape; 'pre' against 'end' says
whether the tray moved during the take.

  center out   kept frames in which the tray's center leaves the left image. This is the test
               behind scripts/check_take.py's gate "out of the camera's view in N training frames"
               (the center of the object's drawn keypoints); a corner leaving it is not a fault
  corner out   kept frames in which a corner (rim top) leaves the left image, for information
  separation   the first object moved (the cube; in cube_stack the block) from its start to the
               tray center, both measured, against the sheet: needs no frame at all, so it holds
               for a weak world frame too

Which object is the tray, and which is moved first, come from qc_common.TASKS.
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

import qc_common as qc
from preprocess.PicoSource import PicoEpisode  # noqa: E402



def footprint(ep, idx, mask, z_cm):
    """The mask's outline cast onto the plane z = z_cm (world, cm): (N, 2) cm, and its area in px."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None, 0
    j = 1 + int(np.argmax(st[1:, 4]))
    cs, _ = cv2.findContours((lab == j).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)[:, 0, :].astype(np.float64)
    c2w = ep.T_world_device(idx) @ ep.T_device_camera()
    d = (c2w[:3, :3] @ (np.linalg.inv(ep.K_native) @ np.c_[c, np.ones(len(c))].T)).T
    o = c2w[:3, 3] * 100.0
    s = (z_cm - o[2]) / d[:, 2]
    P = o + s[:, None] * d
    return P[s > 0, :2], int(st[j, 4])


def box(P):
    (cx, cy), (w, h), ang = cv2.minAreaRect(P.astype(np.float32))
    if w < h:
        w, h, ang = h, w, ang + 90.0
    return np.array([cx, cy]), (float(w), float(h)), float(ang)


def wrap90(a):
    return (a + 90.0) % 180.0 - 90.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    run, takes, streams = qc.load(a.work, "run.json"), qc.load(a.work, "takes.json"), qc.load(a.work, "streams.json")
    objects, fits, prompts = qc.load_objects(a.work), qc.load(a.work, "fits.json"), qc.load(a.work, "tray_prompts.json")
    prof = qc.task_profile(run["task"])
    PICKED, TARGET = prof["moves"][0][0], prof["tray"]
    sam = qc.load(a.work, "tray_sam2.json")
    lay = qc.load_sheet(run["layout_sheet"])
    vdir = os.path.join(a.work, "video")
    out = {}
    for t, r in zip(takes, streams):
        rec = t["recording"]
        if rec not in prompts:
            continue
        f = fits[str(t["world_frame"])]
        R, tr, rot = np.array(f["R"]), np.array(f["t"]), f["rotation_deg"]
        z_tab = f["z_table_cm"]
        eps = {e: PicoEpisode(t["episode_dir"], eye=eye, use_frames_file=False) for e, eye in (("L", "left"), ("R", "right"))}
        tray = {}
        for key, st in prompts[rec].items():
            mask = (cv2.imread(os.path.join(vdir, st["file"][:-4] + "_tray.png"), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
            H, W = mask.shape
            ys, xs = np.where(mask > 0)
            cut = bool(len(xs) and (xs.min() <= 1 or ys.min() <= 1 or xs.max() >= W - 2 or ys.max() >= H - 2))
            P, area = footprint(eps[key[-1]], st["frame"], mask, z_tab + qc.TRAY_PLANE_CM)
            if P is None or len(P) < 10:
                tray[key] = None
                continue
            c, size, ang = box(P)
            cs = R.T @ (c - tr)
            tray[key] = {"centre_world": c.tolist(), "centre_sheet": cs.tolist(), "error_cm": (cs - lay[t["layout"]][TARGET]).tolist(),
                         "angle_deg": float(wrap90(ang - rot)), "angle_world_deg": ang, "size_cm": list(size), "cut": cut,
                         "area_px": area, "score": sam.get(f"{rec}:{key}", {}).get("score")}
        res = {"stills": tray}
        pre, end = tray.get("pre_L"), tray.get("end_L")
        if pre and end:
            res["moved_cm"] = float(np.linalg.norm(np.array(end["centre_sheet"]) - np.array(pre["centre_sheet"])))
        if pre:
            # in view, frame by frame: the center (the gate's test) and the corners
            ep = eps["L"]
            c = np.array(pre["centre_world"])
            ang = np.radians(pre["angle_world_deg"])
            u, v = np.array([np.cos(ang), np.sin(ang)]), np.array([-np.sin(ang), np.cos(ang)])
            corners = [c + sx * qc.TRAY_CM[0] / 2 * u + sy * qc.TRAY_CM[1] / 2 * v for sx in (-1, 1) for sy in (-1, 1)]
            Pc = np.array([[p[0], p[1], z_tab + 1.2] for p in corners]) / 100.0
            Pm = np.array([c[0], c[1], z_tab + qc.TRAY_PLANE_CM]) / 100.0
            a0, a1 = r["auto_range"]
            centre_out, corner_out, margin = 0, 0, []
            for i in range(a0, a1 + 1):
                w2c = np.linalg.inv(ep.T_world_device(i) @ ep.T_device_camera())
                q = qc.project(ep.K_native, w2c, np.vstack([Pc, Pm]))
                inside = (q[:, 2] > 0) & (q[:, 0] >= 0) & (q[:, 0] < ep.w_native) & (q[:, 1] >= 0) & (q[:, 1] < ep.h_native)
                corner_out += not inside[:4].all()
                centre_out += not inside[4]
                margin.append(min(q[4, 0], ep.w_native - q[4, 0], q[4, 1], ep.h_native - q[4, 1]))
            res["centre_out_frames"], res["corner_out_frames"] = centre_out, corner_out
            res["centre_border_margin_px"] = float(min(margin))
            cs = objects.get(rec, {}).get(PICKED, {}).get("start")
            if cs:
                vec = c - np.array(cs[:2])
                sheet_vec = lay[t["layout"]][TARGET] - lay[t["layout"]][PICKED]
                res["separation_error_cm"] = float(np.linalg.norm(vec) - np.linalg.norm(sheet_vec))
                res["separation_angle_error_deg"] = float(wrap90(
                    (pre["angle_world_deg"] - np.degrees(np.arctan2(vec[1], vec[0])))
                    - (0.0 - np.degrees(np.arctan2(sheet_vec[1], sheet_vec[0])))))
        out[rec] = res
        e = pre["error_cm"] if pre else [np.nan, np.nan]
        print(f"{t['layout']:03d}: tray error ({e[0]:+.1f}, {e[1]:+.1f}) cm, "
              f"{pre['angle_deg'] if pre else float('nan'):+.1f} deg, size "
              f"{pre['size_cm'][0] if pre else float('nan'):.1f} x {pre['size_cm'][1] if pre else float('nan'):.1f}, "
              f"center out of view in {res.get('centre_out_frames')} frames", flush=True)
    qc.save(a.work, "tray.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
