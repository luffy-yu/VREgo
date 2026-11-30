# -*- coding: utf-8 -*-
"""
Quick check, stage 3: the cube, and the layout sheet fitted to each world frame.

    python scripts/quickcheck/s3_cube.py --work <dir>

From the cube's track (stage 2), per take:
  start, end   where it stands before the hand comes into view, and after the release; the
               object window (the last second of the walk-up) against the start
  moved        how far it strays from those two before the grasp (pushed?) and after the release
               (slid or tipped?); 95th percentile, cm
  in view      share of kept frames in which the left eye, the one the pipeline uses, sees it
               uncut by the border; the same over the object window
  grasp        the pinch point where the label closes, against the cube: along the line of sight
               from that frame's camera and across it (scripts/check_take.py's "line of sight")
  heading      a 5 cm box standing on the table, fitted to the cube's silhouette in both eyes of
               the 'pre' still: its rotation against the tape, modulo 90 deg

Only frames in which both eyes see the same thing are triangulated: rows within 3 px (the pair
is rectified), areas within 25 %, nothing cut. The hand covers the cube differently in the two
eyes while it grasps it, and the two blob centers are then different points of it.

Per world frame (stage 1) the sheet is fitted to the cube starts, a 2-D rigid fit: the
residuals are the cube's placement errors, and the fit puts the sheet's tray where the cube
ended. A world frame with fewer than three takes is fitted to cube start and cube end (on the
tray) together and marked weak. The fit also gives each take its prompts for the tray (stage 4).

Written for cube_tray: obj1 the green cube, obj2 the tray.
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np
from scipy.optimize import minimize

import qc_common as qc
from preprocess.PicoSource import PicoEpisode  # noqa: E402

PICKED, TARGET = "obj1", "obj2"
PAD = 60


def cube_track(take, r, vdir):
    z = np.load(os.path.join(vdir, take["recording"] + "_cube.npz"))
    det, P = z["det"], z["P"].copy() * 100.0
    ratio = det[:, 0, 2] / det[:, 1, 2]
    good = (np.abs(z["dv"]) <= 3.0) & (ratio > 0.8) & (ratio < 1.25) & (det[:, 0, 7] == 0) & (det[:, 1, 7] == 0)
    P[~good] = np.nan
    off = r["auto_range"][0]
    a0, a1 = r["auto_range"]
    s0, tiv = off + r["first_stop"], off + r["first_tips_in_view"]
    gr, rl = off + r["closures"][0][0], off + r["closures"][-1][1]
    fin = np.isfinite(P[:, 0])

    def med(lo, hi):
        idx = [i for i in range(max(lo, 0), min(hi, len(P))) if fin[i]]
        return (np.median(P[idx], axis=0), len(idx)) if idx else (None, 0)

    start, n_start = med(s0, tiv - 5)
    if start is None or n_start < 10:
        start, n_start = med(s0 - 30, gr - 30)
    end, n_end = med(rl + 30, a1 + 1)
    win, _ = med(s0 - 30, s0)
    t = {"n_start": n_start, "n_end": n_end,
         "start": start.tolist() if start is not None else None, "end": end.tolist() if end is not None else None,
         "window_minus_start_cm": float(np.linalg.norm(win - start)) if (win is not None and start is not None) else None}
    pre = [i for i in range(tiv, gr - 5) if fin[i]]
    if pre and start is not None:
        t["pre_grasp_move_cm"] = float(np.percentile(np.linalg.norm(P[pre] - start, axis=1), 95))
    post = [i for i in range(rl + 15, a1 + 1) if fin[i]]
    if post and end is not None:
        t["post_release_move_cm"] = float(np.percentile(np.linalg.norm(P[post] - end, axis=1), 95))
    seen, border = ~np.isnan(det[:, 0, 0]), det[:, 0, 7] == 1
    rng = np.arange(a0, a1 + 1)
    t["in_view"] = float((seen & ~border)[rng].mean())
    t["in_view_window"] = float((seen & ~border)[max(s0 - 30, 0):s0].mean())
    t["out_of_view_frames"] = [int(i) for i in rng if not seen[i] or border[i]]
    if start is not None and end is not None:
        t["carry_cm"] = float(np.hypot(*(end - start)[:2]))
        t["end_minus_start_z_cm"] = float(end[2] - start[2])
    return t


def colour_hull(img, colour="green"):
    m = qc.colour_mask(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), colour)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    j = 1 + int(np.argmax(st[1:, 4]))
    hull = cv2.convexHull(np.column_stack(np.where(lab == j)[::-1]).astype(np.int32))
    out = np.zeros_like(m)
    cv2.fillConvexPoly(out, hull, 1)
    x, y, w, h = cv2.boundingRect(hull)
    x0, y0 = max(x - PAD, 0), max(y - PAD, 0)
    return out[y0:y + h + PAD, x0:x + w + PAD].copy(), (x0, y0)


def box_corners(x, y, z, yaw_deg, edge=qc.CUBE_EDGE_CM, z_range=None):
    """Corners (m) of a square box of side `edge` standing on the table at height z (cm), from
    z_range[0] to z_range[1] above it (default 0 to edge)."""
    a = np.radians(yaw_deg)
    u, v = np.array([np.cos(a), np.sin(a), 0.0]), np.array([-np.sin(a), np.cos(a), 0.0])
    c = np.array([x, y, z])
    hs = (0.0, edge) if z_range is None else tuple(z_range)
    return np.array([c + su * edge * u + sv * edge * v + np.array([0, 0, h])
                     for su in (-0.5, 0.5) for sv in (-0.5, 0.5) for h in hs]) / 100.0


def heading(take, still, start, colour="green", edge=qc.CUBE_EDGE_CM, z_range=None, to_table=qc.CUBE_TO_TABLE_CM):
    """(x, y, table z, yaw) of a box fitted to an object's silhouette in both eyes of the 'pre'
    still, and the IoU; by default the cube, a 5 cm green box. start: the object's triangulated
    point (cm), to_table: how far that point is above the table."""
    eyes = []
    for eye, tag in (("left", "L"), ("right", "R")):
        ep = PicoEpisode(take["episode_dir"], eye=eye, use_frames_file=False)
        w2c = np.linalg.inv(ep.T_world_device(still) @ ep.T_device_camera())
        mask, origin = colour_hull(cv2.imread(os.path.join(take["_vdir"], f"{take['recording']}_pre_{tag}.png")), colour)
        eyes.append((ep.K_native, w2c, mask, origin))

    def cost(p):
        P = box_corners(*p, edge=edge, z_range=z_range)
        c = 0.0
        for K, w2c, mask, origin in eyes:
            uv = qc.project(K, w2c, P)[:, :2] - np.array(origin, dtype=float)
            m = np.zeros(mask.shape, np.uint8)
            cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
            c += 1.0 - np.logical_and(m, mask).sum() / max(np.logical_or(m, mask).sum(), 1)
        return c

    best = None
    for yaw0 in range(-40, 50, 10):
        x0 = np.array([start[0], start[1], start[2] - to_table, yaw0], dtype=float)
        simplex = np.vstack([x0] + [x0 + d for d in np.diag([0.6, 0.6, 0.6, 6.0])])
        res = minimize(cost, x0, method="Nelder-Mead",
                       options={"xatol": 0.02, "fatol": 1e-5, "maxiter": 600, "initial_simplex": simplex})
        if best is None or res.fun < best.fun:
            best = res
    return best.x, 1.0 - best.fun / 2.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    run, takes, streams = qc.load(a.work, "run.json"), qc.load(a.work, "takes.json"), qc.load(a.work, "streams.json")
    video = qc.load(a.work, "video.json")
    lay = qc.load_sheet(run["layout_sheet"])
    vdir = os.path.join(a.work, "video")
    cube = {}
    for t, r in zip(takes, streams):
        if t["recording"] in video:
            cube[t["recording"]] = cube_track(t, r, vdir)

    # ---- the sheet, fitted per world frame ----------------------------------------------------
    fits = {}
    for wf in sorted({t["world_frame"] for t in takes}):
        members = [t for t in takes if t["world_frame"] == wf and cube.get(t["recording"], {}).get("start")]
        if not members:
            continue
        weak = len(members) < 3
        A = [lay[t["layout"]][PICKED] for t in members]
        B = [np.array(cube[t["recording"]]["start"][:2]) for t in members]
        if weak:
            A += [lay[t["layout"]][TARGET] for t in members if cube[t["recording"]]["end"]]
            B += [np.array(cube[t["recording"]]["end"][:2]) for t in members if cube[t["recording"]]["end"]]
        R, tr = qc.rigid2d(np.array(A), np.array(B))
        z_table = float(np.median([cube[t["recording"]]["start"][2] for t in members])) - qc.CUBE_TO_TABLE_CM
        fits[str(wf)] = {"R": R.tolist(), "t": tr.tolist(), "rotation_deg": qc.rotation_deg(R), "weak": weak,
                         "takes": [t["layout"] for t in members], "z_table_cm": z_table}
        for t in members:
            c = cube[t["recording"]]
            s = R.T @ (np.array(c["start"][:2]) - tr)
            c["start_sheet"], c["start_error_cm"] = s.tolist(), (s - lay[t["layout"]][PICKED]).tolist()
            if c["end"]:
                e = R.T @ (np.array(c["end"][:2]) - tr)
                d = e - lay[t["layout"]][TARGET]
                c["end_from_tray_centre_cm"] = d.tolist()
                c["end_on_tray_floor"] = bool(abs(d[0]) <= qc.TRAY_FLOOR_HALF_CM[0] - qc.CUBE_EDGE_CM / 2
                                              and abs(d[1]) <= qc.TRAY_FLOOR_HALF_CM[1] - qc.CUBE_EDGE_CM / 2)

    # ---- the grasp along and across the line of sight; the cube's heading; the tray prompts ---
    prompts = {}
    for t, r in zip(takes, streams):
        c = cube.get(t["recording"])
        if not c or not c["start"] or str(t["world_frame"]) not in fits:
            continue
        f = fits[str(t["world_frame"])]
        start = np.array(c["start"]) / 100.0
        cam, pinch = np.array(r["cam_grasp_world"]), np.array(r["pinch_grasp_world"])
        los = start - cam
        dist = float(np.linalg.norm(los))
        los /= dist
        d = pinch - start
        along = float(d @ los)
        c["grasp_along_cm"], c["grasp_across_cm"] = 100 * along, 100 * float(np.linalg.norm(d - along * los))
        c["cube_from_camera_at_grasp_m"] = dist

        t["_vdir"] = vdir
        stills = video[t["recording"]]["stills"]
        (x, y, z, yaw), iou = heading(t, stills["pre"], c["start"])
        c["heading_deg"] = float(((yaw - f["rotation_deg"] + 45.0) % 90.0) - 45.0)
        c["heading_iou"], c["table_z_cm"] = float(iou), float(z)
        del t["_vdir"]

        R, tr = np.array(f["R"]), np.array(f["t"])
        floor = [R @ (lay[t["layout"]][TARGET] + np.array([dx, 0.0])) + tr for dx in (-7.0, 7.0)]
        zt = f["z_table_cm"] + qc.TRAY_PLANE_CM
        item = {}
        for tag in ("pre", "end"):
            idx = stills[tag]
            neg = c["start"] if tag == "pre" else (c["end"] or c["start"])
            for eye, e in (("left", "L"), ("right", "R")):
                ep = PicoEpisode(t["episode_dir"], eye=eye, use_frames_file=False)
                w2c = np.linalg.inv(ep.T_world_device(idx) @ ep.T_device_camera())
                pos = qc.project(ep.K_native, w2c, np.array([[p[0], p[1], zt] for p in floor]) / 100.0)[:, :2]
                ng = qc.project(ep.K_native, w2c, np.array(neg) / 100.0)[:, :2]
                item[f"{tag}_{e}"] = {"frame": idx, "file": f"{t['recording']}_{tag}_{e}.png",
                                      "pos": pos.tolist(), "neg": ng.tolist()}
        prompts[t["recording"]] = item
        print(f"{t['layout']:03d}: start error {np.round(c.get('start_error_cm', [np.nan] * 2), 1).tolist()} cm, "
              f"heading {c['heading_deg']:+.1f} deg (IoU {iou:.3f})", flush=True)

    qc.save(a.work, "cube.json", cube)
    # The task-independent part for stages 5 and 6: where each object found by color starts and ends.
    qc.save(a.work, "objects.json", {rec: {PICKED: {"start": c["start"], "end": c["end"]}, "table_z_cm": c.get("table_z_cm")}
                                     for rec, c in cube.items()})
    qc.save(a.work, "fits.json", fits)
    qc.save(a.work, "tray_prompts.json", prompts)
    for wf, f in fits.items():
        print(f"world frame {wf}: layouts {f['takes'][0]:03d}-{f['takes'][-1]:03d}, rotation {f['rotation_deg']:+.1f} deg"
              + (" (weak: fewer than three takes)" if f["weak"] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
