# -*- coding: utf-8 -*-
"""
Quick check of raw Aria takes, stage 3: the tray, the framing square and the layout.

    python scripts/quickcheck/aria_s3_layout.py --work <dir>

Per take, from stage 1's stills and cameras and stage 2's tray masks: the tray's footprint on
the table (the mask's outline cast onto the plane at TRAY_PLANE_CM; its box gives center,
long-axis direction and size, and the size is the check on the mask); whether it moved between
'pre' and 'end'; whether its center ever leaves the pipeline's view (the test behind
check_take.py's "out of view" gate); where the cube ended on it; the cube-tray distance against
the sheet, which needs no frame.

Every Aria recording has its own MPS world frame, so the layout sheet cannot be fitted per
sitting as for the PICO. The black framing square on the counter is the reference instead:
found in each take's 'pre' still, it puts the cube and the tray in its own frame, and one fit
over all takes (square frame -> sheet, mirrored or not) gives each object's placement error.
Each take is also matched to the nearest of the sheet's layouts with that fit made WITHOUT it.
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

import qc_common as qc

PICKED, TARGET = "obj1", "obj2"
SQUARE_PLANE_CM = 0.15            # the square's top above the table
SQUARE_USABLE_CM = 1.5            # median residual of the square-frame -> sheet fit
OUTLIER_CM = 3.0                  # a take this far off (or 3 x the median) is left out of that fit


def cam_of(r):
    c = r["camera"]
    return np.array(c["K_portrait"]), int(c["size_portrait"][0]), int(c["size_portrait"][1])


def landscape_to_portrait(xy, h_p):
    """landscape (x, y) -> portrait (u, v); landscape = rot90(portrait, k=3)."""
    xy = np.atleast_2d(xy).astype(float)
    return np.c_[xy[:, 1], h_p - 1 - xy[:, 0]]


def cast(uv, K, c2w, z_m):
    """Portrait pixels -> points on the plane z = z_m (world), in cm."""
    d = (np.asarray(c2w)[:3, :3] @ (np.linalg.inv(K) @ np.c_[uv, np.ones(len(uv))].T)).T
    o = np.asarray(c2w)[:3, 3]
    s = (z_m - o[2]) / d[:, 2]
    P = o + s[:, None] * d
    return 100.0 * P[s > 0, :2]


def footprint(mask_land, K, c2w, h_p, z_m):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask_land)
    if n <= 1:
        return None
    j = 1 + int(np.argmax(st[1:, 4]))
    cs, _ = cv2.findContours((lab == j).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)[:, 0, :]
    P = cast(landscape_to_portrait(c, h_p), K, c2w, z_m)
    if len(P) < 10:
        return None
    (cx, cy), (w, h), ang = cv2.minAreaRect(P.astype(np.float32))
    if w < h:
        w, h, ang = h, w, ang + 90.0
    H, W = mask_land.shape
    ys, xs = np.where(lab == j)
    cut = bool(xs.min() <= 1 or ys.min() <= 1 or xs.max() >= W - 2 or ys.max() >= H - 2)
    return {"centre_world_cm": [float(cx), float(cy)], "size_cm": [float(w), float(h)], "angle_world_deg": float(ang),
            "cut": cut, "area_px": int(st[j, 4])}


def wrap90(a):
    return (a + 90.0) % 180.0 - 90.0


def nearest(lay, cube_sheet, tray_sheet):
    ks = sorted(lay)
    d = np.array([np.hypot(*(lay[j][PICKED] - cube_sheet)) ** 2 + np.hypot(*(lay[j][TARGET] - tray_sheet)) ** 2 for j in ks]) ** 0.5
    o = np.argsort(d)
    return {"best_layout": ks[o[0]], "best_cm": float(d[o[0]]), "next_layout": ks[o[1]], "next_cm": float(d[o[1]])}


def fit_square_to_sheet(A, B):
    """Square frame -> sheet, the better of plain and mirrored: (R, t, flip, residuals)."""
    best = None
    for flip in (1, -1):
        R, t = qc.rigid2d(A * [1, flip], B)
        res = np.linalg.norm((A * [1, flip]) @ R.T + t - B, axis=1)
        if best is None or np.median(res) < np.median(best[3]):
            best = (R, t, flip, res)
    return best


def robust_fit(A, B, keep):
    """The fit over the takes in `keep` (A, B: n cube rows, then n tray rows), dropping a take
    whose worse object is off by more than max(OUTLIER_CM, 3 x the median) and fitting again,
    until nothing changes. -> (R, t, flip, residual per row, takes kept)."""
    n = len(keep)
    keep = keep.copy()
    for _ in range(10):
        rows = np.r_[np.where(keep)[0], n + np.where(keep)[0]]
        R, t, flip, _ = fit_square_to_sheet(A[rows], B[rows])
        res = np.linalg.norm((A * [1, flip]) @ R.T + t - B, axis=1)
        worse = np.maximum(res[:n], res[n:])
        new = keep & (worse <= max(OUTLIER_CM, 3 * np.median(worse[keep])))
        if (new == keep).all():
            break
        keep = new
    return R, t, flip, res, keep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--reference-work", help="an earlier run's work directory, whose takes join the square -> sheet fit")
    a = ap.parse_args()
    run, takes = qc.load(a.work, "run.json"), qc.load(a.work, "takes.json")
    lay = qc.load_sheet(run["layout_sheet"])
    vdir = os.path.join(a.work, "video")
    rng = np.random.default_rng(0)
    out = {}
    for t in takes:
        rec = t["recording"]
        p = os.path.join(a.work, "aria", f"{rec}.json")
        if not os.path.exists(p):
            continue
        r = qc.load(os.path.join(a.work, "aria"), f"{rec}.json")
        if "stills" not in r or r.get("table_z_m") is None or not (r.get("cube") or {}).get("start"):
            continue
        K, w_p, h_p = cam_of(r)
        z_tab = r["table_z_m"]
        res = {"stills": {}}
        for tag in ("pre", "after"):
            mp = os.path.join(vdir, f"{rec}_{tag}_tray.png")
            if os.path.exists(mp) and tag in r["stills"]:
                m = (cv2.imread(mp, cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
                res["stills"][tag] = footprint(m, K, r["stills"][tag]["c2w"], h_p, z_tab + qc.TRAY_PLANE_CM / 100.0)
        pre, end = res["stills"].get("pre"), res["stills"].get("after")
        cube_start, cube_end = np.array(r["cube"]["start"][:2]) * 100, (np.array(r["cube"]["end"][:2]) * 100 if r["cube"].get("end") else None)
        if pre and end:
            res["moved_cm"] = float(np.linalg.norm(np.array(end["centre_world_cm"]) - np.array(pre["centre_world_cm"])))
        if pre:
            c = np.array(pre["centre_world_cm"])
            ang = np.radians(pre["angle_world_deg"])
            u, v = np.array([np.cos(ang), np.sin(ang)]), np.array([-np.sin(ang), np.cos(ang)])
            # in the pipeline's view, frame by frame: the center (the gate's test) and the corners
            fr = np.load(os.path.join(a.work, "aria", f"{rec}_frames.npz"))
            Pm = np.array([c[0], c[1], 100 * z_tab + qc.TRAY_PLANE_CM]) / 100.0
            Pc = np.array([[*(c + sx * qc.TRAY_CM[0] / 2 * u + sy * qc.TRAY_CM[1] / 2 * v), 100 * z_tab + 1.2]
                           for sx in (-1, 1) for sy in (-1, 1)]) / 100.0
            centre_out, corner_out, margin, out_trimmed = 0, 0, [], 0
            limit = (r["rescue_last"] - r["auto_range"][0]) if r.get("rescue_last") is not None else None
            for i, c2w in enumerate(fr["c2w"]):
                q = qc.project(K, np.linalg.inv(c2w), np.vstack([Pc, Pm]))
                inside = (q[:, 2] > 0) & (q[:, 0] >= 0) & (q[:, 0] < w_p) & (q[:, 1] >= 0) & (q[:, 1] < h_p)
                corner_out += not inside[:4].all()
                centre_out += not inside[4]
                out_trimmed += (not inside[4]) and limit is not None and i <= limit
                margin.append(min(q[4, 0], w_p - q[4, 0], q[4, 1], h_p - q[4, 1]))
            res["centre_out_frames"], res["corner_out_frames"] = int(centre_out), int(corner_out)
            if limit is not None:
                res["centre_out_frames_if_trimmed"] = int(out_trimmed)
            res["centre_border_margin_px"] = float(min(margin))
            # frame-free: cube start -> tray center against the sheet
            vec = c - cube_start
            sv = lay[t["layout"]][TARGET] - lay[t["layout"]][PICKED]
            res["separation_error_cm"] = float(np.linalg.norm(vec) - np.linalg.norm(sv))
            res["separation_angle_error_deg"] = float(wrap90((pre["angle_world_deg"] - np.degrees(np.arctan2(vec[1], vec[0])))
                                                             - (0.0 - np.degrees(np.arctan2(sv[1], sv[0])))))
            if cube_end is not None:
                d = cube_end - c
                du, dv = float(d @ u), float(d @ v)
                res["cube_end_on_tray_cm"] = [du, dv]
                res["cube_end_on_tray_floor"] = bool(abs(du) <= qc.TRAY_FLOOR_HALF_CM[0] - qc.CUBE_EDGE_CM / 2
                                                     and abs(dv) <= qc.TRAY_FLOOR_HALF_CM[1] - qc.CUBE_EDGE_CM / 2)
            # the framing square
            img = cv2.imread(os.path.join(vdir, f"{rec}_pre.png"))
            uv = qc.dark_arm_pixels(img, scale=img.shape[1] / 1280.0, exclude_green=True)
            if uv is not None and len(uv) >= 100:
                P = cast(landscape_to_portrait(uv[::2], h_p), K, r["stills"]["pre"]["c2w"], z_tab + SQUARE_PLANE_CM / 100.0)
                sq = qc.square_frame(P, rng) if len(P) > 50 else None
                if sq is not None:
                    corner, d1, d2 = sq["corner"], sq["long_dir"], sq["short_dir"]
                    rel = lambda p: [float((np.asarray(p) - corner) @ d1), float((np.asarray(p) - corner) @ d2)]   # noqa: E731
                    res["square"] = {"long_cm": sq["long_cm"], "short_cm": sq["short_cm"], "squareness_deg": sq["squareness_deg"],
                                     "cube_sq": rel(cube_start), "tray_sq": rel(c),
                                     "tray_angle_sq_deg": float(wrap90(pre["angle_world_deg"] - np.degrees(np.arctan2(d1[1], d1[0]))))}
        out[rec] = res

    # ---- the layout through the square, across takes -------------------------------------------------
    by = {t["recording"]: t for t in takes}
    use = [rec for rec, x in out.items() if "square" in x]
    pts = [(out[r_]["square"]["cube_sq"], out[r_]["square"]["tray_sq"], by[r_]["layout"], f"{by[r_]['layout']:03d}") for r_ in use]
    if a.reference_work:              # an earlier run's takes, for the fit only: the square must not have moved
        ref_takes = {t["recording"]: t for t in qc.load(a.reference_work, "takes.json")}
        for rec, x in qc.load(a.reference_work, "layout.json")["takes"].items():
            if "square" in x and rec in ref_takes:
                pts.append((x["square"]["cube_sq"], x["square"]["tray_sq"], ref_takes[rec]["layout"],
                            f"reference {ref_takes[rec]['layout']:03d}"))
    summary = {"found_in": len(use), "of": len(out), "reference_takes": len(pts) - len(use)}
    if len(pts) >= 4:
        A = np.array([p[0] for p in pts] + [p[1] for p in pts])
        B = np.array([lay[p[2]][PICKED] for p in pts] + [lay[p[2]][TARGET] for p in pts])
        n = len(pts)
        R, tr, flip, resid, inl = robust_fit(A, B, np.ones(n, bool))
        rot = qc.rotation_deg(R)
        rows = np.r_[np.where(inl)[0], n + np.where(inl)[0]]
        summary.update({"fit_median_cm": float(np.median(resid[rows])), "fit_max_cm": float(resid[rows].max()),
                        "fit_takes": int(inl.sum()), "left_out": [pts[j][3] for j in range(n) if not inl[j]],
                        "mirror": int(flip), "rotation_deg": rot, "usable": bool(np.median(resid[rows]) < SQUARE_USABLE_CM)})
        for i, rec in enumerate(use):
            sq = out[rec]["square"]
            lyt = by[rec]["layout"]
            cs = R @ (np.array(sq["cube_sq"]) * [1, flip]) + tr
            ts = R @ (np.array(sq["tray_sq"]) * [1, flip]) + tr
            sq["cube_error_cm"], sq["tray_error_cm"] = (cs - lay[lyt][PICKED]).tolist(), (ts - lay[lyt][TARGET]).tolist()
            # the tray's long axis in the sheet: its angle to the square's long arm, through the fit
            sq["tray_angle_deg"] = float(wrap90(flip * sq["tray_angle_sq_deg"] + rot))
            sq["in_fit"] = bool(inl[i])
            others = inl.copy()
            others[i] = False
            R2, t2, f2, _, _ = robust_fit(A, B, others)
            c2 = R2 @ (np.array(sq["cube_sq"]) * [1, f2]) + t2
            t2_ = R2 @ (np.array(sq["tray_sq"]) * [1, f2]) + t2
            out[rec]["order"] = {"method": "framing square, leave one out", **nearest(lay, c2, t2_)}
    for rec, x in out.items():
        if "order" in x or "separation_error_cm" not in x:
            continue
        # no square: the layout's shape only (distance and the tray's angle to the cube-tray line)
        pre = x["stills"]["pre"]
        cs = np.array(qc.load(os.path.join(a.work, "aria"), f"{rec}.json")["cube"]["start"][:2]) * 100
        v = np.array(pre["centre_world_cm"]) - cs
        d_m = np.linalg.norm(v)
        a_m = wrap90(pre["angle_world_deg"] - np.degrees(np.arctan2(v[1], v[0])))
        score = {}
        for j in lay:
            sv = lay[j][TARGET] - lay[j][PICKED]
            score[j] = abs(np.linalg.norm(sv) - d_m) + 0.3 * abs(wrap90(a_m - wrap90(-np.degrees(np.arctan2(sv[1], sv[0])))))
        o = sorted(score, key=score.get)
        x["order"] = {"method": "layout shape", "best_layout": o[0], "best_cm": float(score[o[0]]),
                      "next_layout": o[1], "next_cm": float(score[o[1]])}
    qc.save(a.work, "layout.json", {"takes": out, "square_summary": summary})
    for t in takes:
        x = out.get(t["recording"])
        if not x:
            continue
        sq, o = x.get("square", {}), x.get("order", {})
        ce, te = sq.get("cube_error_cm"), sq.get("tray_error_cm")
        print(f"{t['layout']:03d}: cube {np.round(ce, 1).tolist() if ce else '-'} tray {np.round(te, 1).tolist() if te else '-'} "
              f"sep {x.get('separation_error_cm', float('nan')):+.1f} cm; best layout {o.get('best_layout', -1):03d} ({o.get('method', '-')})"
              + ("" if o.get("best_layout") == t["layout"] else "   <-- NOT ITS LAYOUT"))
    if "fit_median_cm" in summary:
        print(f"framing square in {summary['found_in']} of {summary['of']} takes; square -> sheet over {summary['fit_takes']}: "
              f"mirror {summary['mirror']}, rotation {summary['rotation_deg']:+.1f} deg, residual median {summary['fit_median_cm']:.1f}, "
              f"max {summary['fit_max_cm']:.1f} cm; left out: {summary['left_out']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
