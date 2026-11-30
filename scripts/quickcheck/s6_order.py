# -*- coding: utf-8 -*-
"""
Quick check, stage 6: was each take recorded on its own layout?

    python scripts/quickcheck/s6_order.py --work <dir>

Leave one out: the sheet is fitted to the OTHER takes of the world frame (the starts of the
objects found by color and the tray centers), this take's measured objects are put into the
sheet with that fit, and the nearest of all the sheet's layouts is named, with the runner-up. A take whose world frame has
fewer than three takes has no others to fit to; it is placed with the framing square instead.

The framing square: in this set-up a black carpenter's square lies on the counter as the
reference the objects are measured from. It is found in each take's 'pre' still (dark thin
pixels cast onto the table plane, two perpendicular lines through them), and the objects are
expressed in its frame. Fitted over every take that has a world frame, square frame ->
sheet says whether the square stayed put (all takes agree) and then places the takes that have
no world frame of their own. Without a usable square such a take falls back to the shape of
its layout (cube_tray only): cube-tray distance and the tray's angle to the cube-tray line, both
frame-free, and several layouts can look alike that way.
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

import qc_common as qc
from preprocess.PicoSource import PicoEpisode  # noqa: E402

SQUARE_USABLE_CM = 1.5        # median residual of the square-frame -> sheet fit
rng = np.random.default_rng(0)


def to_plane(ep, idx, uv, z_cm):
    c2w = ep.T_world_device(idx) @ ep.T_device_camera()
    d = (c2w[:3, :3] @ (np.linalg.inv(ep.K_native) @ np.c_[uv, np.ones(len(uv))].T)).T
    o = c2w[:3, 3] * 100
    return (o + ((z_cm - o[2]) / d[:, 2])[:, None] * d)[:, :2]


def find_square(take, still, z_cm, points: dict):
    uv = qc.dark_arm_pixels(cv2.imread(os.path.join(take["_vdir"], f"{take['recording']}_pre_L.png")))
    if uv is None or len(uv) < 200:
        return None
    ep = PicoEpisode(take["episode_dir"], eye="left", use_frames_file=False)
    sq = qc.square_frame(to_plane(ep, still, uv[::3], z_cm), rng)
    if sq is None:
        return None
    corner, d1, d2 = sq["corner"], sq["long_dir"], sq["short_dir"]
    rel = lambda p: [float((np.asarray(p) - corner) @ d1), float((np.asarray(p) - corner) @ d2)]   # noqa: E731
    return {"corner_world": corner.tolist(), "long_cm": sq["long_cm"], "short_cm": sq["short_cm"],
            "squareness_deg": sq["squareness_deg"], "points_sq": {k: rel(p) for k, p in points.items()},
            "long_dir": d1.tolist()}


def nearest(lay, pts_sheet: dict):
    """The sheet's layout nearest to the measured objects (root of the summed squared distances)."""
    ks = sorted(lay)
    d = np.array([sum(np.hypot(*(lay[j][k] - p)) ** 2 for k, p in pts_sheet.items()) for j in ks]) ** 0.5
    o = np.argsort(d)
    return {"best_layout": ks[o[0]], "best_cm": float(d[o[0]]), "next_layout": ks[o[1]], "next_cm": float(d[o[1]])}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    run, takes = qc.load(a.work, "run.json"), qc.load(a.work, "takes.json")
    objects, tray, fits = qc.load_objects(a.work), qc.load(a.work, "tray.json"), qc.load(a.work, "fits.json")
    video = qc.load(a.work, "video.json")
    lay = qc.load_sheet(run["layout_sheet"])
    vdir = os.path.join(a.work, "video")
    prof = qc.task_profile(run["task"])
    TARGET, keys = prof["tray"], list(prof["colour"]) + [prof["tray"]]
    meas = {}
    for t in takes:
        o, tr = objects.get(t["recording"], {}), tray.get(t["recording"], {}).get("stills", {}).get("pre_L")
        if tr and all((o.get(k) or {}).get("start") for k in prof["colour"]):
            meas[t["recording"]] = {**{k: np.array(o[k]["start"][:2]) for k in prof["colour"]}, TARGET: np.array(tr["centre_world"])}
    out = {}

    # ---- leave one out within each world frame ----------------------------------------------
    for wf, f in fits.items():
        members = [t for t in takes if str(t["world_frame"]) == wf and t["recording"] in meas]
        if f["weak"] or len(members) < 3:
            continue
        for t in members:
            others = [o for o in members if o is not t]
            A = np.array([lay[o["layout"]][k] for o in others for k in keys])
            B = np.array([meas[o["recording"]][k] for o in others for k in keys])
            R, tr = qc.rigid2d(A, B)
            pts = {k: R.T @ (p - tr) for k, p in meas[t["recording"]].items()}
            out[t["recording"]] = {"method": "leave one out", **nearest(lay, pts)}

    # ---- the framing square ---------------------------------------------------------------------
    square = {}
    for t in takes:
        rec = t["recording"]
        if rec not in meas or objects.get(rec, {}).get("table_z_cm") is None:
            continue
        t["_vdir"] = vdir
        sq = find_square(t, video[rec]["stills"]["pre"], objects[rec]["table_z_cm"], meas[rec])
        del t["_vdir"]
        if sq is None:
            continue
        f = fits[str(t["world_frame"])]
        if not f["weak"]:
            R, tr = np.array(f["R"]), np.array(f["t"])
            sq["corner_sheet"] = (R.T @ (np.array(sq["corner_world"]) - tr)).tolist()
        square[rec] = sq
    fit_recs = [t["recording"] for t in takes if t["recording"] in square and not fits[str(t["world_frame"])]["weak"]]
    summary = {"found_in": len(square), "of": len(meas)}
    if len(fit_recs) >= 3:
        by = {t["recording"]: t for t in takes}
        A = np.array([square[r]["points_sq"][k] for r in fit_recs for k in keys])
        B = np.array([lay[by[r]["layout"]][k] for r in fit_recs for k in keys])
        best = None
        for flip in (1, -1):                       # the square's frame may be mirrored against the sheet's
            R, tr = qc.rigid2d(A * [1, flip], B)
            res = np.linalg.norm((A * [1, flip]) @ R.T + tr - B, axis=1)
            if best is None or np.median(res) < best[0]:
                best = (float(np.median(res)), flip, R, tr, res)
        med, flip, R, tr, res = best
        corners = np.array([square[r]["corner_sheet"] for r in fit_recs])
        summary.update({"fit_median_cm": med, "fit_max_cm": float(res.max()), "mirror": flip,
                        "rotation_deg": qc.rotation_deg(R), "corner_sheet_mean": corners.mean(0).tolist(),
                        "corner_sheet_spread_cm": float(np.max(np.linalg.norm(corners - corners.mean(0), axis=1))),
                        "usable": med < SQUARE_USABLE_CM})
        if summary["usable"]:
            for t in takes:
                rec = t["recording"]
                if rec in square and rec not in out:
                    pts = {k: R @ (np.array(p) * [1, flip]) + tr for k, p in square[rec]["points_sq"].items()}
                    out[rec] = {"method": "framing square", **nearest(lay, pts),
                                # each object against its own layout's mark, through the square: the
                                # placement errors of a take that has no world frame to share
                                "errors_cm": {k: (p - lay[t["layout"]][k]).tolist() for k, p in pts.items()}}

    # ---- the shape of the layout, for whatever is left (one object and the tray only) ---------------
    PICKED = prof["moves"][0][0]
    for t in takes:
        rec = t["recording"]
        if len(keys) != 2 or rec in out or rec not in meas or "separation_error_cm" not in tray.get(rec, {}):
            continue
        cs, tc = meas[rec][PICKED], meas[rec][TARGET]
        v = tc - cs
        d_m = np.linalg.norm(v)
        a_m = (tray[rec]["stills"]["pre_L"]["angle_world_deg"] - np.degrees(np.arctan2(v[1], v[0])) + 90) % 180 - 90
        score = {}
        for j in lay:
            sv = lay[j][TARGET] - lay[j][PICKED]
            a_s = (0.0 - np.degrees(np.arctan2(sv[1], sv[0])) + 90) % 180 - 90
            score[j] = abs(np.linalg.norm(sv) - d_m) + 0.3 * abs(((a_m - a_s) + 90) % 180 - 90)
        o = sorted(score, key=score.get)
        out[rec] = {"method": "layout shape", "best_layout": o[0], "best_cm": float(score[o[0]]),
                    "next_layout": o[1], "next_cm": float(score[o[1]])}

    qc.save(a.work, "order.json", {"takes": out, "square": square, "square_summary": summary})
    bad = 0
    for t in takes:
        o = out.get(t["recording"])
        if o is None:
            continue
        ok = o["best_layout"] == t["layout"]
        bad += not ok
        print(f"{t['layout']:03d}: best {o['best_layout']:03d} ({o['best_cm']:.1f}), next {o['next_layout']:03d} "
              f"({o['next_cm']:.1f}) by {o['method']}" + ("" if ok else "   <-- NOT ITS LAYOUT"))
    if "usable" in summary:
        print(f"framing square: found in {summary['found_in']} of {summary['of']} takes; square -> sheet residual median "
              f"{summary['fit_median_cm']:.1f} cm, max {summary['fit_max_cm']:.1f}; corner spread {summary['corner_sheet_spread_cm']:.1f} cm"
              + ("" if summary["usable"] else "  (not used)"))
    print(f"{len(out) - bad} of {len(out)} takes match their own layout")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
