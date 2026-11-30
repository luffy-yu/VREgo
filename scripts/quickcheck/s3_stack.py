# -*- coding: utf-8 -*-
"""
Quick check, stage 3 for cube_stack (task 2): the block and the cube, and the layout sheet
fitted to each world frame. Stage 3 for cube_tray is s3_cube.py.

    python scripts/quickcheck/s3_stack.py --work <dir>

Two moves: the red block (obj2) onto the tray (obj1), then the green cube (obj3) onto the
block's studs. From the two objects' tracks (stage 2), per take:
  start        where each stands before the hand comes into view (from the second after the
               key press on: a take recorded standing at the mark has no stop to start from),
               and in the pipeline's object window against that
  block        where it ends after the first move, before the hand goes for the cube; whether
               that is on the tray's floor; whether it slid after the release, and whether
               setting the cube on it moved it
  cube         whether it moved before its own grasp (it waits behind the block through the
               first move, and the hand passes it), where it ends, and whether that is on the
               block's studs: over the block's center and risen by the block's height
  in view      share of kept frames in which the left eye sees each uncut, overall and in the
               object window; and where each object is (where it stands, the pinch point while
               it is carried) inside the left image in every kept frame: scripts/check_take.py's
               gate "out of the camera's view in N training frames"
  grasp        per move, the pinch point where the label closes against the object, along and
               across the line of sight from that frame's camera, and the object's distance
  heading      a box fitted to each object's silhouette in both eyes of the 'pre' still: its
               rotation against the tape, modulo 90 deg

Per world frame (stage 1) the sheet is fitted to the starts of both objects, a 2-D rigid fit:
the residuals are their placement errors. The tray is measured against the same fit in stage 5.
Prompts for the tray (stage 4): two points on its floor where the sheet puts it (in the 'end'
still away from the block, which then stands on it), negative points on the block and the cube.
Writes objects.json, fits.json and tray_prompts.json.
"""
from __future__ import annotations

import argparse
import os

import numpy as np

import qc_common as qc
from s3_cube import heading
from preprocess.PicoSource import PicoEpisode  # noqa: E402

TRAY, BLOCK, CUBE = "obj1", "obj2", "obj3"
THUMB_TIP, INDEX_TIP = 5, 10
SETTLE_FRAMES = 30            # the key press that starts the recorder: left out of the start
BLOCK_TO_TABLE_CM = 2.4       # the block's triangulated point above the table; the box fit's first guess
FLOOR_CANDIDATES_CM = [(-7.0, 0.0), (7.0, 0.0), (-7.0, 4.0), (7.0, 4.0), (-7.0, -4.0), (7.0, -4.0), (0.0, 5.0), (0.0, -5.0)]


def track(take, vdir, name):
    """(P: world points per frame in cm, NaN unless both eyes see the same thing; seen: the left
    eye sees it uncut), as s3_cube.cube_track judges a frame."""
    z = np.load(os.path.join(vdir, f"{take['recording']}_{name}.npz"))
    det, P = z["det"], z["P"].copy() * 100.0
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = det[:, 0, 2] / det[:, 1, 2]
        good = (np.abs(z["dv"]) <= 3.0) & (ratio > 0.8) & (ratio < 1.25) & (det[:, 0, 7] == 0) & (det[:, 1, 7] == 0)
    P[~good] = np.nan
    return P, ~np.isnan(det[:, 0, 0]) & (det[:, 0, 7] == 0)


def med(P, lo, hi):
    idx = [i for i in range(max(lo, 0), min(hi, len(P))) if np.isfinite(P[i, 0])]
    return (np.median(P[idx], axis=0), len(idx)) if idx else (None, 0)


def p95_from(P, lo, hi, ref):
    """95th percentile of the distance from ref over frames lo..hi-1 (cm), or None."""
    if ref is None:
        return None
    idx = [i for i in range(max(lo, 0), min(hi, len(P))) if np.isfinite(P[i, 0])]
    return float(np.percentile(np.linalg.norm(P[idx] - ref, axis=1), 95)) if idx else None


def lst(v):
    return v.tolist() if v is not None else None


def hdist(a, b):
    return float(np.hypot(*(np.asarray(a)[:2] - np.asarray(b)[:2]))) if (a is not None and b is not None) else None


def place_out_of_view(ep, a0, a1, pinch, phases):
    """Frames of a0..a1 in which an object's place falls outside the left image, and the
    smallest margin to the border (px). phases: [(first, last, point or None for the pinch)]."""
    K, W, H = ep.K_native, ep.w_native, ep.h_native
    out, margin = [], np.inf
    for i in range(a0, a1 + 1):
        p = next((q for lo, hi, q in phases if lo <= i <= hi), None)
        if p is None:
            p = pinch[i]
        if p is None or not np.isfinite(p).all():
            continue
        w2c = np.linalg.inv(ep.T_world_device(i) @ ep.T_device_camera())
        u, v, zc = qc.project(K, w2c, np.asarray(p) / 100.0)[0]
        if zc <= 0 or not (0 <= u < W and 0 <= v < H):
            out.append(i)
        else:
            margin = min(margin, u, W - 1 - u, v, H - 1 - v)
    return out, (float(margin) if np.isfinite(margin) else None)


def take_objects(t, r, vdir) -> dict:
    off = r["auto_range"][0]
    a0, a1 = r["auto_range"]
    cl = [(off + a, off + b) for a, b in r.get("closures", [])]
    res = {"moves_found": len(cl)}
    if len(cl) < 2:
        return res
    (g1, r1), (g2, r2) = cl[0], cl[1]
    fj_rel = r.get("first_joint_in_view")
    fj = off + (fj_rel if fj_rel is not None else r["first_tips_in_view"])
    lo = off + r["first_stop"] if r.get("first_stop") else SETTLE_FRAMES
    Pb, seen_b = track(t, vdir, "block")
    Pc, seen_c = track(t, vdir, "cube")

    bs, nbs = med(Pb, lo, fj - 5)
    cs, ncs = med(Pc, lo, fj - 5)
    win_b, _ = med(Pb, a0, a0 + 30)
    win_c, _ = med(Pc, a0, a0 + 30)
    gap = (r1 + 30, g2 - 30) if g2 - r1 > 80 else (r1 + 10, g2 - 10)
    be, nbe = med(Pb, *gap)                       # the block set down, before the hand goes for the cube
    bf, nbf = med(Pb, r2 + 30, a1 + 1)            # ... and with the cube on it
    ce, nce = med(Pc, r2 + 30, a1 + 1)

    rng = slice(a0, a1 + 1)
    blk = {"start": lst(bs), "n_start": nbs, "end": lst(be), "n_end": nbe, "final": lst(bf), "n_final": nbf,
           "window_minus_start_cm": float(np.linalg.norm(win_b - bs)) if (win_b is not None and bs is not None) else None,
           "pre_grasp_move_cm": p95_from(Pb, fj, g1 - 5, bs),
           "post_release_move_cm": p95_from(Pb, r1 + 15, g2 - 5, be),
           "moved_by_cube_cm": hdist(bf, be),
           "carry_cm": hdist(be, bs),
           "end_minus_start_z_cm": float(be[2] - bs[2]) if (be is not None and bs is not None) else None,
           "in_view": float(seen_b[rng].mean()), "in_view_window": float(seen_b[a0:a0 + 30].mean()),
           "unseen_frames": int((~seen_b[rng]).sum())}
    cub = {"start": lst(cs), "n_start": ncs, "end": lst(ce), "n_end": nce,
           "window_minus_start_cm": float(np.linalg.norm(win_c - cs)) if (win_c is not None and cs is not None) else None,
           "pre_grasp_move_cm": p95_from(Pc, fj, g2 - 5, cs),
           "move1_move_cm": p95_from(Pc, g1 - 5, r1 + 30, cs),
           "post_release_move_cm": p95_from(Pc, r2 + 15, a1 + 1, ce),
           "carry_cm": hdist(ce, cs),
           "in_view": float(seen_c[rng].mean()), "in_view_window": float(seen_c[a0:a0 + 30].mean()),
           "unseen_frames": int((~seen_c[rng]).sum()),
           "unseen_in_move1": int((~seen_c[g1:r1 + 1]).sum())}
    stack = {}
    if ce is not None and be is not None and cs is not None:
        stack = {"cube_over_block_cm": (ce[:2] - be[:2]).tolist(), "cube_off_block_cm": hdist(ce, be),
                 "cube_rise_cm": float(ce[2] - cs[2]), "cube_above_block_cm": float(ce[2] - be[2])}

    # where each object is, frame by frame, inside the left image (the gate's test) -----------------
    ep = PicoEpisode(t["episode_dir"], eye="left", use_frames_file=False)
    pinch = [None] * ep.n_recorded_frames
    for i in range(a0, a1 + 1):
        hs = ep.hand("right", i)
        if hs is not None:
            pinch[i] = 100.0 * 0.5 * (hs.joints_world[THUMB_TIP] + hs.joints_world[INDEX_TIP])
    if bs is not None and be is not None:
        blk["out_of_view"], blk["border_margin_px"] = place_out_of_view(ep, a0, a1, pinch, [(a0, g1 - 1, bs), (r1 + 1, a1, be)])
    if cs is not None and ce is not None:
        cub["out_of_view"], cub["border_margin_px"] = place_out_of_view(ep, a0, a1, pinch, [(a0, g2 - 1, cs), (r2 + 1, a1, ce)])

    # the grasp of each move, along and across the line of sight --------------------------------------
    grasps = []
    for key, g, start in ((BLOCK, g1, bs), (CUBE, g2, cs)):
        if start is None or pinch[g] is None:
            grasps.append(None)
            continue
        cam = 100.0 * (ep.T_world_device(g) @ ep.T_device_camera())[:3, 3]
        los = start - cam
        dist = float(np.linalg.norm(los))
        los /= dist
        d = pinch[g] - start
        along = float(d @ los)
        grasps.append({"object": key, "frame": int(g), "along_cm": along, "across_cm": float(np.linalg.norm(d - along * los)),
                       "from_camera_m": dist / 100.0})
    return {**res, BLOCK: blk, CUBE: cub, "stack": stack, "grasps": grasps}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    run, takes, streams = qc.load(a.work, "run.json"), qc.load(a.work, "takes.json"), qc.load(a.work, "streams.json")
    video = qc.load(a.work, "video.json")
    lay = qc.load_sheet(run["layout_sheet"])
    vdir = os.path.join(a.work, "video")
    objs = {}
    for t, r in zip(takes, streams):
        if t["recording"] in video:
            objs[t["recording"]] = take_objects(t, r, vdir)

    # ---- the sheet, fitted per world frame to the starts of block and cube -------------------------
    has = lambda rec: bool(objs.get(rec, {}).get(BLOCK, {}).get("start") and objs[rec][CUBE].get("start"))   # noqa: E731
    fits = {}
    for wf in sorted({t["world_frame"] for t in takes}):
        members = [t for t in takes if t["world_frame"] == wf and has(t["recording"])]
        if not members:
            continue
        A = [lay[t["layout"]][k] for t in members for k in (BLOCK, CUBE)]
        B = [np.array(objs[t["recording"]][k]["start"][:2]) for t in members for k in (BLOCK, CUBE)]
        R, tr = qc.rigid2d(np.array(A), np.array(B))
        z_table = float(np.median([objs[t["recording"]][CUBE]["start"][2] for t in members])) - qc.CUBE_TO_TABLE_CM
        fits[str(wf)] = {"R": R.tolist(), "t": tr.tolist(), "rotation_deg": qc.rotation_deg(R), "weak": len(members) < 3,
                         "takes": [t["layout"] for t in members], "z_table_cm": z_table, "fitted_to": [BLOCK, CUBE]}
        for t in members:
            o = objs[t["recording"]]
            for k in (BLOCK, CUBE):
                s = R.T @ (np.array(o[k]["start"][:2]) - tr)
                o[k]["start_sheet"], o[k]["start_error_cm"] = s.tolist(), (s - lay[t["layout"]][k]).tolist()
            o[BLOCK]["start_above_table_cm"] = float(o[BLOCK]["start"][2] - z_table)
            if o[BLOCK]["end"]:
                d = R.T @ (np.array(o[BLOCK]["end"][:2]) - tr) - lay[t["layout"]][TRAY]
                o[BLOCK]["end_from_tray_centre_cm"] = d.tolist()
                o[BLOCK]["end_on_tray_floor"] = bool(abs(d[0]) <= qc.TRAY_FLOOR_HALF_CM[0] - qc.BLOCK_PLATE_CM / 2
                                                     and abs(d[1]) <= qc.TRAY_FLOOR_HALF_CM[1] - qc.BLOCK_PLATE_CM / 2)

    # ---- headings; the tray prompts --------------------------------------------------------------------
    prompts = {}
    for t, r in zip(takes, streams):
        rec = t["recording"]
        o = objs.get(rec, {})
        if not has(rec) or str(t["world_frame"]) not in fits:
            continue
        f = fits[str(t["world_frame"])]
        stills = video[rec]["stills"]
        t["_vdir"] = vdir
        for k, kw in ((CUBE, {}), (BLOCK, {"colour": "red", "edge": qc.BLOCK_BODY_CM, "z_range": qc.BLOCK_RED_Z_CM,
                                           "to_table": BLOCK_TO_TABLE_CM})):
            (x, y, z, yaw), iou = heading(t, stills["pre"], o[k]["start"], **kw)
            o[k]["heading_deg"] = float(((yaw - f["rotation_deg"] + 45.0) % 90.0) - 45.0)
            o[k]["heading_iou"], o[k]["table_z_cm"] = float(iou), float(z)
        del t["_vdir"]
        o["table_z_cm"] = o[CUBE]["table_z_cm"]

        R, tr = np.array(f["R"]), np.array(f["t"])
        zt = f["z_table_cm"] + qc.TRAY_PLANE_CM
        centre = lay[t["layout"]][TRAY]
        to_world = lambda xy: np.r_[R @ (centre + np.asarray(xy)) + tr, zt]           # noqa: E731
        floor_pre = [to_world(c) for c in FLOOR_CANDIDATES_CM[:2]]
        floor_end = floor_pre
        if o[BLOCK].get("end_from_tray_centre_cm") is not None:
            b = np.array(o[BLOCK]["end_from_tray_centre_cm"])
            far = sorted(FLOOR_CANDIDATES_CM, key=lambda c: -np.hypot(*(np.array(c) - b)))
            pick = [far[0]] + [c for c in far[1:] if np.hypot(*(np.array(c) - np.array(far[0]))) >= 6.0][:1]
            floor_end = [to_world(c) for c in pick]
        item = {}
        for tag, floor, negs in (("pre", floor_pre, [o[BLOCK]["start"], o[CUBE]["start"]]),
                                 ("end", floor_end, [p for p in (o[BLOCK]["end"], o[CUBE]["end"]) if p])):
            idx = stills[tag]
            for eye, e in (("left", "L"), ("right", "R")):
                ep = PicoEpisode(t["episode_dir"], eye=eye, use_frames_file=False)
                w2c = np.linalg.inv(ep.T_world_device(idx) @ ep.T_device_camera())
                pos = qc.project(ep.K_native, w2c, np.array(floor) / 100.0)[:, :2]
                ng = qc.project(ep.K_native, w2c, np.array(negs) / 100.0)[:, :2]
                item[f"{tag}_{e}"] = {"frame": idx, "file": f"{rec}_{tag}_{e}.png", "pos": pos.tolist(), "neg": ng.tolist()}
        prompts[rec] = item
        st = o.get("stack", {})
        print(f"{t['layout']:03d}: block {np.round(o[BLOCK]['start_error_cm'], 1).tolist()} cm from its mark, "
              f"cube {np.round(o[CUBE]['start_error_cm'], 1).tolist()}; block ends "
              f"{'on' if o[BLOCK].get('end_on_tray_floor') else 'OFF'} the tray floor; cube "
              f"{st.get('cube_off_block_cm', float('nan')):.1f} cm off the block, risen {st.get('cube_rise_cm', float('nan')):.1f} cm; "
              f"headings block {o[BLOCK]['heading_deg']:+.1f} cube {o[CUBE]['heading_deg']:+.1f}", flush=True)
    for t in takes:
        o = objs.get(t["recording"])
        if o is not None and o.get("moves_found", 0) < 2:
            print(f"{t['layout']:03d}: only {o['moves_found']} move(s) found; nothing measured")

    qc.save(a.work, "objects.json", objs)
    qc.save(a.work, "fits.json", fits)
    qc.save(a.work, "tray_prompts.json", prompts)
    for wf, f in fits.items():
        print(f"world frame {wf}: layouts {f['takes'][0]:03d}-{f['takes'][-1]:03d}, rotation {f['rotation_deg']:+.1f} deg, "
              f"table at {f['z_table_cm']:.1f} cm" + (" (weak: fewer than three takes)" if f["weak"] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
