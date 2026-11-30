# -*- coding: utf-8 -*-
"""
Quick check of raw Aria takes, stage 4: one verdict per take, the report, contact sheets.

    python scripts/quickcheck/aria_s4_report.py --work <dir> --out <dir>

Writes <out>/report.txt, <out>/quickcheck.json and <out>/sheets/sheet_N.jpg (per take: the
object window's reference frame, grasp, release, two seconds later with the tray mask, and the
last kept frame). RE-RECORD, LOOK and OK as for the PICO (s7_report.py, whose thresholds are
used), plus MPS's own status and what the take does after the cube is set down: the auto-trim
of scripts/aria_frames_auto.py keeps everything up to a second before the right hand leaves,
so a hand that closes again or a head that turns away in that time is kept too, and the last
second is what the pipeline labels "finished".
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

import qc_common as qc
from s7_report import (CUBE_MOVED_LOOK_CM, FINISHED_FRAMES, GATE_APPROACH_FRAMES, GATE_HAND_COVERAGE, GRASP_OFFSET_LOOK_CM,
                       GRASP_RANGE_LOOK_M, HEAD_STEP_LOOK_CM, HEAD_TURN_LOOK_DEG, LAYOUT_LOOK_CM, LAYOUT_OFF_CM,
                       TRAY_ANGLE_LOOK_DEG, TRAY_ANGLE_OFF_DEG, TRAY_MOVED_LOOK_CM, TRAY_MOVED_OFF_CM, TRAY_SIZE_TOL_CM,
                       WRIST_STEP_LOOK_CM, fmt, thumb)

LOW_HAND_FRACTION = 0.4          # scripts/import_aria_take.py warns below this
END_TURN_LOOK_DEG = 45.0         # the head turned this far after the release: the take ends looking away


def judge(t, r, x):
    out = []
    add = lambda lvl, txt, end=False: out.append((lvl, txt, end))          # noqa: E731
    if t["mps_state"] != "complete":
        add(2, f"MPS {t['mps_state']}")
        return out
    if r is None:
        add(2, "not checked")
        return out
    m = r.get("mps", {})
    for step, st in (m.get("slam_failed_steps") or {}).items():
        add(2, f"MPS {step}: {st}")
    for w in m.get("health_errors", []):
        add(2, f"health check: {w}")
    for w in m.get("health_warnings", []):
        add(0, f"health check: {w.split(':')[0]}: {w.split(':')[1].split('(')[0].strip() if ':' in w else ''}")
    frac = (m.get("hand_tracking") or {}).get("valid_pose_frame_fraction_right_hand")
    if frac is not None and frac < LOW_HAND_FRACTION:
        add(1, f"MPS tracks the right hand in only {100 * frac:.0f}% of the take")
    drops = {k: v for k, v in (r.get("device_drops") or {}).items() if v and k in ("rgb_camera", "slam_camera_1", "slam_camera_2")}
    if drops:
        add(0, "frames dropped by the glasses: " + ", ".join(f"{k} {v}" for k, v in drops.items()))
    if r.get("frames_without_pose"):
        add(1, f"{r['frames_without_pose']} frames without an MPS pose")
    if "fatal" in r:
        add(2, r["fatal"])
        return out
    if r.get("trimmed"):
        add(0, f"trimmed by hand: frames {r['auto_range'][0]}..{r['auto_range'][1]}")
    if r["approach_frames"] < GATE_APPROACH_FRAMES:
        rot = r.get("rotate_frames_before_stop", 0)
        add(2, f"approach of only {r['approach_frames']} frames (gate {GATE_APPROACH_FRAMES})"
               + (f": the phases label the walk-up ROTATE ({rot} frames), the head turning as it walks in" if rot >= GATE_APPROACH_FRAMES else ""))
    s0 = r.get("first_stop") or 0
    n_close = sum(1 for a, b in r.get("closures", []) if b >= s0)
    if not r.get("closures"):
        add(2, "the grasp label never closes")
        return out
    g = r.get("grasp_rule", {})
    if g and not g.get("per_take"):
        add(2, "no two clear fingertip states: the fixed threshold would be used (a check_take gate)")
    ar = r.get("after_release", {})
    if n_close != 1:
        extra = [e for e in r.get("extra_closures", []) if e[1] >= s0]
        where = "; ".join(f"frames {a}..{b}" + (" (after the release)" if a > r["release_frame"] else " (before the grasp)")
                          for a, b in extra)
        add(2, f"grasp label closes {n_close}x (check_take gate): extra at {where}",
            all(a > r["release_frame"] for a, b in extra))
    cov = r.get("coverage_entry_to_release")
    if cov is not None and cov < GATE_HAND_COVERAGE:
        add(2, f"right hand tracked on {100 * cov:.0f}% from entry to release (gate {100 * GATE_HAND_COVERAGE:.0f}%)")
    if not r.get("manipulation_in_one_stop", True):
        add(1, "the head moves during the manipulation: the phases split it")
    if ar.get("frames", 99) < FINISHED_FRAMES:
        add(1, f"only {ar.get('frames')} frames after the release")
    if ar.get("head_turn_deg", 0) > END_TURN_LOOK_DEG or ar.get("cube_seen_last_second", 1) < 0.5:
        add(1, f"the take ends looking away: the head turns {ar.get('head_turn_deg', 0):.0f} deg after the release and the cube "
               f"is in {100 * ar.get('cube_seen_last_second', 1):.0f}% of the last second (labeled 'finished')", True)
    if r.get("head_step_max_cm", 0) > HEAD_STEP_LOOK_CM or r.get("head_turn_step_max_deg", 0) > HEAD_TURN_LOOK_DEG:
        add(1, f"head pose jumps {r['head_step_max_cm']:.1f} cm / {r['head_turn_step_max_deg']:.1f} deg in one frame")
    if (r.get("wrist_step_max_cm") or 0) > WRIST_STEP_LOOK_CM:
        add(1, f"right wrist jumps {r['wrist_step_max_cm']:.1f} cm in one frame")
    c = r.get("cube") or {}
    if not c.get("start"):
        add(2, "cube not located")
        return out
    if c.get("in_view_window", 1.0) < 0.9:
        add(2, f"cube in the pipeline's view, uncut, in only {100 * c['in_view_window']:.0f}% of the object window")
    if c.get("in_view", 1.0) < 1.0:
        add(1, f"cube missing or cut in {100 * (1 - c['in_view']):.0f}% of the frames before the release")
    if c.get("pre_grasp_move_cm", 0) > CUBE_MOVED_LOOK_CM:
        add(1, f"the cube moves {c['pre_grasp_move_cm']:.1f} cm before the grasp")
    if c.get("post_release_move_cm", 0) > CUBE_MOVED_LOOK_CM:
        add(1, f"the cube moves {c['post_release_move_cm']:.1f} cm after the release")
    if c.get("cube_from_camera_at_grasp_m", 0) > GRASP_RANGE_LOOK_M:
        add(1, f"grasp {c['cube_from_camera_at_grasp_m']:.2f} m from the camera")
    if abs(c.get("grasp_along_cm", 0)) > GRASP_OFFSET_LOOK_CM or c.get("grasp_across_cm", 0) > GRASP_OFFSET_LOOK_CM:
        add(1, f"pinch {c['grasp_along_cm']:+.1f} cm along / {c['grasp_across_cm']:.1f} across the line of sight from the cube")
    if x is None:
        add(1, "no tray result")
        return out
    pre = x["stills"].get("pre")
    if not pre:
        add(1, "no tray mask")
        return out
    size_ok = abs(pre["size_cm"][0] - qc.TRAY_CM[0]) <= TRAY_SIZE_TOL_CM and abs(pre["size_cm"][1] - qc.TRAY_CM[1]) <= TRAY_SIZE_TOL_CM
    if not size_ok:
        add(1, f"tray mask {pre['size_cm'][0]:.0f} x {pre['size_cm'][1]:.0f} cm, not 26 x 18: tray numbers not trusted")
    else:
        if x.get("centre_out_frames", 0) > 0:
            add(2, f"tray out of view in {x['centre_out_frames']} kept frames (gate: 0)", x.get("centre_out_frames_if_trimmed") == 0)
        if x.get("moved_cm", 0) > TRAY_MOVED_OFF_CM:
            add(2, f"the tray moves {x['moved_cm']:.1f} cm during the take")
        elif x.get("moved_cm", 0) > TRAY_MOVED_LOOK_CM:
            add(1, f"the tray moves {x['moved_cm']:.1f} cm during the take")
        if x.get("cube_end_on_tray_floor") is False:
            add(2, "the cube does not end on the tray")
        if abs(x.get("separation_error_cm", 0)) > LAYOUT_OFF_CM:
            add(2, f"cube-tray distance {x['separation_error_cm']:+.1f} cm off the sheet")
        sq = x.get("square") or {}
        for obj, key in (("cube", "cube_error_cm"), ("tray", "tray_error_cm")):
            if key in sq:
                e = float(np.hypot(*sq[key]))
                if e > LAYOUT_OFF_CM:
                    add(2, f"{obj} {e:.1f} cm from its mark")
                elif e > LAYOUT_LOOK_CM:
                    add(1, f"{obj} {e:.1f} cm from its mark")
        if "tray_angle_deg" in sq:
            if abs(sq["tray_angle_deg"]) > TRAY_ANGLE_OFF_DEG:
                add(2, f"tray turned {sq['tray_angle_deg']:+.0f} deg")
            elif abs(sq["tray_angle_deg"]) > TRAY_ANGLE_LOOK_DEG:
                add(1, f"tray turned {sq['tray_angle_deg']:+.0f} deg")
    o = x.get("order")
    if o and o["best_layout"] != t["layout"]:
        add(2, f"matches layout {o['best_layout']:03d}, not {t['layout']:03d} ({o['method']})")
    elif not o:
        add(1, "layout not identified")
    return out


def sheets(takes, vdir, out_dir, per_sheet=7):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for t in takes:
        rec = t["recording"]
        if not os.path.exists(os.path.join(vdir, f"{rec}_pre.png")):
            continue
        rd = lambda name: cv2.imread(os.path.join(vdir, name))            # noqa: E731
        cells = [thumb(rd(f"{rec}_{tag}.png"), f"{t['layout']:03d} {tag}") for tag in ("ref", "grasp", "release")]
        cells.append(thumb(rd(f"{rec}_after_tray_ov.jpg") if os.path.exists(os.path.join(vdir, f"{rec}_after_tray_ov.jpg"))
                           else rd(f"{rec}_after.png"), f"{t['layout']:03d} after + tray"))
        cells.append(thumb(rd(f"{rec}_end.png"), f"{t['layout']:03d} end (last kept)"))
        rows.append(np.hstack(cells))
    for s in range(0, len(rows), per_sheet):
        cv2.imwrite(os.path.join(out_dir, f"sheet_{s // per_sheet}.jpg"), np.vstack(rows[s:s + per_sheet]), [cv2.IMWRITE_JPEG_QUALITY, 82])
    return (len(rows) + per_sheet - 1) // per_sheet


def stat(vals, unit, spec=".1f"):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)])
    if not len(v):
        return "n/a"
    return f"median {format(np.median(v), spec)}, {format(v.min(), spec)} to {format(v.max(), spec)} {unit} (n {len(v)})"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    run, takes = qc.load(a.work, "run.json"), qc.load(a.work, "takes.json")
    lay_p = os.path.join(a.work, "layout.json")
    layout = qc.load(a.work, "layout.json") if os.path.exists(lay_p) else {"takes": {}, "square_summary": {}}
    merged, L = [], []
    for t in takes:
        rec = t["recording"]
        p = os.path.join(a.work, "aria", f"{rec}.json")
        r = qc.load(os.path.join(a.work, "aria"), f"{rec}.json") if os.path.exists(p) else None
        x = layout["takes"].get(rec)
        findings = judge(t, r, x)
        lvl = max([f[0] for f in findings], default=0)
        verdict = {2: "RE-RECORD", 1: "LOOK", 0: "OK"}[lvl]
        if lvl == 2 and r and r.get("rescue_last") is not None and all(f[2] for f in findings if f[0] == 2):
            verdict = "TRIM"
            findings.append((2, f"or keep it: frames.json {{\"first\": {r['auto_range'][0]}, \"last\": {r['rescue_last']}}} ends it "
                                f"two seconds after the release, instead of --frames auto", True))
        merged.append({"take": t, "verdict": verdict,
                       "findings": [{"level": l_, "text": f_, "after_release": e_} for l_, f_, e_ in findings], "take_result": r, "layout": x})

    L.append(f"Quick check of raw Aria takes: task {run['task']} (task file {run['task_file']}), {len(takes)} recordings")
    L.append(f"  recordings: {run['aria_dir']}  (layout = order of start_time)")
    L.append(f"  sheet:      {run['layout_sheet']}")
    L.append(f"  work:       {os.path.abspath(a.work)}")
    L.append("")
    cnt = {v: sum(1 for m in merged if m["verdict"] == v) for v in ("RE-RECORD", "TRIM", "LOOK", "OK")}
    L.append(f"Verdict: {cnt['RE-RECORD']} to record again, {cnt['TRIM']} to trim or record again (they only go wrong after the "
             f"release), {cnt['LOOK']} to look at, {cnt['OK']} OK.")
    for m in merged:
        if m["verdict"] != "OK":
            t = m["take"]
            L.append(f"  {t['layout']:03d} {t['time']} {t['recording'][:8]}  {m['verdict']}: "
                     + "; ".join(f["text"] for f in m["findings"] if f["level"] > 0))
    L.append("")
    L.append(f"{'lay':>3} {'time':>8} {'uuid':8s} {'verdict':9s} {'close':>5} {'hold':>4}/{'open':<4} {'cov':>4} {'appr':>4} "
             f"{'cube err':>11} {'tray err':>11} {'tray':>5} {'sep':>5} {'match':>5} {'on tray':>11} {'after':>5} {'turn':>4} "
             f"{'grasp':>5} {'R hand':>6}")
    L.append("  cube/tray err: placement against the sheet through the framing square, x along the tape / y away (cm); tray: its"
             " angle (deg); sep: cube-tray distance against the sheet (cm); match: nearest layout (fit without this take);"
             " on tray: where the cube was set down, from the tray center along / across it; after: frames from the release to"
             " the end of the kept take; turn: how far the head turns in them (deg); grasp: cube from the camera (m); R hand:"
             " MPS's valid fraction")
    for m in merged:
        t, r, x = m["take"], m["take_result"] or {}, m["layout"] or {}
        g, c, sq = r.get("grasp_rule", {}), r.get("cube") or {}, x.get("square") or {}
        pre, o, ar = (x.get("stills") or {}).get("pre") or {}, x.get("order") or {}, r.get("after_release") or {}
        ce, te, ot = sq.get("cube_error_cm"), sq.get("tray_error_cm"), x.get("cube_end_on_tray_cm")
        ht = ((r.get("mps") or {}).get("hand_tracking") or {}).get("valid_pose_frame_fraction_right_hand")
        L.append(f"{t['layout']:03d} {t['time']:>8} {t['recording'][:8]} {m['verdict']:9s} {len(r.get('closures', [])):>5} "
                 f"{fmt(g.get('holding_cm'), '4.1f')}/{fmt(g.get('open_cm'), '<4.1f')} "
                 f"{fmt(100 * r['coverage_entry_to_release'] if r.get('coverage_entry_to_release') is not None else None, '4.0f')} "
                 f"{r.get('approach_frames', 0):>4} "
                 f"{('(%+4.1f,%+4.1f)' % tuple(ce)) if ce else '          -':>11} {('(%+4.1f,%+4.1f)' % tuple(te)) if te else '          -':>11} "
                 f"{fmt(sq.get('tray_angle_deg'), '+5.1f')} {fmt(x.get('separation_error_cm'), '+5.1f')} "
                 f"{('%03d' % o['best_layout']) if o else '  -':>5} {('(%+4.1f,%+4.1f)' % tuple(ot)) if ot else '          -':>11} "
                 f"{ar.get('frames', -1):>5} {fmt(ar.get('head_turn_deg'), '4.0f')} {fmt(c.get('cube_from_camera_at_grasp_m'), '5.2f')} "
                 f"{fmt(100 * ht if ht is not None else None, '5.0f')}%")
    L.append("")
    done = [m for m in merged if m["take_result"] and m["take_result"].get("cube")]
    inlay = [m for m in done if m["layout"] and (m["layout"].get("square") or {}).get("cube_error_cm")]
    L.append("Summaries")
    L.append("  cube from its mark       " + stat([np.hypot(*m["layout"]["square"]["cube_error_cm"]) for m in inlay], "cm"))
    L.append("  tray from its mark       " + stat([np.hypot(*m["layout"]["square"]["tray_error_cm"]) for m in inlay], "cm"))
    L.append("  tray angle               " + stat([m["layout"]["square"].get("tray_angle_deg") for m in inlay], "deg"))
    pres = [m["layout"]["stills"]["pre"] for m in done if m["layout"] and m["layout"]["stills"].get("pre")]
    L.append("  tray size (mask check)   " + stat([p["size_cm"][0] for p in pres], "cm long") + "; " + stat([p["size_cm"][1] for p in pres], "cm wide"))
    sep = np.array([m["layout"]["separation_error_cm"] for m in done if m["layout"] and "separation_error_cm" in m["layout"]])
    if len(sep):
        L.append(f"  cube-tray distance       error mean {sep.mean():+.2f}, sd {sep.std():.2f} cm over {len(sep)} takes"
                 f" (check_take's gate on its own estimate: sd 1 cm)")
    L.append("  grasp, cube from camera  " + stat([m["take_result"]["cube"].get("cube_from_camera_at_grasp_m") for m in done], "m", ".2f"))
    L.append("  pinch, line of sight     along " + stat([m["take_result"]["cube"].get("grasp_along_cm") for m in done], "cm")
             + "; across " + stat([m["take_result"]["cube"].get("grasp_across_cm") for m in done], "cm"))
    L.append("  holding / open           " + stat([(m["take_result"].get("grasp_rule") or {}).get("holding_cm") for m in done], "cm")
             + " / " + stat([(m["take_result"].get("grasp_rule") or {}).get("open_cm") for m in done], "cm"))
    L.append("  MPS right hand valid     " + stat([100 * ((m["take_result"].get("mps") or {}).get("hand_tracking") or {}).get(
        "valid_pose_frame_fraction_right_hand", np.nan) for m in done], "%", ".0f"))
    L.append("  after the release        " + stat([(m["take_result"].get("after_release") or {}).get("frames") for m in done], "frames", ".0f")
             + "; head turn " + stat([(m["take_result"].get("after_release") or {}).get("head_turn_deg") for m in done], "deg", ".0f"))
    sq = layout.get("square_summary", {})
    if "fit_median_cm" in sq:
        ref = f" (with {sq['reference_takes']} takes of an earlier run)" if sq.get("reference_takes") else ""
        L.append(f"  framing square           found in {sq['found_in']} of {sq['of']} takes; square -> sheet over {sq['fit_takes']} takes{ref}:"
                 f" residual median {sq['fit_median_cm']:.1f}, max {sq['fit_max_cm']:.1f} cm (mirror {sq['mirror']}, rotation"
                 f" {sq['rotation_deg']:+.1f} deg); left out of the fit: {', '.join(str(k) for k in sq['left_out']) or 'none'}")
    n_sheets = sheets(takes, os.path.join(a.work, "video"), os.path.join(a.out, "sheets"))
    L.append("")
    L.append(f"Contact sheets: {n_sheets} in {os.path.join(os.path.abspath(a.out), 'sheets')}")
    L.append("Not checked here: segmentation, point tracking, keypoint location and the replay; scripts/check_take.py after")
    L.append("preprocessing decides whether a take is kept (docs/RECORDING.md).")
    with open(os.path.join(a.out, "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    qc.save(a.out, "quickcheck.json", merged)
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
