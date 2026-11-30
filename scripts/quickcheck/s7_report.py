# -*- coding: utf-8 -*-
"""
Quick check, stage 7: one verdict per take, the report, and contact sheets.

    python scripts/quickcheck/s7_report.py --work <dir> --out <dir>

Writes <out>/report.txt, <out>/quickcheck.json (every number of every stage, per take) and
<out>/sheets/sheet_N.jpg (per take: end of the walk-up, grasp, release, end with the tray mask,
and the runtime's left hand where it is most in the image).

A take is RE-RECORD when a check below says so, LOOK when one asks for a look, otherwise OK.
Most RE-RECORD tests are the gates scripts/check_take.py applies after preprocessing (named in
the comments), measured here on the raw take; the others are the recording guide's reasons to record
a layout again. Passing them does not promise `gates OK`: segmentation, point tracking and the
replay are not part of this check.
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

import qc_common as qc

# check_take.py gates
GATE_APPROACH_FRAMES = 30
GATE_HAND_COVERAGE = 0.95
# docs/RECORDING.md: "one take more than about 2 cm off means the layout was set wrong"
LAYOUT_OFF_CM = 2.0
LAYOUT_LOOK_CM = 1.0
TRAY_ANGLE_LOOK_DEG, TRAY_ANGLE_OFF_DEG = 5.0, 10.0
TRAY_MOVED_LOOK_CM, TRAY_MOVED_OFF_CM = 1.0, 3.0
TRAY_SIZE_TOL_CM = 2.0                 # a mask whose box is further off 26 x 18 is not trusted
CUBE_MOVED_LOOK_CM = 3.0               # outside the carry
CUBE_HEADING_LOOK_DEG = 10.0
GRASP_RANGE_LOOK_M = 0.70              # pinch precision falls off beyond ~70 cm (the pilot takes)
GRASP_OFFSET_LOOK_CM = 4.0
FINISHED_FRAMES = 30                   # the last second, labeled "finished"
FRAME_INTERVAL_LOOK_MS = 35.0          # 30 fps nominal; more means dropped frames
HEAD_STEP_LOOK_CM, HEAD_TURN_LOOK_DEG, WRIST_STEP_LOOK_CM = 5.0, 5.0, 10.0
PHANTOM_TABLE_CM = 8.0                 # a "left hand" this close to the table plane, beside the right hand


def judge(t, r, c, tr, o, run, fits):
    """(verdict, [(level, text)]) for one take. level: 2 re-record, 1 look, 0 information."""
    out = []
    add = lambda lvl, txt: out.append((lvl, txt))          # noqa: E731
    if "fatal" in r:
        add(2, r["fatal"])
        return out
    for p in r["file_problems"]:
        add(2, f"files: {p}")
    if (r.get("overlay") or "").upper() != "OFF":
        add(2, f"hand overlay burn-in {r.get('overlay')}")
    side = str(run["task_cfg"]["AriaHands"].get("hand_selection", "right")).lower()
    for w in r["import_warnings"]:
        other = {"right": "LEFT HAND", "left": "RIGHT HAND"}.get(side)
        if other and w.startswith(other):
            continue                                        # the pipeline drops the other hand
        add(2, "import: " + w.split(":")[0].split(" (")[0])
    if run["task_cfg"]["AriaPhases"].get("walk_up", True) and r["approach_frames"] < GATE_APPROACH_FRAMES:
        add(2, f"approach of only {r['approach_frames']} frames (gate {GATE_APPROACH_FRAMES})")
    n_close = len(r.get("closures", []))
    if n_close != r["expected_grasps"]:
        add(2, f"grasp label closes {n_close}x, the task has {r['expected_grasps']}")
    g = r.get("grasp_rule", {})
    if g and not g.get("per_take"):
        add(2, "no two clear fingertip states: the fixed threshold would be used (a check_take gate)")
    cov = r.get("coverage_entry_to_release")
    if cov is not None and cov < GATE_HAND_COVERAGE:
        add(2, f"right hand tracked on {100 * cov:.0f}% from entry to release (gate {100 * GATE_HAND_COVERAGE:.0f}%)")
    if n_close and not r.get("manipulation_in_one_stop", True):
        add(1, "the head moves during the manipulation: the phases split it")
    if n_close and r.get("frames_after_release", 99) < FINISHED_FRAMES:
        add(1, f"only {r['frames_after_release']} frames after the release")
    if r.get("frame_interval_ms", 0) > FRAME_INTERVAL_LOOK_MS:
        add(1, f"frame interval {r['frame_interval_ms']:.1f} ms: dropped frames?")
    if r.get("head_step_max_cm", 0) > HEAD_STEP_LOOK_CM or r.get("head_turn_step_max_deg", 0) > HEAD_TURN_LOOK_DEG:
        add(1, f"head pose jumps {r['head_step_max_cm']:.1f} cm / {r['head_turn_step_max_deg']:.1f} deg in one frame")
    if (r.get("wrist_step_max_cm") or 0) > WRIST_STEP_LOOK_CM:
        add(1, f"right wrist jumps {r['wrist_step_max_cm']:.1f} cm in one frame")
    if not c:
        if n_close:
            add(2, "no video result")
        return out

    weak = fits.get(str(t["world_frame"]), {}).get("weak", True)
    if c.get("in_view_window", 1.0) < 0.9:
        add(2, f"cube in the left image, uncut, in only {100 * c['in_view_window']:.0f}% of the object window")
    if c.get("in_view", 1.0) < 1.0:
        add(1, f"cube missing or cut in {len(c['out_of_view_frames'])} kept frames")
    if not weak and "start_error_cm" in c:
        e = float(np.hypot(*c["start_error_cm"]))
        if e > LAYOUT_OFF_CM:
            add(2, f"cube {e:.1f} cm from its mark")
        elif e > LAYOUT_LOOK_CM:
            add(1, f"cube {e:.1f} cm from its mark")
    if c.get("end_on_tray_floor") is False:
        add(2, "the cube does not end on the tray")
    if c.get("pre_grasp_move_cm", 0) > CUBE_MOVED_LOOK_CM:
        add(1, f"the cube moves {c['pre_grasp_move_cm']:.1f} cm before the grasp")
    if c.get("post_release_move_cm", 0) > CUBE_MOVED_LOOK_CM:
        add(1, f"the cube moves {c['post_release_move_cm']:.1f} cm after the release")
    if abs(c.get("heading_deg", 0)) > CUBE_HEADING_LOOK_DEG:
        add(1, f"cube turned {c['heading_deg']:+.0f} deg from square")
    if c.get("cube_from_camera_at_grasp_m", 0) > GRASP_RANGE_LOOK_M:
        add(1, f"grasp {c['cube_from_camera_at_grasp_m']:.2f} m from the camera")
    if abs(c.get("grasp_along_cm", 0)) > GRASP_OFFSET_LOOK_CM or c.get("grasp_across_cm", 0) > GRASP_OFFSET_LOOK_CM:
        add(1, f"pinch {c['grasp_along_cm']:+.1f} cm along / {c['grasp_across_cm']:.1f} across the line of sight from the cube")

    pre = (tr or {}).get("stills", {}).get("pre_L")
    if not pre:
        add(1, "no tray mask")
    else:
        size_ok = abs(pre["size_cm"][0] - qc.TRAY_CM[0]) <= TRAY_SIZE_TOL_CM and abs(pre["size_cm"][1] - qc.TRAY_CM[1]) <= TRAY_SIZE_TOL_CM
        if not size_ok:
            add(1, f"tray mask {pre['size_cm'][0]:.0f} x {pre['size_cm'][1]:.0f} cm, not 26 x 18: tray numbers not trusted")
        else:
            if not weak:
                e = float(np.hypot(*pre["error_cm"]))
                if e > LAYOUT_OFF_CM:
                    add(2, f"tray {e:.1f} cm from its mark")
                elif e > LAYOUT_LOOK_CM:
                    add(1, f"tray {e:.1f} cm from its mark")
                if abs(pre["angle_deg"]) > TRAY_ANGLE_OFF_DEG:
                    add(2, f"tray turned {pre['angle_deg']:+.0f} deg")
                elif abs(pre["angle_deg"]) > TRAY_ANGLE_LOOK_DEG:
                    add(1, f"tray turned {pre['angle_deg']:+.0f} deg")
            if tr.get("moved_cm", 0) > TRAY_MOVED_OFF_CM:
                add(2, f"the tray moves {tr['moved_cm']:.1f} cm during the take")
            elif tr.get("moved_cm", 0) > TRAY_MOVED_LOOK_CM:
                add(1, f"the tray moves {tr['moved_cm']:.1f} cm during the take")
            if abs(tr.get("separation_error_cm", 0)) > LAYOUT_OFF_CM:
                add(2, f"cube-tray distance {tr['separation_error_cm']:+.1f} cm off the sheet")
        if tr.get("centre_out_frames", 0) > 0:
            add(2, f"tray out of view in {tr['centre_out_frames']} kept frames (gate: 0)")
    if o:
        if o["best_layout"] != t["layout"]:
            add(2, f"matches layout {o['best_layout']:03d}, not {t['layout']:03d} ({o['method']})")
    else:
        add(1, "layout not identified")
    return out


def left_hand_kind(r, c):
    lh = r.get("left_hand") or {}
    if not lh.get("frames"):
        return None
    z_tab = (c or {}).get("table_z_cm")
    beside = lh["frames_with_right"] >= 0.9 * lh["frames"]
    if z_tab is not None and lh.get("z_median_m") is not None and beside and abs(100 * lh["z_median_m"] - z_tab) < PHANTOM_TABLE_CM:
        return "phantom"           # on the table, next to the right hand: its shadow
    return "left hand"


def thumb(img, text, w=256, h=192):
    t = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA) if img is not None else np.zeros((h, w, 3), np.uint8)
    for col, th in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(t, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, th)
    return t


def sheets(takes, video, vdir, out_dir, per_sheet=7):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for t in takes:
        rec = t["recording"]
        if rec not in video:
            continue
        st = video[rec]["stills"]
        rd = lambda name: cv2.imread(os.path.join(vdir, name))            # noqa: E731
        cells = [thumb(rd(f"{rec}_{tag}_L.png"), f"{t['layout']:03d} {tag} f{st[tag]}") for tag in ("ref", "grasp", "release")]
        cells.append(thumb(rd(f"{rec}_end_L_tray_ov.jpg"), f"{t['layout']:03d} end + tray f{st['end']}"))
        cells.append(thumb(rd(f"{rec}_left_L.png"), f"{t['layout']:03d} left hand f{st['left']}") if "left" in st
                     else thumb(rd(f"{rec}_pre_L_tray_ov.jpg"), f"{t['layout']:03d} pre + tray"))
        rows.append(np.hstack(cells))
    for s in range(0, len(rows), per_sheet):
        cv2.imwrite(os.path.join(out_dir, f"sheet_{s // per_sheet}.jpg"), np.vstack(rows[s:s + per_sheet]), [cv2.IMWRITE_JPEG_QUALITY, 82])
    return (len(rows) + per_sheet - 1) // per_sheet


def fmt(v, spec, none="   -"):
    return format(v, spec) if v is not None and np.isfinite(v) else none


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    run, takes, streams = qc.load(a.work, "run.json"), qc.load(a.work, "takes.json"), qc.load(a.work, "streams.json")
    get = lambda name: qc.load(a.work, name) if os.path.exists(os.path.join(a.work, name)) else {}   # noqa: E731
    video, cube, tray, fits, order = get("video.json"), get("cube.json"), get("tray.json"), get("fits.json"), get("order.json")
    otakes = order.get("takes", {})

    merged, lines = [], []
    verdicts = {}
    for t, r in zip(takes, streams):
        rec = t["recording"]
        c, tr, o = cube.get(rec), tray.get(rec), otakes.get(rec)
        findings = judge(t, r, c, tr, o, run, fits)
        lvl = max([x[0] for x in findings], default=0)
        verdict = {2: "RE-RECORD", 1: "LOOK", 0: "OK"}[lvl]
        verdicts[rec] = verdict
        kind = left_hand_kind(r, c)
        merged.append({"take": t, "verdict": verdict, "findings": [{"level": l, "text": x} for l, x in findings],
                       "left_hand_kind": kind, "streams": r, "cube": c, "tray": tr, "order": o})

    # ---- the report -----------------------------------------------------------------------------
    L = lines.append
    L(f"Quick check of raw takes: task {run['task']}, device {run['device']}, {len(takes)} takes")
    L(f"  takes:  {run.get('takes_csv') or 'episode list'}")
    L(f"  sheet:  {run['layout_sheet']}")
    L(f"  work:   {os.path.abspath(a.work)}")
    L("")
    counts = {v: sum(1 for x in verdicts.values() if x == v) for v in ("RE-RECORD", "LOOK", "OK")}
    L(f"Verdict: {counts['RE-RECORD']} to record again, {counts['LOOK']} to look at, {counts['OK']} OK.")
    for m in merged:
        if m["verdict"] != "OK":
            t = m["take"]
            L(f"  {t['layout']:03d} {t['recording']}  {m['verdict']}: " + "; ".join(f["text"] for f in m["findings"] if f["level"] > 0))
    L("")
    L("World frames (the headset's frame is recentered when it goes back on; the sheet is fitted per frame):")
    for wf, f in sorted(fits.items(), key=lambda x: int(x[0])):
        L(f"  {int(wf) + 1}: layouts {f['takes'][0]:03d}-{f['takes'][-1]:03d} ({len(f['takes'])} take{'s' if len(f['takes']) > 1 else ''}), "
          f"rotation {f['rotation_deg']:+.1f} deg"
          + ("; alone, placed by the framing square" if f["weak"] else ""))
    L("")
    hdr = (f"{'lay':>3} {'time':>8} {'wf':>2} {'verdict':9s} {'close':>5} {'hold':>4}/{'open':<4} {'cov':>4} {'appr':>4} "
           f"{'cube err':>11} {'tray err':>11} {'tray':>5} {'sep':>5} {'match':>5} {'on tray':>11} {'head':>5} {'grasp':>5} {'left':>9}")
    L(hdr)
    L("  cube/tray err: placement against the sheet, x along the tape / y away (cm); tray: its angle (deg);"
      " sep: cube-tray distance against the sheet (cm); match: nearest layout; on tray: where the cube ends, from the tray center;"
      " head: cube heading (deg); grasp: cube distance from the camera (m)")
    for m in merged:
        t, r, c, tr, o = m["take"], m["streams"], m["cube"] or {}, m["tray"] or {}, m["order"] or {}
        g = r.get("grasp_rule", {})
        pre = tr.get("stills", {}).get("pre_L") or {}
        ce, te, ot = c.get("start_error_cm"), pre.get("error_cm"), c.get("end_from_tray_centre_cm")
        weak = fits.get(str(t["world_frame"]), {}).get("weak", True)
        L(f"{t['layout']:03d} {t['time']:>8} {t['world_frame'] + 1:>2} {m['verdict']:9s} {len(r.get('closures', [])):>5} "
          f"{fmt(g.get('holding_cm'), '4.1f')}/{fmt(g.get('open_cm'), '<4.1f')} {fmt(100 * r['coverage_entry_to_release'] if r.get('coverage_entry_to_release') is not None else None, '4.0f')} "
          f"{r.get('approach_frames', 0):>4} "
          f"{('(%+4.1f,%+4.1f)' % tuple(ce)) if (ce and not weak) else '        n/a':>11} "
          f"{('(%+4.1f,%+4.1f)' % tuple(te)) if (te and not weak) else '        n/a':>11} {fmt(pre.get('angle_deg') if not weak else None, '+5.1f', '  n/a')} "
          f"{fmt(tr.get('separation_error_cm'), '+5.1f')} {('%03d' % o['best_layout']) if o else '  -':>5} "
          f"{('(%+4.1f,%+4.1f)' % tuple(ot)) if ot else '          -':>11} {fmt(c.get('heading_deg'), '+5.1f')} "
          f"{fmt(c.get('cube_from_camera_at_grasp_m'), '5.2f')} {m['left_hand_kind'] or '':>9}")
    L("")

    # ---- summaries --------------------------------------------------------------------------------
    def stat(vals, unit, spec=".1f"):
        v = np.array([x for x in vals if x is not None and np.isfinite(x)])
        if not len(v):
            return "n/a"
        return f"median {format(np.median(v), spec)}, {format(v.min(), spec)} to {format(v.max(), spec)} {unit} (n {len(v)})"
    ok_frames = [m for m in merged if not fits.get(str(m["take"]["world_frame"]), {}).get("weak", True)]
    L("Summaries")
    L("  cube from its mark       " + stat([np.hypot(*m["cube"]["start_error_cm"]) for m in ok_frames if m["cube"] and "start_error_cm" in m["cube"]], "cm"))
    L("  tray from its mark       " + stat([np.hypot(*m["tray"]["stills"]["pre_L"]["error_cm"]) for m in ok_frames if m["tray"] and m["tray"]["stills"].get("pre_L")], "cm"))
    L("  tray angle               " + stat([m["tray"]["stills"]["pre_L"]["angle_deg"] for m in ok_frames if m["tray"] and m["tray"]["stills"].get("pre_L")], "deg"))
    L("  tray size (mask check)   " + stat([m["tray"]["stills"]["pre_L"]["size_cm"][0] for m in merged if m["tray"] and m["tray"]["stills"].get("pre_L")], "cm long") + "; "
      + stat([m["tray"]["stills"]["pre_L"]["size_cm"][1] for m in merged if m["tray"] and m["tray"]["stills"].get("pre_L")], "cm wide"))
    sep = np.array([m["tray"]["separation_error_cm"] for m in merged if m["tray"] and "separation_error_cm" in m["tray"]])
    if len(sep):
        L(f"  cube-tray distance       error mean {sep.mean():+.2f}, sd {sep.std():.2f} cm over {len(sep)} takes "
          f"(check_take's gate on its own estimate: sd 1 cm)")
    L("  cube heading             " + stat([m["cube"].get("heading_deg") for m in merged if m["cube"]], "deg"))
    L("  grasp, cube from camera  " + stat([m["cube"].get("cube_from_camera_at_grasp_m") for m in merged if m["cube"]], "m", ".2f"))
    L("  pinch, line of sight     along " + stat([m["cube"].get("grasp_along_cm") for m in merged if m["cube"]], "cm")
      + "; across " + stat([m["cube"].get("grasp_across_cm") for m in merged if m["cube"]], "cm"))
    L("  holding / open           " + stat([m["streams"].get("grasp_rule", {}).get("holding_cm") for m in merged], "cm") + " / "
      + stat([m["streams"].get("grasp_rule", {}).get("open_cm") for m in merged], "cm"))
    L("  frame interval           " + stat([m["streams"].get("frame_interval_ms") for m in merged], "ms", ".2f"))
    sq = order.get("square_summary", {})
    if "fit_median_cm" in sq:
        L(f"  framing square           found in {sq['found_in']} of {sq['of']} takes; its frame against the sheet: residual median "
          f"{sq['fit_median_cm']:.1f}, max {sq['fit_max_cm']:.1f} cm; its corner stays within {sq['corner_sheet_spread_cm']:.1f} cm"
          + ("" if sq.get("usable") else " (not used)"))
    ph = [m for m in merged if m["left_hand_kind"] == "phantom"]
    lh = [m for m in merged if m["left_hand_kind"] == "left hand"]
    if ph or lh:
        L(f"  runtime left hand        on the table beside the right hand (its shadow, read as a hand) in {len(ph)} takes, "
          f"{min(m['streams']['left_hand']['frames'] for m in ph) if ph else 0}-{max(m['streams']['left_hand']['frames'] for m in ph) if ph else 0} frames;"
          f" elsewhere in {len(lh)}. The pipeline keeps only the {run['task_cfg']['AriaHands'].get('hand_selection')} hand, and the"
          f" import's 'LEFT HAND tracked on only N%' warning comes from this.")
    n_sheets = sheets(takes, video, os.path.join(a.work, "video"), os.path.join(a.out, "sheets")) if video else 0
    L("")
    L(f"Contact sheets: {n_sheets} in {os.path.join(os.path.abspath(a.out), 'sheets')}")
    L("Not checked here: segmentation, point tracking, keypoint location and the replay; scripts/check_take.py after")
    L("preprocessing decides whether a take is kept (docs/RECORDING.md).")
    with open(os.path.join(a.out, "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    qc.save(a.out, "quickcheck.json", merged)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
