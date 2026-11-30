# -*- coding: utf-8 -*-
"""
Quick check, stage 7 for cube_stack (task 2): one verdict per take, the report, and contact
sheets. Stage 7 for cube_tray is s7_report.py, whose thresholds and helpers this reuses.

    python scripts/quickcheck/s7_stack_report.py --work <dir> --out <dir>

Writes <out>/report.txt, <out>/quickcheck.json (every number of every stage, per take) and
<out>/sheets/sheet_N.jpg (per take: the object window's reference frame, both grasps and both
releases, the end with the tray mask).

RE-RECORD when a check below says so, TRIM when the only fault is extra closures of the label
after the last release (the report gives the frames to import with --frames FIRST LAST), LOOK
when a check asks for a look, otherwise OK. As for task 1, most RE-RECORD tests are gates of
scripts/check_take.py measured on the raw take, the others the recording guide's reasons to record a
layout again; for this task also: the block must end on the tray's floor and the cube on the
block's studs.

Task 2 is recorded standing at the floor mark, without a walk-up (docs/RECORDING.md;
AriaPhases.walk_up: false in cube_stack.yaml). The import then neither warns that there is no
approach nor looks for one, and check_take.py's approach gate does not apply.

A take alone in its world frame (a layout recorded again in a later sitting) has no other takes
to fit the sheet to. Its objects are then measured against their marks through the framing
square (stage 6), and the tray's angle against the line from block to cube of the same take.
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

import qc_common as qc
from s7_report import (FINISHED_FRAMES, FRAME_INTERVAL_LOOK_MS, GATE_HAND_COVERAGE, GRASP_OFFSET_LOOK_CM,
                       GRASP_RANGE_LOOK_M, HEAD_STEP_LOOK_CM, HEAD_TURN_LOOK_DEG, LAYOUT_LOOK_CM, LAYOUT_OFF_CM,
                       TRAY_ANGLE_LOOK_DEG, TRAY_ANGLE_OFF_DEG, TRAY_MOVED_LOOK_CM, TRAY_MOVED_OFF_CM, TRAY_SIZE_TOL_CM,
                       WRIST_STEP_LOOK_CM, fmt, left_hand_kind, thumb)

TRAY, BLOCK, CUBE = "obj1", "obj2", "obj3"
NAMES = {BLOCK: "block", CUBE: "cube", TRAY: "tray"}
# The cube on the studs: its center over the block's within this (the four studs span 4 cm,
# the cube is 5 cm across: further off it does not stand on all four).
STACK_OFF_LOOK_CM, STACK_OFF_CM = 1.2, 2.0
# How far the cube's triangulated point rises from the table to the block (on the tray): the
# block is 4.5 cm with its studs; measured 5.0-6.6 cm on the 41 task-2 takes.
RISE_CM = (4.0, 7.5)
OBJECT_MOVED_LOOK_CM = 3.0             # before its grasp (pushed?) or after its release (slid?)
CUBE_BUMPED_LOOK_CM = 2.0              # while the block is carried past it
HEADING_LOOK_DEG = 10.0
WINDOW_IN_VIEW = 0.9                   # share of the object window that must show an object uncut
TRIM = 1.5                             # a level between RE-RECORD (2) and LOOK (1)
VERDICTS = {2: "RE-RECORD", TRIM: "TRIM", 1: "LOOK", 0: "OK"}


def judge(t, r, o, tr, od, run, fits):
    """[(level, text)] for one take; level 2 re-record, 1.5 trim, 1 look, 0 information."""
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
    other = {"right": "LEFT HAND", "left": "RIGHT HAND"}.get(side)
    for w in r["import_warnings"]:
        if other and w.startswith(other):
            continue
        add(2, "import: " + w.split(":")[0].split(" (")[0])
    n_close, want = len(r.get("closures", [])), r["expected_grasps"]
    sug = r.get("trim_suggestion") or {}
    if n_close > want and sug.get("possible"):
        add(TRIM, f"grasp label closes {n_close}x, {n_close - want} of them after the last release with the hand out of "
                  f"the image; import with --frames {sug['first']} {sug['last']} (closes {sug['closures']}x, "
                  f"{sug['frames_after_release']} frames after the release)")
    elif n_close != want:
        add(2, f"grasp label closes {n_close}x, the task has {want}")
    g = r.get("grasp_rule", {})
    if g and not g.get("per_take"):
        add(2, "no two clear fingertip states: the fixed threshold would be used (a check_take gate)")
    cov = r.get("coverage_entry_to_release")
    if cov is not None and cov < GATE_HAND_COVERAGE:
        add(2, f"right hand tracked on {100 * cov:.0f}% from entry to release (gate {100 * GATE_HAND_COVERAGE:.0f}%)")
    if n_close and not r.get("manipulation_in_one_stop", True):
        add(1, "the head moves during the manipulation: the phases split it")
    if n_close == want and r.get("frames_after_release", 99) < FINISHED_FRAMES:
        add(1, f"only {r['frames_after_release']} frames after the last release")
    if r.get("frame_interval_ms", 0) > FRAME_INTERVAL_LOOK_MS:
        add(1, f"frame interval {r['frame_interval_ms']:.1f} ms: dropped frames?")
    if r.get("head_step_max_cm", 0) > HEAD_STEP_LOOK_CM or r.get("head_turn_step_max_deg", 0) > HEAD_TURN_LOOK_DEG:
        add(1, f"head pose jumps {r['head_step_max_cm']:.1f} cm / {r['head_turn_step_max_deg']:.1f} deg in one frame")
    if (r.get("wrist_step_max_cm") or 0) > WRIST_STEP_LOOK_CM:
        add(1, f"right wrist jumps {r['wrist_step_max_cm']:.1f} cm in one frame")
    if not o or BLOCK not in o:
        if n_close:
            add(2, "no video result" if not o else f"only {o.get('moves_found', 0)} move(s) found")
        return out

    weak = fits.get(str(t["world_frame"]), {}).get("weak", True)
    err = placement_errors(o, tr, od, weak)
    for k in (BLOCK, CUBE):
        d, nm = o[k], NAMES[k]
        if d.get("in_view_window", 1.0) < WINDOW_IN_VIEW:
            add(2, f"{nm} in the left image, uncut, in only {100 * d['in_view_window']:.0f}% of the object window")
        if d.get("out_of_view"):
            add(2, f"{nm} out of the camera's view in {len(d['out_of_view'])} kept frames (gate: 0)")
        if k in err:
            e, how = float(np.hypot(*err[k][0])), err[k][1]
            if e > LAYOUT_OFF_CM:
                add(2, f"{nm} {e:.1f} cm from its mark{how}")
            elif e > LAYOUT_LOOK_CM:
                add(1, f"{nm} {e:.1f} cm from its mark{how}")
        if (d.get("pre_grasp_move_cm") or 0) > OBJECT_MOVED_LOOK_CM:
            add(1, f"the {nm} moves {d['pre_grasp_move_cm']:.1f} cm before its grasp")
        if (d.get("post_release_move_cm") or 0) > OBJECT_MOVED_LOOK_CM:
            add(1, f"the {nm} moves {d['post_release_move_cm']:.1f} cm after its release")
        if abs(d.get("heading_deg", 0)) > HEADING_LOOK_DEG:
            add(1, f"{nm} turned {d['heading_deg']:+.0f} deg from square")
    if (o[CUBE].get("move1_move_cm") or 0) > CUBE_BUMPED_LOOK_CM:
        add(1, f"the cube moves {o[CUBE]['move1_move_cm']:.1f} cm while the block is carried")
    if o[BLOCK].get("end_on_tray_floor") is False:
        add(2, "the block does not end on the tray's floor")
    st = o.get("stack") or {}
    if not st:
        add(2, "where the cube ends is not measured")
    else:
        if st["cube_off_block_cm"] > STACK_OFF_CM:
            add(2, f"the cube ends {st['cube_off_block_cm']:.1f} cm off the block's center")
        elif st["cube_off_block_cm"] > STACK_OFF_LOOK_CM:
            add(1, f"the cube ends {st['cube_off_block_cm']:.1f} cm off the block's center")
        if not RISE_CM[0] <= st["cube_rise_cm"] <= RISE_CM[1]:
            add(2, f"the cube rose {st['cube_rise_cm']:.1f} cm (on the studs: {RISE_CM[0]:.0f}-{RISE_CM[1]:.1f})")
    for m, gr in enumerate(o.get("grasps") or [], start=1):
        if not gr:
            continue
        if gr["from_camera_m"] > GRASP_RANGE_LOOK_M:
            add(1, f"grasp {m} {gr['from_camera_m']:.2f} m from the camera")
        if abs(gr["along_cm"]) > GRASP_OFFSET_LOOK_CM or gr["across_cm"] > GRASP_OFFSET_LOOK_CM:
            add(1, f"grasp {m}: pinch {gr['along_cm']:+.1f} cm along / {gr['across_cm']:.1f} across the line of sight "
                   f"from the {NAMES[gr['object']]}")

    pre = (tr or {}).get("stills", {}).get("pre_L")
    if not pre:
        add(1, "no tray mask")
    else:
        size_ok = abs(pre["size_cm"][0] - qc.TRAY_CM[0]) <= TRAY_SIZE_TOL_CM and abs(pre["size_cm"][1] - qc.TRAY_CM[1]) <= TRAY_SIZE_TOL_CM
        if not size_ok:
            add(1, f"tray mask {pre['size_cm'][0]:.0f} x {pre['size_cm'][1]:.0f} cm, not 26 x 18: tray numbers not trusted")
        else:
            if TRAY in err:
                e, how = float(np.hypot(*err[TRAY][0])), err[TRAY][1]
                if e > LAYOUT_OFF_CM:
                    add(2, f"tray {e:.1f} cm from its mark{how}")
                elif e > LAYOUT_LOOK_CM:
                    add(1, f"tray {e:.1f} cm from its mark{how}")
            if abs(pre["angle_deg"]) > TRAY_ANGLE_OFF_DEG:
                add(2, f"tray turned {pre['angle_deg']:+.0f} deg")
            elif abs(pre["angle_deg"]) > TRAY_ANGLE_LOOK_DEG:
                add(1, f"tray turned {pre['angle_deg']:+.0f} deg")
            if tr.get("moved_cm", 0) > TRAY_MOVED_OFF_CM:
                add(2, f"the tray moves {tr['moved_cm']:.1f} cm during the take")
            elif tr.get("moved_cm", 0) > TRAY_MOVED_LOOK_CM:
                add(1, f"the tray moves {tr['moved_cm']:.1f} cm during the take")
            if abs(tr.get("separation_error_cm", 0)) > LAYOUT_OFF_CM:
                add(2, f"block-tray distance {tr['separation_error_cm']:+.1f} cm off the sheet")
        if tr.get("centre_out_frames", 0) > 0:
            add(2, f"tray out of view in {tr['centre_out_frames']} kept frames (gate: 0)")
    if od:
        if od["best_layout"] != t["layout"]:
            add(2, f"matches layout {od['best_layout']:03d}, not {t['layout']:03d} ({od['method']})")
    else:
        add(1, "layout not identified")
    return out


def placement_errors(o, tr, od, weak) -> dict:
    """{key: ((dx, dy) cm against its mark, how)}: from the world frame's fit of the sheet, or, for
    a take alone in its world frame, through the framing square (stage 6) if it was found."""
    if not weak:
        out = {k: (o[k]["start_error_cm"], "") for k in (BLOCK, CUBE) if "start_error_cm" in (o.get(k) or {})}
        pre = (tr or {}).get("stills", {}).get("pre_L")
        if pre:
            out[TRAY] = (pre["error_cm"], "")
        return out
    sq = (od or {}).get("errors_cm") or {}
    return {k: (v, " (through the framing square)") for k, v in sq.items()}


def sheets(takes, video, vdir, out_dir, per_sheet=7):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for t in takes:
        rec = t["recording"]
        if rec not in video:
            continue
        st = video[rec]["stills"]
        rd = lambda name: cv2.imread(os.path.join(vdir, name))            # noqa: E731
        cells = [thumb(rd(f"{rec}_{tag}_L.png"), f"{t['layout']:03d} {tag} f{st[tag]}") if tag in st
                 else thumb(None, f"{t['layout']:03d} no {tag}") for tag in ("ref", "grasp1", "release1", "grasp2", "release2")]
        cells.append(thumb(rd(f"{rec}_end_L_tray_ov.jpg"), f"{t['layout']:03d} end + tray f{st['end']}"))
        rows.append(np.hstack(cells))
    for s in range(0, len(rows), per_sheet):
        cv2.imwrite(os.path.join(out_dir, f"sheet_{s // per_sheet}.jpg"), np.vstack(rows[s:s + per_sheet]), [cv2.IMWRITE_JPEG_QUALITY, 82])
    return (len(rows) + per_sheet - 1) // per_sheet


def xy(v):
    return ("(%+4.1f,%+4.1f)" % tuple(v)) if v else "        n/a"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    run, takes, streams = qc.load(a.work, "run.json"), qc.load(a.work, "takes.json"), qc.load(a.work, "streams.json")
    get = lambda name: qc.load(a.work, name) if os.path.exists(os.path.join(a.work, name)) else {}   # noqa: E731
    video, objs, tray, fits, order = get("video.json"), get("objects.json"), get("tray.json"), get("fits.json"), get("order.json")
    otakes = order.get("takes", {})

    merged = []
    for t, r in zip(takes, streams):
        rec = t["recording"]
        o, tr, od = objs.get(rec), tray.get(rec), otakes.get(rec)
        findings = judge(t, r, o, tr, od, run, fits)
        lvl = max([x[0] for x in findings], default=0)
        merged.append({"take": t, "verdict": VERDICTS[lvl], "findings": [{"level": l, "text": x} for l, x in findings],
                       "left_hand_kind": left_hand_kind(r, o), "streams": r, "objects": o, "tray": tr, "order": od})
    lines = []
    L = lines.append
    L(f"Quick check of raw takes: task {run['task']}, device {run['device']}, {len(takes)} takes")
    L(f"  takes:  {run.get('takes_csv') or 'episode list'}")
    L(f"  sheet:  {run['layout_sheet']}")
    L(f"  work:   {os.path.abspath(a.work)}")
    if not run["task_cfg"]["AriaPhases"].get("walk_up", True):
        L("  recorded standing at the mark, no walk-up (AriaPhases.walk_up: false): --frames auto keeps each take from")
        L("  1.5 s before the hand comes into the image, and the pipeline locates the objects in its first second")
    L("")
    counts = {v: sum(1 for m in merged if m["verdict"] == v) for v in VERDICTS.values()}
    L(f"Verdict: {counts['RE-RECORD']} to record again, {counts['TRIM']} to import trimmed, {counts['LOOK']} to look at, "
      f"{counts['OK']} OK.")
    for m in merged:
        if m["verdict"] != "OK":
            t = m["take"]
            L(f"  {t['layout']:03d} {t['recording']}  {m['verdict']}: " + "; ".join(f["text"] for f in m["findings"] if f["level"] > 0))
    L("")
    L("World frames (the headset's frame is recentered when it goes back on; the sheet is fitted per frame to block and cube):")
    for wf, f in sorted(fits.items(), key=lambda x: int(x[0])):
        L(f"  {int(wf) + 1}: layouts {f['takes'][0]:03d}-{f['takes'][-1]:03d} ({len(f['takes'])} takes), rotation {f['rotation_deg']:+.1f} deg"
          + ("; weak: fewer than three takes" if f["weak"] else ""))
    L("")
    L(f"{'lay':>3} {'time':>8} {'wf':>2} {'verdict':9s} {'close':>5} {'hold':>4}/{'open':<4} {'cov':>4} "
      f"{'block err':>11} {'cube err':>11} {'tray err':>11} {'tray':>5} {'sep':>5} {'match':>5} "
      f"{'block/tray':>11} {'cube off':>8} {'rise':>4} {'g1 m':>4} {'g2 m':>4} {'left':>9}")
    L("  err: placement against the sheet, x along the tape / y away (cm); tray: its angle (deg); sep: block-tray distance against"
      " the sheet (cm); match: nearest layout; block/tray: where the block ends, from the tray's center (cm); cube off: the cube's"
      " end from the block's center (cm); rise: the cube's end above its start (cm); g1/g2: each grasp's object from the camera (m);"
      " wf*: a take alone in its world frame, measured through the framing square")
    for m in merged:
        t, r, o, tr, od = m["take"], m["streams"], m["objects"] or {}, m["tray"] or {}, m["order"] or {}
        g = r.get("grasp_rule", {})
        pre = tr.get("stills", {}).get("pre_L") or {}
        weak = fits.get(str(t["world_frame"]), {}).get("weak", True)
        b, c, st, gs = o.get(BLOCK) or {}, o.get(CUBE) or {}, o.get("stack") or {}, o.get("grasps") or [None, None]
        cov = r.get("coverage_entry_to_release")
        err = placement_errors(o, tr, od, weak) if (b and c) else {}
        wf = f"{t['world_frame'] + 1}" + ("*" if weak else "")
        L(f"{t['layout']:03d} {t['time']:>8} {wf:>2} {m['verdict']:9s} {len(r.get('closures', [])):>5} "
          f"{fmt(g.get('holding_cm'), '4.1f')}/{fmt(g.get('open_cm'), '<4.1f')} {fmt(100 * cov if cov is not None else None, '4.0f')} "
          f"{xy(err.get(BLOCK, (None,))[0]):>11} {xy(err.get(CUBE, (None,))[0]):>11} "
          f"{xy(err.get(TRAY, (None,))[0]):>11} {fmt(pre.get('angle_deg'), '+5.1f', '  n/a')} "
          f"{fmt(tr.get('separation_error_cm'), '+5.1f')} {('%03d' % od['best_layout']) if od else '  -':>5} "
          f"{xy(b.get('end_from_tray_centre_cm')):>11} {fmt(st.get('cube_off_block_cm'), '8.1f', '       -')} "
          f"{fmt(st.get('cube_rise_cm'), '4.1f')} {fmt((gs[0] or {}).get('from_camera_m'), '4.2f')} "
          f"{fmt((gs[1] or {}).get('from_camera_m') if len(gs) > 1 else None, '4.2f')} {m['left_hand_kind'] or '':>9}")
    L("")

    def stat(vals, unit, spec=".1f"):
        v = np.array([x for x in vals if x is not None and np.isfinite(x)])
        if not len(v):
            return "n/a"
        return f"median {format(np.median(v), spec)}, {format(v.min(), spec)} to {format(v.max(), spec)} {unit} (n {len(v)})"

    ok_frames = [m for m in merged if not fits.get(str(m["take"]["world_frame"]), {}).get("weak", True) and m["objects"]
                 and BLOCK in m["objects"]]
    with_o = [m for m in merged if m["objects"] and BLOCK in m["objects"]]
    pre_of = lambda m: (m["tray"] or {}).get("stills", {}).get("pre_L")         # noqa: E731
    L("Summaries")
    for k in (BLOCK, CUBE):
        L(f"  {NAMES[k]} from its mark       ".ljust(27) + stat([np.hypot(*m["objects"][k]["start_error_cm"]) for m in ok_frames
                                                               if "start_error_cm" in m["objects"][k]], "cm"))
    L("  tray from its mark       " + stat([np.hypot(*pre_of(m)["error_cm"]) for m in ok_frames if pre_of(m)], "cm"))
    lone = [m for m in with_o if fits.get(str(m["take"]["world_frame"]), {}).get("weak", True)]
    for m in lone:
        e = placement_errors(m["objects"], m["tray"], m["order"], True)
        L(f"  {m['take']['layout']:03d} alone in its world frame, through the framing square: "
          + (", ".join(f"{NAMES[k]} {np.hypot(*e[k][0]):.1f}" for k in (BLOCK, CUBE, TRAY) if k in e) + " cm from the marks"
             if e else "the square was not usable"))
    L("  tray angle               " + stat([pre_of(m)["angle_deg"] for m in ok_frames if pre_of(m)], "deg"))
    L("  tray size (mask check)   " + stat([pre_of(m)["size_cm"][0] for m in merged if pre_of(m)], "cm long") + "; "
      + stat([pre_of(m)["size_cm"][1] for m in merged if pre_of(m)], "cm wide"))
    sep = np.array([m["tray"]["separation_error_cm"] for m in merged if m["tray"] and "separation_error_cm" in m["tray"]])
    if len(sep):
        L(f"  block-tray distance      error mean {sep.mean():+.2f}, sd {sep.std():.2f} cm over {len(sep)} takes")
    for k in (BLOCK, CUBE):
        L(f"  {NAMES[k]} heading          ".ljust(27) + stat([m["objects"][k].get("heading_deg") for m in with_o], "deg"))
    on = [m["objects"][BLOCK].get("end_on_tray_floor") for m in with_o]
    L(f"  block ends on the tray   {sum(1 for x in on if x)} of {len(on)}; from the tray's center "
      + stat([np.hypot(*m["objects"][BLOCK]["end_from_tray_centre_cm"]) for m in with_o
              if m["objects"][BLOCK].get("end_from_tray_centre_cm")], "cm"))
    L("  cube on the block        off its center " + stat([(m["objects"].get("stack") or {}).get("cube_off_block_cm") for m in with_o], "cm")
      + "; risen " + stat([(m["objects"].get("stack") or {}).get("cube_rise_cm") for m in with_o], "cm"))
    L("  cube while the block is carried: moves " + stat([m["objects"][CUBE].get("move1_move_cm") for m in with_o], "cm (95th pct)")
      + "; hidden " + stat([m["objects"][CUBE].get("unseen_in_move1") for m in with_o], "frames", ".0f"))
    L("  inside the image         nearest the border: block " + stat([m["objects"][BLOCK].get("border_margin_px") for m in with_o], "px", ".0f")
      + "; cube " + stat([m["objects"][CUBE].get("border_margin_px") for m in with_o], "px", ".0f"))
    for i, k in enumerate((BLOCK, CUBE)):
        gs = [(m["objects"].get("grasps") or [None, None])[i] for m in with_o]
        gs = [x for x in gs if x]
        L(f"  grasp {i + 1} ({NAMES[k]})".ljust(27) + "from the camera " + stat([x["from_camera_m"] for x in gs], "m", ".2f")
          + "; pinch along " + stat([x["along_cm"] for x in gs], "cm") + ", across " + stat([x["across_cm"] for x in gs], "cm"))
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
        L(f"  runtime left hand        on the table beside the right hand (its shadow, read as a hand) in {len(ph)} takes; "
          f"elsewhere in {len(lh)}. The pipeline keeps only the {run['task_cfg']['AriaHands'].get('hand_selection')} hand.")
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
