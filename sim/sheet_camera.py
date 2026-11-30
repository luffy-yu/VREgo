# -*- coding: utf-8 -*-
"""
[VREgo] Where a device's camera stands in the layouts of a layout sheet, e.g. the 100
shared layouts, which no take recorded (sim/layouts.py, "Layouts from a layout sheet").

    python -m sim.sheet_camera --cfg cfg/sim/cube_tray.yaml --sheet cfg/layouts/cube_tray.csv \
        --demo-root data/bulk/cube_tray/pico --takes 1 40 --out cfg/layouts/cube_tray_camera_pico.json \
        --check cfg/layouts/cube_tray_shared.csv

Rebuilds the device's recorded takes of the sheet as the demo layouts do (layout_from_demo),
fits the sheet to each by its objects' centers, and writes the median of their cameras relative
to the sheet's mark O, with the spread and every take's own numbers. By section 6, rule 3 such a
value is set once per device from its recordings, never from how a policy fares: here from the
takes a policy trains on (layouts 001-040), before any policy runs on the shared layouts. The
config names the file as sim.layout.sheet_camera.

--check: builds every layout of another sheet with that camera and reports whether each object
is wholly in the image (a policy works on what the camera shows; a narrower view is the device's
own, but it should be known before policies are scored on those layouts).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import yaml

from sim import layouts as L
from sim.objects import shape_of


def corners_in_view(layout: dict, cfg: dict, margin_px: float = 0.0) -> dict:
    """{object: share of its box's eight corners inside the image} for a layout."""
    cam = cfg["sim"]["camera"]
    w, h, f = float(cam["w"]), float(cam["h"]), float(cam["f"])
    T_tc = np.linalg.inv(np.asarray(layout["T_cam_in_table"], dtype=np.float64))   # table -> camera
    out = {}
    for k, o in cfg["sim"]["objects"].items():
        shp = shape_of(o)
        sx, sy = (float(v) for v in shp.footprint[:2])
        yaw = float(layout["objects"][k].get("yaw", 0.0))
        R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        xy = np.asarray(layout["objects"][k]["xy"], dtype=np.float64)
        pts = [np.r_[xy + R @ np.array([a * sx / 2, b * sy / 2]), z]
               for a in (-1, 1) for b in (-1, 1) for z in (0.0, float(shp.height))]
        inside = 0
        for p in pts:
            c = T_tc[:3, :3] @ p + T_tc[:3, 3]
            if c[2] <= 0:
                continue
            u, v = f * c[0] / c[2] + (w - 1) / 2, f * c[1] / c[2] + (h - 1) / 2
            inside += int(margin_px <= u <= w - 1 - margin_px and margin_px <= v <= h - 1 - margin_px)
        out[k] = inside / len(pts)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", required=True, help="the device's simulator config")
    ap.add_argument("--sheet", required=True, help="the layout sheet the takes were recorded on")
    ap.add_argument("--demo-root", required=True, help="the device's sessions of that sheet")
    ap.add_argument("--takes", nargs=2, type=int, default=[1, 40], metavar=("FIRST", "LAST"),
                    help="the layouts to take the camera from (default: the training takes, 001-040)")
    ap.add_argument("--out", required=True, help="the camera file to write")
    ap.add_argument("--check", default=None, metavar="SHEET", help="report every layout of this sheet in view or not")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.cfg))

    metas = [m for m in L.find_demo_metas(args.demo_root)
             if args.takes[0] <= int(m.replace("\\", "/").split("/")[-3].split("_")[-2]) <= args.takes[1]]
    if not metas:
        print(f"no processed take of layouts {args.takes[0]}-{args.takes[1]} under {args.demo_root}")
        return 1
    layouts = [L.layout_from_demo(L.load_demo_meta(m), cfg) for m in metas]
    cam = L.sheet_camera_from_takes(layouts, args.sheet)
    cam["rule"] = ("the median over the device's takes of its first camera (cam0) relative to the sheet's mark O, "
                   "in a frame at O with the simulator table's axes (x to the wearer's left, y towards the wearer, "
                   "z up); written by python -m sim.sheet_camera")
    cam["cfg"], cam["demo_root"], cam["layouts"] = args.cfg, args.demo_root, list(args.takes)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(cam, f, indent=1)
    s = cam["spread"]
    print(f"{len(cam['takes'])} takes -> {args.out}")
    print(f"  camera from O: x {100 * cam['pos_m'][0]:+.1f} cm (to the wearer's left), y {100 * cam['pos_m'][1]:+.1f} cm "
          f"(towards the wearer), {100 * cam['pos_m'][2]:.1f} cm above the table; sd "
          + ", ".join(f"{100 * v:.1f}" for v in s["pos_sd_m"]) + " cm")
    print(f"  pitch {cam['pitch_deg']:.1f} deg (sd {s['pitch_sd_deg']:.1f}), yaw {cam['yaw_deg']:+.1f} (sd {s['yaw_sd_deg']:.1f}), "
          f"roll {cam['roll_deg']:+.1f} (sd {s['roll_sd_deg']:.1f}); sheet fitted to each take within {s['fit_rms_cm_max']:.1f} cm rms")

    if args.check:
        sheet, O = L.read_sheet(args.check), L.sheet_mark_O(args.check)
        out = []
        for k, objs in sorted(sheet.items()):
            seen = corners_in_view(L.layout_from_sheet(objs, O, cam, cfg), cfg)
            out.append((k, seen))
        full = [k for k, s in out if all(v == 1.0 for v in s.values())]
        print(f"  {args.check}: {len(full)} of {len(out)} layouts with every object wholly in the image")
        for k, s in out:
            if k not in full:
                print(f"    {k:03d}: " + ", ".join(f"{o} {100 * v:.0f} % of its corners" for o, v in sorted(s.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
