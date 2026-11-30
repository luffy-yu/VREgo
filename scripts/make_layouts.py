# -*- coding: utf-8 -*-
"""
The layout sheets: where the objects stand in each take, one list per task, drawn once with a
fixed seed. Take k of every device is recorded on layout k (docs/RECORDING.md).

    python scripts/make_layouts.py --task cube_tray  --out cfg/layouts --pdf /outputs/layouts
    python scripts/make_layouts.py --task cube_stack --out cfg/layouts --pdf /outputs/layouts

writes <out>/<task>.csv, the record of the layouts (`scripts/check_take.py --layout-sheet`
reads the laid-out distances from it), and <pdf>/<task>.pdf, the sheet to print, six layouts
a page. It also prints the layouts at the edges of the ranges, for the dry run (docs/RECORDING.md).

Coordinates are centimeters on the table from the sheet's origin (0, 0), its bottom-left
corner: x to the wearer's right along a tape laid from the origin parallel to the table edge,
y away from the wearer, square to the tape. The layouts are drawn around a mark O, the center
of the zone in which the first object to be picked up stands, and then shifted: the origin is
ORIGIN_FROM_O_CM from O, the same for both tasks, so O is at (50.0, 27.5) on both sheets and
every coordinate is positive. Every object stands square to the table edge, so it is given
by its center and, for placing it, by its front-left corner (on the wearer's side, to the
left): along the tape to the corner's x, then square out from the tape to its y. Corners are
rounded to 0.5 cm, and the centers follow from them.

The ranges are the plan's (section 3.1). Each can be narrowed if the dry run shows that a
layout at their edge leaves the view or the arm's reach; the sheet is then drawn again, with
the same seed, before the first counted take and never after.

    cube_tray    cube (obj1) center in a 16 x 16 cm zone around O; tray (obj2) center 22-32 cm
                 from the cube's, within 25 deg of straight left
    cube_stack   block (obj2, by its plate) center in a 12 x 12 cm zone around O; cube (obj3)
                 10-14 cm straight behind the block; tray (obj1) center 24-30 cm from the
                 block's, within 25 deg of straight left

With --count 100 and another seed it draws the shared layouts of section 5, which neither
device records, from the same distribution.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

SIZES = {"cube": (5.0, 5.0), "tray": (26.0, 18.0), "block": (6.3, 6.3)}   # x by y, cm; the block by its plate
BLOCK_BODY_CM = 4.7
MIN_GAP_CM = 3.0                                    # between any two objects, room for the fingers
GRID_CM = 0.5
MARGIN_CM = 3.0                                     # the sheet's frame around the objects
# The origin, from O: MARGIN_CM beyond the furthest left (x -47.0, cube_stack layout 016) and
# the nearest (y -24.5, both tasks) that any of the 41 layouts of either task reaches.
ORIGIN_FROM_O_CM = (-47.0 - MARGIN_CM, -24.5 - MARGIN_CM)
TASKS = {
    "cube_tray": {"keys": {"obj1": "cube", "obj2": "tray"}, "first": "obj1", "target": "obj2",
                  "zone": 16.0, "dist": (22.0, 32.0), "angle": 25.0, "seed": 1},
    "cube_stack": {"keys": {"obj1": "tray", "obj2": "block", "obj3": "cube"}, "first": "obj2", "target": "obj1",
                   "zone": 12.0, "dist": (24.0, 30.0), "angle": 25.0, "behind": (10.0, 14.0), "seed": 2},
}
COLOURS = {"cube": ("#3a9d4a", "#1e5a28"), "tray": ("#ececec", "#666666"), "block": ("#222222", "#000000")}


def _snap(centre: np.ndarray, size) -> tuple:
    corner = np.round((centre - np.array(size) / 2) / GRID_CM) * GRID_CM
    return corner, corner + np.array(size) / 2


def _gap(a: tuple, b: tuple) -> float:
    (ax, ay), (aw, ad) = a
    (bx, by), (bw, bd) = b
    return max(bx - (ax + aw), ax - (bx + bw), by - (ay + ad), ay - (by + bd))


def draw_layout(task: str, p: dict, rng: np.random.Generator) -> dict:
    """{key: (front-left corner, center)} for one layout, objects at least MIN_GAP_CM apart."""
    while True:
        z = p["zone"] / 2
        first = np.array([rng.uniform(-z, z), rng.uniform(-z, z)])
        d, a = rng.uniform(*p["dist"]), np.radians(rng.uniform(-p["angle"], p["angle"]))
        centres = {p["first"]: first, p["target"]: first + d * np.array([-np.cos(a), np.sin(a)])}
        if "behind" in p:
            centres["obj3"] = first + np.array([0.0, rng.uniform(*p["behind"])])
        lay = {k: _snap(c, SIZES[p["keys"][k]]) for k, c in centres.items()}
        boxes = [(lay[k][0], SIZES[p["keys"][k]]) for k in sorted(lay)]
        if all(_gap(boxes[i], boxes[j]) >= MIN_GAP_CM for i in range(len(boxes)) for j in range(i + 1, len(boxes))):
            return lay


def extremes(layouts: list, keys: dict) -> dict:
    """The layouts that set the outer edges of everything the list puts on the table."""
    def edges(lay):
        lo = [lay[k][0] for k in lay]
        hi = [lay[k][0] + np.array(SIZES[keys[k]]) for k in lay]
        return min(v[0] for v in lo), max(v[0] for v in hi), min(v[1] for v in lo), max(v[1] for v in hi)
    e = np.array([edges(l) for l in layouts])
    return {"furthest left": int(np.argmin(e[:, 0])), "furthest right": int(np.argmax(e[:, 1])),
            "nearest the wearer": int(np.argmin(e[:, 2])), "furthest away": int(np.argmax(e[:, 3])),
            "bounds_cm": [float(e[:, 0].min()), float(e[:, 1].max()), float(e[:, 2].min()), float(e[:, 3].max())]}


def write_csv(path: str, layouts: list, keys: dict) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layout", "key", "object", "centre_x_cm", "centre_y_cm", "left_x_cm", "front_y_cm", "width_cm", "depth_cm"])
        for i, lay in enumerate(layouts):
            for k in sorted(lay):
                corner, centre = lay[k]
                w.writerow([f"{i:03d}", k, keys[k], f"{centre[0]:.2f}", f"{centre[1]:.2f}", f"{corner[0]:.1f}",
                            f"{corner[1]:.1f}", *SIZES[keys[k]]])


def write_pdf(path: str, task: str, layouts: list, keys: dict, p: dict, bounds: list, o: np.ndarray) -> None:
    """The printable sheet; `o` is O on the sheet. The origin is the bottom-left corner of every
    panel, unless something lies left of or in front of it (main() warns)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Rectangle

    x0, x1 = min(0.0, bounds[0] - MARGIN_CM), bounds[1] + MARGIN_CM
    y0, y1 = min(0.0, bounds[2] - MARGIN_CM), bounds[3] + MARGIN_CM
    order = [p["first"]] + [k for k in sorted(keys) if k != p["first"]]
    with PdfPages(path) as pdf:
        for page in range(0, len(layouts), 6):
            fig, axes = plt.subplots(3, 2, figsize=(8.27, 11.69))
            fig.suptitle(f"{task}: x = cm along the tape from the origin (0, 0), y = cm away from you, square to the tape.\n"
                         f"O, the center of the {keys[p['first']]}'s zone, is at x {o[0]:.1f}, y {o[1]:.1f}.\n"
                         f"Put each object's front-left corner (dot) on its mark, its front edge parallel to the tape.",
                         fontsize=9)
            for n, ax in enumerate(axes.flat):
                i = page + n
                if i >= len(layouts):
                    ax.axis("off")
                    continue
                lay = layouts[i]
                z = p["zone"] / 2
                ax.add_patch(Rectangle((o[0] - z, o[1] - z), 2 * z, 2 * z, fill=False, ls="--", lw=0.6, ec="#999999"))
                ax.axhline(0, color="#c8a000", lw=1.6, zorder=3, clip_on=False)   # the tape, from the origin
                ax.plot(*o, marker="+", ms=12, mew=1.4, color="k")
                ax.text(o[0] + 0.8, o[1] + 0.8, "O", fontsize=6.5)
                lines = []
                for k in order:
                    name = keys[k]
                    corner, centre = lay[k]
                    w, d = SIZES[name]
                    fc, ec = COLOURS[name]
                    ax.add_patch(Rectangle(tuple(corner), w, d, fc=fc, ec=ec, lw=1.0))
                    if name == "block":
                        b = BLOCK_BODY_CM
                        ax.add_patch(Rectangle(tuple(centre - b / 2), b, b, fc="#c0392b", ec="#7b241c", lw=0.8))
                    ax.plot(*corner, "o", ms=3.5, color="#d62728")
                    lines.append(f"{name:5s} corner x {corner[0]:5.1f}  y {corner[1]:5.1f}")
                ax.set_xlim(x0, x1)
                ax.set_ylim(y0, y1)
                ax.set_aspect("equal")
                ax.set_xticks(np.arange(np.ceil(x0 / 10) * 10, x1, 10))
                ax.set_yticks(np.arange(np.ceil(y0 / 10) * 10, y1, 10))
                ax.tick_params(labelsize=6)
                ax.grid(lw=0.3, color="#dddddd")
                ax.set_title(f"layout {i:03d}" + ("  (held out)" if i == 0 else ""), fontsize=10, fontweight="bold")
                ax.text(0.5, -0.13, "\n".join(lines), transform=ax.transAxes, ha="center", va="top", fontsize=7.5,
                        family="monospace")
                ax.text(0.99, 0.01, "you", transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color="#888888")
            fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=3.5)
            pdf.savefig(fig)
            plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--count", type=int, default=41, help="layouts, numbered from 000 (default 41: 000 held out, 40 to train)")
    ap.add_argument("--seed", type=int, default=None, help="default: 1 for cube_tray, 2 for cube_stack")
    ap.add_argument("--zone-cm", type=float, default=None, help="side of the square zone of the first object picked up")
    ap.add_argument("--distance-cm", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                    help="tray center from the first object's center")
    ap.add_argument("--angle-deg", type=float, default=None, help="tray at most this far from straight left")
    ap.add_argument("--name", default=None, help="file name without extension (default: the task)")
    ap.add_argument("--out", default="cfg/layouts", help="directory for the CSV")
    ap.add_argument("--pdf", default=None, help="directory for the printable sheet")
    args = ap.parse_args()

    p = dict(TASKS[args.task])
    for key, val in (("zone", args.zone_cm), ("dist", args.distance_cm), ("angle", args.angle_deg)):
        if val is not None:
            p[key] = tuple(val) if isinstance(val, list) else val
    seed = p["seed"] if args.seed is None else args.seed
    rng = np.random.default_rng(seed)
    keys = p["keys"]
    layouts = [draw_layout(args.task, p, rng) for _ in range(args.count)]
    # Drawn around O; from here on everything is measured from the origin.
    o = -np.array(ORIGIN_FROM_O_CM)
    layouts = [{k: (corner + o, centre + o) for k, (corner, centre) in lay.items()} for lay in layouts]
    name = args.name or args.task

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, f"{name}.csv")
    write_csv(csv_path, layouts, keys)
    ex = extremes(layouts, keys)
    meta = {"task": args.task, "count": args.count, "seed": seed, "zone_cm": p["zone"], "distance_cm": list(p["dist"]),
            "angle_deg": p["angle"], "behind_cm": list(p.get("behind", [])), "min_gap_cm": MIN_GAP_CM,
            "grid_cm": GRID_CM, "objects": keys, "dry_run_layouts": {k: v for k, v in ex.items() if k != "bounds_cm"},
            "bounds_cm": ex["bounds_cm"], "O_cm": o.tolist()}
    with open(os.path.join(args.out, f"{name}.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"{csv_path}: {args.count} layouts of {args.task}, seed {seed}")

    first, target = p["first"], p["target"]
    d = np.array([np.linalg.norm(l[first][1] - l[target][1]) for l in layouts])
    print(f"  {keys[target]} center from the {keys[first]}'s: {d.min():.1f}-{d.max():.1f} cm")
    b = ex["bounds_cm"]
    print(f"  everything on the table lies within x {b[0]:.1f} to {b[1]:.1f} cm and y {b[2]:.1f} to {b[3]:.1f} cm "
          f"of the origin; O is at x {o[0]:.1f}, y {o[1]:.1f}")
    if b[0] < 0 or b[2] < 0:
        print(f"  warning: some objects lie left of or in front of the origin (x {b[0]:.1f}, y {b[2]:.1f} cm): "
              f"ORIGIN_FROM_O_CM covers the 41 counted layouts of both tasks")
    print("  dry run, the layouts at the edges: " + ", ".join(f"{v:03d} ({k})" for k, v in ex.items() if k != "bounds_cm"))
    if args.pdf:
        os.makedirs(args.pdf, exist_ok=True)
        pdf_path = os.path.join(args.pdf, f"{name}.pdf")
        write_pdf(pdf_path, args.task, layouts, keys, p, b, o)
        print(f"  sheet: {pdf_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
