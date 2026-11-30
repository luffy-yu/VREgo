# -*- coding: utf-8 -*-
"""
Write <session>/frames.json for an Aria session: the part of the take the pipeline should read.

    python scripts/aria_frames_auto.py <session> [<session> ...]

The same rule as `scripts/import_egokit_episode.py --frames auto` for PICO takes, applied to
an Aria session whose device stage has run once on the whole recording (it reads that stage's
per-frame head speeds and hand records):

    first   15 frames before the last walk before the hand appears (head faster than
            0.10 m/s, averaged over half a second)
    last    30 frames before the end of the longest stretch in which the right hand is
            tracked (interruptions under 15 frames do not end it)

Why: the pipeline locates the objects in the frames before the FIRST standstill, so a wait
before the walk-up becomes the object window; and it labels the LAST second "finished", so
a hand that has left the view, or come back relaxed and reading as closed, is what the done
signal would be trained on. Re-run the device stage after writing the file, from an empty
preprocess/ folder (the frame numbering changes).
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

WALK_SPEED_MPS = 0.10
LEAD_FRAMES = 15
TAIL_FRAMES = 30
GAP_FRAMES = 15


def _runs(mask: np.ndarray, gap: int) -> list:
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return []
    out = [[int(idx[0]), int(idx[0])]]
    for i in idx[1:]:
        if i - out[-1][1] <= gap:
            out[-1][1] = int(i)
        else:
            out.append([int(i), int(i)])
    return out


def auto_range(session: str):
    dirs = sorted(glob.glob(os.path.join(session, "preprocess", "all_data", "*")))
    if not dirs:
        raise ValueError(f"{session}: run the device stage once on the whole take first")
    speed, tracked = [], []
    for d in dirs:
        speed.append(float(json.load(open(os.path.join(d, "aria_phases.json")))["linear_speed_mps"]))
        tracked.append(json.load(open(os.path.join(d, "aria_hands.json"))).get("hand_r") is not None)
    speed = np.convolve(np.array(speed), np.ones(15) / 15.0, mode="same")
    hand = _runs(np.array(tracked), GAP_FRAMES)
    if not hand:
        raise ValueError(f"{session}: the right hand is tracked nowhere")
    h0, h1 = max(hand, key=lambda r: r[1] - r[0])
    walks = [r for r in _runs(speed > WALK_SPEED_MPS, GAP_FRAMES) if r[0] < h0]
    first = max(0, walks[-1][0] - LEAD_FRAMES) if walks else 0
    last = max(first, h1 - TAIL_FRAMES)
    why = (f"walk-up at frames {walks[-1][0]}..{walks[-1][1]}" if walks else "no walk-up before the hand") + \
          f"; right hand tracked {h0}..{h1}"
    return first, last, len(dirs), why


def main() -> int:
    for s in sys.argv[1:]:
        first, last, n, why = auto_range(s.rstrip("/"))
        with open(os.path.join(s, "frames.json"), "w") as f:
            json.dump({"first": first, "last": last, "of": n, "why": why}, f)
        print(f"{os.path.basename(s.rstrip('/'))}: keeping frames {first}..{last} of {n} ({why})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
