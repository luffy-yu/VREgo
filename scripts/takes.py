# -*- coding: utf-8 -*-
"""
The takes a recording session kept, read from the recording log (takes.csv, docs/RECORDING.md).

    python scripts/takes.py <takes.csv>                   # what is kept, per task and device
    python scripts/takes.py <takes.csv> --list pico       # the recordings of one device, one per line
    python scripts/takes.py <takes.csv> --list pico --cleaned <cleaned folder>
                                                          # their cleaned copies, checked against the manifests

A take is kept when its row's status is "recorded". Of several attempts at one layout, the last
kept one counts: an attempt that failed is "rejected", and its layout was recorded again. A row
whose reason says "import with --frames FIRST LAST" is imported with those frames instead of
--frames auto (the quick check's TRIM, scripts/quickcheck/README.md).

A cleaned take (scripts/clean_takes.py) is <cleaned>/<task>/<device>/<recording>, already cut to
those frames, and is imported whole. Each <task>/<device>/manifest.csv says what was cleaned from
what; --cleaned refuses takes whose copy is missing, failed its check, or was made from another
attempt or another trim.

Standard library only. scripts/clean_takes.py reads the log through it.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class Take:
    task: str
    device: str
    layout: int
    attempt: int
    recording: str                 # PICO: the episode directory; Aria: <uuid>.vrs
    frames: Tuple                  # ("auto",) or (FIRST, LAST)

    @property
    def session(self) -> str:
        """The session's path inside the container (relative to the repo)."""
        return f"data/bulk/{self.task}/{self.device}/mps_{self.task}_{self.layout:03d}_vrs"

    @property
    def name(self) -> str:
        return f"{self.task}_{self.device}_{self.layout:03d}"

    @property
    def frames_args(self) -> List[str]:
        return [str(x) for x in self.frames]

    @property
    def cleaned(self) -> str:
        """Its cleaned copy, relative to the cleaned takes' directory."""
        return f"{self.task}/{self.device}/{self.recording}"


def kept_takes(path: str, tasks: Optional[Iterable[str]] = None, devices: Optional[Iterable[str]] = None,
               layouts: Optional[Iterable[int]] = None) -> List[Take]:
    """The kept take of every (task, device, layout), sorted; optionally only some."""
    tasks, devices = set(tasks or []), set(devices or [])
    layouts = set(layouts) if layouts is not None else None
    best = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["status"].strip() != "recorded":
                continue
            if (tasks and r["task"] not in tasks) or (devices and r["device"] not in devices):
                continue
            k = int(r["layout"])
            if layouts is not None and k not in layouts:
                continue
            m = re.search(r"--frames (\d+) (\d+)", r.get("reason") or "")
            t = Take(r["task"], r["device"], k, int(r["attempt"] or 1), r["recording"].strip(),
                     (int(m.group(1)), int(m.group(2))) if m else ("auto",))
            key = (t.task, t.device, t.layout)
            if key not in best or t.attempt >= best[key].attempt:
                best[key] = t
    return [best[k] for k in sorted(best)]


def cleaned_problems(takes: List[Take], root: str) -> List[str]:
    """Why the cleaned copies under root do not stand for these takes; empty if they do."""
    problems, manifests = [], {}
    for t in takes:
        key = (t.task, t.device)
        if key not in manifests:
            p = os.path.join(root, t.task, t.device, "manifest.csv")
            manifests[key] = {int(r["layout"]): r for r in csv.DictReader(open(p, newline=""))} if os.path.exists(p) else {}
        r = manifests[key].get(t.layout)
        if r is None:
            problems.append(f"{t.name}: not cleaned ({t.task}/{t.device}/manifest.csv has no layout {t.layout})")
            continue
        if r["recording"] != t.recording or int(r["attempt"] or 1) != t.attempt:
            problems.append(f"{t.name}: cleaned from {r['recording']} (attempt {r['attempt']}), "
                            f"but takes.csv keeps {t.recording} (attempt {t.attempt})")
        if r["check"] != "ok":
            problems.append(f"{t.name}: its cleaning check says {r['check']}")
        given = r["why"].startswith("as takes.csv gives it")
        last = r["rule_last"] if t.device == "aria" else r["kept_last"]
        if t.frames == ("auto",) and given:
            problems.append(f"{t.name}: cleaned with a trim that takes.csv no longer gives")
        elif t.frames != ("auto",) and not (given and (int(r["rule_first"]), int(last)) == t.frames):
            problems.append(f"{t.name}: cleaned without the trim takes.csv gives (--frames {t.frames[0]} {t.frames[1]})")
        if not os.path.exists(os.path.join(root, t.cleaned)):
            problems.append(f"{t.name}: {t.cleaned} is missing")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("takes_csv")
    ap.add_argument("--list", choices=["pico", "aria"], help="print the kept recordings of this device")
    ap.add_argument("--cleaned", metavar="DIR", help="the cleaned takes' directory: check them; --list prints their paths in it")
    a = ap.parse_args()
    takes = kept_takes(a.takes_csv)
    if a.cleaned:
        problems = cleaned_problems([t for t in takes if not a.list or t.device == a.list], a.cleaned)
        for p in problems:
            print(f"cleaned takes: {p}", file=sys.stderr)
        if problems:
            print(f"cleaned takes: {len(problems)} problem(s); clean those takes again (scripts/clean_takes.py)", file=sys.stderr)
            return 1
    if a.list:
        for t in takes:
            if t.device == a.list:
                print(t.cleaned if a.cleaned else t.recording)
        return 0
    n = Counter((t.task, t.device) for t in takes)
    for (task, dev), c in sorted(n.items()):
        mine = [t for t in takes if (t.task, t.device) == (task, dev)]
        missing = sorted(set(range(41)) - {t.layout for t in mine})
        trims = [f"{t.layout:03d} ({t.frames[0]}-{t.frames[1]})" for t in mine if t.frames != ("auto",)]
        again = [f"{t.layout:03d}" for t in mine if t.attempt > 1]
        print(f"{task:10s} {dev:5s} {c:3d} takes" + (f"; layouts missing {missing}" if missing else "")
              + (f"; recorded again {', '.join(again)}" if again else "")
              + (f"; trimmed {', '.join(trims)}" if trims else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
