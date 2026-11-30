# -*- coding: utf-8 -*-
"""
Quick check, stage 2: every frame of each take's video, both eyes.

    python scripts/quickcheck/s2_video.py --work <dir> [--jobs 8]

The objects the task finds by color (qc_common.TASKS: the green cube; in cube_stack also the
red block) are found in each eye (the largest blob of the color) and triangulated from the two
eyes' blob centers into the world, frame by frame (<work>/video/<recording>_<name>.npz: per eye
center, area, box and whether the blob touches the border; the world point; the gap between
the two rays; the difference in image row between the eyes). Full-resolution stills of both
eyes are kept for the later stages and for looking at:

    ref      the pipeline's reference frame for locating the objects: the last frame before the
             first stop (the end of the walk-up), or, in a take without a walk-up, frame ref_idx
             of the take's first frames, which are then the object window
    pre      standing, just before the hand comes into view (every object uncovered)
    grasp    where the label closes;  release  where it opens (grasp1, release1, ... when the
             task has more than one move);  end  the last kept frame
    left     where the runtime's left hand has the most joints in the image, if it ever does

About two and a half minutes for 41 takes with 10 jobs.
"""
from __future__ import annotations

import argparse
import os
from multiprocessing import Pool

import cv2
import numpy as np

import qc_common as qc
from preprocess.PicoSource import PicoEpisode  # noqa: E402

MIN_AREA_HALF = 120          # px at half resolution; smaller blobs of the color are no detection


def largest_blob(hsv_half, colour):
    m = qc.colour_mask(hsv_half, colour)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None
    j = 1 + int(np.argmax(st[1:, 4]))
    if st[j, 4] < MIN_AREA_HALF:
        return None
    x, y, w, h, a = st[j]
    H, W = m.shape
    border = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1
    cx, cy = (cen[j][0] + 0.5) * 2 - 0.5, (cen[j][1] + 0.5) * 2 - 0.5     # native pixels (cv2.resize convention)
    return [cx, cy, a * 4.0, 2 * x, 2 * y, 2 * (x + w), 2 * (y + h), float(border)]


def ray(K, c2w, u, v):
    d = c2w[:3, :3] @ (np.linalg.inv(K) @ np.array([u, v, 1.0]))
    return c2w[:3, 3], d / np.linalg.norm(d)


def triangulate(o1, d1, o2, d2):
    """Midpoint of the closest points of two rays, the gap between them, distance along ray 1."""
    w0 = o1 - o2
    a, b, c = d1 @ d1, d1 @ d2, d2 @ d2
    d, e = d1 @ w0, d2 @ w0
    den = a * c - b * b
    if abs(den) < 1e-12:
        return None
    s, t = (b * e - c * d) / den, (a * e - b * d) / den
    p1, p2 = o1 + s * d1, o2 + t * d2
    return 0.5 * (p1 + p2), float(np.linalg.norm(p1 - p2)), s


def object_window(r, cot: dict, walk_up: bool = True):
    """(reference frame, last frame of the object window), relative to the kept frames, as
    Preprocess.preprocess_indices picks them: the window ends where the first stop begins; in a
    task recorded without a walk-up (AriaPhases.walk_up: false) it is the first
    object_centric_max_frames frames kept, and in a take that merely has none, the first
    object_centric_min_frames."""
    s0 = r["first_stop"]
    if walk_up and s0:
        return s0 - 1, s0 - 1
    n = cot.get("object_centric_min_frames") if walk_up else cot.get("object_centric_max_frames")
    n_win = min(int(n or 30), r["kept_frames"])
    ref = int(cot.get("ref_idx") if cot.get("ref_idx") is not None else -1)
    ref = ref % n_win if abs(ref) < n_win else n_win - 1
    return ref, n_win - 1


def still_frames(r, grasps: int, cot: dict, walk_up: bool = True) -> dict:
    off, cl = r["auto_range"][0], r["closures"]
    s0, tiv = r["first_stop"], r["first_tips_in_view"]
    ref, _ = object_window(r, cot, walk_up)
    if walk_up and s0:
        pre = max(s0 + 5, tiv - 10)
    else:                  # no walk-up: the reference frame itself, unless the hand is not near yet
        fj = r.get("first_joint_in_view")
        pre = max(ref, (fj if fj is not None else tiv) - 30)
    stills = {"ref": off + ref, "pre": off + pre}
    if grasps == 1:
        stills.update({"grasp": off + cl[0][0], "release": off + cl[-1][1]})
    else:
        for m in range(min(grasps, len(cl))):
            stills[f"grasp{m + 1}"], stills[f"release{m + 1}"] = off + cl[m][0], off + cl[m][1]
    stills["end"] = r["auto_range"][1]
    if r["left_hand"]["frame_most_in_image"] is not None and r["left_hand"]["frames_in_image"] > 0:
        stills["left"] = off + r["left_hand"]["frame_most_in_image"]
    return stills


def work(job):
    take, r, vdir, objects, grasps, cot, walk_up = job
    name = take["recording"]
    L = PicoEpisode(take["episode_dir"], eye="left", use_frames_file=False)
    R = PicoEpisode(take["episode_dir"], eye="right", use_frames_file=False)
    n = L.n_recorded_frames
    stills = still_frames(r, grasps, cot, walk_up)
    want = {}
    for tag, i in stills.items():
        want.setdefault(i, []).append(tag)
    det = {obj: np.full((n, 2, 8), np.nan) for obj, _ in objects}
    cap = cv2.VideoCapture(L.video_path)
    W, i = L.w_native, 0
    while i < n:
        ok, f = cap.read()
        if not ok:
            break
        for e, x0 in ((0, 0), (1, W)):
            half = cv2.resize(f[:, x0:x0 + W], (W // 2, f.shape[0] // 2), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(half, cv2.COLOR_BGR2HSV)
            for obj, colour in objects:
                b = largest_blob(hsv, colour)
                if b is not None:
                    det[obj][i, e] = b
        for tag in want.get(i, []):
            cv2.imwrite(os.path.join(vdir, f"{name}_{tag}_L.png"), f[:, :W])
            cv2.imwrite(os.path.join(vdir, f"{name}_{tag}_R.png"), f[:, W:])
        i += 1
    cap.release()
    n_decoded = i
    out = {"recording": name, "n_decoded": n_decoded, "n_pose": n, "stills": stills}
    for obj, _ in objects:
        out[f"{obj}_triangulated_frames"] = triangulate_track(L, R, det[obj], n, n_decoded,
                                                              os.path.join(vdir, f"{name}_{obj}.npz"))
    return out


def triangulate_track(L, R, det, n, n_decoded, path) -> int:
    KL, KR, cL, cR = L.K_native, R.K_native, L.T_device_camera(), R.T_device_camera()
    P, gap, depth, dv = np.full((n, 3), np.nan), np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for k in range(n_decoded):
        if np.isnan(det[k, 0, 0]) or np.isnan(det[k, 1, 0]):
            continue
        d2w = L.T_world_device(k)
        res = triangulate(*ray(KL, d2w @ cL, det[k, 0, 0], det[k, 0, 1]), *ray(KR, d2w @ cR, det[k, 1, 0], det[k, 1, 1]))
        if res is None:
            continue
        p, g, s = res
        dv[k] = det[k, 0, 1] - det[k, 1, 1]
        if 0.15 < s < 1.3 and g < 0.02:          # in front of the table, the two rays meet
            P[k], gap[k], depth[k] = p, g, s
    np.savez_compressed(path, det=det, P=P, gap=gap, depth=depth, dv=dv)
    return int(np.isfinite(P[:, 0]).sum())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    run, takes, streams = qc.load(a.work, "run.json"), qc.load(a.work, "takes.json"), qc.load(a.work, "streams.json")
    vdir = os.path.join(a.work, "video")
    os.makedirs(vdir, exist_ok=True)
    objects = [(name, colour) for name, colour in qc.task_profile(run["task"])["colour"].values()]
    cot = run["task_cfg"].get("CoTracker", {})
    walk_up = bool(run["task_cfg"]["AriaPhases"].get("walk_up", True))
    jobs = [(t, r, vdir, objects, int(run["grasps"]), cot, walk_up)
            for t, r in zip(takes, streams) if "fatal" not in r and r.get("closures")]
    with Pool(a.jobs) as pool:
        res = pool.map(work, jobs)
    qc.save(a.work, "video.json", {x["recording"]: x for x in res})
    for x in res:
        print(f"{x['recording']}: {x['n_decoded']} of {x['n_pose']} frames decoded, "
              + ", ".join(f"{obj} triangulated in {x[obj + '_triangulated_frames']}" for obj, _ in objects))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
