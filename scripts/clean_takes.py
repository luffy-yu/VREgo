# -*- coding: utf-8 -*-
"""
Cleaned copies of recorded takes: each recording cut to the part the experiments use, every
stream in it cut the same way, the originals left as they are. This is how the released takes
were made from the raw recordings (docs/RECORDING.md: the recording log, takes.csv).

    python scripts/clean_takes.py pico --task cube_tray \
        --takes <takes.csv> --episodes <folder of EgoKit episodes> --out <cleaned folder>

What is kept is what the pipeline reads: the frames scripts/import_egokit_episode.py
--frames auto keeps (task 1: from half a second before the walk-up to a second before the hand
leaves; task 2, without a walk-up: from 1.5 s before the hand first comes into the image), or the
FIRST LAST a takes.csv row names (the quick check's TRIM). The kept takes of
takes.csv are cleaned (status "recorded", the last attempt per layout). A cleaned take is
imported whole: no --frames.

A PICO episode keeps the EgoKit layout, so preprocess.PicoSource, the import and the quick check
read it as they read the original. <out>/<task>/pico/<episode>/:
  headset/cam_stereo.mp4      the kept frames, copied, not re-encoded. A copy can only begin at a
                              keyframe (the recorder writes one every 30 frames), so it begins at
                              the last keyframe before the wearer starts to walk (the rule starts
                              15 frames before that), or, without a walk-up, the last keyframe at
                              or before the rule's first frame. It ends where the rule does
  headset/headset_data.hdf5   the same frames: the head pose of each, the hand joints of those
                              frames, frame indices numbered again from 0; the calibration as it
                              was; timestamps/frame_unix_ms, each frame's wall-clock; the cut in
                              the file's attributes
  headset/mic.m4a             the same span of wall-clock time, copied (cut at AAC frames, 23 ms)
  headset/headset.log         the recorder's track lines for the cut, which PicoSource reads
  headset/headset.source.log  the original log
  metadata.json               the original's, with the new files' hashes and a "cleaning" record
and <out>/<task>/pico/manifest.csv, one line per take.

Time. The recorder stamps the MP4's frames at a nominal 30 fps; its log has the wall-clock of
the first and last frame, about 33.9 ms apart rather than 33.3 (the MP4's clock runs 1.7 %
fast). Every frame's wall-clock is therefore spaced evenly between those two, as
preprocess.PicoSource does, and the audio is cut on that clock from its own start in the log.
Poses belong to frames by index, so they need no clock: frame k of the video, row k of the head
pose, and the hand rows marked k are one instant.

Every cleaned take is checked against its original: frame count; the first and last frames
identical pixel for pixel; head pose and hand joints identical at sampled frames; audio as long
as the video.

Aria takes, in two steps: a plan on the host from takes.csv and the Aria quick check's results
(where each recording is, the offset between its RGB frames and hand results, what to keep), then
the cut in the container, which has projectaria_tools, with the `vrs` tool that
docker/vrs_cli.sh builds:

    python scripts/clean_takes.py aria-plan --task cube_tray --takes <takes.csv> \
        --aria <folder of Aria recordings> --out <cleaned folder> \
        --quickcheck <the Aria quick check's work folders>
    VREGO_GPU=none VREGO_SCRATCH=<folder of Aria recordings> VREGO_OUTPUTS=<cleaned folder> \
        bash docker/run.sh bash -c "bash docker/vrs_cli.sh && python scripts/clean_takes.py aria --task cube_tray --aria /scratch --out /outputs"

<out>/<task>/aria/ then holds what the recordings' folder held, cut:
  <uuid>.vrs                  every stream over the span of the kept RGB frames, half a frame on
                              either side; records copied as they were (images not re-encoded)
  mps_<uuid>_vrs/             MPS's time series (trajectories, online calibration, eye gaze,
                              semidense observations) over the same span on the same clock, with
                              one line more on either side where a look-up at the edge needs a
                              neighbor; hand tracking: the results stamped at the kept frames,
                              result j now RGB frame j in time and in order (the pipeline's own
                              pairing of the original is 1-2 frames late, see the Aria part
                              below); the semidense point map, summaries and health checks as
                              they were
  <uuid>.vrs.json             Aria Studio's file, as it was
  <uuid>.cleaning.json        the cut: source, kept RGB frames and hand results, the time window
and manifest.csv. Checked: the RGB frames' timestamps are the original's and the first and last
images identical; the other sensors lie in the window; closed-loop poses identical at the first,
middle and last frame; one hand result per RGB frame.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

import cv2
import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "server"))
import import_egokit_episode as imp  # noqa: E402
from preprocess.PicoSource import PicoEpisode  # noqa: E402
from takes import kept_takes  # noqa: E402

TRACK = re.compile(r"Track (?P<file>\S+) \[(?P<label>[^\]]*)\]: frames=(?P<n>-?\d+), firstFrameUnixMs=(?P<t0>-?\d+), "
                   r"lastFrameUnixMs=(?P<t1>-?\d+), durationMs=(?P<d>-?\d+)")


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"{' '.join(cmd[:3])} ... failed: {p.stderr.strip()[-400:]}")
    return p.stdout


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def packets(path: str, stream: str):
    """(pts, keyframe) of every packet of a stream, and its time base, in file order."""
    tb = run(["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries", "stream=time_base",
              "-of", "csv=p=0", path]).strip()
    num, den = (int(x) for x in tb.split("/"))
    out = run(["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries", "packet=pts,flags",
               "-of", "csv=p=0", path])
    rows = [line.split(",") for line in out.split() if line]
    return [(int(r[0]), "K" in r[1]) for r in rows], num / den


def log_tracks(text: str) -> dict:
    return {m.group("file"): m for m in TRACK.finditer(text)}


def frames_of(path: str, wanted) -> dict:
    """{index: frame} of a video, decoded in order."""
    want, got = set(wanted), {}
    cap = cv2.VideoCapture(path)
    i = 0
    while want - set(got):
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            got[i] = f
        i += 1
    cap.release()
    return got


def copy_like(dst_group, name, src_ds, data):
    """A dataset with the source's dtype, compression and chunking (as far as the data allows)."""
    kw = {}
    if len(data) and src_ds.chunks:
        kw["chunks"] = tuple(min(c, max(s, 1)) for c, s in zip(src_ds.chunks, data.shape))
        if src_ds.compression:
            kw.update(compression=src_ds.compression, compression_opts=src_ds.compression_opts)
    ds = dst_group.create_dataset(name, data=data.astype(src_ds.dtype), **kw)
    for k, v in src_ds.attrs.items():
        ds.attrs[k] = v
    return ds


def clean_pico(take, src_root: str, out_root: str, walk_up: bool) -> dict:
    src = os.path.join(src_root, take.recording)
    dst = os.path.join(out_root, take.task, "pico", take.recording)
    sh, dh = os.path.join(src, "headset"), os.path.join(dst, "headset")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(dh)

    # ---- what to keep ---------------------------------------------------------------------
    ep = PicoEpisode(src, use_frames_file=False)
    if take.frames == ("auto",):
        first, last, why = imp.auto_range(ep, walk_up)
    else:
        first, last, why = take.frames[0], take.frames[1], "as takes.csv gives it (--frames FIRST LAST)"
    video = os.path.join(sh, "cam_stereo.mp4")
    vpk, vtb = packets(video, "v:0")
    pts = [p for p, _ in vpk]
    if pts != sorted(pts) or len(vpk) != ep.n_video_frames:
        raise RuntimeError("video packets out of display order (B-frames?) or not one per frame: cannot cut by copying")
    # The copy begins at a keyframe: the last one before the wearer starts to walk (a take with a
    # walk-up; the rule's own start is 15 frames earlier), else the last one at or before the
    # rule's first frame. The walk then starts within the copy's first second, as the import
    # expects of a take ("STARTS BEFORE THE WALK-UP" beyond 30 frames).
    walk = re.match(r"walk-up at frames (\d+)\.\.", why)
    anchor = int(walk.group(1)) if walk else first
    first_k = max(i for i, (_, key) in enumerate(vpk) if key and i <= anchor)
    m = last - first_k + 1
    src_log = open(os.path.join(sh, "headset.log"), encoding="utf-8", errors="replace").read()
    tracks = log_tracks(src_log)
    t0_ms = int(tracks["cam_stereo.mp4"].group("t0"))
    n_src = int(tracks["cam_stereo.mp4"].group("n"))
    dt_ms = (int(tracks["cam_stereo.mp4"].group("t1")) - t0_ms) / (n_src - 1)
    unix = t0_ms + dt_ms * np.arange(first_k, last + 1)           # wall-clock of every kept frame

    # ---- video: copied from the keyframe ---------------------------------------------------
    out_video = os.path.join(dh, "cam_stereo.mp4")
    run(["ffmpeg", "-v", "error", "-y", "-ss", f"{pts[first_k] * vtb + 0.0005:.6f}", "-i", video, "-map", "0:v:0",
         "-c", "copy", "-frames:v", str(m), "-avoid_negative_ts", "make_zero", out_video])

    # ---- poses: the same frames ------------------------------------------------------------
    out_h5 = os.path.join(dh, "headset_data.hdf5")
    kept_hand_rows = {}
    with h5py.File(ep.h5_path, "r") as s, h5py.File(out_h5, "w") as d:
        for k, v in s.attrs.items():
            d.attrs[k] = v
        for name in s:
            if name == "transforms":
                continue
            s.copy(s[name], d, name=name)
        st, dtr = s["transforms"], d.create_group("transforms")
        for k, v in st.attrs.items():
            dtr.attrs[k] = v
        for name in st:
            if name.endswith("_frame_index"):
                continue
            idx = st[f"{name}_frame_index"][()].astype(np.int64)
            sel = (idx >= first_k) & (idx <= last)
            copy_like(dtr, name, st[name], st[name][()][sel])
            copy_like(dtr, f"{name}_frame_index", st[f"{name}_frame_index"], idx[sel] - first_k)
            kept_hand_rows[name] = int(sel.sum())
        g = d.create_group("timestamps")
        ts = g.create_dataset("frame_unix_ms", data=unix.astype(np.float64))
        ts.attrs["meaning"] = ("wall-clock of each video frame, spaced evenly between the recorder's first and last frame "
                               "(headset.log); the MP4's own timestamps are a nominal 30 fps")
        d.attrs.update({"cleaned_from": take.recording, "source_frames": ep.n_video_frames,
                        "kept_source_frames": np.array([first_k, last], dtype=np.int64),
                        "rule_first_last": np.array([first, last], dtype=np.int64), "rule": why,
                        "cleaned_by": "scripts/clean_takes.py",
                        "cleaned_at": datetime.datetime.now().isoformat(timespec="seconds")})
    if kept_hand_rows.get("camera") != m:
        raise RuntimeError(f"{kept_hand_rows.get('camera')} head poses for {m} frames")

    # ---- audio: the same wall-clock span ---------------------------------------------------
    audio_start_ms = None
    mic = os.path.join(sh, "mic.m4a")
    if os.path.exists(mic) and "mic.m4a" in tracks:
        a0_ms = int(tracks["mic.m4a"].group("t0"))
        apk, atb = packets(mic, "a:0")
        s_ms, e_ms = unix[0] - a0_ms, t0_ms + dt_ms * (last + 1) - a0_ms
        start = max([p for p, _ in apk if p * atb * 1000 <= s_ms] or [apk[0][0]])
        audio_start_ms = a0_ms + start * atb * 1000
        run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start * atb:.6f}", "-i", mic, "-map", "0:a:0", "-c", "copy",
             "-t", f"{max(e_ms / 1000 - start * atb, 0.05):.6f}", "-avoid_negative_ts", "make_zero",
             os.path.join(dh, "mic.m4a")])

    # ---- logs and metadata -----------------------------------------------------------------
    shutil.copy2(os.path.join(sh, "headset.log"), os.path.join(dh, "headset.source.log"))
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    t_first, t_last = int(round(unix[0])), int(round(unix[-1]))
    lines = ["=" * 80,
             f"Cleaned copy of {take.recording}: video frames {first_k}..{last} of {ep.n_video_frames} "
             f"(the rule keeps {first}..{last}; the copy begins at the keyframe at {first_k}). scripts/clean_takes.py, {stamp}",
             "The original log is headset.source.log.",
             "=" * 80]
    burn = re.search(r"^.*hand overlay burn-in:.*$", src_log, re.M)
    if burn:
        lines.append(burn.group(0))
    lines.append(f"[{stamp}] [INFO] [J/RecordingSession] Track cam_stereo.mp4 [{tracks['cam_stereo.mp4'].group('label')}]: "
                 f"frames={m}, firstFrameUnixMs={t_first}, lastFrameUnixMs={t_last}, durationMs={t_last - t_first}")
    if audio_start_ms is not None:
        lines.append(f"[{stamp}] [INFO] [J/RecordingSession] Track mic.m4a [{tracks['mic.m4a'].group('label')}]: frames=0, "
                     f"firstFrameUnixMs={int(round(audio_start_ms))}, lastFrameUnixMs=-1, durationMs=-1")
    if "headset_data.hdf5" in tracks:
        lines.append(f"[{stamp}] [INFO] [J/RecordingSession] Track headset_data.hdf5 [{tracks['headset_data.hdf5'].group('label')}]: "
                     f"frames={m}, firstFrameUnixMs={t_first}, lastFrameUnixMs={t_last}, durationMs={t_last - t_first}")
    with open(os.path.join(dh, "headset.log"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")

    meta = json.load(open(os.path.join(src, "metadata.json"), encoding="utf-8"))
    meta.setdefault("hashes", {})["files"] = {n: "sha256:" + sha256(os.path.join(dh, n)) for n in sorted(os.listdir(dh))}
    meta["cleaning"] = {"source_episode": take.recording, "task": take.task, "layout": take.layout, "attempt": take.attempt,
                        "source_video_frames": ep.n_video_frames, "kept_source_frames": [first_k, last],
                        "rule_first_last": [first, last], "rule": why, "frames": m,
                        "first_frame_unix_ms": float(unix[0]), "last_frame_unix_ms": float(unix[-1]),
                        "frame_interval_ms": dt_ms, "audio_start_unix_ms": audio_start_ms,
                        "hand_rows": {k: v for k, v in kept_hand_rows.items() if k != "camera" and v},
                        "cleaned_by": "scripts/clean_takes.py",
                        "cleaned_at": datetime.datetime.now().isoformat(timespec="seconds")}
    with open(os.path.join(dst, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)

    # ---- check against the original ------------------------------------------------------------
    check = verify_pico(src, dst, first_k, last, m, dt_ms)
    return {"layout": take.layout, "attempt": take.attempt, "recording": take.recording, "source_frames": ep.n_video_frames,
            "rule_first": first, "kept_first": first_k, "kept_last": last, "frames": m,
            "seconds": round(m * dt_ms / 1000, 2), "source_seconds": round(ep.n_video_frames * dt_ms / 1000, 2),
            "first_frame_unix_ms": round(float(unix[0]), 1), "audio_start_unix_ms": None if audio_start_ms is None else
            round(audio_start_ms, 1), "why": why, **check}


def verify_pico(src: str, dst: str, first_k: int, last: int, m: int, dt_ms: float) -> dict:
    out_video = os.path.join(dst, "headset", "cam_stereo.mp4")
    n_out = int(run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                     "stream=nb_read_packets", "-of", "csv=p=0", out_video]).strip())
    if n_out != m:
        raise RuntimeError(f"cleaned video has {n_out} frames, {m} expected")
    a = frames_of(os.path.join(src, "headset", "cam_stereo.mp4"), [first_k, last])
    b = frames_of(out_video, [0, m - 1])
    if not (np.array_equal(a[first_k], b[0]) and np.array_equal(a[last], b[m - 1])):
        raise RuntimeError("first or last frame differs from the original")
    es, ed = PicoEpisode(src, use_frames_file=False), PicoEpisode(dst, use_frames_file=False)
    if ed.n_frames != m:
        raise RuntimeError(f"PicoEpisode reads {ed.n_frames} frames, {m} expected")
    worst_pose, worst_joint, hand_frames = 0.0, 0.0, 0
    for k in np.unique(np.linspace(0, m - 1, 25).astype(int)):
        worst_pose = max(worst_pose, float(np.abs(es.T_world_device(first_k + k) - ed.T_world_device(k)).max()))
        for side in ("left", "right"):
            hs, hd = es.hand(side, first_k + k), ed.hand(side, k)
            if (hs is None) != (hd is None):
                raise RuntimeError(f"{side} hand tracked in one and not the other at cleaned frame {k}")
            if hs is not None:
                hand_frames += 1
                worst_joint = max(worst_joint, float(np.abs(hs.joints_world - hd.joints_world).max()))
    if worst_pose > 0 or worst_joint > 0:
        raise RuntimeError(f"poses differ from the original: head {worst_pose}, joints {worst_joint}")
    _, dt_ns = ed.first_ts_ns, ed.frame_dt_ns
    out = {"check": "ok", "frame_interval_ms_read_back": round(dt_ns / 1e6, 3)}
    mic = os.path.join(dst, "headset", "mic.m4a")
    if os.path.exists(mic):
        dur = float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", mic]).strip())
        out["audio_minus_video_s"] = round(dur - m * dt_ms / 1000, 3)
        if abs(out["audio_minus_video_s"]) > 0.1:
            raise RuntimeError(f"audio {dur:.3f} s against video {m * dt_ms / 1000:.3f} s")
    return out


# ==== Aria ============================================================================================
# An Aria take is its VRS recording with MPS's output beside it (mps_<uuid>_vrs/). What is kept is
# given in the pipeline's numbering, the hand tracking results from 0, and the pipeline pairs result
# j with RGB frame n_rgb - n_hands + j (Preprocess.init_preprocess, AriaHands zips them in order).
# The kept RGB frames are the ones the pipeline reads, offset plus range. The hand results kept are
# those stamped at those frames: MPS stamps each at a SLAM frame, within 0.3 ms of an RGB frame, but
# its results stop one or two frames before the recording does, so the pipeline's offset pairs each
# with an RGB frame 33-67 ms later than its own. Cut by timestamp, result j of a cleaned take is RGB
# frame j in time as well as in order, and the pipeline's offset there is 0. The VRS is copied by the
# `vrs` tool over the kept frames' span, every stream, records as they were; MPS's files are cut on
# the same clock. The cut is planned on the host from the quick check's results (aria-plan) and made
# in the container, which has projectaria_tools (aria).

VRS_TOOL = "/root/.cache/egokit_vrs"                    # docker/vrs_cli.sh
TS_COLUMNS = ("tracking_timestamp_us", "frame_tracking_timestamp_us")


def aria_plan(a) -> int:
    """Write <out>/<task>/aria/plan.json: per kept take, where it is and what to keep."""
    takes = kept_takes(a.takes, tasks=[a.task], devices=["aria"], layouts=a.layouts)
    qc = {}
    for d in a.quickcheck:                                 # later directories win
        for p in glob.glob(os.path.join(d, "aria", "*.json")):
            qc[os.path.splitext(os.path.basename(p))[0]] = json.load(open(p))
    plan = []
    for t in takes:
        uuid = t.recording[:-4]
        found = glob.glob(os.path.join(a.aria, "*", t.recording))
        if not found:
            raise SystemExit(f"{t.recording} is not under {a.aria}/*/")
        if uuid not in qc:
            raise SystemExit(f"no quick-check result for {uuid} in {a.quickcheck}")
        q = qc[uuid]
        if t.frames == ("auto",):
            first, last, why = q["auto_range"][0], q["auto_range"][1], q["auto_why"]
        else:
            first, last, why = t.frames[0], t.frames[1], "as takes.csv gives it (--frames FIRST LAST)"
        plan.append({"task": t.task, "layout": t.layout, "attempt": t.attempt, "recording": t.recording,
                     "folder": os.path.basename(os.path.dirname(found[0])), "rgb_frames": q["rgb_frames"],
                     "hand_results": q["hand_results"], "start_idx": q["start_idx"], "first": first, "last": last, "why": why})
    out = os.path.join(a.out, a.task, "aria")
    os.makedirs(out, exist_ok=True)
    json.dump(plan, open(os.path.join(out, "plan.json"), "w"), indent=1)
    print(f"{len(plan)} Aria takes planned: {os.path.join(out, 'plan.json')}")
    return 0


def _open(path, mode):
    import gzip
    return gzip.open(path, mode + "t", newline="") if path.endswith(".gz") else open(path, mode, newline="")


def cut_rows(src: str, dst: str, lo_us: int, hi_us: int, bracket: bool) -> tuple:
    """Copy the lines of a CSV(.gz) or JSONL time series whose timestamp lies in [lo_us, hi_us],
    unchanged, plus with `bracket` the last line before and the first after, so that a look-up at
    either end still has a neighbor. -> (lines kept, lines in all)."""
    with _open(src, "r") as f:
        lines = f.read().splitlines()
    if src.endswith(".jsonl"):
        header, body = [], lines
        ts = [int(json.loads(x)["tracking_timestamp_us"]) for x in body]
    else:
        header, body = lines[:1], lines[1:]
        col = next(i for i, c in enumerate(lines[0].split(",")) if c in TS_COLUMNS)
        ts = [int(x.split(",", col + 1)[col]) for x in body]
    ts = np.asarray(ts, dtype=np.int64)
    keep = (ts >= lo_us) & (ts <= hi_us)
    if bracket:
        before, after = np.where(ts < lo_us)[0], np.where(ts > hi_us)[0]
        if len(before):
            keep[before[np.argmax(ts[before])]] = True
        if len(after):
            keep[after[np.argmin(ts[after])]] = True
    with _open(dst, "w") as f:
        f.write("\n".join(header + [x for x, k in zip(body, keep) if k]) + "\n")
    return int(keep.sum()), len(body)


def clean_aria(item: dict, aria_root: str, out_root: str) -> dict:
    from projectaria_tools.core import data_provider, mps
    from projectaria_tools.core.sensor_data import TimeDomain

    uuid = item["recording"][:-4]
    base = os.path.join(aria_root, item["folder"])
    src_vrs, src_mps = os.path.join(base, item["recording"]), os.path.join(base, f"mps_{uuid}_vrs")
    out = os.path.join(out_root, item["task"], "aria")
    dst_vrs, dst_mps = os.path.join(out, item["recording"]), os.path.join(out, f"mps_{uuid}_vrs")
    for p in (dst_vrs, dst_mps, os.path.join(out, f"{uuid}.cleaning.json")):
        if os.path.isdir(p):
            shutil.rmtree(p)
        elif os.path.exists(p):
            os.remove(p)

    # ---- the kept RGB frames and their span of time ------------------------------------------
    vp = data_provider.create_vrs_data_provider(src_vrs)
    sid = vp.get_stream_id_from_label("camera-rgb")
    dev = np.asarray(vp.get_timestamps_ns(sid, TimeDomain.DEVICE_TIME), dtype=np.int64)
    rec = np.asarray(vp.get_timestamps_ns(sid, TimeDomain.RECORD_TIME), dtype=np.int64)
    hand_csv = os.path.join(src_mps, "hand_tracking", "hand_tracking_results.csv")
    n_hands = sum(1 for _ in open(hand_csv)) - 1
    start_idx = len(dev) - n_hands
    if (len(dev), n_hands, start_idx) != (item["rgb_frames"], item["hand_results"], item["start_idx"]):
        raise RuntimeError(f"{len(dev)} RGB frames and {n_hands} hand results here, the plan says "
                           f"{item['rgb_frames']} and {item['hand_results']}")
    first, last = item["first"], item["last"]
    a, b = start_idx + first, start_idx + last
    half = int(np.median(np.diff(dev))) // 2               # the next frame is a whole period away
    # the hand results stamped at the kept RGB frames (MPS's own clock, within 2 ms)
    with open(hand_csv, newline="") as f:
        hand_lines = f.read().splitlines()
    col = hand_lines[0].split(",").index("tracking_timestamp_us")
    hand_ns = np.array([int(x.split(",", col + 1)[col]) for x in hand_lines[1:]], dtype=np.int64) * 1000
    near = np.searchsorted(hand_ns, dev[a:b + 1])
    near = np.where((near > 0) & ((near == len(hand_ns)) | (np.abs(hand_ns[np.minimum(near, len(hand_ns) - 1)] - dev[a:b + 1])
                                                            > np.abs(hand_ns[np.maximum(near - 1, 0)] - dev[a:b + 1]))), near - 1, near)
    gap = np.abs(hand_ns[near] - dev[a:b + 1])
    if gap.max() > 2_000_000:
        raise RuntimeError(f"no hand result within 2 ms of every kept RGB frame (worst {gap.max() / 1e6:.1f} ms)")
    if np.any(np.diff(near) <= 0):
        raise RuntimeError("two kept RGB frames share a hand result")
    h0, h1 = int(near[0]), int(near[-1])
    # MPS has a result for every SLAM frame; where the device dropped RGB frames there is no image
    # for it, and it is left out, so that result j stays RGB frame j (take 019: two frames)
    no_image = sorted(set(range(h0, h1 + 1)) - set(near.tolist()))
    rgb_gaps = int(np.sum(np.diff(dev[a:b + 1]) > 1.5 * 2 * half))
    rec_lo, rec_hi = (rec[a] - half) / 1e9, (rec[b] + half) / 1e9
    dev_lo, dev_hi = int(dev[a] - half), int(dev[b] + half)

    # ---- VRS: every stream over that span, records copied as they were ------------------------
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(VRS_TOOL, "lib"))
    p = subprocess.run([os.path.join(VRS_TOOL, "vrs"), "copy", src_vrs, "--to", dst_vrs, "--range", f"{rec_lo:.9f}",
                        f"{rec_hi:.9f}", "--no-progress", "--mt", "4"], capture_output=True, text=True, env=env)
    if p.returncode:
        raise RuntimeError(f"vrs copy failed: {(p.stderr or p.stdout).strip()[-400:]}")
    if os.path.exists(src_vrs + ".json"):
        shutil.copy2(src_vrs + ".json", dst_vrs + ".json")

    # ---- MPS: the same span on the same clock ------------------------------------------------
    lo_us, hi_us = dev_lo // 1000, -(-dev_hi // 1000)
    cuts = {}
    for d, _, files in os.walk(src_mps):
        for name in files:
            s = os.path.join(d, name)
            rel = os.path.relpath(s, src_mps)
            t = os.path.join(dst_mps, rel)
            os.makedirs(os.path.dirname(t), exist_ok=True)
            if rel.replace("\\", "/") == "hand_tracking/hand_tracking_results.csv":
                with open(t, "w", newline="") as f:          # result j is kept RGB frame j, j from 0
                    f.write("\n".join([hand_lines[0]] + [hand_lines[1 + i] for i in near]) + "\n")
                cuts[rel] = [len(near), n_hands]
            elif name.endswith((".csv", ".csv.gz", ".jsonl")) and name != "semidense_points.csv.gz":
                cuts[rel] = list(cut_rows(s, t, lo_us, hi_us, bracket=name != "semidense_observations.csv.gz"))
            else:                                            # summaries, health checks, the point map
                shutil.copy2(s, t)
                cuts[rel] = "copied"

    record = {"source_recording": item["recording"], "source_folder": item["folder"], "task": item["task"],
              "layout": item["layout"], "attempt": item["attempt"], "source_rgb_frames": int(len(dev)),
              "source_hand_results": n_hands, "pipeline_hand_offset": int(start_idx),
              "rule_hand_results": [first, last], "kept_rgb_frames": [int(a), int(b)], "kept_hand_results": [h0, h1],
              "rgb_frames_dropped_by_the_device": rgb_gaps, "hand_results_without_an_image": no_image,
              "hand_offset_by_time": int(a - h0), "pipeline_pairing_late_frames": int(start_idx - (a - h0)),
              "rule": item["why"],
              "frames": int(b - a + 1), "first_frame_device_ns": int(dev[a]), "last_frame_device_ns": int(dev[b]),
              "window_device_ns": [dev_lo, dev_hi], "window_record_s": [rec_lo, rec_hi], "mps_lines_kept": cuts,
              "cleaned_by": "scripts/clean_takes.py", "vrs_tool": open(os.path.join(VRS_TOOL, "TAG")).read().strip(),
              "cleaned_at": datetime.datetime.now().isoformat(timespec="seconds")}
    json.dump(record, open(os.path.join(out, f"{uuid}.cleaning.json"), "w"), indent=1)

    check = verify_aria(vp, sid, dev, a, b, src_mps, dst_vrs, dst_mps, rec_lo, rec_hi)
    return {"layout": item["layout"], "attempt": item["attempt"], "recording": item["recording"], "folder": item["folder"],
            "source_rgb_frames": int(len(dev)), "pipeline_hand_offset": int(start_idx),
            "hand_offset_by_time": int(a - h0), "rgb_gaps": rgb_gaps, "hand_results_left_out": len(no_image),
            "rule_first": first, "rule_last": last,
            "kept_rgb_first": int(a), "kept_rgb_last": int(b), "frames": int(b - a + 1),
            "seconds": round((dev[b] - dev[a]) / 1e9 + 2 * half / 1e9, 2),
            "source_seconds": round((dev[-1] - dev[0]) / 1e9, 2),
            "source_gb": round(os.path.getsize(src_vrs) / 1e9, 3), "cleaned_gb": round(os.path.getsize(dst_vrs) / 1e9, 3),
            "why": item["why"], **check}


def verify_aria(vp, sid, dev, a, b, src_mps, dst_vrs, dst_mps, rec_lo, rec_hi) -> dict:
    from projectaria_tools.core import data_provider, mps
    from projectaria_tools.core.sensor_data import TimeDomain

    vq = data_provider.create_vrs_data_provider(dst_vrs)
    if vq is None or vq.get_device_calibration() is None:
        raise RuntimeError("the cleaned VRS does not open as an Aria recording with its calibration")
    sq = vq.get_stream_id_from_label("camera-rgb")
    got = np.asarray(vq.get_timestamps_ns(sq, TimeDomain.DEVICE_TIME), dtype=np.int64)
    if not np.array_equal(got, dev[a:b + 1]):
        raise RuntimeError(f"cleaned RGB frames: {len(got)}, {b - a + 1} expected, or their timestamps differ")
    for i, j in ((a, 0), (b, b - a)):
        x = vp.get_image_data_by_index(sid, i)[0].to_numpy_array()
        y = vq.get_image_data_by_index(sq, j)[0].to_numpy_array()
        if not np.array_equal(x, y):
            raise RuntimeError(f"RGB frame {i} differs from the original")
    streams = {}
    for label in ("camera-slam-left", "camera-slam-right", "camera-et", "imu-left", "imu-right", "mic", "baro", "mag0"):
        try:
            s = vq.get_stream_id_from_label(label)
        except Exception:                                   # noqa: BLE001  not every recording has every sensor
            continue
        if s is None:
            continue
        # the cut is made on record time: a sensor's own device time can lie a little outside it
        # (a microphone record holds a block of samples stamped at its start)
        ts = np.asarray(vq.get_timestamps_ns(s, TimeDomain.RECORD_TIME), dtype=np.int64)
        streams[label] = int(len(ts))
        if len(ts) and (ts.min() <= rec_lo * 1e9 - 1000 or ts.max() > rec_hi * 1e9 + 1000):
            raise RuntimeError(f"{label} has records outside the window")
    prov = lambda d: mps.MpsDataProvider(mps.MpsDataPathsProvider(d).get_data_paths())  # noqa: E731
    ms, md = prov(src_mps), prov(dst_mps)
    worst = 0.0
    for t in (int(dev[a]), int(dev[(a + b) // 2]), int(dev[b])):
        ps, pd = ms.get_closed_loop_pose(t), md.get_closed_loop_pose(t)
        if pd is None:
            raise RuntimeError(f"no closed-loop pose at {t} in the cleaned MPS")
        worst = max(worst, float(np.abs(ps.transform_world_device.to_matrix() - pd.transform_world_device.to_matrix()).max()))
    if worst > 1e-9:
        raise RuntimeError(f"closed-loop poses differ from the original by {worst}")
    hands = mps.hand_tracking.read_hand_tracking_results(os.path.join(dst_mps, "hand_tracking", "hand_tracking_results.csv"))
    if len(hands) != b - a + 1:
        raise RuntimeError(f"{len(hands)} hand results for {b - a + 1} RGB frames")
    gap_ms = float(np.max(np.abs(np.array([h.tracking_timestamp.total_seconds() * 1e9 for h in hands]) - dev[a:b + 1]))) / 1e6
    if gap_ms > 2.0:
        raise RuntimeError(f"hand result j is up to {gap_ms:.1f} ms from RGB frame j")
    return {"check": "ok", "rgb_frames_equal": True, "streams": streams, "hand_vs_rgb_max_ms": round(gap_ms, 2)}


def aria_clean(a) -> int:
    plan = json.load(open(os.path.join(a.out, a.task, "aria", "plan.json")))
    if a.layouts is not None:
        plan = [p for p in plan if p["layout"] in a.layouts]
    rows, failed = [], []
    for item in plan:
        try:
            r = clean_aria(item, a.aria, a.out)
            rows.append(r)
            print(f"{item['layout']:03d} {item['recording']}: RGB {r['kept_rgb_first']}..{r['kept_rgb_last']} of "
                  f"{r['source_rgb_frames']} ({r['frames']} frames, {r['seconds']:.1f} of {r['source_seconds']:.1f} s), "
                  f"{r['cleaned_gb']:.2f} of {r['source_gb']:.2f} GB; hand offset {r['hand_offset_by_time']} by time "
                  f"(pipeline {r['pipeline_hand_offset']}), hands vs RGB {r['hand_vs_rgb_max_ms']} ms: {r['check']}",
                  flush=True)
        except Exception as e:                                        # noqa: BLE001  report it, go on
            failed.append(item)
            print(f"{item['layout']:03d} {item['recording']}: FAILED: {e}", flush=True)
    write_manifest(os.path.join(a.out, a.task, "aria", "manifest.csv"), rows)
    kept, total = sum(r["seconds"] for r in rows), sum(r["source_seconds"] for r in rows)
    print(f"{len(rows)} cleaned, {len(failed)} failed; {kept / 60:.1f} of {total / 60:.1f} min kept")
    return 1 if failed else 0


def write_manifest(path: str, rows: list) -> None:
    """One line per take, merged into what the manifest already has."""
    old = {}
    if os.path.exists(path):
        old = {r["recording"]: r for r in csv.DictReader(open(path, newline=""))}
    for r in rows:
        old[r["recording"]] = r
    keys = list(rows[0].keys()) if rows else []
    if keys:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for r in sorted(old.values(), key=lambda r: int(r["layout"])):
                w.writerow(r)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["pico", "aria-plan", "aria"])
    ap.add_argument("--task", required=True)
    ap.add_argument("--takes", help="the recording log, takes.csv (pico, aria-plan)")
    ap.add_argument("--episodes", help="pico: where the PICO episodes are")
    ap.add_argument("--aria", help="aria-plan, aria: the folder whose subfolders hold the Aria recordings")
    ap.add_argument("--quickcheck", nargs="*", default=[],
                    help="aria-plan: the Aria quick check's work directories; a later one wins for a recording in two")
    ap.add_argument("--out", required=True, help="root of the cleaned takes")
    ap.add_argument("--layouts", type=int, nargs="*", default=None, help="only these layouts")
    a = ap.parse_args()
    if a.what == "aria-plan":
        return aria_plan(a)
    if a.what == "aria":
        return aria_clean(a)
    if not (a.takes and a.episodes):
        ap.error("pico needs --takes and --episodes")
    walk_up = imp.task_walk_up(a.task)
    takes = kept_takes(a.takes, tasks=[a.task], devices=["pico"], layouts=a.layouts)
    if not takes:
        ap.error("no kept takes selected")
    rows, failed = [], []
    for t in takes:
        try:
            r = clean_pico(t, a.episodes, a.out, walk_up)
            rows.append(r)
            print(f"{t.layout:03d} {t.recording}: kept {r['kept_first']}..{r['kept_last']} of {r['source_frames']} "
                  f"({r['frames']} frames, {r['seconds']:.1f} of {r['source_seconds']:.1f} s; rule first {r['rule_first']}), "
                  f"audio {r.get('audio_minus_video_s', 0):+.3f} s against the video: {r['check']}", flush=True)
        except Exception as e:                                        # noqa: BLE001  report it, go on
            failed.append(t)
            print(f"{t.layout:03d} {t.recording}: FAILED: {e}", flush=True)
    path = os.path.join(a.out, a.task, "pico", "manifest.csv")
    write_manifest(path, rows)
    kept = sum(r["seconds"] for r in rows)
    total = sum(r["source_seconds"] for r in rows)
    print(f"{len(rows)} cleaned, {len(failed)} failed; {kept / 60:.1f} of {total / 60:.1f} min kept; manifest {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
