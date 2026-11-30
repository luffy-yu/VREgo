# -*- coding: utf-8 -*-
"""
The release version of the cleaned takes: only what the experiments read, in the same layout,
so that the imports and scripts/run_experiments.py read it as they read the cleaned takes. This
is how the released dataset was made. The cleaned takes (scripts/clean_takes.py) are left as
they are.

    VREGO_GPU=none VREGO_SCRATCH=<cleaned folder> VREGO_OUTPUTS=<release folder> \
        bash docker/run.sh python scripts/release_takes.py --cleaned /scratch --out /outputs

It runs in the container, which has projectaria_tools, with the `vrs` tool that
docker/vrs_cli.sh builds into the cache volume.

A release take holds:
  <task>/pico/<episode>/headset/
    cam_stereo.mp4            as cleaned
    headset_data.hdf5         camera0/ and camera1/ (calibration), transforms/ (head pose, hand
                              joints, their frame indices), with their attributes
    headset.log               two lines: the recorder's "hand overlay burn-in: OFF", by which the
                              import knows the video has no hand skeleton drawn into it, and the
                              video's track line (frame count, wall-clock of the first and last
                              frame), by which preprocess.PicoSource spaces the frames
  <task>/aria/
    <uuid>.vrs                the RGB stream, its records as cleaned; the file's and the stream's
                              tags as cleaned, but with the serial numbers (glasses and sensors),
                              Meta's device ID and the session ID blank
    mps_<uuid>_vrs/slam/closed_loop_trajectory.csv          as cleaned
    mps_<uuid>_vrs/slam/online_calibration.jsonl            as cleaned, serial numbers blank
    mps_<uuid>_vrs/hand_tracking/hand_tracking_results.csv  as cleaned
  <task>/<device>/manifest.csv  one line per take: layout, attempt, recording, frames, seconds, and
                              the cut as scripts/takes.py --cleaned checks it against takes.csv
                              (rule_first, kept_last or rule_last, why, check)
  layouts/<task>.csv          the layout sheets (cfg/layouts/), where each layout puts the objects

Left out of the cleaned takes:
  PICO: mic.m4a, headset.source.log, metadata.json (its device id is the headset's Android ID),
        timestamps/ and the cut's attributes in the HDF5
  Aria: the SLAM and eye-tracking cameras, the microphone, IMUs, barometer, magnetometer,
        time-sync and attention streams; the open-loop trajectory, semidense points and
        observations, eye gaze, MPS summaries and health checks; <uuid>.vrs.json and
        <uuid>.cleaning.json
  the manifests' other columns, plan.json and clean_run.log

Each release take is checked against its cleaned copy through the readers the pipeline uses:
  PICO: preprocess.PicoSource.PicoEpisode for both eyes gives the same calibration, head poses,
        hand joints, frame count and frame times; the video is the same file
  Aria: projectaria_tools gives the same RGB timestamps, the same images (every 10th frame and
        the last), the same RGB calibration and devignetting mask, the same corrected RGB
        timestamps and closed-loop poses at every frame; the hand results are the same file;
        no serial number or device ID is left in the tags or the online calibration
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

VRS_DIR = "/root/.cache/egokit_vrs"
VRS_ENV = dict(os.environ, LD_LIBRARY_PATH=os.path.join(VRS_DIR, "lib"))
RGB = "214-1"
MASKS = os.path.join(REPO, "preprocess", "aria_devignetting_masks")
PICO_GROUPS = ("camera0", "camera1", "transforms")
MPS_FILES = (os.path.join("slam", "closed_loop_trajectory.csv"), os.path.join("slam", "online_calibration.jsonl"),
             os.path.join("hand_tracking", "hand_tracking_results.csv"))
# a release manifest's columns: what scripts/takes.py reads, and the take's length
MANIFEST = {"pico": ["layout", "attempt", "recording", "frames", "seconds", "rule_first", "kept_last", "why", "check"],
            "aria": ["layout", "attempt", "recording", "frames", "seconds", "rule_first", "rule_last", "why", "check"]}
TRACK = re.compile(r"Track cam_stereo\.mp4 .*?frames=\d+, firstFrameUnixMs=\d+, lastFrameUnixMs=\d+, durationMs=-?\d+")
OVERLAY = re.compile(r"hand overlay burn-in: .*")         # scripts/import_egokit_episode.py OVERLAY_LOG_KEY
SERIAL = re.compile(r'"(Serial|SerialNumber)":"[^"]*"')
ANSI = re.compile(r"\x1b\[[0-9;]*m")
HEADER = re.compile(r"^\d+ .*\[(\d+-\d+)\] records\.")
TAG = re.compile(r"^  Tag: (.+?) = ?(.*)$")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def vrs_tags(path: str):
    """(file tags, {stream id: tags}) as the vrs tool prints them."""
    out = subprocess.run([os.path.join(VRS_DIR, "vrs"), path], capture_output=True, text=True, env=VRS_ENV).stdout
    files, streams, cur = {}, {}, None
    for line in out.splitlines():
        line = ANSI.sub("", line)
        m = HEADER.match(line)
        if m:
            cur = m.group(1)
            streams[cur] = {}
            continue
        m = TAG.match(line)
        if m:
            (files if cur is None else streams[cur])[m.group(1)] = m.group(2)
    return files, streams


def blank_serials(text: str) -> str:
    return SERIAL.sub(lambda m: f'"{m.group(1)}":""', text)


def replace(src: str, dst: str, tries: int = 20) -> None:
    """os.replace, tried again for a while: in a Windows folder mounted into the container, what
    was just written can be held for a moment (a virus scan), and the rename is then refused."""
    for i in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(1.0)


# ---- PICO ----------------------------------------------------------------------------------
def release_pico(src: str, dst: str) -> None:
    tmp = dst + ".part"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.join(tmp, "headset"))
    shutil.copyfile(os.path.join(src, "headset", "cam_stereo.mp4"), os.path.join(tmp, "headset", "cam_stereo.mp4"))
    with h5py.File(os.path.join(src, "headset", "headset_data.hdf5"), "r") as s, \
            h5py.File(os.path.join(tmp, "headset", "headset_data.hdf5"), "w") as d:
        other = sorted(set(s) - set(PICO_GROUPS) - {"timestamps"})
        if other:
            raise RuntimeError(f"unexpected groups in the HDF5: {other}")
        for g in PICO_GROUPS:
            s.copy(s[g], d, name=g)                 # datasets with their attributes; not the file's
    with open(os.path.join(src, "headset", "headset.log"), encoding="utf-8") as f:
        text = f.read()
    lines = [p.search(text) for p in (OVERLAY, TRACK)]
    if not all(lines):
        raise RuntimeError("headset.log has no burn-in line or no cam_stereo.mp4 track line")
    with open(os.path.join(tmp, "headset", "headset.log"), "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(m.group(0).strip() + "\n" for m in lines))
    shutil.rmtree(dst, ignore_errors=True)                 # --force: a directory is not renamed over another
    replace(tmp, dst)


def verify_pico(src: str, dst: str) -> list:
    from preprocess.PicoSource import PicoEpisode
    problems = []
    if sha256(os.path.join(src, "headset", "cam_stereo.mp4")) != sha256(os.path.join(dst, "headset", "cam_stereo.mp4")):
        problems.append("the video differs")
    logs = []
    for d in (src, dst):
        with open(os.path.join(d, "headset", "headset.log"), encoding="utf-8") as f:
            m = OVERLAY.search(f.read())
        logs.append(m.group(0).strip() if m else None)
    if logs[0] != logs[1] or not (logs[1] or "").split(":", 1)[-1].strip().upper().startswith("OFF"):
        problems.append(f"burn-in line {logs[1]!r}, cleaned {logs[0]!r}")
    for eye in ("left", "right"):
        a, b = PicoEpisode(src, eye=eye), PicoEpisode(dst, eye=eye)
        for k in ("K_native", "T_head_cam", "_head"):
            if not np.array_equal(getattr(a, k), getattr(b, k)):
                problems.append(f"{eye}: {k} differs")
        for side in ("left", "right"):
            for i, what in enumerate(("joint positions", "frame indices")):
                if not np.array_equal(a._hands_raw[side][i], b._hands_raw[side][i]):
                    problems.append(f"{eye}: {side} hand {what} differ")
        for k in ("extrinsic_note", "n_frames", "n_video_frames", "first_ts_ns", "frame_dt_ns", "fps_container"):
            if getattr(a, k) != getattr(b, k):
                problems.append(f"{eye}: {k} {getattr(a, k)} != {getattr(b, k)}")
    return problems


# ---- Aria ----------------------------------------------------------------------------------
def release_aria(src_dir: str, uuid: str, dst_dir: str) -> None:
    src_vrs, src_mps = os.path.join(src_dir, f"{uuid}.vrs"), os.path.join(src_dir, f"mps_{uuid}_vrs")
    dst_vrs, dst_mps = os.path.join(dst_dir, f"{uuid}.vrs"), os.path.join(dst_dir, f"mps_{uuid}_vrs")
    tags, _ = vrs_tags(src_vrs)
    if "calib_json" not in tags or "metadata" not in tags:
        raise RuntimeError("the VRS has no calib_json or metadata tag")
    metadata = re.sub(r'"device_id":"[^"]*"', '"device_id":""', tags["metadata"])
    part_vrs, part_mps = dst_vrs + ".part", dst_mps + ".part"
    for p in (part_vrs,):
        if os.path.exists(p):
            os.remove(p)
    shutil.rmtree(part_mps, ignore_errors=True)
    cmd = [os.path.join(VRS_DIR, "vrs"), "copy", src_vrs, "--to", part_vrs, "+", RGB,
           "--file-tag", "calib_json", blank_serials(tags["calib_json"]),
           "--file-tag", "metadata", metadata,
           "--file-tag", "device_serial", "", "--file-tag", "session_id", "",
           "--stream-tag", RGB, "device_serial", "", "--stream-tag", RGB, "session_id", "",   # the full stream id
           "--no-progress", "--mt", "4"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=VRS_ENV)
    if r.returncode != 0 or not os.path.exists(part_vrs):
        raise RuntimeError(f"vrs copy failed: {(r.stderr or r.stdout)[-800:]}")
    for rel in MPS_FILES:
        os.makedirs(os.path.dirname(os.path.join(part_mps, rel)), exist_ok=True)
        if rel.endswith("online_calibration.jsonl"):
            with open(os.path.join(src_mps, rel), encoding="utf-8") as f:
                text = f.read()
            with open(os.path.join(part_mps, rel), "w", encoding="utf-8", newline="") as f:
                f.write(blank_serials(text))
        else:
            shutil.copyfile(os.path.join(src_mps, rel), os.path.join(part_mps, rel))
    shutil.rmtree(dst_mps, ignore_errors=True)
    replace(part_mps, dst_mps)
    replace(part_vrs, dst_vrs)


def verify_aria(src_dir: str, uuid: str, dst_dir: str) -> list:
    from projectaria_tools.core import data_provider
    from projectaria_tools.core.mps import MpsDataPathsProvider, MpsDataProvider
    from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions
    problems = []
    a = data_provider.create_vrs_data_provider(os.path.join(src_dir, f"{uuid}.vrs"))
    b = data_provider.create_vrs_data_provider(os.path.join(dst_dir, f"{uuid}.vrs"))
    if [str(s) for s in b.get_all_streams()] != [RGB]:
        problems.append(f"streams {[str(s) for s in b.get_all_streams()]}, not only {RGB}")
    sa, sb = a.get_stream_id_from_label("camera-rgb"), b.get_stream_id_from_label("camera-rgb")
    ta = np.asarray(a.get_timestamps_ns(sa, TimeDomain.DEVICE_TIME), dtype=np.int64)
    tb = np.asarray(b.get_timestamps_ns(sb, TimeDomain.DEVICE_TIME), dtype=np.int64)
    if not np.array_equal(ta, tb):
        problems.append(f"RGB timestamps differ ({len(ta)} vs {len(tb)})")
    for i in sorted(set(range(0, len(ta), 10)) | {len(ta) - 1}):
        if not np.array_equal(a.get_image_data_by_index(sa, i)[0].to_numpy_array(),
                              b.get_image_data_by_index(sb, i)[0].to_numpy_array()):
            problems.append(f"RGB image {i} differs")
            break
    ca, cb = a.get_device_calibration(), b.get_device_calibration()
    ra, rb = ca.get_camera_calib("camera-rgb"), cb.get_camera_calib("camera-rgb")
    for what, fa, fb in (("projection", ra.get_projection_params(), rb.get_projection_params()),
                         ("image size", ra.get_image_size(), rb.get_image_size()),
                         ("T_device_camera", ra.get_transform_device_camera().to_matrix(),
                          rb.get_transform_device_camera().to_matrix()),
                         ("valid radius", ra.get_valid_radius(), rb.get_valid_radius()),
                         ("time offset", ra.get_time_offset_sec_device_camera(), rb.get_time_offset_sec_device_camera()),
                         ("readout time", ra.get_readout_time_sec(), rb.get_readout_time_sec())):
        if not np.array_equal(np.asarray(fa), np.asarray(fb)):
            problems.append(f"RGB calibration: {what} differs")
    if rb.get_serial_number():
        problems.append("the RGB camera's serial number is still in the calibration")
    for c in (ca, cb):
        c.set_devignetting_mask_folder_path(MASKS)
    if not np.array_equal(ca.load_devignetting_mask("camera-rgb"), cb.load_devignetting_mask("camera-rgb")):
        problems.append("the devignetting mask differs")
    ma = MpsDataProvider(MpsDataPathsProvider(os.path.join(src_dir, f"mps_{uuid}_vrs")).get_data_paths())
    mb = MpsDataProvider(MpsDataPathsProvider(os.path.join(dst_dir, f"mps_{uuid}_vrs")).get_data_paths())
    for ts in ta:
        xa = ma.get_rgb_corrected_timestamp_ns(int(ts), TimeQueryOptions.CLOSEST)
        xb = mb.get_rgb_corrected_timestamp_ns(int(ts), TimeQueryOptions.CLOSEST)
        if xa != xb:
            problems.append(f"corrected RGB timestamp at {ts} differs")
            break
        pa, pb = ma.get_interpolated_closed_loop_pose(xa), mb.get_interpolated_closed_loop_pose(xb)
        if (pa is None) != (pb is None) or (pa is not None and not np.array_equal(
                pa.transform_world_device.to_matrix(), pb.transform_world_device.to_matrix())):
            problems.append(f"closed-loop pose at {ts} differs")
            break
    for rel in (MPS_FILES[0], MPS_FILES[2]):
        if sha256(os.path.join(src_dir, f"mps_{uuid}_vrs", rel)) != sha256(os.path.join(dst_dir, f"mps_{uuid}_vrs", rel)):
            problems.append(f"{rel} differs")
    with open(os.path.join(dst_dir, f"mps_{uuid}_vrs", MPS_FILES[1]), encoding="utf-8") as f:
        if re.search(r'"(Serial|SerialNumber)":"[^"]+"', f.read()):
            problems.append("a serial number is left in the online calibration")
    files, streams = vrs_tags(os.path.join(dst_dir, f"{uuid}.vrs"))
    left = [k for k in ("device_serial", "session_id") if files.get(k)]
    left += [f"{RGB} {k}" for k in ("device_serial", "session_id") if streams.get(RGB, {}).get(k)]
    if re.search(r'"(Serial|SerialNumber)":"[^"]+"', files.get("calib_json", "")):
        left.append("calib_json serial numbers")
    if re.search(r'"device_id":"[^"]+"', files.get("metadata", "")):
        left.append("metadata device_id")
    if left:
        problems.append("tags not blank: " + ", ".join(left))
    return problems


# ---- the whole release ---------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cleaned", required=True, help="the cleaned takes (scripts/clean_takes.py)")
    ap.add_argument("--out", required=True, help="the release folder")
    ap.add_argument("--layouts", default=None, help='only these layouts, e.g. "1" or "0-4" (a trial)')
    ap.add_argument("--force", action="store_true", help="make again the takes that are there already")
    a = ap.parse_args()
    only = None
    if a.layouts:
        lo, _, hi = a.layouts.partition("-")
        only = set(range(int(lo), int(hi or lo) + 1))
    n, failed = 0, []
    for task_dev in ("cube_tray/pico", "cube_stack/pico", "cube_tray/aria"):
        task, dev = task_dev.split("/")
        src_dir, dst_dir = os.path.join(a.cleaned, task, dev), os.path.join(a.out, task, dev)
        with open(os.path.join(src_dir, "manifest.csv"), newline="") as f:
            manifest = sorted(csv.DictReader(f), key=lambda r: int(r["layout"]))
        os.makedirs(dst_dir, exist_ok=True)
        if only is None:
            with open(os.path.join(dst_dir, "manifest.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=MANIFEST[dev], extrasaction="ignore")
                w.writeheader()
                w.writerows(manifest)
        for r in manifest:
            k = int(r["layout"])
            if only is not None and k not in only:
                continue
            name = f"{task}_{dev}_{k:03d}"
            try:
                if dev == "pico":
                    src, dst = os.path.join(src_dir, r["recording"]), os.path.join(dst_dir, r["recording"])
                    if a.force or not os.path.isdir(dst):
                        release_pico(src, dst)
                    problems = verify_pico(src, dst)
                else:
                    uuid = r["recording"][:-4]
                    if a.force or not os.path.exists(os.path.join(dst_dir, f"{uuid}.vrs")):
                        release_aria(src_dir, uuid, dst_dir)
                    problems = verify_aria(src_dir, uuid, dst_dir)
            except Exception as exc:                       # noqa: BLE001  report it, go on
                problems = [f"{type(exc).__name__}: {exc}"]
            print(f"{name} {r['recording']}: " + ("ok" if not problems else "PROBLEMS: " + "; ".join(problems)), flush=True)
            if problems:
                failed.append(name)
            n += 1
    if only is None:
        os.makedirs(os.path.join(a.out, "layouts"), exist_ok=True)
        for task in ("cube_tray", "cube_stack"):
            shutil.copyfile(os.path.join(REPO, "cfg", "layouts", f"{task}.csv"), os.path.join(a.out, "layouts", f"{task}.csv"))
    print(f"{n} takes, {n - len(failed)} ok" + (f"; FAILED: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
