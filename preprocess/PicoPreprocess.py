# -*- coding: utf-8 -*-
# @FileName: PicoPreprocess.py

"""
====================================================================================================
Preprocessing Orchestrator for EgoKit / PICO 4 Ultra recordings (PicoPreprocess.py)
====================================================================================================

Description:
    Runs the preprocessing pipeline on a take recorded with a PICO 4 Ultra headset through
    EgoKit instead of with Project Aria glasses.

    The device-bound steps are overridden:

        init_preprocess()       open the EgoKit episode instead of a VRS file + MPS output,
                                and build MPS-shaped hand records from the runtime's joints
        _make_cam_generator()   PicoCamGenerator instead of AriaCamGenerator
        preprocess_camtriangulator()  object keypoints located with both eyes (PicoStereo)

    Everything else is inherited from preprocess.Preprocess and runs exactly as it does for
    Aria: AriaHandsGenerator (grasp detection, hand selection, cleaning, pinch-frame
    construction, smoothing), AriaSlamGenerator, AriaPhasesGenerator, then segmentation,
    KptsSelector, CoTracker, CamTriangulator, LaMa, VisualKpts and DatasetGen. The output is
    the same preprocess/ tree and the same training_data.json schema, so the trainer needs no
    changes -- point `data_sources` at the `pico` source instead of `aria`.

Session layout:
    data/<task>/pico/mps_<task>_<id>_vrs/
        egokit/                  the EgoKit episode, verbatim (scripts/import_egokit_episode.py)
            metadata.json
            headset/cam_stereo.mp4, headset_data.hdf5, headset.log
        preprocess/              <- generated here, identical in structure to the Aria output

    The directory keeps the `mps_<task>_<id>_vrs` name purely so upstream's batch discovery
    (get_task_list) and the trainer's ordering treat it like any other session.

Usage:
    python -m preprocess.PicoPreprocess --mps_path data/<task>/pico/mps_<task>_000_vrs --task <task>
    python -m preprocess.PicoPreprocess --mps_path data/<task>/pico --task <task>      # batch

What a PICO recording must contain for this to work -- the pipeline's assumptions, not the
adapter's (docs/RECORDING.md describes a protocol that meets them):
    1. A window in which the objects are in view and untouched. With the stereo pair
       (PicoCam.yaml, stereo.enabled) the objects are located from the two eyes, so the take
       can start standing at the table (AriaPhases.walk_up: false in the task file): the window
       is then its first frames. With walk_up true it is the 30-60 frames before the walk-up
       ends, as for the Aria, whose single camera needs the walk's parallax.
    2. A pause at the end. The last `finished_frames` of the final hold are labeled done.
====================================================================================================
"""

import argparse
import os
import traceback

from preprocess.Preprocess import Preprocess, get_task_list
from preprocess.PicoCam import PicoCamGenerator
from preprocess.PicoHands import build_mps_like_hands
from preprocess.PicoSource import PicoEpisode

from utils.utils_io import load_cfg
from utils.utils_math import time_it

EGOKIT_SUBDIR = "egokit"
DEFAULT_CFG = "./cfg/preprocess/pico/Preprocess.yaml"


def is_pico_session(path: str) -> bool:
    """True if `path` is a session directory holding an imported EgoKit episode."""
    return os.path.exists(os.path.join(path, EGOKIT_SUBDIR, "headset", "headset_data.hdf5"))


class PicoPreprocess(Preprocess):
    """Preprocessing for one PICO 4 Ultra session recorded with EgoKit."""

    @time_it
    def init_preprocess(self) -> None:
        """
        Opens the EgoKit episode and establishes the frame range.

        The Aria version trims the leading RGB frames that have no MPS hand-tracking row.
        There is no equivalent here: the usable range is every video frame with a head pose,
        and a frame with no hand sample simply carries an undetected hand -- which is how MPS
        itself represents one.
        """
        cam_cfg = load_cfg(self.cfg.AriaCam_path)
        eye = str(cam_cfg.get("eye", "left"))

        self.episode = PicoEpisode(os.path.join(self.mps_path, EGOKIT_SUBDIR), eye=eye)
        for line in self.episode.describe():
            print(f"║ [PICO] {line}")

        # The Aria providers do not exist for this source. Set explicitly to None so that any
        # code path that still expects them fails loudly instead of using a stale attribute.
        self.vrs_provider = None
        self.mps_provider = None

        self.start_idx = 0
        self.end_idx = self.episode.n_frames - 1
        self.num_total_frames = self.episode.n_frames

        # MPS-shaped hand records, one per frame, from the headset's own hand tracking,
        # consumed by the unmodified AriaHandsGenerator.
        self.aria_hands_mps = build_mps_like_hands(self.episode, self.start_idx, self.end_idx)
        n_l = sum(1 for f in self.aria_hands_mps if f.left_hand is not None)
        n_r = sum(1 for f in self.aria_hands_mps if f.right_hand is not None)
        print(f"║ [System] Initialization Complete. start_idx: {self.start_idx}, "
              f"end_idx: {self.end_idx}  (hands: left {n_l}, right {n_r} of "
              f"{self.num_total_frames} frames)")

    def _make_cam_generator(self, label: str):
        return PicoCamGenerator(self.mps_path, self.cfg.AriaCam_path, self.episode, label=label)

    def preprocess_camtriangulator(self) -> None:
        """Stage 6, with the second eye added to every view when the episode has one.

        Upstream triangulates object keypoints from the wearer's approach. The PICO's stereo
        pair makes that parallax unnecessary; see preprocess/PicoStereo.py. The upstream
        stage itself runs unchanged -- only the engine it constructs is swapped for the
        duration of the call.
        """
        import json
        import preprocess.CamTriangulator as CT
        from preprocess.PicoStereo import StereoTriangulatorEngine, build_context

        cam_cfg = load_cfg(self.cfg.AriaCam_path)
        st = cam_cfg.get("stereo", None) or {}
        if not bool(st.get("enabled", False)):
            return super().preprocess_camtriangulator()
        try:
            zr = st.get("depth_range_m", [0.15, 2.5])
            ctx = build_context(self.episode, self.object_centric_image_list,
                                int(cam_cfg.cam_size.rgb.w), int(cam_cfg.cam_size.rgb.h),
                                half=int(st.get("patch_half_px", 12)), min_ncc=float(st.get("min_ncc", 0.6)),
                                z_range=(float(zr[0]), float(zr[1])))
        except ValueError as exc:
            # e.g. an episode with one eye only
            print(f"║ [PICO stereo] not used: {exc}")
            return super().preprocess_camtriangulator()

        print(f"║ [PICO stereo] baseline {1000 * ctx.rig.baseline:.1f} mm, {len(ctx.pairs)} frame pairs loaded")
        original = CT.CamTriangulatorEngine
        StereoTriangulatorEngine.context = ctx
        CT.CamTriangulatorEngine = StereoTriangulatorEngine
        try:
            super().preprocess_camtriangulator()
        finally:
            CT.CamTriangulatorEngine = original
            StereoTriangulatorEngine.context = None

        s = ctx.summary()
        print(f"║ [PICO stereo] other-eye views matched: {s['views_matched']}/{s['views_tried']} "
              f"({100 * s['match_rate']:.0f}%), {s['views_rejected']} more rejected as inconsistent"
              + (f", NCC median {s['ncc_median']:.2f}, depth "
              f"{s['depth_m_min']:.3f}..{s['depth_m_max']:.3f} m (median {s['depth_m_median']:.3f})"
              if s["views_matched"] else ""))
        path = os.path.join(self.mps_path, "preprocess", "camtriangulator_results.json")
        if os.path.exists(path):                              # keep a record next to the result it shaped
            with open(path, "r") as f:
                res = json.load(f)
            # how each object's keypoints were located; the triangulator takes objects in sorted order
            keys = sorted(res.get("objects", {}))
            s["keypoints"] = dict(zip(keys, s["keypoints"])) if len(keys) == len(s["keypoints"]) else {}
            for k, c in s["keypoints"].items():
                rms = f", {c['plane_rms_mm']:.1f} mm off it rms" if c["plane_rms_mm"] is not None else ""
                print(f"║ [PICO stereo] {k}: {c['stereo']} keypoints located by stereo, {c['on_plane']} more placed on "
                      f"their plane{rms}, {c['on_edge']} on the edge between their neighbors, "
                      f"{c['by_motion']} by head motion alone, {c['dropped']} dropped")
            res["stereo"] = s
            with open(path, "w") as f:
                json.dump(res, f, indent=4)

    @time_it
    def run_stage1(self) -> None:
        """
        Device stage only: camera, hands, SLAM kinematics, phases, and the aria_vis videos.

        CPU-only and takes about a minute, against ~20 minutes for the full pipeline. It is
        the part that depends on the capture device, so it is the right first check on any
        new recording: look at preprocess/vis/aria_vis.mp4 (do the drawn hands sit on the
        real hands?) and preprocess/aria_phases_analysis.png (is there a navigation phase
        followed by one manipulation phase?) before spending GPU time on the rest.
        """
        self.init_preprocess()
        self.preprocess_aria()
        self.preprocess_indices()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mps_path", type=str, required=True,
                        help="A PICO session directory, or a parent directory of several")
    parser.add_argument("--cfg_path", type=str, default=DEFAULT_CFG,
                        help="Master config (default: the PICO variant of Preprocess.yaml)")
    parser.add_argument("--task", type=str, default=None,
                        help="Task name: selects cfg/preprocess/tasks/<task>.yaml")
    parser.add_argument("--range", type=int, nargs=2, metavar=("START", "END"),
                        help="Batch mode: only sessions whose index is in [START, END]")
    parser.add_argument("--no-video", action="store_false", dest="export_video",
                        help="Disable MP4 video export")
    parser.add_argument("--no-gif", action="store_false", dest="export_gif",
                        help="Disable GIF animation export")
    parser.add_argument("--stage1-only", action="store_true",
                        help="Run only the device stage (camera, hands, phases). CPU-only, "
                             "~1 min: the quick check for a new recording.")
    args = parser.parse_args()

    if is_pico_session(args.mps_path):
        sessions = [args.mps_path]
        print(f"║ [Mode] Single PICO session: {os.path.basename(args.mps_path.rstrip('/'))}")
    else:
        print("║ [Mode] Batch directory. Scanning for PICO sessions...")
        sessions = [p for p in get_task_list(args.mps_path, args.range) if is_pico_session(p)]

    if not sessions:
        print(f"║ [Error] No PICO session found at {args.mps_path}. A session needs "
              f"{EGOKIT_SUBDIR}/headset/headset_data.hdf5 -- import an EgoKit episode with "
              f"scripts/import_egokit_episode.py first.")
        raise SystemExit(1)

    failed = []
    for i, path in enumerate(sessions):
        name = os.path.basename(path.rstrip("/"))
        print(f"\n{'=' * 100}\n║ [{i + 1}/{len(sessions)}] Processing: {name}\n{'=' * 100}\n")

        # Same singleton resets the Aria batch loop performs between sessions.
        from preprocess.CoTrackerOffline import reset_cotracker_offline
        from preprocess.VisualKpts import reset_visualkpts
        from preprocess.CamTriangulator import reset_camtriangulator
        reset_cotracker_offline()
        reset_visualkpts()
        reset_camtriangulator()

        try:
            engine = PicoPreprocess(mps_path=path, cfg_path=args.cfg_path, task=args.task,
                                    export_video=args.export_video, export_gif=args.export_gif)
            if args.stage1_only:
                engine.run_stage1()
            else:
                engine.run()
        except Exception:
            print(f"\n║ [Critical Error] Session failed: {name}")
            print(traceback.format_exc())
            failed.append(name)

    print(f"\n║ [Done] {len(sessions) - len(failed)}/{len(sessions)} session(s) processed.")
    if failed:
        # Unlike the Aria batch loop, report failure in the exit code: a batch that silently
        # "finishes" with sessions missing is how a training set ends up smaller than believed.
        print(f"║ [Failed] {failed}")
        raise SystemExit(1)
