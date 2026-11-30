# -*- coding: utf-8 -*-
# @FileName: Preprocess.py

"""
====================================================================================================
Preprocessing Orchestrator (Preprocess.py)
====================================================================================================

Description:
    This script serves as the central orchestrator for the preprocessing pipeline of a Project
    Aria take (preprocess/PicoPreprocess.py runs the same stages on a PICO 4 Ultra take). It
    sequentially manages the extraction of raw sensor data (AriaCam, AriaHands, AriaSlam),
    temporal segmentation (AriaPhases), visual semantic processing (segmentation with Grounding
    DINO and SAM 2, LaMa), 3D kinematics reconstruction (CoTracker, CamTriangulator), and dataset
    generation (DatasetGen).

Core Functionalities:
    1.  Initialization: Sets up VRS and MPS data providers and establishes global frame bounds.
    2.  Base Extraction (Aria): Processes camera streams, hand tracking, and SLAM poses.
    3.  Phase-based Indexing: Segments the video sequence into logical states (Navigation,
        Transition, Manipulation) and isolates an 'Object-Centric' temporal window.
    4.  Visual-Spatial Pipeline: Executes deep learning models (Grounding DINO, SAM 2, CoTracker,
        LaMa) and geometric triangulators to establish multi-object 6-DOF tracking.
    5.  Consolidation: Generates the final training_data.json and comprehensive
        video/3D visualizations.

Technical Specifics:
    - Recursive Configuration: Loads a master YAML that inherently points to sub-module configs.
    - Decorators: Uses @time_it for precise performance profiling of each pipeline stage.
====================================================================================================
"""
import os
import argparse
import shutil
import time
from tqdm import tqdm
import json
import re
import traceback

from projectaria_tools.core import data_provider, mps
from projectaria_tools.core.mps import MpsDataPathsProvider, MpsDataProvider
from projectaria_tools.core.sensor_data import TimeDomain

from preprocess.AriaCam import AriaCamGenerator
from preprocess.AriaHands import AriaHandsGenerator
from preprocess.AriaSlam import AriaSlamGenerator
from preprocess.AriaPhases import AriaPhasesGenerator
from preprocess.KptsSelector import run_kptsselector
from preprocess.CoTrackerOffline import run_cotracker_offline, print_cotracker_offline_stats
from preprocess.CamTriangulator import run_camtriagulator
from preprocess.Lama import run_lama, print_lama_stats
from preprocess.VisualKpts import run_visualkpts
from preprocess.DatasetGen import run_datasetgen
from preprocess.Sam2VideoBackend import run_sam2_video

from utils.utils_media import create_video_from_frames
from utils.utils_math import time_it
from utils.utils_io import load_cfg_dynamic_task


def get_task_list(parent_path, run_range=None):
    """
    Scans the parent directory for folders matching the 'mps_xxxx_x_xxx_vrs' pattern.
    Extracts the numeric index, sorts them numerically, and filters by the provided range.
    """
    # Regex pattern: 'mps_' followed by any characters, an underscore, numeric digits, and '_vrs'
    pattern = re.compile(r'^mps_.*_(\d+)_vrs$')
    
    task_folders = []
    if not os.path.exists(parent_path):
        print(f"║ [Error] Parent path not found: {parent_path}")
        return []

    # Iterate through directory items
    for item in os.listdir(parent_path):
        full_path = os.path.join(parent_path, item)
        if os.path.isdir(full_path):
            match = pattern.match(item)
            if match:
                # Extract digits and convert to int for proper numerical sorting
                index = int(match.group(1)) 
                task_folders.append({
                    "index": index,
                    "path": full_path
                })
    
    # Sort folders by the numeric index (ascending)
    task_folders.sort(key=lambda x: x["index"])
    
    # Apply range filtering [start, end] inclusive
    if run_range:
        start, end = run_range
        task_folders = [f for f in task_folders if start <= f["index"] <= end]
        print(f"║ [Range] Filtering indices from {start} to {end}. Found {len(task_folders)} task(s).")
    
    return [f["path"] for f in task_folders]


class Preprocess:
    """
    The master orchestrator class executing the end-to-end preprocessing pipeline.
    """
    def __init__(self, mps_path, cfg_path, task, export_video, export_gif):

        self.mps_path = mps_path
        self.cfg_path = cfg_path
        self.task = task
        self.export_video = export_video
        self.export_gif = export_gif
        
        # Recursively loads the master config and automatically resolves all nested sub-configs
        self.cfg = load_cfg_dynamic_task(self.cfg_path, self.mps_path, self.task)


    @time_it
    def init_preprocess(self) -> None:
        """
        Initializes the Project Aria VRS/MPS data providers and determines the valid 
        frame range based on the intersection of RGB timestamps and Hand Tracking data.
        """

        # Providers
        self.vrs_provider = data_provider.create_vrs_data_provider(os.path.join(self.mps_path, "sample.vrs"))
        self.mps_provider = MpsDataProvider(MpsDataPathsProvider(self.mps_path).get_data_paths())

        # Range
        self.aria_hands_mps = mps.hand_tracking.read_hand_tracking_results(os.path.join(self.mps_path, "hand_tracking", "hand_tracking_results.csv"))
        rgb_tss = self.vrs_provider.get_timestamps_ns(self.vrs_provider.get_stream_id_from_label("camera-rgb"), TimeDomain.DEVICE_TIME)
        self.num_total_frames = len(self.aria_hands_mps)
        self.start_idx = len(rgb_tss) - len(self.aria_hands_mps)
        self.end_idx = self.start_idx + len(self.aria_hands_mps) - 1
        # [VREgo] opt-in: <session>/frames.json {"first": F, "last": L} keeps only frames
        # F..L of the take (numbered as above, from start_idx). The pipeline reads a take
        # literally -- the frames before its FIRST standstill locate the objects and its LAST
        # second is "finished" -- so a wait before the walk-up, or a hand that leaves and comes
        # back relaxed after the last release, has to be cut off (scripts/aria_frames_auto.py).
        frames_json = os.path.join(self.mps_path, "frames.json")
        if os.path.exists(frames_json):
            with open(frames_json, "r") as f:
                fr = json.load(f)
            first, last = int(fr["first"]), int(fr["last"])
            if not 0 <= first <= last < len(self.aria_hands_mps):
                raise ValueError(f"{frames_json}: frames {first}..{last} outside 0..{len(self.aria_hands_mps) - 1}")
            self.aria_hands_mps = self.aria_hands_mps[first:last + 1]
            self.num_total_frames = len(self.aria_hands_mps)
            self.start_idx, self.end_idx = self.start_idx + first, self.start_idx + last
            print(f"║ [System] frames.json: keeping frames {first}..{last}")
        print(f"║ [System] Initialization Complete. start_idx: {self.start_idx}, end_idx: {self.end_idx}")


    def _make_cam_generator(self, label: str):
        """
        [VREgo] Camera-source seam. Returns an object exposing
        get_aria_cam(start_idx, end_idx) -> AriaCam. This is the only place the pipeline
        binds to a capture device, so another source (see preprocess/PicoPreprocess.py)
        overrides this one method and reuses every later stage unchanged.
        """
        return AriaCamGenerator(self.mps_path, self.cfg.AriaCam_path, self.vrs_provider, self.mps_provider, label=label)


    @time_it
    def preprocess_aria(self) -> None:
        """
        Extracts foundational device data: Camera frames (rectified), Hand Tracking, 
        SLAM kinematics, and Temporal Task Phases. Renders the baseline Aria visualization.
        """

        # AriaCam
        aria_cam_rgb_generator = self._make_cam_generator(label='rgb')
        aria_cam_rgb = aria_cam_rgb_generator.get_aria_cam(self.start_idx, self.end_idx)
        tss = aria_cam_rgb.tss
        aria_cam_rgb.save_aria_cam_json(label='rgb')
        aria_cam_rgb.save_aria_cam_video_orig(self.export_video, self.export_gif, label='rgb')

        # AriaHands
        aria_hands_generator = AriaHandsGenerator(self.mps_path, self.cfg.AriaHands_path, self.aria_hands_mps, aria_cam_rgb)
        aria_hands = aria_hands_generator.get_aria_hands()
        aria_hands.save_aria_hands_json()

        # AriaSlam
        aria_slam_generator = AriaSlamGenerator(self.mps_path, self.cfg.AriaSlam_path, aria_cam_rgb)
        aria_slam = aria_slam_generator.get_aria_slam()
        aria_slam.save_aria_slam_json()

        # AriaPhases
        aria_phases_generator = AriaPhasesGenerator(self.mps_path, self.cfg.AriaPhases_path, aria_cam_rgb, aria_slam, aria_hands)
        aria_phases = aria_phases_generator.get_aria_phases()
        aria_phases.save_aria_phases_json()
        
        # vis — produces TWO videos per frame in a single pass:
        #   aria_vis.mp4             — simplified gripper view (wrist + thumb + index)
        #   aria_vis_full_hands.mp4  — full 21-keypoint hand skeleton (all fingers + bones)
        # Both share the same SLAM/Phases/HUD overlays; only the hand-skeleton layer differs.
        if self.export_video:
            frames_simplified = []
            frames_full = []
            for idx, ts in enumerate(tqdm(tss, desc="Aria Visualization")):
                img_base = aria_cam_rgb.cam[idx].img.copy()

                for full_skeleton, frames_list in [(False, frames_simplified),
                                                   (True,  frames_full)]:
                    img = img_base.copy()

                    # Overlay: Hands Skeleton (simplified gripper or full 21-keypoint)
                    img = aria_hands_generator.draw_aria_hands_skeleton(
                        img, aria_hands.hands[idx],
                        aria_cam_rgb.cam[idx].k, aria_cam_rgb.cam[idx].d, aria_cam_rgb.cam[idx].c2w,
                        full_skeleton=full_skeleton,
                    )

                    # Overlay: Hands HUD Panel
                    img = aria_hands_generator.draw_aria_hands_panel(img, idx, aria_hands.hands[idx])

                    # Overlay: Slam 3D Trajectory Projection
                    img = aria_slam_generator.draw_future_traj_on_image(img, idx, aria_slam)

                    # Overlay: Slam HUD Panel
                    img = aria_slam_generator.draw_aria_slam_panel(img, aria_slam.frames[idx], aria_slam)

                    # Overlay: Phases HUD Panel
                    img = aria_phases_generator.draw_aria_phases_panel(img, idx, aria_phases)

                    frames_list.append(img)

            create_video_from_frames(
                frames=frames_simplified,
                save_path=os.path.join(self.mps_path, "preprocess", "vis", "aria_vis.mp4"),
                fps=self.cfg.AriaCam.fps,
                export_gif=self.export_gif
            )
            create_video_from_frames(
                frames=frames_full,
                save_path=os.path.join(self.mps_path, "preprocess", "vis", "aria_vis_full_hands.mp4"),
                fps=self.cfg.AriaCam.fps,
                export_gif=self.export_gif
            )
            

    @time_it
    def preprocess_indices(self) -> None:
        """
        Parses the computed phase states to categorize frames into Navigation, Transition, 
        and Manipulation segments. Extracts the crucial 'Object-Centric' temporal window.
        """

        phases_json_path = os.path.join(self.mps_path, "preprocess", "aria_phases_results.json")
        with open(phases_json_path, 'r') as f: 
            phases_data = json.load(f)
        
        windows_dict = phases_data.get("stage_window_check", {}).get("windows", {})
        
        def get_image_list_from_keys(keys):
            allowed_idx = []
            for key in keys:
                wins = windows_dict.get(key, [])
                for win in wins:
                    if not isinstance(win, (list, tuple)) or len(win) != 2:
                        continue
                    s, e = int(win[0]), int(win[1])
                    r_start, r_end = (s, e) if s <= e else (e, s)
                    allowed_idx.extend(range(r_start, r_end + 1))
            allowed_idx = sorted(set(allowed_idx))
            res_paths = []
            for i in allowed_idx:
                img_path = os.path.join(self.mps_path, "preprocess", "all_data", f"{i:05d}", "rgb.png")
                if os.path.exists(img_path):
                    res_paths.append(img_path)
            return res_paths
        
        self.manip_image_list = get_image_list_from_keys(["0", "4"])
        self.nav_image_list = get_image_list_from_keys(["1", "2"])
        self.transition_image_list = get_image_list_from_keys(["3"])

        self.raw_manip_image_list = get_image_list_from_keys(["0", "3", "4"])

        self.all_image_list = [] # actually it's equal to manip_image_list+nav_image_list+transition_image_list
        for i in range(0, self.num_total_frames):
            p = os.path.join(self.mps_path, "preprocess", "all_data", f"{i:05d}", "rgb.png")
            if os.path.exists(p):
                self.all_image_list.append(p)
        
        if not self.manip_image_list:
            print("║ [Warning] Manip (Phase 0) images not found. Manip training data will be empty.")
        if not self.nav_image_list:
            print("║ [Warning] Nav (Phase 1/2) images not found. Nav training data will be empty.")
        
        print(f"║ [Info] Indices Split: Manip={len(self.manip_image_list)} frames, Nav={len(self.nav_image_list)} frame, Transition={len(self.transition_image_list)} frames, Full Sequence: {len(self.all_image_list)} frames, raw_manip_image_list: {len(self.raw_manip_image_list)} frames")
        
        # --- Resolve Object-Centric Image List ---
        # [VREgo] AriaPhases.walk_up: false (a task recorded standing at the table, e.g.
        # cube_stack): there is no walk-up before the first standstill to locate
        # the objects in. They are located in the take's first object_centric_max_frames frames,
        # which the import keeps from 1.5 s before the hand comes into the image. Those frames
        # are taken out of the manipulation list that every stage appends to the window, so no
        # stage sees them twice. Below, without the option, the window would be "supplemented"
        # with the same frames and each of them listed twice. Training frames (manip_image_list)
        # are not affected.
        if not bool(self.cfg.get("AriaPhases", {}).get("walk_up", True)):
            n_win = min(int(self.cfg.CoTracker.object_centric_max_frames), len(self.all_image_list))
            self.object_centric_image_list = self.all_image_list[:n_win]
            window = set(self.object_centric_image_list)
            self.raw_manip_image_list = [p for p in self.raw_manip_image_list if p not in window]
            print(f"║ [Info] No walk-up (AriaPhases.walk_up: false): objects located in the first {n_win} frames")
        else:
            if self.raw_manip_image_list:
                first_manip = self.raw_manip_image_list[0]
                try:
                    split_idx = self.all_image_list.index(first_manip)
                except ValueError:
                    split_idx = 0
            pre_frames_count = min(split_idx, self.cfg.CoTracker.object_centric_max_frames)
            self.object_centric_image_list = self.all_image_list[split_idx - pre_frames_count : split_idx]
            if len(self.object_centric_image_list) < self.cfg.CoTracker.object_centric_min_frames:
                needed = self.cfg.CoTracker.object_centric_min_frames - len(self.object_centric_image_list)
                supplementary_frames = self.raw_manip_image_list[:needed]
                self.object_centric_image_list = self.object_centric_image_list + supplementary_frames
                print(f"║ [Info] Pre-manip frames only {pre_frames_count}, supplemented {len(supplementary_frames)} frames from manip_list to reach 30.")

        actual_ref_idx = self.cfg.CoTracker.ref_idx if abs(self.cfg.CoTracker.ref_idx) < len(self.object_centric_image_list) else -1
        self.object_ref_img_path = self.object_centric_image_list[actual_ref_idx]

        print(f"║ [Info] Object-Centric sequence length: {len(self.object_centric_image_list)}")
        print(f"║ [Info] Selecting reference frame: {self.object_ref_img_path}")


    @time_it
    def preprocess_dinosam(self) -> None:
        """
        Segments the objects and the arm: Grounding DINO and SAM 2 on keyframes, SAM 2's video
        predictor in between (preprocess/Sam2VideoBackend.py). [VREgo] Every frame of the window
        the objects are located in is a keyframe, so its masks are made frame by frame.
        """

        dinosam_image_list = self.object_centric_image_list + self.raw_manip_image_list
        run_sam2_video(self.cfg.DINOSAM_path, dinosam_image_list,
                       os.path.join(self.mps_path, "preprocess", "sam2_video_segment.json"),
                       window=len(self.object_centric_image_list))


    @time_it
    def preprocess_kptsselector(self) -> None:
        """
        Extracts equidistant tracking keypoints from the segmented masks of the reference frame.
        """
        
        ref_frame_dir = os.path.dirname(self.object_ref_img_path)
        obj_keys =[k for k in self.cfg.DINOSAM.dinosam_prompt.keys() if k.startswith("obj")]
        
        all_kpts_data = {}
        
        for obj_key in obj_keys:
            src_mask_path = os.path.join(ref_frame_dir, f"mask_{obj_key}.png")
            dst_mask_path = os.path.join(self.mps_path, "preprocess", f"dinosam_mask_{obj_key}.png")
            
            if os.path.exists(src_mask_path):
                shutil.copy2(src_mask_path, dst_mask_path)
                print(f"║ [Info] Successfully copied {src_mask_path} to {dst_mask_path}")
                
                kpts = run_kptsselector(
                    cfg_path=self.cfg.KptsSelector_path,
                    mask_path=dst_mask_path,
                    save_img_path=os.path.join(self.mps_path, "preprocess", f"kptsselector_vis_{obj_key}.png"),
                    rgb_path=self.object_ref_img_path,
                )
                
                if kpts:
                    all_kpts_data[obj_key] = kpts
            else:
                print(f"║ [Warning] Expected mask file NOT found: {src_mask_path}")

        save_json_path = os.path.join(self.mps_path, "preprocess", "kptsselector_results.json")
        data = {
            "method": "AUTO_MASK_PCA_EDGE",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "objects": all_kpts_data  # {"obj_1": [[u,v]...], "obj_2": [[u,v]...]}
        }
        with open(save_json_path, "w") as f:
            json.dump(data, f, indent=4)
        print(f"║ [Output] Multi-object Keypoints JSON saved: {save_json_path}")


    @time_it
    def preprocess_cotracker(self) -> None:
        """
        Executes CoTracker3 for dense point tracking across the active sequence.
        """

        frames_all_cotracker = []
        cotracker_image_list = self.object_centric_image_list + self.raw_manip_image_list
        print(f"║ [Info] CoTracker Processing {len(cotracker_image_list)} frames...")
        for i, img_path in enumerate(tqdm(cotracker_image_list, desc="CoTracker Pipeline")):
            if not os.path.exists(img_path): continue
            vis_cotracker = run_cotracker_offline(
                image_path=img_path,
                cfg_path=self.cfg.CoTracker_path,
                frame_idx=i,
                all_image_paths=cotracker_image_list,
                mps_path=self.mps_path,
            )


            if self.export_video:
                frames_all_cotracker.append(vis_cotracker)

        print_cotracker_offline_stats()

        # if self.export_video:
        #     create_video_from_frames(
        #         frames=frames_all_cotracker,
        #         save_path=os.path.join(self.mps_path, "preprocess", "vis", "cotracker_vis.mp4"),
        #         fps=self.cfg.AriaCam.fps,
        #         export_gif=self.export_gif
        #     )



    @time_it
    def preprocess_camtriangulator(self) -> None:
        """
        Triangulates 2D tracks into 3D points and estimates 6-DOF object poses.
        """
        
        frames_all_camtriagulator = []
        camtriangulator_image_list = self.object_centric_image_list
        print(f"║ [Info] CamTriangulator Processing {len(camtriangulator_image_list)} frames...")
        for i, img_path in enumerate(tqdm(camtriangulator_image_list, desc="CamTriangulator Pipeline")):
            if not os.path.exists(img_path): continue

            vis_camtriagulator = run_camtriagulator(
                image_path=img_path,
                cfg_path=self.cfg.CamTriangulator_path,
                frame_idx=i,
                all_image_paths=camtriangulator_image_list,
                mps_path=self.mps_path,
            )

            if self.export_video:
                frames_all_camtriagulator.append(vis_camtriagulator)

        # if self.export_video:
        #     create_video_from_frames(
        #             frames=frames_all_camtriagulator,
        #             save_path=os.path.join(self.mps_path, "preprocess", "vis","camtriagulator_vis.mp4"),
        #             fps=self.cfg.AriaCam.fps,
        #             export_gif=self.export_gif
        #     )


    @time_it
    def preprocess_lama(self) -> None:
        """
        Uses LaMa to perform background inpainting (removing the arm and objects).
        """
        
        frames_all_lama = []
        lama_image_list = self.object_centric_image_list + self.raw_manip_image_list
        print(f"║ [Info] Lama Processing {len(lama_image_list)} frames...")
        for i, img_path in enumerate(tqdm(lama_image_list, desc="Lama Pipeline")):
            if not os.path.exists(img_path): continue
            vis_lama = run_lama(
                image_path=img_path,
                cfg_path=self.cfg.Lama_path
            )

            if self.export_video:
                frames_all_lama.append(vis_lama)
        
        print_lama_stats()

        # if self.export_video:
        #     create_video_from_frames(
        #         frames=frames_all_lama,
        #         save_path=os.path.join(self.mps_path, "preprocess", "vis", "lama_vis.mp4"),
        #         fps=self.cfg.AriaCam.fps,
        #         export_gif=self.export_gif
        #     )


    @time_it
    def preprocess_visualkpts(self) -> None:
        """
        Renders the aesthetic visual keypoints (gripper wireframes and multi-object trails).
        """
        
        frames_all_visualkpts = []
        visualkpts_image_list = self.object_centric_image_list + self.raw_manip_image_list
        print(f"║ [Info] VisualKpts Processing {len(visualkpts_image_list)} frames...")
        for i, img_path in enumerate(tqdm(visualkpts_image_list, desc="VisualKpts Pipeline")):
            if not os.path.exists(img_path): continue
            vis_visualkpts = run_visualkpts(
                    image_path=img_path,
                    cfg_path=self.cfg.VisualKpts_path,
                    frame_idx=i,
                    all_image_paths=visualkpts_image_list,
                    mps_path=self.mps_path,
                )

            if self.export_video:
                frames_all_visualkpts.append(vis_visualkpts)

        if self.export_video:
            create_video_from_frames(
                frames=frames_all_visualkpts,
                save_path=os.path.join(self.mps_path, "preprocess", "vis", "visualkpts_vis.mp4"),
                fps=self.cfg.AriaCam.fps,
                export_gif=self.export_gif
            )


    @time_it
    def preprocess_datasetgen(self) -> None:
        """
        Consolidates spatial kinematics into the final training_data.json.
        """

        datasetgen_image_list = self.manip_image_list
        if datasetgen_image_list:
            print(f"║ [Info] Generating training_data.json for training...")
            ds_stats = run_datasetgen(
                image_list=datasetgen_image_list,
                mps_path=self.mps_path,
                cfg_path=self.cfg.DatasetGen_path,
            )
        else:
            print("║ [Skip] datasetgen image_list is empty. Skipping dataset generation.")


    @time_it
    def run(self) -> None:
        """
        Executes the entire preprocessing workflow in sequence.
        """

        self.init_preprocess()
        self.preprocess_aria()
        self.preprocess_indices()                                          
        self.preprocess_dinosam()
        self.preprocess_kptsselector()
        self.preprocess_cotracker()
        self.preprocess_camtriangulator()
        self.preprocess_lama()
        if self.draws_objects_from_record():
            # [VREgo] the drawing stage then reads what the dataset stage writes
            self.preprocess_datasetgen()
            self.preprocess_visualkpts()
        else:
            self.preprocess_visualkpts()
            self.preprocess_datasetgen()

    def draws_objects_from_record(self) -> bool:
        """[VREgo] True if VisualKpts.objects_from_record is set (preprocess/VisualKpts.py).

        The training images then show objects where training_data.json has them, so the
        dataset stage has to run before the drawing stage. It can: it reads the per-frame
        camera, hand and phase files and the object locations, never an image.
        """
        return bool(getattr(getattr(self.cfg, "VisualKpts", None), "objects_from_record", False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
   # mps_path can now be a single task folder OR a parent directory containing multiple tasks
    parser.add_argument("--mps_path", type=str, required=True, 
                        help="Path to a single MPS directory or a parent directory for batch processing")
    
    parser.add_argument("--cfg_path", type=str, default="./cfg/preprocess/base/Preprocess.yaml", 
                        help="Path to the base Preprocess.yaml")
    
    parser.add_argument("--task", type=str, default=None,
                        help="Task file (e.g., cube_tray_aria) to load specific YAML overrides")
    
    parser.add_argument("--range", type=int, nargs=2, metavar=('START', 'END'), 
                        help="Numeric range of indices to process (e.g., --range 0 10)")
    
    parser.add_argument("--no-video", action="store_false", dest="export_video", help="Disable MP4 video export")
    parser.add_argument("--no-gif", action="store_false", dest="export_gif", help="Disable GIF animation export")
    args = parser.parse_args()

    # 1. Identify Task Execution Mode
    if os.path.exists(os.path.join(args.mps_path, "sample.vrs")):
        final_tasks = [args.mps_path]
        print(f"║ [Mode] Single task detected: {os.path.basename(args.mps_path)}")
    else:
        # Otherwise, scan for sub-folders matching the naming convention
        print(f"║ [Mode] Batch directory detected. Scanning for sub-tasks...")
        final_tasks = get_task_list(args.mps_path, args.range)

    if not final_tasks:
        print("║ [Error] No valid MPS task folders found. Terminating execution.")
        exit(1)

    # 2. Sequential Pipeline Execution
    print(f"║ [Batch] Starting sequence for {len(final_tasks)} task(s)...")
    
    for i, path in enumerate(final_tasks):
        folder_name = os.path.basename(path)
        print(f"\n{'='*100}")
        print(f"║ [{i+1}/{len(final_tasks)}] Processing: {folder_name}")
        print(f"{'='*100}\n")

        # Reset all singletons between sessions to avoid stale state
        from preprocess.CoTrackerOffline import reset_cotracker_offline
        from preprocess.VisualKpts import reset_visualkpts
        from preprocess.CamTriangulator import reset_camtriangulator   # [VREgo] see its docstring
        reset_cotracker_offline()
        reset_visualkpts()
        reset_camtriangulator()

        try:
            preprocess_engine = Preprocess(
                mps_path=path,
                cfg_path=args.cfg_path,
                task=args.task,
                export_video=args.export_video,
                export_gif=args.export_gif
            )
            preprocess_engine.run()

        except Exception as e:
            print(f"\n║ [Critical Error] Task failed: {folder_name}")
            print(traceback.format_exc())
            print(f"║ [System] Skipping to next task...\n")
            continue 

    print(f"\n║ [Done] All tasks in the batch have been processed.")


# python -m preprocess.Preprocess --mps_path ./data/bulk/cube_tray/aria/mps_cube_tray_001_vrs --task cube_tray_aria
# python -m preprocess.Preprocess --mps_path ./data/bulk/cube_tray/aria --task cube_tray_aria --range 0 40