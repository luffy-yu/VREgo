# Preprocessing

From a recorded take to per-frame training data (`training_data.json`) and the images the
policy is trained on. The same stages run for a PICO 4 Ultra take recorded with EgoKit
(`preprocess.PicoPreprocess`) and for a Project Aria take with its MPS output
(`preprocess.Preprocess`); only the device stage and the object localization differ.

```bash
# a PICO take, imported first with scripts/import_egokit_episode.py
bash docker/run.sh python -m preprocess.PicoPreprocess --mps_path data/bulk/cube_tray/pico/mps_cube_tray_001_vrs --task cube_tray
# several: the sessions of a folder whose index is in the range
bash docker/run.sh python -m preprocess.PicoPreprocess --mps_path data/bulk/cube_tray/pico --task cube_tray --range 0 40 --no-gif
# an Aria take, imported first with scripts/import_aria_take.py
bash docker/run.sh python -m preprocess.Preprocess --mps_path data/bulk/cube_tray/aria/mps_cube_tray_001_vrs --task cube_tray_aria
```

`python -m preprocess.PicoPreprocess ... --stage1-only` runs the device stage alone (about a
minute, CPU only): the first check of a new take. `scripts/resume_preprocess.py` runs selected
later stages again on a session whose earlier stages are done.

## 1. Session layout

```
data/bulk/<task>/pico/mps_<task>_<NNN>_vrs/          data/bulk/<task>/aria/mps_<task>_<NNN>_vrs/
├── egokit/                 the EgoKit episode       ├── sample.vrs              the recording
│   ├── metadata.json                                ├── slam/, hand_tracking/   MPS output
│   └── headset/cam_stereo.mp4, headset_data.hdf5,   └── preprocess/ ...
│       headset.log
└── preprocess/             ← everything below is GENERATED
    ├── <top-level files>   per-stage results and diagnostic plots
    ├── vis/                visualization clips
    ├── cfg/                the merged configs this run used
    └── all_data/<idx>/     per-frame data (rgb, masks, poses, training_data.json)
```

The session folders keep the `mps_<task>_<NNN>_vrs` name of the reference pipeline's Aria
sessions, so that batch discovery and the trainer's ordering treat both devices alike. Index 000
is the take the training holds out.

## 2. Stages

| # | Stage | What it does | Models |
|---|-------|--------------|--------|
| 1 | **device** | Frames and camera poses (`AriaCam` / `PicoCam`), hand records (MPS; for the PICO, MPS-shaped records built from the headset's own joints, `PicoHands`), head poses (`AriaSlam`), and the take split into phases (`AriaPhases`); the grasp label from the fingertip distance (`AriaHands`) | projectaria_tools (Aria) |
| 2 | **indices** | The **object-centric window**: the frames the objects are located in — the end of the walk-up, or the take's first second when it has none (`AriaPhases.walk_up: false`) | — |
| 3 | **segmentation** | Masks of the prompted objects and the arm: Grounding DINO + SAM 2 on keyframes (every frame of the window, then every `video_step` frames), SAM 2's video predictor in between (`Sam2VideoBackend`) | Grounding DINO, SAM 2 |
| 4 | **kptsselector** | Keypoints along each object's mask outline in the reference frame | — |
| 5 | **cotracker** | 2D tracks of the keypoints across the window and the manipulation | CoTracker3 |
| 6 | **camtriangulator** | The objects' keypoints in 3D: for a PICO take with both eyes at each instant (`PicoStereo`; keypoints on edges along the baseline placed on their object's plane or edge), for an Aria take by triangulation over the walk-up; every object gets the upright frame (`ObjectFrame`) | — (geometry) |
| 7 | **lama** | The arm inpainted out of the frames | LaMa |
| 8 | **visualkpts** | Arm and object keypoints drawn onto the frames: the policy's image | — |
| 9 | **datasetgen** | Per-frame `training_data.json`: 4×4 poses of camera, hand and objects; an object attached to the hand while it is held ("latch"), and located again where the camera sees it after each release | — |

With `VisualKpts.objects_from_record`, stage 9 runs before stage 8, and the objects are drawn
where their record has them.

## 3. Outputs

### 3.1 Top-level `preprocess/` files

| File | Stage | Meaning |
|------|-------|---------|
| `aria_cam_rgb_config.json` | device | Camera calibration/config (intrinsics, resolution, fps) |
| `aria_phases_results.json` | device | The phases and the object-centric window |
| `aria_hands_grasp.json` | device | The grasp threshold the take was given (per take, or the fixed one) |
| `aria_*_analysis*.png` | device | Phase, head-pose and hand plots |
| `sam2_video_segment.json` | segmentation | Keyframes, how many found each prompt, seconds spent |
| `kptsselector_results.json`, `kptsselector_vis_obj*.png` | kptsselector | The keypoints selected on each object |
| `cotracker_results.json` | cotracker | 2D tracks of the keypoints |
| `camtriangulator_results.json` | camtriangulator | 3D keypoints and frames of the objects; for a PICO take, how each keypoint was located (`stereo`) |
| `camtriangulator_vis.ply`, `.png` | camtriangulator | 3D and 2D diagnostics of the located objects |
| `object_centric.ply`, `.png` | datasetgen | The object-centric scene with the hand's trajectory |

### 3.2 `preprocess/all_data/<idx>/` — per frame

Image names: **W** = with, **Wo** = without, **Arm**/**Obj** = arm/object, **Kpts** = keypoints drawn.

| File | Meaning |
|------|---------|
| `rgb.png` | The frame |
| `rgb_WoArm.png` | The frame with the arm inpainted out |
| `rgb_WArmObjKpts.png`, `rgb_WoArm_WArmObjKpts.png` | With arm and object keypoints drawn; the second is the policy's image |
| `mask_obj<N>.png`, `mask_arm.png`, `mask_arm_and_obj.png` | Segmentation masks |
| `aria_cam_rgb.json` | The camera's pose (`c2w`) and intrinsics |
| `aria_hands.json`, `aria_slam.json`, `aria_phases.json` | Hand record, head pose, phase label |
| `training_data.json` | **The training target** (below), for the manipulation frames |

### 3.3 `training_data.json`

```jsonc
{
  "metadata": {
    "idx", "ts",                 // frame index, timestamp
    "w", "h", "fps",
    "k":   [3×3 intrinsics],
    "c2w": [4×4 camera-to-world],
    "anchor_key": "obj1",        // the object that defines the object-centric frame; never attached to the hand
    "is_finished": <float>,      // 1.0 on the final frames of the take
    "world_transforms": { ... }  // reference frames (cam0, ...)
  },
  "obs": { "rgb_path", "mask_arm_path", "rgb_WoArm_WArmObjKpts_path", ... },   // relative to the working directory
  "entities": {
    "hands":   { "right": { "T_hand_to_world": [4×4], "grasp": <float> } },
    "objects": { "obj1": { "T_obj_to_world": [4×4], "is_dynamic": <bool> }, ... }
  }
}
```

The image paths are relative to the directory preprocessing ran in, so a session is not moved
or renamed after stage 9. `scripts/rewrite_records.py` writes copies of these files whose image
paths still point at the original images.

## 4. Configuration

Configs live under `cfg/preprocess/` and are merged per run (`utils/utils_io.load_cfg_dynamic_task`):

- **`base/Preprocess.yaml`** (Aria) and **`pico/Preprocess.yaml`** (PICO): the master configs,
  pointing to each stage's YAML. The PICO's differs only in its camera config, `pico/PicoCam.yaml`.
- **`base/<Stage>.yaml`**: each stage's defaults, documented inline.
- **`tasks/<task>.yaml`**: the task's overrides, selected with `--task <task>` and deep-merged
  over the base. `cube_tray.yaml` and `cube_stack.yaml` (PICO) and `cube_tray_aria.yaml` (Aria)
  say where each value comes from.

VREgo's options, each off unless a task file turns it on:

| Key | Stage | Meaning |
|-----|-------|---------|
| `AriaHands.grasp_threshold_per_take` | device | The grasp threshold half-way between the take's own holding and open fingertip distances; `grasp_threshold` is the fallback |
| `AriaHands.grasp_open_until_in_view` | device | The hand counts as open until its fingertips are inside the image |
| `AriaHands.grasp_min_run_frames` | device | No closed or open stretch shorter than this |
| `AriaPhases.walk_up` | indices | `false`: a take recorded standing at the table; the objects are located in its first frames |
| `DINOSAM.single_box_keys` | segmentation | Prompts that name one object keep their best box only |
| `DINOSAM.video_step` | segmentation | Frames between keyframes after the window |
| `CamTriangulator.kpt_outlier_mad` | camtriangulator | Drop isolated keypoints far from the rest of their object |
| `PicoCam.stereo.enabled` | camtriangulator | Locate a PICO take's keypoints with both eyes |
| `VisualKpts.objects_from_record` | visualkpts | Draw objects where their record has them (`true`, or a list of keys) |
| `DatasetGen.relocate_after_release` | datasetgen | Locate a carried object again after each release, where the camera sees it |

A new task needs a task file with a prompt for each object (`DINOSAM.dinosam_prompt.obj1`, ...,
each phrase ending with " ."; `obj1` is the anchor) and for the arm, the hand to keep
(`AriaHands.hand_selection`), and the thresholds that depend on the operator (the files above say
how they were set). Check `preprocess/all_data/*/mask_obj*.png` and the `cfg/` snapshot on the
first takes.
