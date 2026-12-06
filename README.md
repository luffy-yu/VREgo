# VREgo: Consumer VR Headsets for Learning Robot Manipulation from Egocentric Demonstrations

[Paper](https://arxiv.org/abs/2611.07272) · [Project page](https://vrego.chuange.org/) ·
[Dataset](https://huggingface.co/datasets/pVcixq/VREgo) · [EgoKit](https://arxiv.org/abs/2605.16797) ·
[EgoKit app](https://drive.google.com/file/d/1qU5-A4QHL7O5TO0ybz592ocjp1LMaFnV/view?usp=drive_link)

VREgo trains robot manipulation policies from demonstrations recorded on consumer VR headsets.
This repository instantiates it on one such headset, the PICO 4 Ultra, recorded with
[EgoKit](https://arxiv.org/abs/2605.16797): on-device head and hand tracking and stereo object
localization let the operator begin a demonstration at the table. The pipeline turns each
recorded take into training data for a flow-matching policy, checks it, and evaluates the
policies in simulation, on a MuJoCo model of a Trossen WidowX AI arm. It also processes Project
Aria Gen 1 recordings of the same task, for comparison.

Two tabletop tasks, recorded by one operator on 41 layouts each:

- **Task 1 (`cube_tray`)**: a 5 cm cube onto a tray, recorded with both the PICO and the Aria.
- **Task 2 (`cube_stack`)**: a block onto the tray, then the cube onto the block's studs,
  recorded with the PICO alone, standing at the table. For this task the training records are
  rewritten for a gripper before training, and rules for executing the policy's output guide
  release timing, grasp position and placement.

The [paper](https://arxiv.org/abs/2611.07272) reports the results, and how far they generalize:
the task-2 rules were designed on the same 100 simulated layouts used to score them, with one
training seed.

## What is here

|                     |                                                                                                                                                                                                                                                                                                                                                                            |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `preprocess/`       | From a take to training data: device stage (PICO: `PicoSource`, `PicoCam`, `PicoHands`; Aria: VRS + MPS), phases and grasp label, segmentation (Grounding DINO + SAM 2, propagated between keyframes), point tracks (CoTracker), object keypoints located with both eyes (`PicoStereo`) or by triangulation, the arm removed (LaMa), keypoints drawn, `training_data.json` |
| `training/`         | The flow-matching policy and its trainer                                                                                                                                                                                                                                                                                                                                   |
| `inference/`        | The policy wrapper, controller and control loop, which the simulator drives                                                                                                                                                                                                                                                                                                |
| `sim/`              | The simulated rig and evaluation: scenes rebuilt from takes or from layout sheets, replay of a take's own hand path, closed-loop episodes (`run_sim`), and the task-2 execution rules (`execution_rules`)                                                                                                                                                                  |
| `scripts/`          | Imports (`import_egokit_episode`, `import_aria_take`), quality gates (`check_take`), open-loop evaluation, the task-2 record rewriting (`rewrite_records`), the experiment runner (`run_experiments`), and the tools for recording takes (`quickcheck/`, `make_layouts`, `clean_takes`, `release_takes`)                                                                   |
| `cfg/`              | Preprocessing task files, simulator configs, training configs, layout sheets and the shared layouts' cameras                                                                                                                                                                                                                                                               |
| `docker/`           | The container image, its launcher and its self-check                                                                                                                                                                                                                                                                                                                       |
| `docs/RECORDING.md` | How the takes were recorded, and how to record your own                                                                                                                                                                                                                                                                                                                    |

## Requirements

- An NVIDIA GPU with 24 GB or more (developed on an RTX 3090; the experiments ran on an H200),
  and a driver for CUDA 12.1 or later.
- Docker: on Linux with the NVIDIA Container Toolkit, or Docker Desktop with the WSL 2 backend
  on Windows (run the commands from Git Bash).
- About 250 GB of disk for all the processed takes, runs and outputs, and about 25 GB for the
  image.
- Internet access for the image build and the first runs, which download the models (Grounding
  DINO, SAM 2, CoTracker, LaMa) into the Docker volume `vrego_cache`.

## Setup

```bash
docker build -f docker/Dockerfile -t vrego:latest .     # about 15-40 minutes
bash docker/run.sh bash docker/verify.sh                 # must end with ALL CHECKS PASSED
```

`docker/run.sh` runs any command in the container, with this repository mounted at
`/workspace/VREgo`, the processed takes and the runs in the Docker volumes `vrego_data` and
`vrego_runs`, and `./outputs` at `/outputs` (its header lists the options).

## Data

The released takes are on Hugging Face as
[EgoKit/VREgo](https://huggingface.co/datasets/EgoKit/VREgo): 41 PICO and 41 Aria takes of
task 1 and 41 PICO takes of task 2 (11.7 GB), each cut to the frames the pipeline uses, with a
`manifest.csv` per task and device and the layout sheets. Only what the experiments read is
included: video, head pose, hand tracking and calibration. The dataset is licensed CC BY-NC 4.0.

```bash
pip install -U huggingface_hub          # provides the hf command
hf download EgoKit/VREgo --repo-type dataset --local-dir /path/to/dataset
```

## Reproducing the experiments

One command runs every step, resumable at any point:

```bash
python3 scripts/run_experiments.py --data /path/to/dataset --root /path/to/work plan   # what will run
python3 scripts/run_experiments.py --data /path/to/dataset --root /path/to/work smoke  # take 001 of each task and device
python3 scripts/run_experiments.py --data /path/to/dataset --root /path/to/work all
```

It imports and preprocesses every take, checks and replays them, trains the policies (task 1:
10, 20 and 40 takes per device, the 40-take runs with three seeds; task 2: 10, 20 and 40 takes),
evaluates them open loop on the held-out take and in the simulator on the recorded layouts and
on 100 shared layouts that no take recorded, rewrites the task-2 records, retrains the 40-take
task-2 policy on them and evaluates it with the execution rules over four noise seeds. It writes
`results/results.md` under `--root`. `--gpus` picks the GPUs (`any` on Docker Desktop); `status`
shows the progress. On one H200 the whole run took about four days, most of it training.

The stages one by one, for a single take or policy:

```bash
# import and preprocess (PICO; the Aria: scripts/import_aria_take.py, preprocess.Preprocess, --task cube_tray_aria)
EGOKIT_EPISODES=/path/to/dataset/cube_tray/pico bash docker/run.sh python scripts/import_egokit_episode.py \
    /egokit/episodes/<episode> --task cube_tray --index 1 --data-root data/bulk
bash docker/run.sh python -m preprocess.PicoPreprocess --mps_path data/bulk/cube_tray/pico --task cube_tray --range 1 1

# quality gates, and the take's own hand path through the simulated arm
bash docker/run.sh python scripts/check_take.py data/bulk/cube_tray/pico/mps_cube_tray_001_vrs --layout-sheet cfg/layouts/cube_tray.csv
bash docker/run.sh python -m sim.replay_demo --cfg cfg/sim/cube_tray.yaml --sessions data/bulk/cube_tray/pico/mps_cube_tray_001_vrs --out /outputs/replay

# train, then evaluate on the 100 shared layouts
bash docker/run.sh python -m training.FlowMatchingTrainer --task cube_tray --exp bulk --job pico40
bash docker/run.sh python -m sim.run_sim --cfg cfg/sim/cube_tray.yaml --set policy.ckpt=./runs/cube_tray/bulk/pico40/latest.pt \
    --layout sheet:cfg/layouts/cube_tray_shared.csv --out /outputs/sim_cube_tray_pico --tag pico40_shared
bash docker/run.sh python -m sim.summarize /outputs/sim_cube_tray_pico
```

### Task 2: rewritten records and execution rules

```bash
# the records rewritten for a gripper (images untouched), and the policy retrained on them
bash docker/run.sh python scripts/rewrite_records.py --sessions data/bulk/cube_stack/pico --out data/rewritten/cube_stack/pico
bash docker/run.sh python -m training.FlowMatchingTrainer --task cube_stack --exp rewritten --job pico40

# evaluated with the rules, one noise seed per run (the paper: 0-3)
bash docker/run.sh python -m sim.run_sim --cfg cfg/sim/cube_stack.yaml --set policy.ckpt=./runs/cube_stack/rewritten/pico40/latest.pt \
    --layout sheet:cfg/layouts/cube_stack_shared.csv --rules --seed 0 --out /outputs/rules --tag pico40_rules_s0
```

`sim/execution_rules.py` describes each rule. The `rules` section of `cfg/sim/cube_stack.yaml`
switches them one at a time (`--set rules.from_above=false`, for example), and
`run_experiments.py --ladder` evaluates every step of the paper's ladder. The rules assume the
shared sheet layouts, and the placement and reach rules locate objects by their keypoints on the
simulated bodies.

## Recording your own takes

The PICO takes are recorded with EgoKit's app for the PICO 4 Ultra:
[download the APK](https://drive.google.com/file/d/1qU5-A4QHL7O5TO0ybz592ocjp1LMaFnV/view?usp=drive_link).

> [!NOTE]
> This version of EgoKit requires a license. For a demo, contact [liuchuany@acm.org](mailto:liuchuany@acm.org) and provide the device ID shown within the App.

[docs/RECORDING.md](docs/RECORDING.md) is the protocol the takes were recorded with: the layout
sheets and the marks on the counter, the order of a session, one take step by step, and the log.
`scripts/quickcheck/` checks raw takes right after a session, before any preprocessing, and
`scripts/clean_takes.py` and `scripts/release_takes.py` turn them into takes like the released
ones.

## Relation to HumanEgo

VREgo starts from the released implementation of
[HumanEgo](https://github.com/TX-Leo/HumanEgo) (Wang et al., 2026), and keeps its representation
of a demonstration and its policy. What VREgo adds or changes, each an option of the task files
where it touches preprocessing:

- the PICO 4 Ultra as a capture device (EgoKit episodes, MPS-shaped hand records from the
  headset's tracking) and stereo localization of object keypoints, with keypoints on edges
  along the stereo baseline placed on their object's plane or edge;
- recording without a walk-up (`AriaPhases.walk_up: false`);
- a grasp threshold per take, and the hand counted open until it is in the image;
- objects drawn into the training images from their record, and carried objects located again
  after each release, in the data and in the simulator;
- segmentation with SAM 2 propagating masks between keyframes;
- fixes to the released code: batch preprocessing no longer drops every recording after the
  first, the grasp output is decoded at 0.622 rather than 0.5, the control loop runs under
  NumPy 2, and cleaned Aria takes pair hand results with images by timestamp;
- a MuJoCo simulator in place of the real robot, built on the reference's control loop;
- for task 2, records rewritten for a gripper and rules for executing the policy's output.

## License

This repository is distributed under the [PolyForm Noncommercial License 1.0.0](LICENSE), the
license of HumanEgo's released implementation, which it is based on: noncommercial use only. The
models it downloads at run time, and MuJoCo Menagerie's arm model, come under their own licenses.

## Citation

```bibtex
@article{yu2026vrego,
  title         = {{VREgo}: Consumer {VR} Headsets for Learning Robot Manipulation from Egocentric Demonstrations},
  author        = {Yu, Liuchuan},
  year          = {2026},
  eprint        = {2611.07272},
  archiveprefix = {arXiv},
  primaryclass  = {cs.RO},
  url           = {https://arxiv.org/abs/2611.07272}
}

@article{yu2026egokit,
  title   = {{EgoKit}: Towards Unified Low-Cost Egocentric Data Collection with Heterogeneous Devices},
  author  = {Yu, Liuchuan and Murat, Erdem and Wang, Beichen and Zeng, Yan and Luo, Tingting and Zhou, Huizhen and
             Li, Shanghao and Feng, Huining and Zhao, Zhigen and Yang, Ning and Jing, Ke and Liu, Yunhao and Sheng, Ruoya},
  journal = {arXiv preprint arXiv:2605.16797},
  year    = {2026}
}
```
