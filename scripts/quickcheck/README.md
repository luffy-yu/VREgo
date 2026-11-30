# Quick check of raw takes

Which layouts must be recorded again, decided from the raw takes right after a session, before
any preprocessing. For both tasks on the PICO (`cube_tray`; `cube_stack`, the block and the cube
found by color and two moves), and for task 1 on the Aria (below). 41 PICO takes of task 1
take about 4.4 minutes on an RTX 3090, half of it decoding video; 41 of task 2 about 7.

The import check (`scripts/import_egokit_episode.py --check-only`, [docs/RECORDING.md](../../docs/RECORDING.md))
looks at one take's streams. This also measures the layout itself (where the cube and tray
stood against the sheet, and whether the take is on the layout the log says) and what the
pipeline will make of the take.

## Running it

```bash
python scripts/quickcheck/run_quickcheck.py --task cube_tray --device pico \
    --takes <your takes.csv> --episodes-root <folder of EgoKit episodes> --recordings-like 20261017 \
    --work <work folder> --out <report folder> \
    --sam2-python <python with sam2> --sam2-repo <facebookresearch/sam2 checkout>
```

- **Interpreters.** The driver, and with it stages 1–3 and 5–7, runs with Python 3.10 or later
  and NumPy, SciPy, OpenCV, h5py and PyYAML; the stages import `preprocess.PicoSource`,
  `preprocess.AriaPhasesOps` and `scripts/import_egokit_episode.py` from this repository.
  Stage 4 needs SAM 2.1: an interpreter with the `sam2` package, a checkout of
  facebookresearch/sam2 for its configs, and the SAM 2.1 large checkpoint
  (`--sam2-python`, `--sam2-repo`). The check has not been tried in the container image.
- **Which takes.** The rows of the recording log (`takes.csv`, [docs/RECORDING.md](../../docs/RECORDING.md))
  for `--task` and `--device`; narrow them with `--recordings-like` (a date) or
  `--status recorded`. Each row's `layout` is the layout the take is checked against. Without a
  log: `--episodes <dir> ... --first-layout N`.
- **`--work`** holds the intermediate files, about 8 MB a take (stills, masks, cube tracks).
  `--from-stage N` runs again from stage N.
- **`--out`** gets `report.txt` (the verdict per take, a table and summaries),
  `quickcheck.json` (every number of every stage) and `sheets/` (contact sheets: end of the
  walk-up, grasp, release, end with the tray mask, and the runtime's left hand).

## The stages

| | Script | What it does |
|---|---|---|
| 1 | `s1_streams.py` | Files against `metadata.json`'s hashes; the import's own check on the frames `--frames auto` keeps; the pipeline's phases (`AriaPhasesOps`) and grasp label (`AriaHands` rules), with the task file's settings; extra closures after the last release, and the `--frames` that trims them off; pinch point, frame timing, pose jumps, the left hand; groups the takes into world frames |
| 2 | `s2_video.py` | Every frame, both eyes: the green cube (and in task 2 the red block) by color, triangulated into the world; full-size stills |
| 3 | `s3_cube.py` (task 1) | Cube start, end and moves; the sheet fitted per world frame, so the cube's placement error; the grasp along and across the line of sight; the cube's heading (a 5 cm box fitted to its silhouette); prompts for the tray |
| 3 | `s3_stack.py` (task 2) | Block and cube: starts against the sheet (fitted to both), the block's end on the tray's floor, the cube's end on the block's studs (over its center, risen by its height), whether either was pushed or bumped, each object inside the image in every kept frame, both grasps along and across the line of sight, both headings; prompts for the tray |
| 4 | `s4_tray_sam2.py` | SAM 2.1 masks of the tray (white on a white counter: color cannot find it) |
| 5 | `s5_tray.py` | The tray's footprint on the table: position, angle and size against the sheet, whether it moved, whether its center leaves the image |
| 6 | `s6_order.py` | Which layout each take matches, holding the take out of its world frame's fit; the framing square |
| 7 | `s7_report.py` (task 1), `s7_stack_report.py` (task 2) | Verdict, report, contact sheets |

`run_quickcheck.py` picks stages 3 and 7 by the task (`qc_common.TASKS`: which object is the
tray, which are found by color, the moves).

The headset's world frame stays put while it is worn and is recentered when it goes back on,
so the layout sheet can be fitted to all the takes of one sitting at once. Stage 1 starts a new
group after a break of more than ten minutes, or where the wearer stands more than 30 cm from
the previous take's spot. Check the report's "World frames" lines; `--world-frames "0-9,10-19"`
sets the groups by hand.

## The verdict

`RE-RECORD` when the take fails a test that `scripts/check_take.py` applies as a gate after
preprocessing, measured here on the raw take:
- an approach of under 30 frames (task 1);
- the right hand tracked under 95 % from entry to release;
- no two clear fingertip states;
- the tray's center out of view.

It is also given for the recording guide's reasons to record a layout again:
- a file problem, or the hand overlay burned in;
- an import warning, other than for the hand the task does not use;
- the grasp label not closing once per move;
- the cube or tray more than 2 cm from its mark, the tray turned more than 10°, or the cube-tray distance more than 2 cm off;
- the cube not ending on the tray, or the tray moving more than 3 cm;
- the take matching another layout better than its own.

`LOOK` covers smaller deviations (1–2 cm, tray turned 5–10°, the cube turned over 10°, the cube
moving over 3 cm outside the carry, the grasp beyond 0.70 m), split phases, dropped frames and
pose jumps. The thresholds are at the top of `s7_report.py`.

For task 2 (`s7_stack_report.py`):
- `RE-RECORD` also when the block does not end on the tray's floor, when the cube ends more than
  2 cm from the block's center, or when it does not rise as far as the block's height;
- `TRIM` when the take's only fault is extra closures of the label after the last release, with
  the hand out of the image. The report gives the `--frames FIRST LAST` that ends the take
  before them, and the label is derived again on that range;
- no approach is asked for, because task 2 is recorded standing at the mark
  (`AriaPhases.walk_up: false` in `cube_stack.yaml`). The import neither warns about one nor
  looks for one.

## Limits

- **The two cube tasks only** (`qc_common.TASKS`). Objects are found by color: the cube by its
  green and the block by its red, saturated far beyond the operator's skin. The tray is found
  by SAM 2.1 where the sheet puts it.
- **Task 2's block, once the cube is on it,** shows only its lower sides. Its red center then
  drops and shifts by about 2 cm, so whether stacking moved the block is judged by the cube: it
  ends where the block stood.
- A take alone in its world frame has no other takes to fit to. It is placed with the
  **framing square** (a black carpenter's square on the counter, found in each take and checked
  to stay put). Without one it falls back to the layout's shape, and similar layouts can then
  be confused.
- The cube's heading is good to about ±1.5°: the silhouette changes little over a degree or
  two, and a slightly different starting point for the fit moves it that much. (The run itself
  is deterministic: the same takes give the same numbers.)
- Not checked: segmentation, point tracking, keypoint location, the replay.
  `scripts/check_take.py` after preprocessing still decides what is kept.

## Aria takes

```bash
python scripts/quickcheck/run_aria_quickcheck.py --aria-dir <folder of Aria recordings> --task cube_tray \
    --work <work folder under ./outputs> --out <report folder>
```

The recordings stay where Aria Studio put them (`<uuid>.vrs`, `<uuid>.vrs.json`,
`mps_<uuid>_vrs/`). Their order by `start_time` in the `.vrs.json` gives the layouts
(`--first-layout`). `--status` prints each take's MPS state (complete, uploading, processing,
writing, failed). A take is checked once its MPS output is complete, and running the driver
again checks the ones that have finished since.

| | Script | What it does |
|---|---|---|
| 1 | `aria_s1_take.py` | In the container, which has projectaria_tools. It covers MPS's status and health checks and the pipeline's frame pairing and auto-trim (`scripts/aria_frames_auto.py`). It runs the phases and the grasp label from MPS's fingertips, choosing as the move the closure nearest the cube, and records what the take does after the release. Every kept frame is undistorted into the pipeline's 640 x 480 view, and the green cube is cast onto the table plane (MPS semidense points). It also writes the stills and the tray prompts |
| 2 | `s4_tray_sam2.py` | As for the PICO, `--only-missing` |
| 3 | `aria_s3_layout.py` | The tray's footprint, the framing square, and the layout. Every Aria recording has its own MPS world frame, so the square is the reference: one fit over all takes, refitted without outliers, and each take matched with a fit made without it |
| 4 | `aria_s4_report.py` | The PICO thresholds plus MPS's own checks. TRIM marks a take whose only gate failures come after the release, with the `frames.json` that keeps it |

Two Aria facts the stages rely on:
- `distort_by_calibration` renders the rotated pinhole's intrinsics in the fisheye's orientation,
  so the portrait image's geometry is the fisheye frame. The pipeline's frame (the rotated pinhole)
  only fits after its `np.rot90`.
- The pipeline pairs hand result j with RGB frame `n_rgb - n_hands + j`.

The check is validated by MPS's own pinch point, which lands on the fingertips in the grasp
still.

## What it found on the released takes

- **Task 1, PICO (41 takes):** all OK. Every take is on its own layout; the cubes and trays
  stood within 0.7 cm of their marks, and the trays within 1.6° of square; every cube was set
  down near the tray's center; one grasp per take, with the hand tracked throughout. In 22
  takes the PICO runtime reports the right hand's shadow on the counter as a left hand. The
  pipeline keeps only the right hand, so this is harmless here, and it is where the import's
  "LEFT HAND tracked on only N %" warning comes from.
- **Task 1, Aria:** two layouts were recorded again (the hand withdrew out of view reading
  closed; the head turned during the walk-up, so the approach gate failed), and four takes were
  trimmed by hand (the hand still tracked while the wearer turned away).
- **Task 2, PICO (41 takes, standing at the mark):** one layout recorded again (its tray stood
  6.2 cm from its mark, x and y swapped); two takes trimmed (005, 031: the hand left the image
  after the last release and, still tracked, read closed). Every block and cube stood within
  0.6 cm of its mark; every block ended on the tray's floor, and every cube 0.1–0.8 cm from the
  block's center; no object's place left the image in any frame; the grasps were at 0.49–0.60 m.
