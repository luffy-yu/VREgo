# Recording takes

The protocol VREgo's takes were recorded with: task 1 with a PICO 4 Ultra (through
[EgoKit](https://arxiv.org/abs/2605.16797)) and a Project Aria Gen 1, task 2 with the PICO
alone. Following it, the released code processes new takes without changes; another task needs
its own task file, simulator config and layout sheet (see `cfg/`).

| | Task 1, `cube_tray` | Task 2, `cube_stack` |
|---|---|---|
| What is done | the green cube onto the white tray | the red block onto the tray, then the cube onto the block's studs |
| Devices | PICO 4 Ultra and Project Aria | PICO 4 Ultra |
| Layouts | 000–040, `cfg/layouts/cube_tray.csv` | 000–040, `cfg/layouts/cube_stack.csv` |
| Takes | 41 per device, about 25 s each | 41, about 25 s each |
| Walk-up | yes: the Aria's single camera needs it to locate the objects | no: standing at the floor mark (`AriaPhases.walk_up: false`) |

The objects: a 5 cm cube (a 3D-printed calibration cube at 2.5×, 38 g), a white tray 26 × 18 cm
outside with a 1.2 cm rim, and a red LEGO block (4.7 × 4.7 × 3.3 cm with four studs, on a
6.3 × 6.3 cm black plate).

Three rules run through everything below:

- **Take *k* of a device is recorded on layout *k*.** Layout 000 is the take that device's
  training holds out.
- **A take that fails is recorded again on its own layout, with the same device,** and both
  attempts go in the log.
- **The layout sheet is fixed once the first counted take exists.** It may be drawn again only
  before that (the dry run below).

## 1. Once, before the first session

### 1.1 The layout sheets

`cfg/layouts/cube_tray.csv` and `cube_stack.csv` are the record of the layouts, drawn with fixed
seeds; `scripts/make_layouts.py` draws them and their printable sheets (six layouts a page).
Coordinates are centimeters from the origin (0, 0), the bottom-left corner of every panel:
x along the tape, y away from you. Each panel shows the tape along its bottom edge, O and the
zone, every object to scale, and the front-left corner of each object with its coordinates.

```bash
bash docker/run.sh python scripts/make_layouts.py --task cube_tray  --out cfg/layouts --pdf /outputs/layouts
bash docker/run.sh python scripts/make_layouts.py --task cube_stack --out cfg/layouts --pdf /outputs/layouts
```

The 100 shared layouts the policies are evaluated on (`*_shared.csv`) are drawn the same way,
from the same ranges with another seed, and no take is recorded on them.

### 1.2 Marks on the counter

- **O**, a small tape cross: the center of the zone in which the first object to be picked up
  stands (the cube in task 1, the block in task 2). On both sheets it is at x 50.0, y 27.5.
- **The tape**: a straight strip parallel to the counter edge, 27.5 cm towards you from O.
  Its zero is the origin (0, 0), 50.0 cm to the left of O; from there a mark every 5 cm, at
  least 65 cm long.
- **The floor mark**, where the walk-up ends: O about 15 cm right of straight ahead, every
  object within about 70 cm of the headset and in the image for the whole take.
- **Free counter**: everything any layout puts on the table lies within x 3.0 to 60.5 cm and
  y 3.0 to 53.0 cm. That rectangle, about 58 × 50 cm, must be clear and on the counter, and so
  must the tape in front of it.
- **A framing square** (optional): a black carpenter's square on the counter that never moves.
  The quick check uses it to place a take recorded alone in a sitting.

An object is placed by its front-left corner, the corner on your side and to the left: along
the tape to its x, then square out from the tape, away from you, to its y, with a set square
or a ruler held square to the tape. Front edge parallel to the tape. The cube with the same face
towards you and on top in every take; the tray with its long side left–right.

### 1.3 Dry run: the layouts at the edges

Before the first counted take, record with each device the layouts at the outer edges of each
sheet (`make_layouts.py` prints them), and process them like counted takes, imported with
`--data-root data/_dryrun` so that they do not take the counted takes' places. Then check:

1. `scripts/check_take.py` ends each report with `gates OK`;
2. every object stays in the image for the whole take: the report's `drawn` lines say
   `out of view in 0 frames`. The PICO sees 76° × 61°, less than the Aria's 90° × 74°;
3. the replay completes the task (section 3).

If one fails because of where the objects stand, move O (the tape moves with it) or the floor
mark, or narrow the ranges (`make_layouts.py --zone-cm`, `--distance-cm`, `--angle-deg`), draw
the sheet again and dry-run again.

### 1.4 The log

Two CSV files, one row per session and one per attempt:

```
sessions.csv   session,date,start,end,task,notes
takes.csv      session,task,device,layout,attempt,recording,time,status,reason
```

`recording` is the PICO episode folder (`episode_<date>_<time>`, named when recording started)
or the Aria file name. `status` is `recorded`, then `kept` or `rejected` once checked.
`reason` says why a take was rejected (the gate `check_take.py` names, an import or MPS
warning, or what went wrong while recording), or `import with --frames FIRST LAST` for a take
the quick check marks TRIM. `scripts/takes.py` reads the log, and `scripts/clean_takes.py`
and the quick check work from it.

### 1.5 The devices

- **PICO 4 Ultra**: the EgoKit recorder with the hand overlay off. The take's `headset.log`
  must say `hand overlay burn-in: OFF`, and the import warns when it does not. Volume + starts a
  take, Volume − stops it.
- **Project Aria Gen 1**: a recording profile with the RGB camera at 30 fps, and MPS (SLAM and
  hand tracking) for every recording.

## 2. A recording session

### 2.1 Before the first take

The same lighting every session. Nothing on the counter but the tape, O and the objects. Both
devices charged. Note the start time in `sessions.csv`.

### 2.2 Order

**Task 1** in blocks of five layouts. The device that records a block first alternates, so that
practice and fatigue fall on both alike. Lay out a layout, record it, lay out the next, through
the block; then the other device records the same five layouts.

| Layouts | First | Then |
|---|---|---|
| 000–004 | Aria | PICO |
| 005–009 | PICO | Aria |
| 010–014 | Aria | PICO |
| ... | alternating | |
| 040 | Aria | PICO |

Any row is a place to stop: both devices then have the same layouts. Layouts 000–020 are
enough for the 10- and 20-take policies; 40 takes need 000–040. About an hour a session (two
rows, 20 takes) is a sensible length in the headset.

**Task 2** after task 1, with the PICO only: 000–040 in order, after a few practice takes.

### 2.3 One take

1. **Lay out** the layout from the sheet: each front-left corner on its mark, front edges
   parallel to the tape. Check the layout number against the log.
2. **Record**:
   1. Task 1: stand one or two steps back, hands at your sides, and start the recorder. Walk up
      to the floor mark **looking at the objects, not your feet**, both hands out of view.
      Stop.
      Task 2: stand on the floor mark from the start, start the recorder, lower the hand out of
      view, and look at the objects, still, for about 2 s. The PICO's two cameras locate the
      objects without a walk-up.
   2. About a second later bring the right hand in from the right, palm down, **thumb and
      index spread wide before the hand comes up**: a half-closed hand coming in reads as a
      grasp.
   3. **Reach the object's height first, stop, then close the fingers quickly**: thumb on the
      face towards you, index on the opposite face.
   4. Lift, carry no higher than about 20 cm at an even pace, set it down on the target, and
      **spread thumb and index wide at once**.
   5. Task 2: with the fingers still spread, back to the cube from the right, not across it;
      the same with the cube onto the block's studs. Keep the head still.
   6. The hand over the table, clear of the objects, fingers spread; everything still for
      2 s. Stop the recorder.
3. **Log** the attempt: layout, attempt number, time, and the recording's name if you have it.
4. If anything went wrong (a fumble, an object pushed, a hand that left the view, a glance at
   the floor), record the layout again at once as attempt 2, and log the first as rejected,
   with what went wrong.

### 2.4 After each PICO block

Pull the new episodes from the headset (EgoKit stores them under `/sdcard/DCIM/Recordings/`;
`adb pull` copies them) and let the import check them. It takes seconds and catches what makes
a take unusable before the layout is gone from the table:

```bash
EGOKIT_EPISODES=<folder of pulled episodes> bash docker/run.sh python scripts/import_egokit_episode.py \
    /egokit/episodes/<episode> --task cube_tray --index <k> --frames auto --check-only
```

Write the episode names into `takes.csv` against their layouts, in recording order. A take the
check warns about (no walk-up in task 1, the right hand tracked in too few frames, too short,
the hand overlay burned in) is recorded again now. With `--task cube_stack` the check does not
look for a walk-up.

After the session, the quick check ([scripts/quickcheck/](../scripts/quickcheck/README.md),
about 7 minutes for 41 takes) measures every take against its layout and names those to record
again. For task 2 it also checks that the block ends on the tray and the cube on the block's
studs.

### 2.5 End of the session

- The end time into `sessions.csv`.
- **Aria**: request MPS (SLAM and hand tracking) for the session's recordings, so that each
  `mps_<name>_vrs/` lands beside its recording; then run the Aria quick check.
- A second copy of the new raw recordings. Charge the devices.

## 3. From raw takes to the experiments

**Cleaned takes.** `scripts/clean_takes.py` cuts every kept take to the frames the pipeline
uses, every stream alike (PICO: video, poses, hand joints and audio; Aria: every VRS stream and
every MPS time series), and leaves the originals as they are. A cleaned take is imported whole;
for the Aria it also pairs each hand result with its RGB frame by timestamp (the raw pipeline
pairs them by position from the end, one or two frames late). `scripts/release_takes.py` then
keeps only what the experiments read and blanks the device identifiers: that is the released
dataset. `scripts/run_experiments.py --data <folder>` processes either.

**Processing takes one by one**, instead of the runner:

```bash
# PICO
EGOKIT_EPISODES=<episodes> bash docker/run.sh python scripts/import_egokit_episode.py /egokit/episodes/<episode> \
    --task cube_tray --index <k> --data-root data/bulk
bash docker/run.sh python -m preprocess.PicoPreprocess --mps_path data/bulk/cube_tray/pico --task cube_tray --range 5 9 --no-gif
# Aria (the recording and its mps_<name>_vrs/ in the folder given)
VREGO_SCRATCH=<folder> bash docker/run.sh python scripts/import_aria_take.py /scratch/<name>.vrs \
    --task cube_tray --index <k> --data-root data/bulk
bash docker/run.sh python -m preprocess.Preprocess --mps_path data/bulk/cube_tray/aria --task cube_tray_aria --range 5 9 --no-gif
```

A raw take is imported with `--frames auto` (from just before the walk-up, or 1.5 s before the
hand comes into view in task 2, to a second before the hand leaves) or with the
`--frames FIRST LAST` the quick check gives for a TRIM. Preprocessing takes about 6–12 minutes
per take on an RTX 3090, one take at a time (two at once can run out of GPU memory).

**Checks.**

```bash
bash docker/run.sh python scripts/check_take.py data/bulk/cube_tray/pico/mps_cube_tray_0{05..09}_vrs \
    --layout-sheet cfg/layouts/cube_tray.csv
bash docker/run.sh python -m sim.replay_demo --cfg cfg/sim/cube_tray.yaml \
    --sessions data/bulk/cube_tray/pico/mps_cube_tray_0{05..09}_vrs --out /outputs/replay --tag 005-009
```

For the Aria: `data/bulk/cube_tray/aria/...` and `cfg/sim/cube_tray_aria.yaml`. For task 2:
`check_take.py ... --pair obj2 obj1 --grasps 2 --layout-sheet cfg/layouts/cube_stack.csv`, and
the replay with `cfg/sim/cube_stack.yaml --retarget` (each move aimed at its target's place in
the simulation). Task 2 has no walk-up, so `check_take.py` skips its approach gate for it.

**Keep or reject.** A take is kept when its import (Aria: MPS too) went through and
`check_take.py` ends its report with `gates OK`. Its replay does not decide it: a take that
passes the gates is trained on either way, and the replay rate is reported beside the policy's.
Otherwise it is rejected: `takes.csv` gets the reason, and the layout is recorded again with the
same device. Watch the summary of `check_take.py` over all of a device's kept takes:

- **separation error**: its spread should stay within 1 cm. One take more than about 2 cm off
  means the layout was set wrong or an object was located wrong: look at it before going on;
- **line of sight**: where the hand is at the grasp, along and across the line of sight;
- **the replay rate**.

When two takes of one block fail for the same reason, find the cause before recording more.
