#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VREgo's experiments, from the released takes to the report: every take imported and
preprocessed, checked and replayed, the training runs, their evaluation in the simulator and open
loop, and for task 2 the records rewritten for a gripper, the policy retrained on them and
evaluated with the execution rules.

    python3 scripts/run_experiments.py --data /path/to/dataset --root /path/to/work plan    # the jobs; nothing runs
    python3 scripts/run_experiments.py --data ... --root ... smoke    # take 001 of each task and device
    python3 scripts/run_experiments.py --data ... --root ... all      # every stage below, in order
    python3 scripts/run_experiments.py --data ... --root ... train --only pico40 aria40
    python3 scripts/run_experiments.py --data ... --root ... status
    python3 scripts/run_experiments.py --data ... --root ... stop     # stop this runner's containers

--data is the dataset as released (README.md, "Data"): cube_tray/pico, cube_tray/aria and
cube_stack/pico, each with its takes and a manifest.csv. --root is any directory with room
(about 250 GB for everything): data/, runs/ and outputs/ go there, mounted into the container,
and the runner's own logs/, state/ and results/.

Stages, in this order:
  prepare     the Aria devignetting masks, fetched once into preprocess/ (if Aria takes are selected)
  import      every take of the manifests into data/bulk (the takes are already cut to the frames used)
  preprocess  the nine stages per take (PICO: preprocess.PicoPreprocess, Aria: preprocess.Preprocess)
  check       scripts/check_take.py over each task and device's takes, against the layout sheet
  replay      sim/replay_demo.py: each take's own hand path through the simulated arm
              (task 2 aimed at each move's target, --retarget)
  cameras     sim/sheet_camera.py: each device's camera for the shared layouts, from takes 001-040.
              The repository ships the cameras of the reported runs (cfg/layouts/*_camera_*.json);
              this stage only writes a missing one, or all of them with --redo cameras
  rewrite     scripts/rewrite_records.py: the task-2 records rewritten for a gripper, into data/rewritten
  train       cfg/training/<task>/bulk/*.yaml: 10 runs for task 1 (both devices), 3 for task 2; and
              cfg/training/cube_stack/rewritten/pico40.yaml on the rewritten records
  evaluate    per bulk policy: the open-loop error on take 000 (its own device's, and for task 1 the
              other device's too) and the simulator on its device's recorded layouts and on the 100
              shared ones; the rewritten task-2 policy on the shared layouts with the execution rules
              (sim/execution_rules.py), one run per noise seed (--rule-seeds; --ladder adds the
              rules one at a time, as in the paper)
  report      results/results.md and .json: the measures of the paper, the paired comparison of the
              two devices, the task-2 rules, and the costs, from logs/steps.csv

Each job runs in the container (docker/run.sh) with one GPU of its own, or none, and leaves
state/<stage>/<job>.done when it succeeds. A stage run again skips what is done (--redo runs it
all again), so the runner can be stopped and started at any point. Every job writes
logs/<stage>/<job>.log, and one line to logs/steps.csv when it ends.

Standard library only, Python 3.8 or later. The container image is vrego:latest (VREGO_IMAGE
overrides it); the model cache is the Docker volume vrego_cache.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import glob
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

STAGES = ["prepare", "import", "preprocess", "check", "replay", "cameras", "rewrite", "train", "evaluate", "report"]
# What differs between the tasks. Task files: cfg/preprocess/tasks/; simulator configs: cfg/sim/.
TASKS = {
    "cube_tray": {"devices": ["pico", "aria"],
                  "preprocess": {"pico": "cube_tray", "aria": "cube_tray_aria"},
                  "sim": {"pico": "cube_tray", "aria": "cube_tray_aria"},
                  "check_args": [], "replay_args": [], "transfer": True},
    "cube_stack": {"devices": ["pico"],
                   "preprocess": {"pico": "cube_stack"},
                   "sim": {"pico": "cube_stack"},
                   "check_args": ["--pair", "obj2", "obj1", "--grasps", "2"], "replay_args": ["--retarget"],
                   "transfer": False},
}
SMOKE_LAYOUTS = [1]
# The task-2 rules, added one at a time (the paper's ladder): run_sim overrides per row. "rules"
# is every rule; "plain" is the retrained policy executed as trained.
LADDER = {
    "plain": None,
    "commitment": ["rules.grasp=false", "rules.placement=false", "rules.reach=false", "rules.from_above=false"],
    "grasp": ["rules.placement=false", "rules.reach=false", "rules.from_above=false"],
    "placement": ["rules.reach=false", "rules.from_above=false"],
    "reach": ["rules.from_above=false"],
    "rules": [],
}
REWRITTEN = "data/rewritten/cube_stack/pico"
MASKS_URL = "https://www.projectaria.com/async/sample/download/?bucket=core&filename=devignetting_masks_bin.zip"
PRINT_LOCK = threading.Lock()


def say(msg: str) -> None:
    with PRINT_LOCK:
        print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


@dataclass(frozen=True)
class Take:
    task: str
    device: str
    layout: int
    recording: str                 # PICO: the episode directory; Aria: <uuid>.vrs

    @property
    def session(self) -> str:
        """The session's path inside the container (relative to the repo)."""
        return f"data/bulk/{self.task}/{self.device}/mps_{self.task}_{self.layout:03d}_vrs"

    @property
    def name(self) -> str:
        return f"{self.task}_{self.device}_{self.layout:03d}"


def manifest_takes(data: str, task: str, device: str) -> List[Take]:
    """The takes of one task and device, from the dataset's <task>/<device>/manifest.csv."""
    p = os.path.join(data, task, device, "manifest.csv")
    if not os.path.exists(p):
        return []
    with open(p, newline="") as f:
        return sorted((Take(task, device, int(r["layout"]), r["recording"].strip()) for r in csv.DictReader(f)),
                      key=lambda t: t.layout)


@dataclass
class Job:
    stage: str
    name: str                                  # unique in its stage, used in file names
    cmd: List[str]                             # inside the container, from the repo
    gpu: bool = True
    env: Dict[str, str] = field(default_factory=dict)
    product: Optional[Callable[[], bool]] = None   # True once what the job makes exists
    ok_rc: tuple = (0,)
    note: str = ""                             # kept in the .done marker
    host: Optional[Callable[[], int]] = None   # run on the host instead of in a container
    keep_log: Optional[str] = None             # copy the job's output here as well


class Runner:
    def __init__(self, a):
        self.a = a
        self.root = os.path.abspath(a.root)
        self.data = os.path.abspath(a.data)
        self.tasks = a.tasks
        self.devices = a.devices
        self.layouts = a.layouts
        self.suffix = "" if self.layouts is None else "_layouts-" + "-".join(f"{k:03d}" for k in self.layouts)
        self.steps_lock = threading.Lock()
        self.stop = threading.Event()
        self.failed: List[Job] = []
        self.quiet = False
        self.held: Dict[str, int] = {}

    def hold(self, stage: str, msg: str) -> None:
        """A job that cannot be made yet: said, or (status) counted."""
        self.held[stage] = self.held.get(stage, 0) + 1
        if not self.quiet:
            say(msg)

    # ---- paths ------------------------------------------------------------------------------
    def host(self, p: str) -> str:
        """A path as the container sees it (relative to the repo, or /outputs/...) on the host."""
        p = p[2:] if p.startswith("./") else p
        for prefix, base in (("data/", "data"), ("runs/", "runs"), ("/outputs/", "outputs")):
            if p.startswith(prefix):
                return os.path.join(self.root, base, p[len(prefix):])
        return os.path.join(REPO, p)

    def marker(self, job: Job, kind: str) -> str:
        return os.path.join(self.root, "state", job.stage, f"{job.name}.{kind}")

    def done(self, stage: str, name: str) -> bool:
        return os.path.exists(os.path.join(self.root, "state", stage, f"{name}.done"))

    def takes(self, task: Optional[str] = None, device: Optional[str] = None) -> List[Take]:
        out = []
        for t_, d_ in self.task_devices():
            if (task and t_ != task) or (device and d_ != device):
                continue
            out += [t for t in manifest_takes(self.data, t_, d_) if self.layouts is None or t.layout in self.layouts]
        return out

    def task_devices(self):
        for task in self.tasks:
            for dev in TASKS[task]["devices"]:
                if dev in self.devices:
                    yield task, dev

    def is_done(self, job: Job) -> bool:
        p = self.marker(job, "done")
        if not os.path.exists(p):
            return False
        if job.note:
            try:
                note = json.load(open(p)).get("note", "")
            except (OSError, ValueError):
                note = ""
            if note != job.note:
                say(f"{job.stage}/{job.name} was done with {note or 'other settings'}, not {job.note}: it runs again")
                return False
        return True

    # ---- the stages --------------------------------------------------------------------------
    def jobs_prepare(self) -> List[Job]:
        masks = os.path.join(REPO, "preprocess", "aria_devignetting_masks")
        if "aria" not in self.devices or not any(d == "aria" for _, d in self.task_devices()) or os.path.isdir(masks):
            return []
        # fetched once here; preprocess/AriaCam.py would fetch them itself, but parallel jobs race
        sh = (f'curl -fL -o /tmp/devignetting_masks.zip "{MASKS_URL}" && '
              'unzip -o /tmp/devignetting_masks.zip -d preprocess/aria_devignetting_masks')
        return [Job("prepare", "aria_devignetting_masks", ["bash", "-c", sh], gpu=False,
                    product=lambda: os.path.isdir(masks))]

    def jobs_import(self) -> List[Job]:
        jobs = []
        for t in self.takes():
            src = os.path.join(self.data, t.task, t.device)
            if t.device == "pico":
                cmd = ["python", "scripts/import_egokit_episode.py", f"/egokit/episodes/{t.recording}", "--task", t.task,
                       "--index", str(t.layout), "--data-root", "data/bulk", "--force"]
                jobs.append(Job("import", t.name, cmd, gpu=False, env={"EGOKIT_EPISODES": src},
                                product=lambda t=t: os.path.isdir(os.path.join(self.host(t.session), "egokit"))))
            else:
                cmd = ["python", "scripts/import_aria_take.py", f"/scratch/{t.recording}", "--task", t.task,
                       "--index", str(t.layout), "--data-root", "data/bulk", "--force"]
                jobs.append(Job("import", t.name, cmd, gpu=True, env={"VREGO_SCRATCH": src},
                                product=lambda t=t: os.path.exists(os.path.join(self.host(t.session), "sample.vrs"))))
        return jobs

    def jobs_preprocess(self) -> List[Job]:
        jobs = []
        for t in self.takes():
            module = "preprocess.PicoPreprocess" if t.device == "pico" else "preprocess.Preprocess"
            task_file = TASKS[t.task]["preprocess"][t.device]
            cmd = ["python", "-m", module, "--mps_path", f"data/bulk/{t.task}/{t.device}", "--task", task_file,
                   "--range", str(t.layout), str(t.layout), "--no-gif"]
            jobs.append(Job("preprocess", t.name, cmd, note=task_file,
                            product=lambda t=t: bool(glob.glob(os.path.join(self.host(t.session), "preprocess", "all_data", "*",
                                                                            "training_data.json")))))
        return jobs

    def jobs_check(self) -> List[Job]:
        jobs = []
        for task, dev in self.task_devices():
            sessions = [t.session for t in self.takes(task, dev)]
            if not sessions:
                continue
            out = f"/outputs/bulk/check_{task}_{dev}{self.suffix}.json"
            cmd = ["python", "scripts/check_take.py", *sessions, "--layout-sheet", f"cfg/layouts/{task}.csv",
                   *TASKS[task]["check_args"], "--json", out]
            # check_take.py exits 1 when a take misses a gate: a result, not a failure
            jobs.append(Job("check", f"{task}_{dev}{self.suffix}", cmd, gpu=False, ok_rc=(0, 1),
                            product=lambda out=out: os.path.exists(self.host(out))))
        return jobs

    def jobs_replay(self) -> List[Job]:
        jobs = []
        for task, dev in self.task_devices():
            sessions = [t.session for t in self.takes(task, dev)]
            if not sessions:
                continue
            out = f"/outputs/bulk/replay_{task}_{dev}{self.suffix}"
            cmd = ["python", "-m", "sim.replay_demo", "--cfg", f"cfg/sim/{TASKS[task]['sim'][dev]}.yaml",
                   "--sessions", *sessions, "--out", out, "--tag", "replay", *TASKS[task]["replay_args"]]
            jobs.append(Job("replay", f"{task}_{dev}{self.suffix}", cmd,
                            product=lambda out=out: os.path.exists(os.path.join(self.host(out), "replay.json"))))
        return jobs

    def jobs_cameras(self) -> List[Job]:
        jobs = []
        for task, dev in self.task_devices():
            if not os.path.exists(os.path.join(REPO, "cfg", "layouts", f"{task}_shared.csv")):
                continue
            out = f"cfg/layouts/{task}_camera_{dev}.json"
            if os.path.exists(self.host(out)) and "cameras" not in self.a.redo:
                continue                               # shipped with the repository: the reported runs' camera
            cmd = ["python", "-m", "sim.sheet_camera", "--cfg", f"cfg/sim/{TASKS[task]['sim'][dev]}.yaml",
                   "--sheet", f"cfg/layouts/{task}.csv", "--demo-root", f"data/bulk/{task}/{dev}", "--takes", "1", "40",
                   "--out", out, "--check", f"cfg/layouts/{task}_shared.csv"]
            jobs.append(Job("cameras", f"{task}_{dev}", cmd, gpu=False, product=lambda out=out: os.path.exists(self.host(out))))
        return jobs

    def missing_preprocessed(self, task: str, dev: str, n: int) -> List[int]:
        return [k for k in range(n + 1) if not self.done("preprocess", f"{task}_{dev}_{k:03d}")]

    def jobs_rewrite(self) -> List[Job]:
        if "cube_stack" not in self.tasks or "pico" not in self.devices:
            return []
        missing = self.missing_preprocessed("cube_stack", "pico", 40)
        if missing and not self.a.ignore_missing:
            self.hold("rewrite", "rewrite/cube_stack_pico: held back, takes not preprocessed yet: "
                      + ", ".join(f"{k:03d}" for k in missing[:12]) + (" ..." if len(missing) > 12 else ""))
            return []
        cmd = ["python", "scripts/rewrite_records.py", "--sessions", "data/bulk/cube_stack/pico", "--out", REWRITTEN,
               "--write-bias", "/outputs/bulk/rewrite_bias_cube_stack_pico.json"]
        return [Job("rewrite", "cube_stack_pico", cmd, gpu=False,
                    product=lambda: bool(glob.glob(os.path.join(self.host(REWRITTEN), "*", "preprocess", "all_data"))))]

    def runs(self):
        """(task, exp, job, device, training takes) of every training config of the selected tasks and devices."""
        for task in self.tasks:
            for exp in ("bulk", "rewritten"):
                for p in sorted(glob.glob(os.path.join(REPO, "cfg", "training", task, exp, "*.yaml"))):
                    name = os.path.splitext(os.path.basename(p))[0]
                    m = re.match(r"(pico|aria)", name)
                    if not m or m.group(1) not in self.devices or (self.a.only and name not in self.a.only):
                        continue
                    n = re.search(rf"^\s+{m.group(1)}:\s*(\d+)", open(p).read(), re.M)
                    yield task, exp, name, m.group(1), int(n.group(1)) if n else 40

    def jobs_train(self) -> List[Job]:
        jobs = []
        for task, exp, name, dev, n in self.runs():
            ckpt = f"runs/{task}/{exp}/{name}/latest.pt"
            if exp == "rewritten":
                if not self.done("rewrite", f"{task}_{dev}"):
                    self.hold("train", f"train/{task}_{exp}_{name}: held back, the records are not rewritten yet")
                    continue
            else:
                missing = self.missing_preprocessed(task, dev, n)
                if missing and not self.a.ignore_missing:
                    self.hold("train", f"train/{task}_{name}: held back, takes not preprocessed yet: "
                              + ", ".join(f"{k:03d}" for k in missing[:12]) + (" ..." if len(missing) > 12 else "")
                              + " (--ignore-missing trains anyway)")
                    continue
            cmd = ["python", "-m", "training.FlowMatchingTrainer", "--task", task, "--exp", exp, "--job", name]
            jobs.append(Job("train", f"{task}_{exp}_{name}" if exp != "bulk" else f"{task}_{name}", cmd,
                            product=lambda ckpt=ckpt: os.path.exists(self.host(ckpt))))
        return jobs

    def jobs_evaluate(self) -> List[Job]:
        jobs = []
        for task, exp, name, dev, _ in self.runs():
            ckpt = f"runs/{task}/{exp}/{name}/latest.pt"
            train_name = f"{task}_{exp}_{name}" if exp != "bulk" else f"{task}_{name}"
            # the trainer rewrites latest.pt every 5 epochs: only a finished run is evaluated
            if not (os.path.exists(self.host(ckpt)) and self.done("train", train_name)):
                self.hold("evaluate", f"evaluate/{train_name}: its training has not finished ({ckpt})")
                continue
            sim_cfg = f"cfg/sim/{TASKS[task]['sim'][dev]}.yaml"
            if exp == "rewritten":
                rows = list(LADDER) if self.a.ladder else ["rules"]
                out = f"/outputs/bulk/rules_{task}_{dev}"
                for row in rows:
                    for seed in self.a.rule_seeds:
                        tag = f"{name}_{row}_s{seed}"
                        cmd = ["python", "-m", "sim.run_sim", "--cfg", sim_cfg, "--set", f"policy.ckpt=./{ckpt}",
                               *(LADDER[row] or []), "--layout", f"sheet:cfg/layouts/{task}_shared.csv",
                               "--out", out, "--tag", tag, "--seed", str(seed)] + ([] if LADDER[row] is None else ["--rules"])
                        jobs.append(Job("evaluate", f"rules_{task}_{tag}", cmd,
                                        product=lambda out=out, tag=tag: os.path.exists(os.path.join(self.host(out), f"{tag}.json"))))
                continue
            ons = [dev] + [d for d in TASKS[task]["devices"] if d != dev and TASKS[task]["transfer"] and d in self.devices]
            for on in ons:
                out = f"/outputs/bulk/openloop/{task}_{name}_on_{on}.json"
                cmd = ["python", "scripts/eval_openloop.py", "--ckpt", ckpt,
                       "--session", f"data/bulk/{task}/{on}/mps_{task}_000_vrs", "--out", out]
                jobs.append(Job("evaluate", f"openloop_{task}_{name}_on_{on}", cmd,
                                product=lambda out=out: os.path.exists(self.host(out))))
            for kind in ("demo", "shared"):
                if kind == "shared":
                    if not os.path.exists(os.path.join(REPO, "cfg", "layouts", f"{task}_shared.csv")):
                        continue
                    if not os.path.exists(os.path.join(REPO, "cfg", "layouts", f"{task}_camera_{dev}.json")):
                        self.hold("evaluate", f"evaluate/{task}_{name}: shared layouts held back, run the cameras stage first")
                        continue
                layout = "demo:all" if kind == "demo" else f"sheet:cfg/layouts/{task}_shared.csv"
                out, tag = f"/outputs/bulk/sim_{task}_{dev}", f"{name}_{kind}"
                cmd = ["python", "-m", "sim.run_sim", "--cfg", sim_cfg,
                       "--set", f"policy.ckpt=./{ckpt}", "--layout", layout, "--demo-root", f"./data/bulk/{task}/{dev}",
                       "--out", out, "--tag", tag]
                jobs.append(Job("evaluate", f"sim_{task}_{name}_{kind}", cmd,
                                product=lambda out=out, tag=tag: os.path.exists(os.path.join(self.host(out), f"{tag}.json"))))
        return jobs

    def jobs_report(self) -> List[Job]:
        jobs = []
        for d in sorted(glob.glob(os.path.join(self.root, "outputs", "bulk", "sim_*"))
                        + glob.glob(os.path.join(self.root, "outputs", "bulk", "rules_*"))):
            name = os.path.basename(d)
            out = os.path.join(self.root, "results", f"summarize_{name}.txt")
            jobs.append(Job("report", f"summarize_{name}", ["python", "-m", "sim.summarize", f"/outputs/bulk/{name}"],
                            gpu=False, ok_rc=(0, 1), keep_log=out))
        jobs.append(Job("report", "results", [], gpu=False, host=self.write_report))
        return jobs

    def jobs(self, stage: str) -> List[Job]:
        return getattr(self, f"jobs_{stage}")()

    # ---- running ---------------------------------------------------------------------------
    def slots(self, stage: str, gpu: bool) -> List[Optional[str]]:
        if not gpu:
            return [None] * max(1, self.a.cpu_jobs)
        per = {"preprocess": self.a.per_gpu, "evaluate": self.a.eval_per_gpu}.get(stage, 1)
        return [g for g in self.a.gpus for _ in range(per)]

    def env(self, job: Job, gpu: Optional[str]) -> Dict[str, str]:
        e = dict(os.environ)
        e.update({"VREGO_DATA_DIR": os.path.join(self.root, "data"), "VREGO_RUNS_DIR": os.path.join(self.root, "runs"),
                  "VREGO_OUTPUTS": os.path.join(self.root, "outputs"),
                  "VREGO_NAME": f"vrego_{job.stage}_{re.sub(r'[^A-Za-z0-9_.-]', '_', job.name)}_{int(time.time() * 1000) % 10 ** 7}"})
        e.pop("VREGO_SCRATCH", None)
        if job.gpu and gpu and gpu.isdigit():
            e.update({"VREGO_GPU": "native", "VREGO_GPU_DEVICES": gpu})
        elif job.gpu and gpu == "any":               # one GPU slot, the way docker/run.sh picks by itself
            e["VREGO_GPU"] = os.environ.get("VREGO_GPU", "auto")
        else:
            e["VREGO_GPU"] = "none"
        e.update(job.env)
        return e

    def run_job(self, job: Job, gpu: Optional[str]) -> bool:
        log = os.path.join(self.root, "logs", job.stage, f"{job.name}.log")
        os.makedirs(os.path.dirname(log), exist_ok=True)
        os.makedirs(os.path.dirname(self.marker(job, "done")), exist_ok=True)
        for kind in ("done", "failed"):
            if os.path.exists(self.marker(job, kind)):
                os.remove(self.marker(job, kind))
        if job.stage == "import":                      # a take imported again is preprocessed again
            stale = os.path.join(self.root, "state", "preprocess", f"{job.name}.done")
            if os.path.exists(stale):
                os.remove(stale)
        where = "host" if job.host else (f"GPU {gpu}" if job.gpu and gpu and gpu.isdigit()
                                         else ("GPU" if job.gpu and gpu == "any" else "CPU"))
        say(f"{job.stage}/{job.name}: started ({where})")
        start, t0 = datetime.datetime.now().isoformat(timespec="seconds"), time.time()
        with open(log, "w") as f:
            f.write(f"# {start}  {where}\n# {' '.join(job.cmd) if job.cmd else 'host'}\n")
            f.flush()
            if job.host:
                try:
                    rc = job.host()
                except Exception as exc:                               # noqa: BLE001  report it, go on
                    import traceback
                    f.write(traceback.format_exc())
                    rc = 1
                    say(f"{job.stage}/{job.name}: {type(exc).__name__}: {exc}")
            else:
                p = subprocess.run([self.a.bash, os.path.join(REPO, "docker", "run.sh"), *job.cmd], env=self.env(job, gpu),
                                   stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
                rc = p.returncode
        secs = time.time() - t0
        if job.keep_log:
            with open(log) as f:
                text = f.read()
            os.makedirs(os.path.dirname(job.keep_log), exist_ok=True)
            with open(job.keep_log, "w") as f:
                f.write(text)
        ok = rc in job.ok_rc and (job.product is None or job.product())
        with self.steps_lock:
            path = os.path.join(self.root, "logs", "steps.csv")
            new = not os.path.exists(path)
            with open(path, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["stage", "job", "where", "start", "seconds", "rc", "ok", "note"])
                w.writerow([job.stage, job.name, where, start, f"{secs:.1f}", rc, int(ok), job.note])
        with open(self.marker(job, "done" if ok else "failed"), "w") as f:
            json.dump({"rc": rc, "seconds": round(secs, 1), "start": start, "where": where, "note": job.note,
                       "cmd": job.cmd}, f, indent=1)
        say(f"{job.stage}/{job.name}: " + (f"done in {secs / 60:.1f} min" if ok else
                                           f"FAILED (exit {rc}) after {secs / 60:.1f} min, see {log}"))
        return ok

    def run_stage(self, stage: str) -> bool:
        jobs = self.jobs(stage)
        todo = [j for j in jobs if stage in self.a.redo or stage == "report" or not self.is_done(j)]
        say(f"== {stage}: {len(jobs)} jobs, {len(jobs) - len(todo)} done before, {len(todo)} to run")
        if self.a.dry_run:
            for j in todo:
                print(f"   {'GPU' if j.gpu else 'CPU'} {j.name}: " + (" ".join(j.cmd) if j.cmd else "(on the host)"))
            return True
        failed = []
        queues = {g: queue.Queue() for g in (False, True)}
        host_jobs = [j for j in todo if j.host]
        for j in todo:
            if not j.host:
                queues[j.gpu].put(j)

        def worker(q, gpu):
            while not self.stop.is_set():
                try:
                    j = q.get_nowait()
                except queue.Empty:
                    return
                if not self.run_job(j, gpu):
                    failed.append(j)

        threads = []
        for g in (False, True):
            n = min(queues[g].qsize(), len(self.slots(stage, g)))
            for slot in self.slots(stage, g)[:n]:
                threads.append(threading.Thread(target=worker, args=(queues[g], slot), daemon=True))
        for th in threads:
            th.start()
        try:
            while any(th.is_alive() for th in threads):
                time.sleep(1.0)
        except KeyboardInterrupt:
            self.stop.set()
            say("stopping: the running jobs are told to stop too (their containers get the interrupt)")
            for th in threads:
                th.join()
            raise
        for j in host_jobs:
            if not self.run_job(j, None):
                failed.append(j)
        self.failed += failed
        if failed:
            say(f"== {stage}: {len(failed)} failed: " + ", ".join(j.name for j in failed))
        return not failed

    # ---- the report --------------------------------------------------------------------------
    def write_report(self) -> int:
        R = {"generated": datetime.datetime.now().isoformat(timespec="seconds")}
        out = os.path.join(self.root, "outputs", "bulk")
        md = ["# VREgo experiments: results", "",
              f"Generated {R['generated']} by scripts/run_experiments.py. The logs and every number behind them are",
              "under the root's logs/ and outputs/bulk/.", ""]

        # takes
        md += ["## Takes", "", "| task | device | takes | imported | preprocessed | failed |", "|---|---|---|---|---|---|"]
        R["takes"] = {}
        for task, dev in self.task_devices():
            ts = self.takes(task, dev)
            st = lambda stage, kind: sum(os.path.exists(os.path.join(self.root, "state", stage, f"{t.name}.{kind}")) for t in ts)  # noqa: E731
            row = {"takes": len(ts), "imported": st("import", "done"), "preprocessed": st("preprocess", "done"),
                   "failed": st("import", "failed") + st("preprocess", "failed")}
            R["takes"][f"{task}/{dev}"] = row
            md.append(f"| {task} | {dev} | {row['takes']} | {row['imported']} | {row['preprocessed']} | {row['failed']} |")
        md.append("")

        # geometry: check_take
        md += ["## Quality gates (scripts/check_take.py)", "",
               "| task | device | takes | all gates | separation error, mean (sd), cm | pinch along / across the line of sight, median, cm |",
               "|---|---|---|---|---|---|"]
        R["check"] = {}
        for task, dev in self.task_devices():
            p = os.path.join(out, f"check_{task}_{dev}{self.suffix}.json")
            if not os.path.exists(p):
                continue
            reps = json.load(open(p))
            err = [r["separation"]["error_cm"] for r in reps if "error_cm" in r.get("separation", {})]
            los = [(r["pinch_sight"]["along_cm"], r["pinch_sight"]["across_cm"]) for r in reps if "pinch_sight" in r]
            row = {"takes": len(reps), "gates_ok": sum(1 for r in reps if not r.get("problems")),
                   "separation_mean_cm": mean(err), "separation_sd_cm": sd(err),
                   "along_median_cm": median([a for a, _ in los]), "across_median_cm": median([b for _, b in los]),
                   "problems": {os.path.basename(r["session"]): r["problems"] for r in reps if r.get("problems")}}
            R["check"][f"{task}/{dev}"] = row
            md.append(f"| {task} | {dev} | {row['takes']} | {row['gates_ok']} | {fmt(row['separation_mean_cm'], '+.2f')} "
                      f"({fmt(row['separation_sd_cm'], '.2f')}) | {fmt(row['along_median_cm'], '+.1f')} / {fmt(row['across_median_cm'], '.1f')} |")
        md.append("")
        for k, row in R["check"].items():
            for s, probs in row["problems"].items():
                md.append(f"- {k} {s}: " + "; ".join(probs))
        md.append("")

        # replay
        md += ["## Replay (sim/replay_demo.py)", "", "| task | device | takes | every move placed | single moves placed |",
               "|---|---|---|---|---|"]
        R["replay"] = {}
        for task, dev in self.task_devices():
            p = os.path.join(out, f"replay_{task}_{dev}{self.suffix}", "replay.json")
            if not os.path.exists(p):
                continue
            d = json.load(open(p))
            rows = d["replays"]
            row = {"n": len(rows), "placed": sum(1 for r in rows if r.get("placed")),
                   "steps_placed": sum(r.get("steps_placed", 0) for r in rows), "steps": sum(r.get("n_task_steps", 0) for r in rows)}
            R["replay"][f"{task}/{dev}"] = row
            md.append(f"| {task} | {dev} | {row['n']} | {row['placed']} | {row['steps_placed']}/{row['steps']} |")
        md.append("")

        # learning: open loop
        md += ["## Held-out error (scripts/eval_openloop.py), mm, mean over the horizon", "",
               "| task | run | on take 000 of | policy | hand stays still | change with the image blanked |", "|---|---|---|---|---|---|"]
        R["openloop"] = {}
        for p in sorted(glob.glob(os.path.join(out, "openloop", "*.json"))):
            d = json.load(open(p))
            key = os.path.splitext(os.path.basename(p))[0]
            m = re.match(r"(cube_\w+?)_((?:pico|aria)\w*)_on_(pico|aria)$", key)
            if not m:
                continue
            acc = d.get("accuracy", {})
            row = {"policy_mm": 1000 * acc.get("policy", {}).get("pos", {}).get("all", {}).get("mean", float("nan")),
                   "baseline_mm": 1000 * acc.get("baseline", {}).get("pos", {}).get("all", {}).get("mean", float("nan")),
                   "image_blanked_change_mm": 1000 * d.get("prediction_change", {}).get("img_black", {}).get("all", {}).get("mean", float("nan"))}
            R["openloop"][key] = row
            md.append(f"| {m.group(1)} | {m.group(2)} | {m.group(3)} | {row['policy_mm']:.1f} | {row['baseline_mm']:.1f} | "
                      f"{row['image_blanked_change_mm']:.1f} |")
        md.append("")

        # simulation
        md += ["## Simulation (sim/run_sim.py)", "",
               "Set down: the object was already on its target when the policy's loop ended (sim/summarize.py's column). "
               "For task 2 every move counts, and single moves are given beside it.", "",
               "| task | device | run | layouts | n | grasped | placed | set down | done | false done | single moves placed |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        R["sim"], eps = {}, {}
        for p in sorted(glob.glob(os.path.join(out, "sim_*", "*.json"))):
            d = json.load(open(p))
            if not (isinstance(d, dict) and "episodes" in d):
                continue
            task_dev = os.path.basename(os.path.dirname(p))[4:]
            m = re.match(r"(cube_\w+?)_(pico|aria)$", task_dev)
            tag = d["summary"]["tag"]
            k = re.match(r"(.+)_(demo|shared)$", tag)
            if not (m and k):
                continue
            e = d["episodes"]
            row = {"n": len(e), "errors": sum(1 for r in e if "error" in r), "grasped": sum(bool(r.get("grasped")) for r in e),
                   "placed": sum(bool(r.get("placed")) for r in e), "set_down": sum(set_down(r) for r in e),
                   "done": sum(bool(r.get("done")) for r in e),
                   "false_done": sum(bool(r.get("done")) and not r.get("placed") for r in e),
                   "steps_placed": sum(r.get("steps_placed", 0) for r in e), "steps": sum(r.get("n_task_steps", 0) for r in e)}
            key = f"{m.group(1)}/{m.group(2)}/{k.group(1)}/{k.group(2)}"
            R["sim"][key] = row
            eps[key] = {r["layout"]: set_down(r) for r in e}
            md.append(f"| {m.group(1)} | {m.group(2)} | {k.group(1)} | {k.group(2)} | {row['n']} | {row['grasped']} | {row['placed']} | "
                      f"**{row['set_down']}** | {row['done']} | {row['false_done']} | {row['steps_placed']}/{row['steps']} |")
        md.append("")

        # headline and the paired comparison (task 1, shared layouts)
        md += ["## Task 1: set down on the 100 shared layouts, by training takes", "",
               "| device | 10 | 20 | 40 (seed 7) | 40, seeds 7 / 8 / 9 |", "|---|---|---|---|---|"]
        R["headline"] = {}
        for dev in ("pico", "aria"):
            g = lambda run: R["sim"].get(f"cube_tray/{dev}/{run}/shared", {}).get("set_down")  # noqa: E731
            row = {"10": g(f"{dev}10"), "20": g(f"{dev}20"), "40": g(f"{dev}40"),
                   "40_seeds": [g(f"{dev}40"), g(f"{dev}40_seed8"), g(f"{dev}40_seed9")]}
            R["headline"][dev] = row
            md.append(f"| {dev} | {fmt(row['10'], 'd')} | {fmt(row['20'], 'd')} | {fmt(row['40'], 'd')} | "
                      + " / ".join(fmt(v, "d") for v in row["40_seeds"]) + " |")
        md += ["", "## Paired comparison of the two devices, task 1 shared layouts", "",
               "Layouts where exactly one of the two policies sets the cube down decide it. p: two-sided exact sign "
               "test on those layouts.", "",
               "| runs | layouts | both | PICO only | Aria only | neither | PICO - Aria, points | p |", "|---|---|---|---|---|---|---|---|"]
        R["paired"] = {}
        for sfx in ("", "_seed8", "_seed9"):
            a, b = eps.get(f"cube_tray/pico/pico40{sfx}/shared"), eps.get(f"cube_tray/aria/aria40{sfx}/shared")
            if not (a and b):
                continue
            common = sorted(set(a) & set(b))
            both = sum(a[x] and b[x] for x in common)
            po = sum(a[x] and not b[x] for x in common)
            ao = sum(b[x] and not a[x] for x in common)
            nei = len(common) - both - po - ao
            diff = 100.0 * (po - ao) / max(len(common), 1)
            p = sign_test(po, ao)
            row = {"layouts": len(common), "both": both, "pico_only": po, "aria_only": ao, "neither": nei,
                   "difference_points": diff, "p": p}
            R["paired"][f"pico40{sfx} vs aria40{sfx}"] = row
            md.append(f"| pico40{sfx} vs aria40{sfx} | {len(common)} | {both} | {po} | {ao} | {nei} | {diff:+.0f} | {p:.3f} |")
        md.append("")

        # task 2: rewritten records and the execution rules
        md += ["## Task 2: rewritten records and execution rules (sim/execution_rules.py), 100 shared layouts", "",
               "Both moves done, per noise seed, and their mean. Rows add the rules one at a time; `rules` is every rule.", "",
               "| run | seeds | both moves per seed | mean | block on the tray, mean |", "|---|---|---|---|---|"]
        R["rules"] = {}
        runs = {}
        for p in sorted(glob.glob(os.path.join(out, "rules_*", "*.json"))):
            d = json.load(open(p))
            if not (isinstance(d, dict) and "episodes" in d):
                continue
            m = re.match(r"(.+)_s(\d+)$", d["summary"]["tag"])
            if m:
                runs.setdefault(m.group(1), {})[int(m.group(2))] = d["episodes"]
        order = [r for row in LADDER for r in runs if r.endswith(f"_{row}")]
        for run in order:
            per = {s: sum(set_down(r) for r in e) for s, e in sorted(runs[run].items())}
            block = {s: sum(1 for r in e if "error" not in r and r["task_steps"][0]["at_loop_exit"]["placed"])
                     for s, e in sorted(runs[run].items())}
            row = {"both_moves": per, "mean": mean(list(per.values())), "block_on_tray_mean": mean(list(block.values()))}
            R["rules"][run] = row
            md.append(f"| {run} | {', '.join(str(s) for s in per)} | {' / '.join(str(v) for v in per.values())} | "
                      f"**{fmt(row['mean'], '.1f')}** | {fmt(row['block_on_tray_mean'], '.1f')} |")
        md.append("")

        # costs
        md += ["## Costs (logs/steps.csv)", "", "| stage | jobs | wall-clock of the jobs, h | median per job, min |", "|---|---|---|---|"]
        R["costs"] = {}
        sp = os.path.join(self.root, "logs", "steps.csv")
        if os.path.exists(sp):
            rows = [r for r in csv.DictReader(open(sp)) if r["ok"] == "1"]
            last = {}
            for r in rows:                                     # a job run twice counts once, its last run
                last[(r["stage"], r["job"])] = r
            for stage in STAGES:
                secs = [float(r["seconds"]) for (s, _), r in last.items() if s == stage]
                if secs:
                    R["costs"][stage] = {"jobs": len(secs), "hours": sum(secs) / 3600, "median_min": median(secs) / 60}
                    md.append(f"| {stage} | {len(secs)} | {sum(secs) / 3600:.1f} | {median(secs) / 60:.1f} |")
            md += ["", "Preprocessing per take, minutes:", ""]
            for task, dev in self.task_devices():
                secs = [float(r["seconds"]) / 60 for (s, j), r in last.items() if s == "preprocess" and j.startswith(f"{task}_{dev}_")]
                if secs:
                    R["costs"][f"preprocess {task}/{dev}"] = {"median_min": median(secs), "min": min(secs), "max": max(secs)}
                    md.append(f"- {task} {dev}: median {median(secs):.1f}, {min(secs):.1f} to {max(secs):.1f} ({len(secs)} takes)")
            md += ["", "Training, hours per run:", ""]
            for (s, j), r in sorted(last.items()):
                if s == "train":
                    md.append(f"- {j}: {float(r['seconds']) / 3600:.2f}")
        md.append("")
        os.makedirs(os.path.join(self.root, "results"), exist_ok=True)
        json.dump(R, open(os.path.join(self.root, "results", "results.json"), "w"), indent=1)
        with open(os.path.join(self.root, "results", "results.md"), "w") as f:
            f.write("\n".join(md) + "\n")
        say(f"report: {os.path.join(self.root, 'results', 'results.md')}")
        return 0

    # ---- status ------------------------------------------------------------------------------
    def status(self) -> None:
        self.quiet = True
        for stage in STAGES[:-1]:
            jobs = self.jobs(stage)
            done = [j for j in jobs if os.path.exists(self.marker(j, "done"))]
            bad = [j for j in jobs if os.path.exists(self.marker(j, "failed"))]
            held = self.held.get(stage, 0)
            print(f"{stage:11s} {len(done):4d} done, {len(bad):3d} failed, {len(jobs) - len(done) - len(bad):4d} to run"
                  + (f", {held} not yet possible" if held else "")
                  + (f"   failed: {', '.join(j.name for j in bad[:8])}" + (" ..." if len(bad) > 8 else "") if bad else ""))
        try:
            ps = subprocess.run(["docker", "ps", "--filter", "name=vrego_", "--format", "{{.Names}}  {{.Status}}"],
                                capture_output=True, text=True).stdout.strip()
            print("running containers:\n  " + ("\n  ".join(ps.splitlines()) if ps else "none"))
        except OSError:
            pass


def set_down(r: dict) -> bool:
    """sim/summarize.py's "set down": on the target when the policy's loop ended."""
    return "error" not in r and bool((r.get("at_loop_exit") or {}).get("placed"))


def sign_test(a: int, b: int) -> float:
    """Two-sided exact binomial test of a against b discordant pairs (p = 0.5)."""
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def mean(v):
    return sum(v) / len(v) if v else None


def sd(v):
    if len(v) < 2:
        return None
    m = mean(v)
    return (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5


def median(v):
    v = sorted(v)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def fmt(v, spec):
    return "-" if v is None else format(v, spec)


def parse_gpus(s: str) -> List[str]:
    """auto: every GPU nvidia-smi lists, one job slot each; any: one slot, with docker/run.sh's own
    choice of GPU access (a single-GPU machine, e.g. Docker Desktop on Windows); none: no GPU."""
    if s in ("any", "none"):
        return [s]
    if s == "auto":
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=30).stdout.split()
            return [x.strip() for x in out if x.strip().isdigit()] or ["any"]
        except (OSError, subprocess.SubprocessError):
            return ["any"]
    gpus = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            gpus += [str(i) for i in range(int(a), int(b) + 1)]
        elif part:
            gpus.append(part)
    return gpus


def parse_layouts(s: Optional[str]) -> Optional[List[int]]:
    if not s:
        return None
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=STAGES + ["all", "smoke", "plan", "status", "stop"])
    ap.add_argument("--data", required=True, help="the released dataset: cube_tray/{pico,aria}, cube_stack/pico")
    ap.add_argument("--root", required=True, help="a directory for this work: data, runs, outputs, logs, results")
    ap.add_argument("--gpus", default="auto",
                    help='GPU indices, e.g. "0-7" or "0,2"; default every GPU nvidia-smi lists; "any": one job slot, '
                         'docker/run.sh choosing how to reach the GPU (Docker Desktop on Windows); "none": no GPU')
    ap.add_argument("--per-gpu", type=int, default=1, help="preprocessing jobs per GPU at once (2 fits a GPU of 80 GB or more)")
    ap.add_argument("--eval-per-gpu", type=int, default=2, help="evaluation jobs per GPU at once")
    ap.add_argument("--cpu-jobs", type=int, default=6, help="jobs without a GPU at once (PICO imports, checks)")
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    ap.add_argument("--devices", nargs="+", default=["pico", "aria"], choices=["pico", "aria"])
    ap.add_argument("--layouts", default=None, help='only these takes, e.g. "0-4" (the training runs need their own)')
    ap.add_argument("--only", nargs="+", default=None, help="train/evaluate: only these runs, e.g. pico40 aria40")
    ap.add_argument("--rule-seeds", nargs="+", type=int, default=[0, 1, 2, 3],
                    help="noise seeds of the task-2 rules evaluation (the paper: 0-3)")
    ap.add_argument("--ladder", action="store_true",
                    help="evaluate the task-2 rules one at a time too (the paper's ladder: 6 rows x the seeds)")
    ap.add_argument("--redo", nargs="*", default=[], choices=STAGES, help="run these stages' jobs again, done or not")
    ap.add_argument("--ignore-missing", action="store_true", help="train even if some of a run's takes are not preprocessed")
    ap.add_argument("--dry-run", action="store_true", help="print the jobs that would run")
    ap.add_argument("--bash", default="bash", help="the shell that runs docker/run.sh")
    a = ap.parse_args()
    a.gpus = parse_gpus(a.gpus)
    a.layouts = parse_layouts(a.layouts)
    if a.what == "smoke":
        a.layouts = a.layouts or SMOKE_LAYOUTS
    r = Runner(a)
    if not any(manifest_takes(r.data, t, d) for t, d in r.task_devices()):
        ap.error(f"no takes under {r.data}: it should hold cube_tray/pico/manifest.csv and the others")
    # outputs/bulk too: scripts/check_take.py writes its --json there and does not make the directory
    for d in ("logs", "state", "results", os.path.join("outputs", "bulk"), "data", "runs"):
        os.makedirs(os.path.join(r.root, d), exist_ok=True)

    if a.what == "status":
        r.status()
        return 0
    if a.what == "stop":
        ids = subprocess.run(["docker", "ps", "-q", "--filter", "name=vrego_"], capture_output=True, text=True).stdout.split()
        if ids:
            subprocess.run(["docker", "stop", *ids])
        print(f"stopped {len(ids)} container(s)")
        return 0
    if a.what == "plan":
        a.dry_run = True
    stages = {"all": STAGES, "plan": STAGES, "smoke": ["prepare", "import", "preprocess", "check", "replay"]}.get(a.what, [a.what])
    say(f"data {r.data}; root {r.root}; GPUs {', '.join(a.gpus)}; tasks {' '.join(a.tasks)}; devices {' '.join(a.devices)}"
        + (f"; layouts {r.suffix[9:]}" if a.layouts else ""))
    try:
        for stage in stages:
            ok = r.run_stage(stage)
            if not ok and stage in ("import", "preprocess") and a.what in ("all", "smoke"):
                say(f"{stage} had failures; the later stages run on what succeeded (status shows them; --redo {stage} retries)")
    except KeyboardInterrupt:
        say("interrupted; run the same command again to go on")
        return 130
    if r.failed:
        say(f"{len(r.failed)} job(s) failed: " + ", ".join(f"{j.stage}/{j.name}" for j in r.failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
