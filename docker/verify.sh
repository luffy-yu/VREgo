#!/usr/bin/env bash
#
# verify.sh -- run-time verification of the VREgo environment.
#
#   docker/run.sh bash docker/verify.sh
#
# setup.sh already verifies the packages, but it does so during `docker build`, where there
# is no GPU and no source tree. This script checks CUDA with the GPU attached and the repo
# mounted, then the behavior the pipeline and the simulator rely on. Exit code is non-zero if
# anything fails; the last line says ALL CHECKS PASSED otherwise.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

fail=0
check() {
  local name="$1"; shift
  local out
  if out=$(python -c "$@" 2>&1); then
    printf '  \033[0;32mOK\033[0m   %-34s %s\n' "$name" "$(echo "$out" | tail -1)"
  else
    printf '  \033[0;31mFAIL\033[0m %-34s %s\n' "$name" "$(echo "$out" | tail -1)"
    fail=1
  fi
}

echo "== what setup.sh could not check at build time =="
check "torch (CUDA)" "
import torch
assert torch.cuda.is_available(), 'CUDA not available'
x = torch.randn(2048, 2048, device='cuda'); (x @ x).sum().item()
print(torch.__version__, '|', torch.cuda.get_device_name(0))"
check "utils.utils_math" "from utils.utils_math import rotmat_to_o6d, normalize_o6d; print('ok')"
check "utils.utils_io"   "from utils.utils_io import load_cfg; print('ok')"

echo "== entry points import cleanly =="
check "preprocess.Preprocess"          "import preprocess.Preprocess; print('ok')"
check "training.FlowMatchingTrainer"   "import training.FlowMatchingTrainer; print('ok')"
check "training.FlowMatchingModel"     "from training.FlowMatchingModel import FlowMatchingModel; print('ok')"

echo "== versions that matter =="
check "numpy"            "import numpy; print(numpy.__version__)"
check "projectaria_tools" "import projectaria_tools, importlib.metadata as m; print(m.version('projectaria-tools'))"
check "transformers"     "import transformers; print(transformers.__version__)"
check "xformers"         "import xformers; print(xformers.__version__)"
check "onnxruntime"      "import onnxruntime as ort; print(ort.__version__)"

# Both of these passed a version/import check while being broken. Each was found only by
# running the pipeline, so each is now tested by what it DOES.
echo "== behavior the pipeline depends on =="
# AriaPhasesOps.close_binary_mask() closes a 1-D mask with a (k, 1) kernel. OpenCV 4 reads a
# 1-D array as a column, so that closes gaps; OpenCV 5 reads it as a row, and it does nothing.
check "opencv: 1-D mask is a column" "
import cv2, numpy as np
m = np.zeros(9, np.uint8); m[[2, 4]] = 1
out = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))
assert int(out.ravel()[3]) == 1, f'{cv2.__version__}: shape {out.shape}, 1-sample gap not closed'
print(cv2.__version__, '| closes a 1-sample gap, shape', out.shape)"
# get_available_providers() lists CUDA even when its libraries cannot be loaded, and Lama.py
# then falls back to CPU with only a warning. Build the engine the way the pipeline does --
# in a child process, which is what makes setup_cuda_paths()'s LD_LIBRARY_PATH take effect.
check "LaMa runs on CUDAExecutionProvider" "
import subprocess, sys
import preprocess.Lama                      # importing it runs setup_cuda_paths()
code = 'import sys; from preprocess.Lama import LamaEngine; print(LamaEngine(sys.argv[1]).session.get_providers()[0])'
r = subprocess.run([sys.executable, '-c', code, './cfg/preprocess/base/Lama.yaml'], capture_output=True, text=True)
got = (r.stdout.strip().splitlines() or ['<no output>'])[-1]
assert got == 'CUDAExecutionProvider', 'LaMa would run on ' + got
import onnxruntime as ort; print(ort.__version__, '|', got)"

echo "== PICO episodes, stereo and the simulator =="
check "h5py"             "import h5py; print(h5py.__version__)"
check "preprocess.PicoSource" "import preprocess.PicoSource; print('ok')"
check "preprocess.PicoHands"  "import preprocess.PicoHands; print('ok')"
check "mujoco"           "import mujoco; print(mujoco.__version__)"
check "mujoco offscreen render" "
import mujoco, numpy as np
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos=\"0 0 3\"/><geom type=\"sphere\" size=\".2\" rgba=\"1 0 0 1\"/><camera name=\"c\" pos=\"0 -1.5 0.3\" xyaxes=\"1 0 0 0 0.2 1\"/></worldbody></mujoco>')
d = mujoco.MjData(m); mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, 240, 320); r.update_scene(d, camera='c'); img = r.render()
assert img.shape == (240, 320, 3) and img.max() > 0, 'blank render'
import os; print('backend', os.environ.get('MUJOCO_GL'), '| nonzero px', int((img.sum(-1) > 0).sum()))"
check "trossen_wxai model" "
import mujoco, os
p = os.path.join(os.environ['MUJOCO_MENAGERIE'], 'trossen_wxai', 'wxai_follower.xml')
m = mujoco.MjModel.from_xml_path(p); print('nq', m.nq, 'nu', m.nu, 'bodies', m.nbody)"
check "preprocess.PicoStereo" "import preprocess.PicoStereo; print('ok')"
# the pose method for objects without usable axes: gravity down the Y axis, X horizontal
check "pose method: upright" "
import numpy as np
from preprocess.ObjectFrame import estimate_frame_upright
g = np.array([0.01, 0.84, 0.54]); P = np.random.default_rng(0).normal(size=(20, 3))
T, info = estimate_frame_upright(P, g); R = T[:3, :3]
assert np.allclose(T[:3, 3], P.mean(0)) and abs(np.linalg.det(R) - 1) < 1e-9
assert np.allclose(R[:, 1], g / np.linalg.norm(g)) and abs(R[:, 0] @ g) < 1e-9 and R[0, 0] > 0
print(info['method'], '| Y along gravity, X horizontal and to the camera right')"
# the simulated rig end to end, without a policy: build the nominal scene, solve one IK, render
check "sim: scene, IK, render" "
import yaml, numpy as np
from sim import layouts as L
from sim.world import SimWorld
cfg = yaml.safe_load(open('cfg/sim/cube_tray.yaml'))
w = SimWorld(cfg, L.nominal_layout(cfg))
T = w.tcp_pose(); T[0, 3] += 0.05; T[2, 3] += 0.05
q, ok, err = w.ik(T, np.array([0.0, 0.6, 0.6, 0.0, 0.0, 0.0]), restarts=10)
img = w.render_bgr(); m = w.render_masks()
assert ok, 'IK did not converge'; assert img.max() > 0 and m['obj1'].any() and m['obj2'].any(), 'objects not in view'
print('IK miss %.2f mm | cube %d px, tray %d px in view' % (1000 * err[0], (m['obj1'] > 0).sum(), (m['obj2'] > 0).sum()))"
# scenes described object by object (sim/objects.py): the comparison's two tasks, done by a
# script that reads the objects' true poses -- no policy, no recording
check "sim: cube onto tray, scripted" "
import yaml
from sim import layouts as L
from sim.check_objects import Script
cfg = yaml.safe_load(open('cfg/sim/cube_tray.yaml'))
s = Script(cfg, L.nominal_layout(cfg)); r = s.run(); s.close()
assert r['placed'], r['task_steps']
print('cube on the tray floor, %.1f cm from its center' % (100 * max(abs(v) for v in r['task_steps'][0]['final']['offset_xy'])))"
check "sim: block onto tray, cube onto block, scripted" "
import yaml
from sim import layouts as L
from sim.check_objects import Script
cfg = yaml.safe_load(open('cfg/sim/cube_stack.yaml'))
s = Script(cfg, L.nominal_layout(cfg)); r = s.run(); s.close()
assert r['steps_placed'] == 2, r['task_steps']
print('block on the tray, cube level on its studs (tilt %.1f deg)' % r['task_steps'][1]['final']['tilt_deg'])"
# keypoints the second eye cannot locate are placed from the ones it can: on their plane (a
# tray's long edges) or on the straight edge between two neighbors (a box)
check "PICO stereo: held-back keypoints" "
import numpy as np, types
from preprocess.PicoStereo import StereoContext, StereoTriangulatorEngine as E
K = np.array([[407.0, 0, 319.5], [0, 407.0, 239.5], [0, 0, 1]])
def cam(x):
    z = np.array([0.0, 0.5, -0.5]) - np.array([x, 0, 0]); z /= np.linalg.norm(z)
    r = np.cross(z, [0, 0, 1.0]); r /= np.linalg.norm(r); T = np.eye(4)
    T[:3, :3] = np.stack([r, np.cross(z, r), z], axis=1); T[:3, 3] = [x, -0.5, 0.5]; return T
cams = [cam(x) for x in (-0.02, 0.0, 0.03)]
def held(X):
    uv = []
    for T in cams:
        p = np.linalg.inv(T) @ np.append(X, 1.0); uv.append((K @ p[:3])[:2] / p[2])
    return {'poses': cams, 'Ks': [K] * 3, 'uv': np.array(uv)}
def run(points, status):
    E.context = StereoContext(rig=None, pairs={})
    e = E(types.SimpleNamespace(ba_f_scale=1.0))
    e._order = list(status); e._held = [held(p) for p, s in zip(points, status) if s == 'held']
    out = e.complete_object([p for p, s in zip(points, status) if s == 'located'])
    stats = E.context.objects[-1]; E.context = None
    return np.array(out), stats
short = [np.array([sx * 0.125, y, 0.005]) for sx in (1, -1) for y in np.linspace(-0.08, 0.08, 4)]
long_ = [np.array([x, sy * 0.0825, 0.005]) for sy in (-1, 1) for x in np.linspace(-0.1, 0.1, 6)]
tray = short[:4] + long_[:6] + short[4:] + long_[6:]
out, st = run(tray, ['located'] * 4 + ['held'] * 6 + ['located'] * 4 + ['held'] * 6)
assert st['on_plane'] == 12 and np.abs(out - np.array(tray)).max() < 1e-6, st
box = [np.array(p, dtype=float) for p in ((0, 0, 0), (0.2, 0, 0), (0.2, 0.2, 0), (0.2, 0.2, 0.2), (0.1, 0.2, 0.2), (0, 0.2, 0.2), (0, 0, 0.2))]
out, st2 = run(box, ['located'] * 4 + ['held'] + ['located'] * 2)
assert st2['on_edge'] == 1 and st2['plane_rms_mm'] is None and np.abs(out - np.array(box)).max() < 1e-6, st2
print('tray: %d on the plane | box: %d on an edge | both exact' % (st['on_plane'], st2['on_edge']))"
# grasp_threshold_per_take: half-way between a take's own holding and open fingertip distances
check "grasp label: per-take threshold" "
import numpy as np
from preprocess.AriaHands import AriaHandsGenerator as G
rng = np.random.default_rng(0)
noise = lambda n: 0.004 * rng.standard_normal(n)
x = np.r_[0.09 + noise(150), np.linspace(0.09, 0.03, 12), 0.03 + noise(90), np.linspace(0.03, 0.09, 12), 0.09 + noise(60)]
thr, lo, hi = G._two_state_threshold(x)
assert abs(thr - 0.06) < 0.004 and abs(lo - 0.03) < 0.003 and abs(hi - 0.09) < 0.003, (thr, lo, hi)
assert G._two_state_threshold(0.09 + noise(300)) is None, 'a hand that never closes has one state'
print('holding %.1f cm, open %.1f cm -> %.1f cm | a single state -> none (fixed threshold)' % (100 * lo, 100 * hi, 100 * thr))"
# VisualKpts.objects_from_record: the drawing stage projects each object's record, frame by frame
check "drawing: objects from their record" "
import numpy as np, json, os, tempfile
from preprocess.VisualKpts import VisualKptsEngine
d = tempfile.mkdtemp(); pre = os.path.join(d, 'preprocess'); os.makedirs(pre); frames = []
P = [[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.0, 0.1, 1.0]]
T0 = np.eye(4); T0[:3, 3] = np.mean(P, axis=0)
json.dump({'cam0_c2w': np.eye(4).tolist(), 'objects': {'obj1': {'points_3d_cam0': P, 'object_to_cam0_matrix': T0.tolist()}}},
          open(os.path.join(pre, 'camtriangulator_results.json'), 'w'))
moved = T0.copy(); moved[0, 3] += 0.2
for i, T in enumerate([None, T0, None, moved, None]):
    f = os.path.join(pre, 'all_data', '%05d' % i); os.makedirs(f); frames.append(os.path.join(f, 'rgb.png'))
    if T is not None:
        json.dump({'entities': {'objects': {'obj1': {'T_obj_to_world': T.tolist(), 'is_dynamic': False}}}},
                  open(os.path.join(f, 'training_data.json'), 'w'))
e = VisualKptsEngine()
e.record = e._load_object_record(d, frames)
e.preloaded_cams = [{'k': [[400.0, 0, 320.0], [0, 400.0, 240.0], [0, 0, 1]], 'c2w': np.eye(4).tolist()}] * 5
uv = [e._record_kpts_2d(i, 'obj1') for i in range(5)]
assert np.allclose(uv[0], [[320, 240], [360, 240], [320, 280]]) and np.allclose(uv[2], uv[0]), uv[0]
assert np.allclose(uv[3], uv[0] + [80, 0]) and np.allclose(uv[4], uv[3]), uv[3]
e.record_keys = {'obj2'}
assert e._record_kpts_2d(3, 'obj1') is None
print('record projected into 5 frames | a frame without one keeps the last | unlisted objects stay on their tracks')"
# relocate_after_release in the simulation: on release the token goes where relocate puts it
check "latching: object located again on release" "
import numpy as np, sys
sys.path.insert(0, 'inference')
from interfaces import ObjectState
from sim.latching import latch_objects_datasetgen as latch
objs = {'obj1': ObjectState(np.eye(4, dtype=np.float32), np.zeros((3, 3), np.float32)),
        'obj2': ObjectState(np.eye(4, dtype=np.float32), np.zeros((3, 3), np.float32))}
objs['obj2'].T_in_cam[:3, 3] = [0.10, 0.0, 0.0]
L, seen = {}, []
def relocate(k, T):
    seen.append(k); T = np.array(T); T[0, 3] += 0.03; return T
H = np.eye(4); H[:3, 3] = [0.11, 0.0, 0.0]
latch(objs, {'right': H}, {'right': 0.0}, L, 'obj1', relocate=relocate)           # open
latch(objs, {'right': H}, {'right': 1.0}, L, 'obj1', relocate=relocate)           # closes on obj2
H2 = H.copy(); H2[:3, 3] = [0.30, 0.05, 0.0]
latch(objs, {'right': H2}, {'right': 1.0}, L, 'obj1', relocate=relocate)          # carried
out = latch(objs, {'right': H2}, {'right': 0.0}, L, 'obj1', relocate=relocate)    # let go
p = np.asarray(out['obj2'].T_in_cam)[:3, 3]
assert seen == ['obj2'] and np.allclose(p, [0.32, 0.05, 0.0], atol=1e-6), (seen, p)
print('carried to (0.29, 0.05), located again at (0.32, 0.05) on release')"

echo
if [ "$fail" -eq 0 ]; then echo "ALL CHECKS PASSED"; else echo "SOME CHECKS FAILED"; fi
exit "$fail"
