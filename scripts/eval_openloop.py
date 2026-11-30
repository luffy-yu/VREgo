# -*- coding: utf-8 -*-
"""
Open-loop evaluation of a policy checkpoint on a preprocessed (human) session.

Everything here runs on recorded data -- no robot, no simulator -- and answers the three
questions that have to be settled BEFORE a closed loop means anything:

  [1] INPUT EQUIVALENCE.  Does the inference-side input construction
      (inference/policy.py: build_ict / prepare_image / compute_anchor_uv) produce the tensors
      the model was trained on (training/FlowMatchingDataloader)?  Both are fed the same
      frame; the difference should be float noise.

  [2] ACCURACY.  How well does the checkpoint predict the demonstrator's next `pred_horizon`
      frames, against the trivial "hand stays where it is" baseline?

  [3] WHAT THE MODEL LISTENS TO.  How much does the prediction degrade when
        - the image is blanked or taken from another moment        (does it use the image?)
        - a grasped anchor object's token follows the hand, as inference/control_loop.py's
          latch_objects() does, instead of staying put as preprocess/DatasetGen.py leaves it
          in the training data                                    (does that mismatch matter?)

Usage (from the repo root):
    python scripts/eval_openloop.py --ckpt runs/cube_tray/bulk/pico40/latest.pt \
        --session data/bulk/cube_tray/pico/mps_cube_tray_000_vrs --out /outputs/openloop_pico40.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "inference")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from training.FlowMatchingDataloader import FlowMatchingDataloader, MPSSessions  # noqa: E402
from utils.utils_math import normalize_o6d, o6d_to_rotmat, unnormalize_pos     # noqa: E402
from interfaces import ObjectState                                           # noqa: E402
from policy import ICTPolicy                                                 # noqa: E402
from control_loop import latch_objects                                       # noqa: E402

HORIZONS = (1, 5, 10, 25, 50)


# ---------------------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------------------
def build_dataset(session: str, tcfg: dict, stats: dict) -> FlowMatchingDataloader:
    """The eval dataloader exactly as training/FlowMatchingTrainer.py builds it."""
    ds = FlowMatchingDataloader(
        sessions=[MPSSessions(mps_path=session)],
        image_size=tuple(tcfg.get("image_size", [240, 320])),
        pred_horizon=tcfg.get("pred_horizon", 50),
        single_hand=tcfg.get("single_hand", False),
        single_hand_side=tcfg.get("single_hand_side", "right"),
        max_ict=tcfg.get("max_ict", 8),
        img_name=tcfg.get("img_name", "rgb_WoArm_WArmObjKpts.png"),
        centric_mode=tcfg.get("centric_mode", "object_centric"),
        frame_mode=tcfg.get("frame_mode", "anchor_frame"),
        action_mode=tcfg.get("action_mode", "absolute"),
        use_pcd_features=tcfg.get("use_pcd_features", False),
        use_aux_obj_dynamics=tcfg.get("use_aux_obj_dynamics", False),
        use_aux_visual_foresight=tcfg.get("use_aux_visual_foresight", False),
        use_aux_temporal_contrastive=tcfg.get("use_aux_temporal_contrastive", False),
        enable_augmentation=False,
        hand_tracking_method=tcfg.get("hand_tracking_method", "aria_mps"),
        use_legacy_image_loading=tcfg.get("use_legacy_image_loading", False),
        use_legacy_rng=tcfg.get("use_legacy_rng", False),
        seed=tcfg.get("seed", 7),
        stats=stats,
    )
    return ds


def frame_dir_of(session: str, d: dict) -> str:
    return os.path.join(session, "preprocess", "all_data", f"{int(d['metadata']['idx']):05d}")


def relocate_image_paths(ds: FlowMatchingDataloader, session: str) -> None:
    """Make the dataloader read THIS session's images.

    training_data.json stores image paths relative to the directory the session was
    preprocessed in (e.g. "./data/bulk/cube_tray/pico/mps_cube_tray_000_vrs/..."), and the
    dataloader opens those stored paths, not files next to the JSON. A session that has been
    moved or copied is therefore read from its ORIGINAL location -- silently picking up another
    run's images if something lives there, or all-black frames if nothing does
    (utils_io.safe_imread_rgb returns zeros for a missing file). Rewriting the paths to the
    frame's actual directory removes that dependency.
    """
    original = ds._load_image_tensor

    def patched(d0: dict, idx: int):
        fd = frame_dir_of(session, d0)
        d = dict(d0)
        d["obs"] = {k: (os.path.join(fd, os.path.basename(v)) if isinstance(v, str) and k.endswith("_path") else v)
                    for k, v in d0.get("obs", {}).items()}
        return original(d, idx)

    ds._load_image_tensor = patched


# ---------------------------------------------------------------------------------------
# Geometry / metrics
# ---------------------------------------------------------------------------------------
def rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Chordal rotation distance: exactly 0 for identical inputs, stable near 0."""
    return float(np.degrees(2.0 * np.arcsin(min(1.0, np.linalg.norm(Ra - Rb) / (2.0 * np.sqrt(2.0))))))


def traj_errors(pos_n, o6d, grasp, y, pos_mean, pos_std):
    """(K,) position error [m], (K,) rotation error [deg], (K,) grasp agreement, vs target y (K,10).

    `grasp` is what ICTPolicy.infer returns, i.e. sigmoid(channel); agreement is scored the way
    the inference template and the trainer's own evaluation score it (sigmoid > 0.5).
    """
    p_pred = unnormalize_pos(np.asarray(pos_n), pos_mean, pos_std)
    p_gt = unnormalize_pos(y[:, 0:3], pos_mean, pos_std)
    e_pos = np.linalg.norm(p_pred - p_gt, axis=1)
    e_rot = np.array([rot_angle_deg(o6d_to_rotmat(normalize_o6d(np.asarray(o6d[k]))),
                                    o6d_to_rotmat(normalize_o6d(y[k, 3:9]))) for k in range(len(y))])
    g_ok = ((np.asarray(grasp).reshape(-1) > 0.5) == (y[:, 9] > 0.5)).astype(np.float64)
    return e_pos, e_rot, g_ok


def grasp_channel(grasp_prob) -> np.ndarray:
    """Undo ICTPolicy.infer's sigmoid: the value the flow actually integrated to."""
    p = np.clip(np.asarray(grasp_prob, dtype=np.float64).reshape(-1), 1e-9, 1 - 1e-9)
    return np.log(p / (1.0 - p))


def pred_positions(traj_side, pos_mean, pos_std) -> np.ndarray:
    return unnormalize_pos(np.asarray(traj_side[0]), pos_mean, pos_std)


def summarize(rows: np.ndarray) -> dict:
    """rows: (N, K). Per-horizon mean/median plus the mean over the whole horizon."""
    out = {f"k{k}": {"mean": float(rows[:, k - 1].mean()), "median": float(np.median(rows[:, k - 1]))}
           for k in HORIZONS if k <= rows.shape[1]}
    out["all"] = {"mean": float(rows.mean()), "median": float(np.median(rows))}
    return out


def fmt_row(label: str, s: dict, unit_scale: float = 1.0, digits: int = 1) -> str:
    cells = "  ".join(f"{s[f'k{k}']['mean'] * unit_scale:8.{digits}f}" for k in HORIZONS if f"k{k}" in s)
    return f"    {label:<34s} {cells}   | {s['all']['mean'] * unit_scale:8.{digits}f}"


# ---------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="checkpoint; config.json + dataset_stats.json must sit next to it")
    ap.add_argument("--session", required=True, help="preprocessed session directory (contains preprocess/all_data)")
    ap.add_argument("--stride", type=int, default=4, help="evaluate every Nth training frame")
    ap.add_argument("--num-inference-steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0, help="seeds the policy's fixed flow noise")
    ap.add_argument("--no-ablations", action="store_true")
    ap.add_argument("--out", default=None, help="write the summary as JSON")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ckpt_dir = os.path.dirname(args.ckpt)
    tcfg = json.load(open(os.path.join(ckpt_dir, "config.json")))
    stats = json.load(open(os.path.join(ckpt_dir, "dataset_stats.json")))

    torch.manual_seed(args.seed)
    pcfg = {"ckpt": args.ckpt}
    if args.num_inference_steps:
        pcfg["num_inference_steps"] = args.num_inference_steps
    policy = ICTPolicy(pcfg, device=args.device)
    side = policy.sides[0]
    if not policy.single_hand:
        print("[eval_openloop] dual-hand checkpoints are not handled by this script.")
        return 2

    ds = build_dataset(args.session, tcfg, stats)
    relocate_image_paths(ds, args.session)
    if len(ds) == 0:
        print(f"[eval_openloop] no training frames under {args.session}")
        return 2
    pos_mean, pos_std = policy.pos_mean, policy.pos_std
    img_name = tcfg.get("img_name", "rgb_WoArm_WArmObjKpts.png")
    anchor_key_default = "obj1"

    # -----------------------------------------------------------------------------------
    # Pass 1 (every frame, cheap): the latch state the inference template would be in.
    # latch_objects() is stateful, so it has to see the frames in order.
    # -----------------------------------------------------------------------------------
    frames = []
    latches = {side: None}
    static_objs = None
    for jp in ds.samples:
        d = json.load(open(jp))
        md = d["metadata"]
        T_w2c0 = np.linalg.inv(np.array(md["world_transforms"]["cam0"], dtype=np.float64))
        anchor_key = md.get("anchor_key", anchor_key_default)
        hand = d["entities"]["hands"][side]
        T_h = T_w2c0 @ np.array(hand["T_hand_to_world"], dtype=np.float64)
        g = 1.0 if float(hand["grasp"]) > 0.5 else 0.0          # the dataloader binarizes
        objs = {k: ObjectState((T_w2c0 @ np.array(v["T_obj_to_world"], dtype=np.float64)).astype(np.float32))
                for k, v in d["entities"]["objects"].items()}
        if static_objs is None:
            static_objs = {k: ObjectState(v.T_in_cam.copy()) for k, v in objs.items()}
        tmpl = latch_objects(static_objs, {side: T_h.astype(np.float32)}, {side: g}, latches, anchor_key)
        frames.append({"json": jp, "d": d, "T_h": T_h.astype(np.float32), "g": g, "objs": objs,
                       "objs_template": tmpl, "anchor_key": anchor_key,
                       "latched": latches[side][0] if latches[side] is not None else None})

    n_latched = sum(f["latched"] is not None for f in frames)
    latched_keys = sorted({f["latched"] for f in frames if f["latched"] is not None})
    n_dyn_train = {k: sum(bool(f["d"]["entities"]["objects"][k]["is_dynamic"]) for f in frames)
                   for k in frames[0]["objs"]}

    # -----------------------------------------------------------------------------------
    # Pass 2: evaluate every `stride`-th frame.
    # -----------------------------------------------------------------------------------
    eq = {"ict": [], "mask": [], "img": [], "uv": []}
    res = {k: {"pos": [], "rot": [], "grasp": []} for k in
           ("policy", "baseline", "img_black", "img_shift", "tok_template")}
    done_rows, phase = [], []
    g_raw, g_gt = [], []                                   # raw grasp channel vs target, all horizon steps
    change = {k: [] for k in ("img_black", "img_shift", "tok_template")}   # |prediction - unchanged prediction|
    black_frames = 0
    idxs = list(range(0, len(ds), max(1, args.stride)))

    for n, i in enumerate(idxs):
        s = ds[i]
        f = frames[i]
        d = f["d"]
        y = s["y_action"].numpy()
        x_rgb = s["x_rgb"].unsqueeze(0).to(args.device)
        x_ict = s["x_ict"].unsqueeze(0).to(args.device)
        m_ict = s["ict_mask"].unsqueeze(0).to(args.device)
        uv = s["anchor_uv"].unsqueeze(0).to(args.device)
        if float(s["x_rgb"].max()) == 0.0:
            black_frames += 1

        # ---- [1] inference-side inputs for the same frame ----
        xi, mi = policy.build_ict({side: f["T_h"]}, {side: f["g"]}, f["objs"], f["anchor_key"])
        eq["ict"].append(float((xi - x_ict).abs().max()))
        eq["mask"].append(bool((mi == m_ict).all()))
        img_bgr = cv2.imread(os.path.join(frame_dir_of(args.session, d), img_name))
        if img_bgr is not None:
            eq["img"].append(float((policy.prepare_image(img_bgr) - x_rgb).abs().max()))
        md = d["metadata"]
        K = np.array(md["k"], dtype=np.float64).reshape(3, 3)
        T_w2c = np.linalg.inv(np.array(md["c2w"], dtype=np.float64))
        anchor_now = ObjectState((T_w2c @ np.array(
            d["entities"]["objects"][f["anchor_key"]]["T_obj_to_world"], dtype=np.float64)).astype(np.float32))
        uv_inf = policy.compute_anchor_uv(anchor_now, K, int(md["w"]), int(md["h"]))
        if uv_inf is not None:
            eq["uv"].append(float((uv_inf - uv).abs().max()))

        # ---- [2] accuracy ----
        traj, done_prob = policy.infer(x_rgb, x_ict, m_ict, uv)
        e = traj_errors(*traj[side], y, pos_mean, pos_std)
        for key, v in zip(("pos", "rot", "grasp"), e):
            res["policy"][key].append(v)
        g_raw.append(grasp_channel(traj[side][2]))
        g_gt.append(y[:, 9] > 0.5)
        p_ref = pred_positions(traj[side], pos_mean, pos_std)
        # baseline: the hand does not move and keeps its grasp state
        hand_tok = s["x_ict"][0].numpy()
        K_h = len(y)
        base = traj_errors(np.tile(hand_tok[1:4], (K_h, 1)), np.tile(hand_tok[4:10], (K_h, 1)),
                           np.full(K_h, hand_tok[-1]), y, pos_mean, pos_std)
        for key, v in zip(("pos", "rot", "grasp"), base):
            res["baseline"][key].append(v)
        y_done = s["y_done"].numpy().reshape(-1)
        done_rows.append((done_prob, float(y_done[0]), float(y_done.max())))
        phase.append("carry" if f["g"] > 0.5 else ("reach" if not any(fr["g"] > 0.5 for fr in frames[:i]) else "after"))

        if args.no_ablations:
            continue
        # ---- [3] ablations ----
        t_b, _ = policy.infer(torch.zeros_like(x_rgb), x_ict, m_ict, uv)
        j = idxs[(n + len(idxs) // 2) % len(idxs)]                       # image from half an episode away
        t_s, _ = policy.infer(ds[j]["x_rgb"].unsqueeze(0).to(args.device), x_ict, m_ict, uv)
        xt, mt = policy.build_ict({side: f["T_h"]}, {side: f["g"]}, f["objs_template"], f["anchor_key"])
        t_t, _ = policy.infer(x_rgb, xt, mt, uv)
        for name, t in (("img_black", t_b), ("img_shift", t_s), ("tok_template", t_t)):
            for key, v in zip(("pos", "rot", "grasp"), traj_errors(*t[side], y, pos_mean, pos_std)):
                res[name][key].append(v)
            change[name].append(np.linalg.norm(pred_positions(t[side], pos_mean, pos_std) - p_ref, axis=1))

    # -----------------------------------------------------------------------------------
    # Report
    # -----------------------------------------------------------------------------------
    phase = np.array(phase)
    summary = {"ckpt": args.ckpt, "session": args.session, "frames_total": len(ds), "frames_evaluated": len(idxs),
               "frame_mode": policy.frame_mode, "pred_horizon": policy.pred_horizon,
               "num_inference_steps": policy.num_inference_steps, "black_frames": black_frames}
    print(f"\n{'=' * 96}\nOPEN-LOOP EVALUATION\n  checkpoint : {args.ckpt}\n  session    : {args.session}")
    print(f"  frames     : {len(idxs)} evaluated of {len(ds)} (stride {args.stride}); "
          f"phases reach/carry/after = {(phase == 'reach').sum()}/{(phase == 'carry').sum()}/{(phase == 'after').sum()}")
    if black_frames:
        print(f"  !! {black_frames} evaluated frames loaded as ALL-BLACK images -- image paths do not resolve.")

    print("\n[1] INPUT EQUIVALENCE  inference/policy.py vs training dataloader, same frame (max |difference|)")
    print(f"    ICT tokens      : max {max(eq['ict']):.2e}   (mask identical in {sum(eq['mask'])}/{len(eq['mask'])})")
    if eq["img"]:
        print(f"    image tensor    : max {max(eq['img']):.2e}   ({len(eq['img'])} frames)")
    if eq["uv"]:
        print(f"    anchor uv       : max {max(eq['uv']):.2e}   (training divides by 2*cx, inference by the width)")
    summary["equivalence"] = {"ict_max": max(eq["ict"]), "mask_all_equal": all(eq["mask"]),
                              "img_max": max(eq["img"]) if eq["img"] else None,
                              "uv_max": max(eq["uv"]) if eq["uv"] else None}

    hdr = "  ".join(f"{'k=' + str(k):>8s}" for k in HORIZONS if k <= policy.pred_horizon)
    P = {k: {m: np.array(v[m]) for m in v} for k, v in res.items() if v["pos"]}
    print(f"\n[2] ACCURACY vs the demonstrator's future (k = frames ahead at 30 Hz)\n"
          f"    position error, mm                 {hdr}   | horizon mean")
    print(fmt_row("policy", summarize(P["policy"]["pos"]), 1000.0))
    print(fmt_row("baseline: hand stays put", summarize(P["baseline"]["pos"]), 1000.0))
    for ph in ("reach", "carry", "after"):
        if (phase == ph).sum() >= 3:
            print(fmt_row(f"  policy, {ph} ({(phase == ph).sum()} frames)", summarize(P["policy"]["pos"][phase == ph]), 1000.0))
            print(fmt_row(f"  baseline, {ph}", summarize(P["baseline"]["pos"][phase == ph]), 1000.0))
    print(f"    rotation error, deg                {hdr}   | horizon mean")
    print(fmt_row("policy", summarize(P["policy"]["rot"]), 1.0, 2))
    print(fmt_row("baseline: hand stays put", summarize(P["baseline"]["rot"]), 1.0, 2))
    print(f"    grasp-state agreement, %           {hdr}   | horizon mean")
    print(fmt_row("policy", summarize(P["policy"]["grasp"]), 100.0))
    print(fmt_row("baseline: grasp unchanged", summarize(P["baseline"]["grasp"]), 100.0))
    # The flow target for grasp is 0 (open) or 1 (closed) -- see FlowMatchingDataloader._build_targets
    # and FlowMatchingTrainer (x_1 = y_action). The template then applies a sigmoid and thresholds at
    # 0.5, i.e. it thresholds the channel at 0, which is where "open" sits.
    G, T = np.concatenate(g_raw), np.concatenate(g_gt)
    acc_template = float(((G > 0.0) == T).mean())
    acc_mid = float(((G > 0.5) == T).mean())
    print("    grasp channel before the sigmoid (target is 0 = open, 1 = closed):")
    print(f"      target open   : mean {G[~T].mean():+.3f}  sd {G[~T].std():.3f}  | {100 * (G[~T] > 0).mean():5.1f}% above 0   "
          f"{100 * (G[~T] > 0.5).mean():5.1f}% above 0.5   (n={int((~T).sum())})")
    print(f"      target closed : mean {G[T].mean():+.3f}  sd {G[T].std():.3f}  | {100 * (G[T] > 0).mean():5.1f}% above 0   "
          f"{100 * (G[T] > 0.5).mean():5.1f}% above 0.5   (n={int(T.sum())})")
    print(f"      agreement, all horizon steps: {100 * acc_template:.1f}% thresholding sigmoid at 0.5 (the template)  |  "
          f"{100 * acc_mid:.1f}% thresholding the channel at 0.5 (= sigmoid at 0.622)")
    summary["grasp_channel"] = {"open_mean": float(G[~T].mean()), "open_sd": float(G[~T].std()),
                                "closed_mean": float(G[T].mean()), "closed_sd": float(G[T].std()),
                                "open_frac_above_0": float((G[~T] > 0).mean()),
                                "agreement_sigmoid_0p5": acc_template, "agreement_channel_0p5": acc_mid}
    dr = np.array(done_rows)
    fin = dr[:, 2] > 0.5
    print(f"    done probability: mean {dr[~fin, 0].mean():.3f} on {int((~fin).sum())} frames with no 'finished' "
          f"frame in the horizon" + (f", {dr[fin, 0].mean():.3f} on {int(fin.sum())} frames that have one" if fin.any() else ""))
    summary["accuracy"] = {k: {m: summarize(P[k][m]) for m in ("pos", "rot", "grasp")} for k in ("policy", "baseline")}
    summary["accuracy"]["by_phase"] = {ph: {"n": int((phase == ph).sum()),
                                            "policy_pos": summarize(P["policy"]["pos"][phase == ph]),
                                            "baseline_pos": summarize(P["baseline"]["pos"][phase == ph])}
                                       for ph in ("reach", "carry", "after") if (phase == ph).sum() >= 3}
    summary["done"] = {"mean_not_finished": float(dr[~fin, 0].mean()) if (~fin).any() else None,
                       "mean_finished_in_horizon": float(dr[fin, 0].mean()) if fin.any() else None}

    if not args.no_ablations:
        print(f"\n[3] WHAT THE MODEL LISTENS TO  (position error, mm)   {hdr}   | horizon mean")
        print(fmt_row("unchanged inputs", summarize(P["policy"]["pos"]), 1000.0))
        print(fmt_row("image blanked", summarize(P["img_black"]["pos"]), 1000.0))
        print(fmt_row("image from half an episode away", summarize(P["img_shift"]["pos"]), 1000.0))
        print(fmt_row("tokens: inference-template latching", summarize(P["tok_template"]["pos"]), 1000.0))
        carry = phase == "carry"
        if carry.sum() >= 3:
            print(fmt_row(f"  carry only ({carry.sum()}): unchanged", summarize(P["policy"]["pos"][carry]), 1000.0))
            print(fmt_row("  carry only: template latching", summarize(P["tok_template"]["pos"][carry]), 1000.0))
            print(fmt_row("  carry only: image blanked", summarize(P["img_black"]["pos"][carry]), 1000.0))
        C = {k: np.array(v) for k, v in change.items()}
        print(f"    how far the PREDICTION itself moves, mm       {hdr}   | horizon mean")
        print(fmt_row("image blanked", summarize(C["img_black"]), 1000.0))
        print(fmt_row("image from half an episode away", summarize(C["img_shift"]), 1000.0))
        print(fmt_row("tokens: inference-template latching", summarize(C["tok_template"]), 1000.0))
        print(f"    latching: the inference template would latch {latched_keys or 'nothing'} for {n_latched} of "
              f"{len(frames)} frames; the training data marks is_dynamic for {n_dyn_train}")
        summary["ablations"] = {k: {m: summarize(P[k][m]) for m in ("pos", "rot", "grasp")}
                                for k in ("img_black", "img_shift", "tok_template")}
        if carry.sum() >= 3:
            summary["ablations"]["carry_only"] = {k: summarize(P[k]["pos"][carry])
                                                  for k in ("policy", "img_black", "img_shift", "tok_template")}
        summary["prediction_change"] = {k: summarize(v) for k, v in C.items()}
        summary["latching"] = {"template_latched_frames": n_latched, "template_latched_keys": latched_keys,
                               "training_is_dynamic_frames": n_dyn_train, "frames": len(frames)}
    print("=" * 96)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(summary, open(args.out, "w"), indent=2)
        print(f"wrote {args.out}")
    return 1 if black_frames else 0


if __name__ == "__main__":
    sys.exit(main())
