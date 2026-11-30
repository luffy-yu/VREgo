# Training

The flow-matching policy of the reference pipeline (HumanEgo), trained on preprocessed takes. It
predicts the next 50 steps of the hand's 6-DoF pose and grasp from the policy's image (the frame
with the arm inpainted out and the keypoints drawn) and a set of *interaction-centric tokens*
(ICTs): the hand and the objects.

```bash
bash docker/run.sh python -m training.FlowMatchingTrainer --task cube_tray --exp bulk --job pico40
```

`--task`, `--exp` and `--job` select the config `cfg/training/<task>/<exp>/<job>.yaml`, and the
run is written to `runs/<task>/<exp>/<job>/`. A run resumes from its `latest.pt` when started
again.

## 1. Data

The trainer reads the preprocessed sessions under the config's `data_root`:

```
<data_root>/<task>/<source>/mps_<task>_<NNN>_vrs/preprocess/all_data/<idx>/training_data.json
```

With `data_sources: {pico: 40}` it takes the sessions of `<data_root>/<task>/pico/` in name
order, holds out the first (take 000) for evaluation, and trains on the next 40. `eval_source`
names the source the held-out take comes from. Each frame's `training_data.json` (see the
[preprocessing outputs](../preprocess/README.md#33-training_datajson)) gives the poses and the
grasp label, and `img_name` the image the policy sees.

## 2. The experiment configs

| Config | Data | Takes | Seeds |
|--------|------|-------|-------|
| `cube_tray/bulk/pico{10,20,40}.yaml` | `data/bulk/cube_tray/pico` | 10, 20, 40 | 7 (40 takes: also 8 and 9, `pico40_seed{8,9}`) |
| `cube_tray/bulk/aria{10,20,40}.yaml` | `data/bulk/cube_tray/aria` | 10, 20, 40 | 7 (40 takes: also 8 and 9, `aria40_seed{8,9}`) |
| `cube_stack/bulk/pico{10,20,40}.yaml` | `data/bulk/cube_stack/pico` | 10, 20, 40 | 7 |
| `cube_stack/rewritten/pico40.yaml` | `data/rewritten/cube_stack/pico` | 40 | 7 |

All use one recipe, the reference's: only the data, the number of takes and the seed differ.
The last config trains task 2's final policy on the records `scripts/rewrite_records.py` writes
(its header describes the rewriting); those records point at the images of `data/bulk`, which
are not rewritten. `scripts/run_experiments.py` trains them all.

## 3. Files

| File | What it is |
|------|------------|
| `FlowMatchingTrainer.py` | The entry point: the config, the training and evaluation loop, checkpoints |
| `FlowMatchingModel.py` | The policy: a transformer decoder that attends to the image's patches and the ICTs, trained by flow matching, with region-aware attention and optional auxiliary heads |
| `FlowMatchingDataloader.py` | The samples: the image, the ICTs and the future poses, built from `training_data.json`, with the augmentations |
| `FlowMatchingEvaluator.py` | Renders predicted against recorded trajectories on the held-out take during training |

## 4. What a run writes

| File | Meaning |
|------|---------|
| `latest.pt` | The checkpoint, saved every 5 epochs: the model's EMA weights, the optimizer, the config and the epoch; the simulator and the open-loop evaluation load it |
| `dataset_stats.json` | The normalization statistics, computed once |
| `config.json` | The config the run used |
| `train_curve.png`, `eval_curve.png` | The losses over the epochs |
| `eval_snapshots/eval_ep_*.json` | The evaluation on the held-out take, every `eval_every` epochs |
| `eval_render/epoch_*/` | Predicted against recorded trajectories, every `vis_eval_every` epochs |

## 5. Configuration

The trainer starts from the defaults of `TrainConfig` (top of `FlowMatchingTrainer.py`), then
applies the YAML config (loaded when `--exp` or `--use_cfg` is given; without `--exp`, from
`cfg/training/<task>/<job>.yaml`), then the command-line flags (`--epochs 5`, `--seed 8`, ...).
`data_sources`, `data_root` and `eval_source` are set in the YAML only; `--train_data` and
`--eval_data` give session lists instead.

The keys the experiment configs set, grouped as in the files:

| Group | Keys | The recipe |
|-------|------|------------|
| Optimization | `epochs`, `batch_size`, `lr`, `weight_decay`, `grad_clip`, `use_lr_schedule`, `warmup_steps`, `min_lr_ratio`, `use_amp` | 400 epochs of 32, AdamW at 1e-4 with a cosine schedule, mixed precision |
| EMA | `use_ema`, `ema_decay` | 0.999 |
| Model | `num_inference_steps`, `patch_size`, `vision_embed_dim`, `num_decoder_layers`, `num_heads`, `mlp_ratio`, `dropout` | 20 integration steps; 6 layers of 384, 8 heads |
| Evaluation | `eval_every`, `vis_eval_every` | Every 5 epochs; renders off |
| Augmentation | `enable_augmentation`, `enable_aug_img`, `enable_aug_rrc`, `enable_aug_target_jittering`, `enable_aug_cutout`, `enable_aug_interpolation`, `enable_aug_temporal_stride`, `use_legacy_rng` | All on except the temporal stride; the reference's random seeding |
| Data | `single_hand`, `single_hand_side`, `hand_tracking_method`, `data_root`, `data_sources`, `eval_source`, `seed`, `num_workers` | The right hand alone; `aria_mps` (the hand records of `training_data.json`, from either device) |
| Representation | `pred_horizon`, `img_name`, `image_size`, `centric_mode`, `frame_mode`, `action_mode`, `max_ict` | 50 steps, `rgb_WoArm_WArmObjKpts.png` at 240×320, object-centric, in the camera's frame, absolute poses |
| Architecture switches | `use_region_attn`, `use_ot_cfm`, `use_pre_norm`, `use_ctx_norm`, `use_done_in_flow`, `use_legacy_image_loading` | Region attention, pre-norm, context norm and the reference's image loading on |
| Loss weights | `w_flow`, `w_pos`, `w_rot`, `w_g`, `w_done` | 1, 5, 1, 10, 0.2 |
| Auxiliary heads | `use_aux_obj_dynamics`, `use_aux_visual_foresight`, `use_aux_temporal_contrastive` (with `w_foresight`, `w_contrastive`) | Off |

`TrainConfig` lists every key with its default; several defaults differ from the recipe, so copy
an experiment config rather than starting from the defaults.

## 6. A new task

1. Preprocess the takes (see [preprocessing](../preprocess/README.md)) into
   `data/bulk/<task>/<device>/mps_<task>_<NNN>_vrs`, with take 000 the one to hold out: at least
   two takes.
2. Copy `cfg/training/cube_tray/bulk/pico40.yaml` to `cfg/training/<task>/bulk/<job>.yaml`, and
   set `data_sources` and `eval_source` to the device and the number of takes, and
   `single_hand_side` to the hand that does the task.
3. Run `python -m training.FlowMatchingTrainer --task <task> --exp bulk --job <job>`; add
   `--epochs 5` to check first that the data loads and a step runs.
