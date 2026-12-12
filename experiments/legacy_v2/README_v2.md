# experiments_A_to_F_complete_v2: changes for under-trained runs

This directory is a copy of `experiments_A_to_F_complete`. The original directory was not modified. v2 addresses the under-training seen in formal_v1 (seed 42). It changes the seven training scripts A, B, B-continued, C, D, E, and F, and adds two shared modules. The four original files under `common/` (`unet_model.py`, `datasets_and_eval.py`, `xla_compat.py`, `__init__.py`) are unchanged, so the common hash recorded by F stays the same.

## 1. What changed

| Area | v1 (formal_v1) | v2 default | Arguments |
| --- | --- | --- | --- |
| Optimizer | SGD, lr 0.001, momentum 0 | SGD, lr 0.01, momentum 0.9, weight decay 1e-4 | `--lr` `--momentum` `--weight_decay` `--nesterov` |
| Learning-rate curve | Polynomial decay (power 0.9), no warmup | Linear rise from 0.1×lr to lr over the first 500 steps, then the same polynomial decay | `--warmup_iters` `--warmup_start_factor` |
| Gradients | Not recorded | Gradient norm is computed every step and written to the log and history. Above 5.0 it is scaled down | `--grad_clip_norm` (≤0 records only, no clip) |
| Batch size | 2 (passed on the command line) | 8 | `--batch_size` (scale `--lr` when this changes) |
| Steps | 4000, validate every 200 | A, B, C, D, E: 12000, validate every 500. B-continued, F: 6000 | `--max_iters` `--val_interval` |
| Supervised loss | Cross-entropy | Cross-entropy plus soft Dice on the building class (main head and auxiliary head) | `--loss_type ce/ce_dice` `--dice_weight` `--ce_class_weights` |
| Normalization | BatchNorm | Still BatchNorm; GroupNorm is optional | `--norm_type BN/GN` `--gn_groups` |
| Pseudo-label threshold | One threshold, 0.95 | Background 0.95, building 0.8 | `--conf_thresh` (background) `--conf_thresh_building` |
| Unsupervised loss start | Starts at step 1, 1000-step ramp | B and D: supervised only for 1500 steps, then a 1500-step ramp. B-continued and F: start at step 1, 1000-step ramp | `--unsup_start_iter` `--rampup_iters` |
| Pseudo-label monitor | Fraction only | When λ_u>0, if the building share of valid pseudo-labels stays below 0.1% for 500 steps, the log prints a warning and history sets `pseudo_label_alert=true`. Training is not stopped | `--pseudo_alert_min_ratio` `--pseudo_alert_patience` |
| SimCLR (stage 1 of C) | lr 0.001, momentum 0, batch size from `--batch_size` | lr 0.01, momentum 0.9, 200-step warmup. The batch size can be set separately to add negatives | `--simclr_lr` `--simclr_momentum` `--simclr_warmup_iters` `--simclr_batch_size` |
| Tuning runs | None | A, C, and E gain `--tuning_run`: output goes to `seed_<s>/tuning/` and the run never opens NC data | `--tuning_run` |

Passing `--momentum 0 --warmup_iters 0 --loss_type ce --conf_thresh_building 0.95 --unsup_start_iter 0 --rampup_iters 1000` together recovers the v1 learning-rate curve, loss, and pseudo-label rule. Gradient clipping can be turned off with `--grad_clip_norm 0`.

## 2. New files

- `common/v2_schedules.py`: learning rate and λ_u, class-weight parsing, and the pseudo-label monitor. It does not depend on torch, so it can be tested alone.
- `common/v2_training.py`: argument groups, SGD and schedule config, gradient norm and clipping, per-class confidence filtering, soft Dice, and `UNetV2` (a subclass of `UNetWithFCNHead` with the same parameter names as v1). With `--norm_type BN --loss_type ce` the model and loss match v1 exactly.
- `run_lr_sweep_AE.sh`: learning-rate search on A and E (Vegas val only).
- `summarize_tuning.py`: collects the search results.
- `tests/test_v2_schedules.py`: unit tests that do not need torch.
- `README_v2.md`: this file.

## 3. What each run records

`run_config.json` and the `config` stored in checkpoints add:

- `training_spec = "v2-2026-12-05"`
- `optimizer_config` (including momentum) and `scheduler_config` (including warmup; B-continued and F also set `reset_stage_step=true`)
- `v2_training`: normalization, loss, and gradient clipping. Mean Teacher groups also store thresholds, the start step, the ramp, and EMA
- each `history.jsonl` row adds `lr` and `grad_norm`. Mean Teacher groups add `pseudo_label_alert`

On `--resume`, `optimizer_config`, `scheduler_config`, `v2_training`, and the new arguments are compared item by item. A mismatch is an error.

## 4. Suggested order (overfit test not included)

**Step 0: smoke test (20 steps per script).** v2 has not been run on a TPU. The new computation (gradient norm, per-class thresholds, Dice) changes the XLA graph, so run `--smoke_test` once for each script before a formal run. The existing `run_smoke_DE.sh` and `run_smoke_F.sh` still work, but D needs a v2 C encoder and F needs a v2 B checkpoint.

**Step 1: search the learning rate on A and E (Vegas val only).**

```bash
VEGAS_ROOT=/path/to/spacenet_vegas bash run_lr_sweep_AE.sh
# default lr in {0.003, 0.01, 0.03}, 2000 steps, batch 8; override with LRS, ITERS, BATCH_SIZE, and similar variables
python summarize_tuning.py /mnt/group/roof_solar/results/v2_lr_sweep
```

**Step 2: freeze the config.** Take the best lr on Vegas val. Check whether the A and E Vegas val curves plateau before `--max_iters`, and change the step count if they do. After that, every group uses the same `--lr --batch_size --max_iters --warmup_iters --loss_type --norm_type`.

**Step 3: formal run.** Example with `OUT=/mnt/group/roof_solar/results/formal_v2` and `SPLIT=$VEGAS_ROOT/semi_splits.json`:

```bash
python -u exp_A_supervised_fewshot.py --vegas_root $VEGAS_ROOT --nc_root $NC_ROOT --split_json $SPLIT --work_dir $OUT/exp_A --seed 42
python -u exp_E_full_supervised.py   --vegas_root $VEGAS_ROOT --nc_root $NC_ROOT --work_dir $OUT/exp_E --seed 42
python -u exp_B_vegas_semisup.py     --vegas_root $VEGAS_ROOT --nc_root $NC_ROOT --split_json $SPLIT --work_dir $OUT/exp_B --seed 42
python -u exp_C_simclr_pretrain_and_fewshot.py --vegas_root $VEGAS_ROOT --nc_root $NC_ROOT --split_json $SPLIT --work_dir $OUT/exp_C --seed 42
python -u exp_D_simclr_semisup.py    --vegas_root $VEGAS_ROOT --nc_root $NC_ROOT --split_json $SPLIT --work_dir $OUT/exp_D --seed 42 \
    --pretrained_encoder $OUT/exp_C/seed_42/formal/pretrain/simclr_encoder.pth
python -u exp_B_continued_control.py --vegas_root $VEGAS_ROOT --nc_root $NC_ROOT --split_json $SPLIT --work_dir $OUT/exp_B_continued --seed 42 \
    --init_checkpoint $OUT/exp_B/seed_42/formal/best_model.pth
python -u exp_F_nc_uda.py            --vegas_root $VEGAS_ROOT --nc_root $NC_ROOT --split_json $SPLIT --work_dir $OUT/exp_F --seed 42 \
    --init_checkpoint $OUT/exp_B/seed_42/formal/best_model.pth --b_continued_work_dir $OUT/exp_B_continued/seed_42/formal
```

Add the lr and other settings chosen in step 1 to every command. B-continued and F must use exactly the same v2 arguments and `--max_iters`. F checks them item by item and writes the result to `b_continued_comparability_audit`.

`run_formal_v2.sh` can run the whole sequence for three seeds: `SMOKE=1 bash run_formal_v2.sh` for a smoke test, `LR=<chosen value> bash run_formal_v2.sh` for the formal run, and `SEEDS="42"` for one seed. The script passes lr, batch, and step count to every group, and F automatically receives `--b_continued_work_dir`. After an interruption, rerun the same command: finished runs are skipped and unfinished runs resume from the latest checkpoint. Do not change LR, BATCH_SIZE, or the other settings on resume. Each script checks and rejects a mismatched resume.

**Step 4: add seeds 43 and 44.**

## 5. Memory and time

- At batch 8, a Mean Teacher group does 3 forwards per step (student supervised, teacher weak view, student strong view) and uses the most memory. If B, D, F, or B-continued runs out of memory, try `--batch_size 4 --lr 0.005` first, then `--norm_type GN`. Change every comparison group the same way.
- In formal_v1, F took about 44 minutes for 4000 steps at batch 2. v2 defaults to batch 8 and 12000 steps, so it takes longer (on the order of hours, depending on the TPU and on the speedup from the larger batch). `--resume` can split the run.

## 6. Compatibility and known limits

- A v1 checkpoint cannot be used with v2 `--resume`. D accepts only a v2 C encoder. B-continued and F accept only a v2 B checkpoint (a mismatched `training_spec` is an error).
- The `analysis/` statistics and figure package understands v2. See section 8.
- `PACKAGE_MANIFEST.json`, `VALIDATION.json`, and `docs/` describe v1.
- Not implemented: a new experiment group with an ImageNet-pretrained encoder; data-parallel training on multiple TPU cores (`common/xla_compat.py` is still single-process); choosing the prediction threshold on Vegas val.
- `exp_PV_california_to_nc.py` was not changed.
- Resume fix (2026-12-06): on TPU, `xm.save` stores the tuple from `random.getstate()` as a list. The old code then failed in A, B, B-continued, C, D, and E on resume with `TypeError: state vector must be a tuple` (`random.setstate`). v1 had the same bug. F already used `restore_python_rng`. v2 converts the list back to a tuple in those six scripts before restoring, so the random sequence matches an uninterrupted run.

## 7. Checks done on the training code

- Every modified or new Python file passed `py_compile`. Ruff's pyflakes rules found no undefined names (only an unused `UNetWithFCNHead` import, which does not affect execution).
- `tests/test_v2_schedules.py`: 8 tests passed, including a check that `warmup_iters=0` matches the v1 learning rate step by step and that `unsup_start_iter=0` matches v1 λ_u step by step.
- The seven scripts were imported with a stand-in torch module. Argument parsing, defaults, smoke-mode overrides, and config generation were checked.
- Training was not run on a TPU or on any machine with torch and mmseg. The existing `tests/test_pipeline.py` needs torch and mmseg and was not run.

## 8. v2 support in the analysis package

The analysis package in the original v1 directory was not changed. The copy in this directory's `analysis/` was changed as follows:

- **Check against the training version.** Each run picks expected values from its own `training_spec`. v1 runs are checked against `expected_protocol` (lr 0.001, momentum 0, no warmup). v2 runs are checked against the new `expected_protocol_v2` (default lr 0.01, momentum 0.9, 500-step warmup, start factor 0.1). After the learning-rate search, edit `expected_protocol_v2.optimizer.lr` (and any other value you changed) in `analysis_config.json`. The code does not need to change.
- **Do not mix v1 and v2.** New `collection_and_audit.publication_training_spec`: `"auto"` (the default) publishes only v2 once any formal v2 run is collected, and otherwise publishes only v1. It can also be set to `"v1"` or `"v2-2026-12-05"`. Runs of the other version are excluded as `training_spec_mismatch` and do not enter means, paired differences, or duplicate-run checks. `analysis_config.local_formal_v1.json` is set to `"v1"`, so it can still reproduce the formal_v1 analysis.
- **Tuning runs are not published.** Output from `--tuning_run` (`mode=tuning`) is recognized and excluded.
- **Stricter pairing and merging.** v2 paired comparisons and cross-seed merges also require matching normalization, loss settings, gradient clipping, `optimizer_config`, and `scheduler_config` (`reset_stage_step`, which is specific to B-continued and F, is ignored). F vs B-continued also requires matching `conf_thresh_building` and `unsup_start_iter`.
- **v2 fields are recorded.** `normalized_runs.json` records `training_spec` and `v2_training`. History keeps `grad_norm` and `pseudo_label_alert`. `run_audit.csv` adds columns `training_spec`, `momentum`, `weight_decay`, `warmup_iters`, `norm_type`, `loss_type`, `dice_weight`, `grad_clip_norm`, `conf_thresh`, `conf_thresh_building`, and `unsup_start_iter`. `statistics_summary.json` and `source_inventory.json` record the training version published this time.
- **Re-evaluating checkpoints.** `evaluate_checkpoints.py` adds a `v2_runtime` hash archive (the original four common files plus the two v2 modules). Pointing `--runtime_dir` at this directory uses that archive automatically. `--runtime_profile` can select it explicitly. The model's normalization is built from the checkpoint's own config, so a GroupNorm checkpoint can be evaluated. Evaluating a GroupNorm checkpoint with the old runtime directory fails immediately and tells you to use this directory.
- **Report text.** When v2 is published, `evidence_notes.md` and the figure 1 footer are rewritten with the v2 optimizer, schedule, and Mean Teacher settings, and they describe the new fields in v2 output.

Checks: new `analysis/test_analysis_v2.py` (9 tests, all passed) covers pure v2, pure v1, a mixed directory, a forced version, a learning-rate mismatch, a tuning run, the pairing rule, the full flow and report text, and the v2 runtime-directory hash. The existing `test_analysis.py` result is the same as before this change: 1 of 15 tests skipped (needs torch) and 1 failed. That failure existed before this change (the caption says "planned experimental design" and the test expects "planned design") and is unrelated.

If `common/v2_training.py` or `common/v2_schedules.py` changes later, update the SHA-256 of the `v2_runtime` archive in `analysis/analysis_core.py`. Otherwise checkpoint re-evaluation will refuse to run.
