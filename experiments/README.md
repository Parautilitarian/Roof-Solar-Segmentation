# v3.1: California PV segmentation and CT/NY cross-domain evaluation

This directory is the training package. Run the scripts below from here. The default data path is `../data/processed`.

v3 was revised to follow `docs/Final_Experimental_Plan_UNet_SemiSupervised_CT_NY_Revised.txt`. The previous v3 package was archived at the project root as `experiments_A_to_F_complete_v3_backup_before_v3.1.zip`. The model is still the native MMSegmentation U-Net plus FCNHead, and the SGD settings follow the plan.

## Changes from v3

| Area | v3.1 |
| --- | --- |
| Train/test separation | Training scripts read only CA train/val (F and B-BN also read CT/NY adapt images). They never open a test set or a target-domain mask. After every setting is fixed, `evaluate_final.py` evaluates CA test, CT test, and NY test once. |
| Checkpoint rule | A, C, and E keep an EMA copy with the same decay. EMA is the main model and the raw weights are auxiliary. B and D use the Teacher as the main model and the Student as auxiliary. A through E select the best CA val checkpoint. B-continued and F use the last-step Teacher as the main model and the best CA val checkpoint as secondary. |
| Initialization | For a given seed, A, B, and E start from the same weights. C's non-encoder parameters match A. D's non-encoder parameters match B. |
| Class imbalance | `--fg_crop_prob`: labeled crops are centered on a PV pixel with this probability (0 is uniform cropping). Unlabeled crops and SimCLR always crop uniformly and never use the mask to choose a location. The supervised loss may be `ce`, `ce_dice`, or class-weighted cross-entropy. |
| Overfit check | Take the first 4 labeled images that contain PV. Crops are centered on the PV pixel nearest the PV centroid. The old center crop contained zero PV pixels for seeds 42 and 43. |
| New controls | `exp_B_bn_adapt.py` (B-BN): B's Teacher does not update parameters; it only re-estimates BN statistics on CT/NY adapt images. `exp_F_ct_ny_uda.py --target_domains CT\|NY` is the optional F-CT and F-NY ablation. |
| Label ratio | `--label_ratio`. `make_nested_splits.py` builds nested 10% and 5% splits (5% ⊂ 10% ⊂ 20%) without changing the data directory. |
| Tuning | `run_tuning_v3.sh` uses only CA val and seed 42. Shared settings are chosen on A, Mean Teacher settings on B, and SimCLR settings on C. `analysis/summarize_tuning.py` records the candidate ranges and counts and reports the A–E gap. |
| Metrics | Pixel metrics are pooled over the whole test set. Array detection uses 8-connectivity and at least 50% coverage, with small/medium/large bins from the CA train area tertiles. Empty masks are counted separately. CA test is also reported by city. CT and NY have an equal-weight macro average. Confidence intervals use 1,000 spatial-block bootstrap resamples, and paired differences use the same seed. |
| Figures | Typical tiles are chosen with a fixed seed before any prediction. Failure windows are the largest misses and false alarms of B (seed 42). Each figure shows a full-image thumbnail and a 512-pixel native window, and the same window compares A, B, E and B, B-continued, B-BN, F. |

## Speed changes (results unchanged)

- **DataLoader workers:** `NUM_WORKERS` (default 8 per training stream), `persistent_workers`, and prefetch. Each sample's crop and augmentation depend only on (stream seed, sample index), so the worker count does not change results.
- **Resume does not replay data:** the sample index is computed from the step. v3 re-decoded every finished batch.
- **Optional `.npy` cache:** set `CACHE_DIR`. The first read stores an uncompressed array; later reads memory-map only the bytes a crop needs. A 5000×5000 image is about 75 MB and its mask about 25 MB.
- **Batched sliding-window inference:** `TILE_BATCH` windows run in one forward (fixed shape, so XLA compiles once). uint8 is moved to the device and then normalized. `EVAL_WORKERS` prefetch validation decoding. The prediction rule is unchanged (window 512, stride 256, threshold 0.5).
- **Auxiliary models are evaluated only at the last step:** raw weights and the Student are evaluated only at the last step by default (`--aux_eval every` evaluates them at every validation). This halves full-image inference during validation.
- **Less host sync:** loss and gradient norm stay on device and are fetched every `LOG_INTERVAL` steps (default 20), with a non-finite check. A failed check stops the run and does not write a checkpoint. Label checks run in the DataLoader process.
- **Dataset construction no longer decodes every mask:** it reads the PNG header. A full pixel audit is `check_processed_data.py --pixels`.

## How to run

```bash
python check_environment.py --device tpu
python check_processed_data.py                       # manifest check for all three domains
python check_processed_data.py --pixels --output DATA_CHECK_FULL.json   # optional full pixel audit

# Smoke: 20 steps per stage, seed 42
SMOKE=1 bash run_formal_v3.sh

# 1) Tune on CA val only, seed 42. Each run is 200 steps and validates only at the last step
#    (TUNE_ITERS; a new step count needs a new TUNE_ROOT). Formal training remains 8000 steps
#    unless MAIN_ITERS is overridden.
PHASE=A bash run_tuning_v3.sh
LR=<chosen> FG_CROP_PROB=<chosen> LOSS_TYPE=<chosen> PHASE=E_GAP bash run_tuning_v3.sh   # add 10%/5% if the A–E gap is small
LR=... FG_CROP_PROB=... LOSS_TYPE=... PHASE=B bash run_tuning_v3.sh
LR=... FG_CROP_PROB=... LOSS_TYPE=... PHASE=C bash run_tuning_v3.sh

# 2) Formal training (three seeds). Rerun the same command to resume.
LR=... FG_CROP_PROB=... LOSS_TYPE=... CONF_PV=... UNSUP_WEIGHT=... EMA_DECAY=... SIMCLR_LR=... \
NUM_WORKERS=8 CACHE_DIR=/path/to/cache bash run_formal_v3.sh
# Optional: LABEL_RATIO=0.1 or 0.05 (use a new RUN_ROOT). RUN_F_ABLATIONS=1 adds F-CT and F-NY.

# 3) After training finishes and every setting is fixed, evaluate and summarize once.
RUN_ROOT=./work_dirs/formal_v3.1 bash run_final_eval_v3.sh
```

Normalization defaults to GroupNorm (`NORM_TYPE=GN`). On the course TPU, BatchNorm running variances became negative and every evaluation was NaN. B-BN runs only when `NORM_TYPE=BN` and is skipped under GroupNorm. Environment variables are listed at the top of each script. `STAGES` selects a subset (default `A B E C D BC F BBN`). If CT/NY are not ready, the launcher skips F and B-BN; rerun the same command later to continue. `protocol_lock.json` refuses to resume when the data or settings change. Final evaluation has its own `final_eval/eval_lock.json` and refuses to continue when the test data change.

The released formal run did not use the script defaults. It used learning rate 0.01, momentum 0.9, foreground-crop probability 0.5, and 4000 steps. See the repository `README.md`.

## Optional: Protocol 3 (experiment G, few-label target fine-tuning)

This is not part of `run_formal_v3.sh`. Run it only if you choose to, and report it separately from protocols 1 and 2. The design is section 6, "Protocol 3," of the revised plan.

```bash
# Prerequisite: formal training is finished. For before/after differences, run run_final_eval_v3.sh first.
RUN_ROOT=./work_dirs/formal_v3.1 bash run_finetune_v3.sh          # default 1000 steps
FT_ITERS=2000 FT_ROOT=./work_dirs/formal_v3.1/finetune_2000 bash run_finetune_v3.sh   # a new step count needs a new FT_ROOT
SMOKE=1 RUN_ROOT=<smoke formal directory> bash run_finetune_v3.sh            # smoke: 20 steps, 2 images per test set
FT_STEPS=stats RUN_ROOT=./work_dirs/formal_v3.1 bash run_finetune_v3.sh   # statistics only
```

- `exp_G_target_finetune.py` runs one fine-tune. It loads the main checkpoint from `RUN_ROOT` (A, C, E, B, and D use `best_model.pth`; B-continued and F use `final_model.pth`; scratch is a random initialization), fine-tunes on a fixed set of k labeled adapt tiles, and evaluates the last-step EMA weights.
- `run_finetune_v3.sh` uses 10 tiles for every source. B and scratch also use 5, 10, and 20. CT and NY are fine-tuned separately. Switches: `FT_ITERS`, `FT_SOURCES`, `FT_MAIN_BUDGET`, `FT_CURVE_SOURCES`, `FT_CURVE_BUDGETS`, `FT_SAMPLING` (`stratified` or `pv_only`), `FT_EVAL_CA`, `FT_EVAL_OTHER`. Learning rate and related settings default to formal experiment A's `run_config.json`.
- `analysis/compute_finetune_statistics.py` compares before and after, differences between sources and how those differences change, the label-budget curve, and the CT/NY macro average. Confidence intervals use the same resampling units as the formal statistics.
- Output is `<RUN_ROOT>/finetune_v3.1/`: `G_<source>_<CT|NY>_k<count>/seed_*/formal/` (`final_model.pth`, `per_image/`, `metrics/`), `target_label_subsets.json` (the tiles actually used), and `analysis/` (`overview.csv`, `summary.csv`, `comparisons.csv`, `ct_ny_macro.csv`, `per_seed.csv`, `statistics.json`).

## Outputs

- Training: `<RUN_ROOT>/exp_*/seed_*/formal/`, including `best_model.pth` (main selection), `final_model.pth` (last step, main and auxiliary weights), `latest_model.pth` (resume), `history.jsonl` (CA val), and `train_log.jsonl`. F also writes `target_history.jsonl` (domain, unsupervised loss, valid pseudo-label fraction, PV fraction, and image count at each step).
- Final evaluation: `<RUN_ROOT>/final_eval/`, including `per_image/`, `metrics/`, `vis_selection.json`, and `figures/`.
- Statistics: `<RUN_ROOT>/analysis/`, including `summary.csv`, `per_seed.csv`, `comparisons.csv`, `ca_by_city.csv`, `ct_ny_macro.csv`, and `statistics.json`.

## Data checked on 2026-12-07 (see `DATA_CHECK.json`)

| Domain | Counts | Notes |
| --- | --- | --- |
| CA | train 300, val 87, test 76 | City split (plan section 3.2). Seeds 42/43/44 each have L 60 and U 240. |
| CT | adapt 54, test 30 | 3 of the original 57 train tiles were removed by the 50 m buffer. |
| NY | adapt 297, test 336 | West half is adapt, east half is test, downsampled to 0.3048 m. |

## What was checked here

- This environment has neither torch nor MMSegmentation, so the training and evaluation code was not executed here.
- `tests/test_v31_nontorch.py` (10 tests) passed on real CA/CT data: resumable sampling, crop and geometry alignment, PV-centered overfit crops, cache reads, array statistics, window selection, nested splits, and the statistics script.
- `tests/test_v3.py` covers every training stage on synthetic data and a TinyModel, including "training does not open test files," bit-exact resume of F, the EMA formula, weak/strong view alignment, thresholds, and final evaluation. It needs torch: `python -m unittest discover -s tests -v`.
- Static checks: every file compiles, and a cross-check of undefined names, module attributes, and import names passed.
