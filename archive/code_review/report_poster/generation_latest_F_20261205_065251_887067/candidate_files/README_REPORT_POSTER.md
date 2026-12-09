# Reproducible Analysis, Statistics, and Figure Generation Guide (`analysis/`)

This guide documents the standalone CPU-first analysis package for Experiments **A, B, B-continued, C, D, E, and F** (`experiments_A_to_F_complete/analysis/`). It maps the exact raw outputs produced by each training script (`exp_A_*.py` through `exp_F_*.py`), records verified discrepancies between the experimental plan and observed source code, defines the statistical and fairness auditing rules, and provides exact CLI commands and output dictionaries for the academic project report and poster.

All statements about source interfaces are grounded in the consolidated repository files under `experiments_A_to_F_complete/` and the design specification in `docs/Final_Experimental_Plan_UNet_SemiSupervised_and_NC_CrossDomain_Evaluation.txt`. No experimental metrics, completed formal runs, or hardware test results are fabricated or assumed here.

---

## 1. Scope and Core Guarantees

1. **CPU-Only Collection, Statistics, Plotting, and Report Notes:**
   - `analysis_core.py`, `collect_results.py`, `compute_statistics.py`, `make_figures.py`, and `build_report_assets.py` (subcommands `collect`/`inventory`, `statistics`, `plots`, `report-notes`, and `all`) run strictly on CPU using Python standard library modules plus `numpy`, `matplotlib`, and `Pillow`.
   - They **never** import training scripts (`exp_*.py`), `common/`, `torch`, `torch_xla`, `mmseg`, `mmengine`, `mmcv`, or any external/course API, and they **never** trigger checkpoint inference or TPU provisioning.
2. **Isolated Optional Frozen-Checkpoint Evaluation:**
   - `evaluate_checkpoints.py` (and `build_report_assets.py evaluate`) is an explicit standalone CLI for running tiled sliding-window inference on locally trusted `.pth` checkpoints.
   - Each evaluation runs in an isolated subprocess against an explicit, SHA-256-verified per-experiment `--runtime-dir` (or `runtime_mappings.experiments.<exp>.runtime_dir`) so distinct `common/` versions across experiments never collide in `sys.modules`.
3. **Zero Fabrication & Non-Destructive Outputs:**
   - When no formal runs are present, `build_report_assets.py all` succeeds with an availability/audit report (`status="no_runs_collected"`), empty metric tables, and a **planned design** schematic (`fig_01_experimental_design`) explicitly labeled as unverified.
   - Output guards (`analysis_core.py::guard_output_dir` and `evaluate_checkpoints.py::_guard_eval_output_dir`) forbid writing into `vegas_root`, `nc_root`, `result_roots`, or `runtime_dir`, and require `--overwrite` (or `overwrite_output: true`) before replacing existing analysis outputs.

---

## 2. Source Schema Map and Provenance Citations

Every experiment adapter in `analysis_core.py` and `collect_results.py` maps raw experiment files to the normalized schema without assuming that A–E share Experiment F's nested evaluation schema.

### 2.1 Experiment-by-Experiment Raw Output Schema

| Experiment | Source File & Entry Function | Directory Layout | Raw Files Inspected | JSON Pointers / History Fields / Checkpoint Metadata | Mode, Stage, Selected Branch & Protocol |
| --- | --- | --- | --- | --- | --- |
| **A** | `exp_A_supervised_fewshot.py::main` | `<work_dir>/seed_<seed>/<mode>/` | `run_config.json`, `model_config.json`, `history.jsonl`, `metrics_summary.json`, `best_model.pth`, `latest_model.pth`, `nc_visualizations/*.png` | Summary: `/experiment` (`"A"`), `/seed`, `/mode`, `/best_vegas_building_iou`, `/vegas_val_metrics`, `/nc_charlotte_protocol1_metrics` (or `/nc_status`). History: `iter`, `loss`, `vegas_val`, optional `overfit_train`. Config: `split_sha256`, `train_labeled`, `architecture="mmseg_1.2.2_unet_fcn_bn_aux0.4"`, `evaluation="full_image_sliding_window"`, `optimizer_config`, `scheduler_config`. Checkpoint: `iter`, `state_dict`, `optimizer`, `best_iou`, `val_metrics`, `config`, RNG states (no `selected_model` key). | `mode`: `"smoke"`, `"overfit"`, or `"formal"`. `stage`: `"segmentation"`. `selected_branch`: `"single_model"`. Selection: Vegas `val` `building_iou`. Protocol: `Protocol 1 (Direct Cross-Domain)`. |
| **B** | `exp_B_vegas_semisup.py::main` | `<work_dir>/seed_<seed>/<mode>/` | `run_config.json`, `model_config.json`, `history.jsonl`, `metrics_summary.json`, `best_model.pth`, `latest_model.pth`, `nc_visualizations/*.png` | Summary: `/experiment` (`"B"`), `/selected_model` (`"teacher"`), `/best_vegas_building_iou`, `/vegas_val_metrics`, `/nc_charlotte_protocol1_metrics`. History: `iter`, `loss`, `loss_sup`, `loss_unsup`, `w_u`, `valid_pseudo_ratio`, `building_pseudo_ratio`, `vegas_val` (Teacher), `vegas_val_student` (Student), optional `overfit_train_teacher` / `overfit_train_student`. Config: `method="mean_teacher"`, `ema_decay`, `conf_thresh`, `unsup_weight`, `rampup_iters`, `train_labeled`, `train_unlabeled`, `split_sha256`. Checkpoint: `state_dict` == `teacher_state_dict`, `student_state_dict`, `teacher_state_dict`, `selected_model="teacher"`, `val_metrics`, `val_metrics_student`. | `mode`: `"smoke"`, `"overfit"`, or `"formal"`. `stage`: `"segmentation"`. `selected_branch`: `"teacher"`. Selection: Vegas `val` Teacher `building_iou`. Protocol: `Protocol 1 (Direct Cross-Domain)`. |
| **B-continued** | `exp_B_continued_control.py::main` | `<work_dir>/seed_<seed>/<mode>/` | `run_config.json`, `model_config.json`, `history.jsonl`, `metrics_summary.json`, `best_model.pth`, `latest_model.pth`, `nc_visualizations/*.png` | Summary: `/experiment` (`"B-continued"`), `/init_checkpoint`, `/init_checkpoint_sha256`, `/source_b_selected_model`, `/source_b_best_iou`, `/selected_model` (`"teacher"`), `/best_vegas_building_iou`, `/vegas_val_metrics`, `/nc_charlotte_protocol1_metrics`. History: identical keys to B (`w_u`, `vegas_val`, `vegas_val_student`). Config: `method="mean_teacher_continued_control"`, `init_checkpoint_sha256`, `additional_budget`, `source_b_config`, `split_sha256`. Checkpoint: same structure as B. | `mode`: `"smoke"`, `"overfit"`, or `"formal"`. `stage`: `"segmentation"`. `selected_branch`: `"teacher"`. Selection: Vegas `val` Teacher `building_iou`. Protocol: `Protocol 1 (Direct Cross-Domain)`. |
| **C (Pretrain)** | `exp_C_simclr_pretrain_and_fewshot.py::run_pretrain_stage` | `<work_dir>/seed_<seed>/<mode>/pretrain/` | `pretrain_config.json`, `pretrain_history.jsonl`, `latest_pretrain.pth`, `simclr_encoder.pth` | Config: `stage="pretrain"`, `architecture="mmseg_1.2.2_unet_encoder_simclr"`, `simclr_iters`, `simclr_lr`, `temperature`, `proj_dim`, `train_images_count`, `split_sha256`, `optimizer_config` (SGD), `scheduler_config` (polynomial). History: `iter`, `loss` (NT-Xent), `lr` (logged every 200 iters or final iter). Export checkpoint `simclr_encoder.pth`: `encoder_state_dict`, `config`, `simclr_iters`, `seed`. | `stage`: `"pretrain"`. Always excluded from segmentation publication tables (`pretrain_stage_only_no_segmentation_eval`); pretraining loss is kept separate from segmentation loss. |
| **C (Finetune)** | `exp_C_simclr_pretrain_and_fewshot.py::run_finetune_stage` | `<work_dir>/seed_<seed>/<mode>/finetune/` | `run_config.json`, `model_config.json`, `history.jsonl`, `metrics_summary.json`, `best_model.pth`, `latest_model.pth`, `nc_visualizations/*.png` | Summary: `/experiment` (`"C"`), `/best_vegas_building_iou`, `/vegas_val_metrics`, `/nc_charlotte_protocol1_metrics`. History: `iter`, `loss`, `vegas_val`, optional `overfit_train`. Config: `stage="finetune"`, `architecture="mmseg_1.2.2_unet_fcn_bn_aux0.4_simclr_init"`, `encoder_checkpoint`, `encoder_checkpoint_sha256`, `split_sha256`, `train_labeled`. Collector attaches sibling `../pretrain/pretrain_history.jsonl` and `simclr_encoder.pth` SHA-256 without merging pretraining loss into segmentation loss. | `mode`: `"smoke"`, `"overfit"`, or `"formal"`. `stage`: `"finetune"`. `selected_branch`: `"single_model"`. Selection: Vegas `val` `building_iou`. Protocol: `Protocol 1 (Direct Cross-Domain)`. |
| **D** | `exp_D_simclr_semisup.py::main` | `<work_dir>/seed_<seed>/<mode>/` | `run_config.json`, `model_config.json`, `history.jsonl`, `metrics_summary.json`, `best_model.pth`, `latest_model.pth`, `nc_visualizations/*.png` | Summary: `/experiment` (`"D"`), `/selected_model` (`"teacher"`), `/best_vegas_building_iou`, `/vegas_val_metrics`, `/nc_charlotte_protocol1_metrics`. History: same keys as B (`w_u`, `vegas_val`, `vegas_val_student`). Config: `method="mean_teacher"`, `architecture="mmseg_1.2.2_unet_fcn_bn_aux0.4_simclr_init"`, `encoder_checkpoint`, `encoder_checkpoint_sha256`, `encoder_pretrain_config`, `split_sha256`. Checkpoint: same structure as B. | `mode`: `"smoke"`, `"overfit"`, or `"formal"`. `stage`: `"segmentation"`. `selected_branch`: `"teacher"`. Selection: Vegas `val` Teacher `building_iou`. Protocol: `Protocol 1 (Direct Cross-Domain)`. |
| **E** | `exp_E_full_supervised.py::main` | `<work_dir>/seed_<seed>/<mode>/` | `run_config.json`, `model_config.json`, `history.jsonl`, `metrics_summary.json`, `best_model.pth`, `latest_model.pth`, `nc_visualizations/*.png` | Summary: `/experiment` (`"E"`), `/best_vegas_building_iou`, `/vegas_val_metrics`, `/nc_charlotte_protocol1_metrics`. History: `iter`, `loss`, `main_loss`, `aux_loss`, `vegas_val`, optional `overfit_train`. Config: `method="fully_supervised"`, `architecture="mmseg_1.2.2_unet_fcn_bn_aux0.4"`, `train_manifest_sha256`, `train_images_count` (no `split_sha256` because all Vegas train images are used). Checkpoint: same structure as A. | `mode`: `"smoke"`, `"overfit"`, or `"formal"`. `stage`: `"segmentation"`. `selected_branch`: `"single_model"`. Selection: Vegas `val` `building_iou`. Protocol: `Protocol 1 (Direct Cross-Domain)` (100% Vegas reference). |
| **F (Train)** | `exp_F_nc_uda.py::main` | `<work_dir>/seed_<seed>/<mode>/` | `run_config.json`, `model_config.json`, `history.jsonl`, `metrics_summary.json`, `best_model.pth`, `latest_model.pth` | Summary: `/experiment` (`"F"`), `/protocol`, `/init_checkpoint_sha256`, `/selected_model` (`"teacher"`), `/best_iter`, `/best_vegas_building_iou`, `/vegas_val_metrics`, `/total_training_wall_clock_sec`, `/nc_charlotte_protocol2_metrics` (`null` during training), `/disclosures`. History: `iter`, `loss`, `loss_sup`, `loss_unsup`, `lambda_u`, `lr`, `valid_pseudo_ratio`, `building_pseudo_ratio`, `processed_labeled_images`, `processed_unlabeled_raleigh_images`, `step_wall_sec`, `val_wall_sec`, `elapsed_wall_sec`, `vegas_val`, `vegas_val_student`. Config: `method="mean_teacher_nc_uda"`, `raleigh_manifest_sha256`, `vegas_split_csv_sha256`, `nc_split_csv_sha256`, `spatial_isolation_audit`, `b_continued_comparability_audit`, `runtime_common_hashes`, `environment_versions`. Checkpoint adds `numpy_rng`, `gen_l_state`, `gen_u_state`. | `mode`: `"smoke"`, `"overfit"`, or `"formal"`. `stage`: `"segmentation"`. `selected_branch`: `"teacher"`. Selection: SpaceNet Vegas `val` Teacher `building_iou`. Protocol: `Protocol 2 (NC Raleigh Unsupervised Domain Adaptation)`. |
| **F (Eval-Only)** | `exp_F_nc_uda.py::run_eval_only_mode` | `<work_dir>/seed_<seed>/formal/final_evaluation/` (plus updates `../metrics_summary.json`) | `final_eval_summary.json`, `nc_charlotte_visualizations/*.png`, `nc_charlotte_cases/*.png`, optional `vegas_test_visualizations/*.png` | Pointers: `/evaluated_checkpoint_sha256`, `/evaluation_config`, `/vegas_val_metrics`, `/nc_charlotte_evaluation/metrics`, `/nc_charlotte_evaluation/per_chip`, `/nc_charlotte_evaluation/charlotte_manifest_sha256`, `/nc_charlotte_evaluation/spatial_block_bootstrap_ci`, `/vegas_test_evaluation/metrics`. | `stage`: `"eval_only"`. Reconciled with parent training run by `collect_results.py` when `checkpoint_sha256` matches. |
| **F (Three-Way)** | `exp_F_nc_uda.py::run_three_way_comparison` | `<work_dir>/three_way_comparison/` | `three_way_comparison_summary.json`, `seed_<seed>/{B,B_continued,F}/...` | Pointers: `/per_seed/<seed>/groups/{B,B_continued,F}/vegas_val_metrics`, `/.../nc_charlotte_evaluation/metrics`, `/.../nc_charlotte_evaluation/per_chip`, `/.../vegas_test_evaluation/metrics`, `/per_seed/<seed>/lineage_and_fairness_audit`, `/paired_difference_aggregates`. | `stage`: `"three_way_eval"`. Extracts `B` (Protocol 1), `B-continued` (Protocol 1), and `F` (Protocol 2) when `status == "evaluated"`. |
| **Frozen Eval CLI** | `analysis/evaluate_checkpoints.py::run_evaluation` | `<output_dir>/` | `frozen_eval_summary.json`, `per_chip_eval.csv`, `<cohort>_visualizations/*.png` | Pointers: `/cohorts/<cohort>/metrics`, `/cohorts/<cohort>/per_chip`, `/cohorts/<cohort>/manifest_sha256`, `/checkpoint_sha256`, `/evaluation_config`, `/runtime_provenance`. | `stage`: `"frozen_eval"`. Standalone evaluation across `vegas_val`, `vegas_test`, `nc_durham`, `nc_charlotte`. |

### 2.2 Evaluation Metric & Validation Mapping

- All standard segmentation evaluations (`common/datasets_and_eval.py::evaluate_segmentation`) return a dictionary with:
  `building_iou`, `building_dice`, `building_f1`, `building_precision`, `building_recall`, `miou`, `tp`, `fp`, `fn`, `tn`, `samples`.
- `analysis_core.py::validate_metric_dict` checks finiteness, `[0, 1]` bounds, `building_dice == building_f1`, non-negative integer pixel counts (`tp`, `fp`, `fn`, `tn`), and exact consistency between reported metrics and recomputed pooled ratios `TP/(TP+FP+FN)`.
- **Never flatten validation IoU into test score:** `best_vegas_building_iou` and `vegas_val_metrics` are stored exclusively under cohort `vegas_val`, separate from `vegas_test`, `nc_charlotte`, and `nc_durham`.

---

## 3. Verified-Source Discrepancies and Protocol Differences

The analysis package preserves and documents observed discrepancies between the experimental plan and the actual source implementations rather than hiding them:

1. **Zero-Denominator Policy Discrepancy (Pooled vs. Per-Chip):**
   - `common/datasets_and_eval.py::evaluate_segmentation` defines `def ratio(n, d): return n/d if d else 0.0`, returning `0.0` for pooled cohorts when the denominator is zero.
   - `exp_F_nc_uda.py::evaluate_with_per_chip_breakdown` sets per-chip `building_iou = 1.0` when `tp + fp + fn == 0` and `building_dice = 1.0` when `2*tp + fp + fn == 0`.
   - `collect_results.py`, `compute_statistics.py`, and `evaluate_checkpoints.py` retain both policies explicitly in `zero_denominator_policy` columns/metadata and never silently substitute macro per-chip IoU for pooled IoU.
2. **History Field & Wall-Clock Logging Differences:**
   - `exp_B_vegas_semisup.py`, `exp_B_continued_control.py`, and `exp_D_simclr_semisup.py` log the ramp-up weight in `history.jsonl` under key `w_u` and do not log wall-clock seconds (`step_wall_sec`, `total_training_wall_clock_sec`).
   - `exp_F_nc_uda.py` logs `lambda_u`, `lr`, `processed_labeled_images`, `processed_unlabeled_raleigh_images`, `step_wall_sec`, `val_wall_sec`, `elapsed_wall_sec`, and `total_training_wall_clock_sec`.
   - `analysis_core.py::_parse_history_file` normalizes `lambda_u = r.get("lambda_u") if "lambda_u" in r else r.get("w_u")`, and `make_figures.py` (`fig_10_runtime_summary`) plots runtime **only** for runs with measured timing logs, never estimating runtime from iteration counts.
3. **Standalone `exp_A` vs. Consolidated `BC_runtime` `common/`:**
   - In `experiments_A_to_F_complete/`, the shared `common/` modules were consolidated from identical copies across `BC_final`, `DE_smoke`, and `F_smoke` (`README.md`). However, an earlier standalone Experiment A package (`A_baseline`) could have used an older `common/datasets_and_eval.py` without `return_valid_mask` (documented in `docs/F/REPAIR_GUIDE_F_API_REFERENCE.txt` and `analysis_config.example.json`).
   - Therefore, `analysis_config.example.json` keeps `expected_common_sha256: null` for `A` by default and `evaluate_checkpoints.py` enforces explicit per-experiment `--runtime-dir` isolation.
4. **Static Gaps in `exp_B_continued_control.py` (Documented in `exp_F_nc_uda.py::audit_b_continued_comparability` and `docs/F/REPAIR_GUIDE_F_API_REFERENCE.txt`):**
   - `exp_B_continued_control.py` only checks `"state_dict" in init_ckpt` without verifying source method/seed/`split_sha256`, omits `numpy_rng` and `loader` generator states from checkpoints during `--resume`, hardcodes `4` overfit samples, and has no `--eval_only` flag (automatically evaluating NC Charlotte at the end of a non-diagnostic run).
   - `compute_statistics.py` and `collect_results.py` cross-verify `init_checkpoint_sha256`, `split_sha256`, budget, SGD config, and Mean Teacher hyperparameters across `B`, `B-continued`, and `F` before marking `F_minus_B_continued` as `eligible` and `compute_controlled=True`.
5. **Experiment C Nested Directory & `pretrain` Loss Separation:**
   - Unlike A/B/D/E/F (whose outputs reside directly in `<work_dir>/seed_<seed>/<mode>/`), Experiment C writes Stage 1 to `.../pretrain/` and Stage 2 to `.../finetune/`. `exp_C_simclr_pretrain_and_fewshot.py` logs SimCLR `pretrain_history.jsonl` every 200 steps (or final step) and records NT-Xent loss, which `analysis_core.py` keeps strictly separated from segmentation cross-entropy loss.
6. **Experiment E Split Manifest:**
   - `exp_E_full_supervised.py` trains on `split="train"` (100% of Vegas train) and therefore records `train_manifest_sha256` instead of `split_sha256` (`semi_splits.json`). `analysis_core.py::audit_pair_comparability` and `collect_results.py` handle this explicitly without marking E as missing `split_sha256`.
7. **Experiment F Training vs. Final Evaluation Output:**
   - In `exp_F_nc_uda.py`, training writes `nc_charlotte_protocol2_metrics: null` in `metrics_summary.json` to prevent test-set leakage during training/selection. Quantitative Charlotte metrics appear only after running `--eval_only` (`final_evaluation/final_eval_summary.json`) or `--compare_three_way` (`three_way_comparison/three_way_comparison_summary.json`).
8. **Data Quality & Preprocessing Limitations (`docs/Final_Experimental_Plan_*.txt` Section 9):**
   - Existing SpaceNet preprocessing (`stats.json`) estimates percentile-stretch parameters over all downloaded imagery rather than strictly on the training split.
   - `split.csv` `block` disjointness confirms blocks are not shared across splits, but `split.csv` lacks verified physical distance buffers (audited in `data_audit.json::*.spatial_buffer_verified`).
   - `common/datasets_and_eval.py::LabeledSegDataset` rejects raw `0/255` masks on disk in `masks_mmseg/` and requires preconverted `0/1` masks.

---

## 4. Package Files and Interfaces

| File | Role | Imports PyTorch/MMSeg? | Primary Entry Points |
| --- | --- | --- | --- |
| `analysis_config.example.json` | Default configuration template (`paths`, `collection`, `expected_training_protocol`, `experiment_mappings`, `runtime_mappings`, `frozen_inference`, `statistics`, `plotting`). | No | Read via `analysis_core.load_analysis_config(path)`. |
| `analysis_core.py` | Config loader, SHA-256 helpers, path/overwrite guards, metric & dataset auditors, run adapters, deduplication, comparability audit, spatial block bootstrap. | No | `load_analysis_config`, `build_data_audit`, `discover_and_adapt_runs`, `deduplicate_runs`, `audit_pair_comparability`, `spatial_block_bootstrap_ci`, `paired_spatial_block_bootstrap_ci`. |
| `collect_results.py` | Scans configured `result_roots`, adapts A–F outputs, supplements orphaned `final_eval_summary.json`, reconciles multi-source runs, builds availability & lineage audits. | No | `run_collection(...)`, CLI `main()`. |
| `compute_statistics.py` | Computes per-cohort means, sample SD (`ddof=1`), compatibility checks, pairwise comparability audits, paired deltas, and spatial block bootstrap CIs. | No | `run_statistics(...)`, CLI `main()`. |
| `make_figures.py` | Headless Matplotlib (`Agg`) generator for report (`report_figures/`) and poster (`poster_figures/`) outputs in PDF/SVG/300-dpi PNG, source CSVs, `figure_manifest.json`, and `captions.md`. | No | `run_plotting(...)`, CLI `main()`. |
| `build_report_assets.py` | Unified CLI orchestrating `collect`/`inventory`, `statistics`, `plots`, `report-notes`, `all` (CPU-only), and explicit `evaluate` wrapper. | No (unless `evaluate` subcommand is explicitly invoked) | `run_all(...)`, `run_report_notes(...)`, CLI `main()`. |
| `evaluate_checkpoints.py` | Standalone frozen-checkpoint tiled inference CLI spawning isolated subprocesses per experiment runtime directory. | Only inside isolated `_run_worker` when explicitly executed | `run_evaluation(...)`, `verify_runtime_directory(...)`, CLI `main()`. |
| `test_analysis.py` | Synthetic CPU-only unit and end-to-end tests using temporary directories; isolated from real outputs. | No | `python -m unittest test_analysis.py -v`. |
| `requirements-analysis.txt` | CPU analysis dependencies (`numpy>=1.26.0,<2.3.0`, `matplotlib>=3.7.0,<3.11.0`, `Pillow>=10.0.0,<13.0.0`). | No | `pip install -r analysis/requirements-analysis.txt`. |

---

## 5. Environment Setup

### 5.1 CPU Analysis Environment (Required for Report & Poster Generation)

Use Python 3.10 or later in a dedicated virtual environment separated from TPU/GPU training packages:

```bash
# From experiments_A_to_F_complete/
python -m venv .venv_analysis
source .venv_analysis/bin/activate        # Windows PowerShell: .\.venv_analysis\Scripts\Activate.ps1
python -m pip install -r analysis/requirements-analysis.txt
```

### 5.2 Optional Training / Frozen-Checkpoint Evaluation Runtime

Ordinary analysis (`collect`, `statistics`, `plots`, `report-notes`, `all`) does **not** require a training runtime. Only optional `evaluate_checkpoints.py` / `build_report_assets.py evaluate` requires an explicit, compatible per-experiment runtime directory containing:
- `mmsegmentation==1.2.2`, `mmengine>=0.5,<1.0` (`0.10.7` in `requirements_mmseg.txt` and `constraints_vm.txt`), compiled `mmcv>=2.0,<2.2` (e.g., `mmcv==2.1.0` built with ops; `mmcv-lite` is not a substitute).
- Matched PyTorch stack (e.g., `torch==2.6.0`, `torch_xla==2.6.0`, `numpy==1.26.4` per `constraints_vm.txt` on TPU VM, or the exact standalone runtime used by Experiment A when evaluating A checkpoints).
- Verify target runtime compatibility separately using `python check_environment.py --device cpu` or `--device tpu`. Note that dependency installation and runtime execution in a target training environment are not claimed to have been tested here.

---

## 6. Exact CLI Usage Examples

First copy and edit the configuration template (never write analysis outputs inside data or result directories):

```bash
cp analysis/analysis_config.example.json analysis/analysis_config.json
# Edit paths.result_roots, paths.vegas_root, paths.nc_root, paths.split_json, and output_dir
```

### 6.1 Default / No-Result Audit Execution

Running without configured `result_roots` produces a clean availability audit, disclosures, and a `PLANNED DESIGN ONLY` schematic (`fig_01_experimental_design`):

```bash
python analysis/build_report_assets.py all --output-dir ./analysis_outputs_empty
```

### 6.2 Full CPU Analysis Pipeline

```bash
python analysis/build_report_assets.py all \
  --config analysis/analysis_config.json \
  --output-dir ./analysis_outputs_v1
```

To replace existing outputs in `./analysis_outputs_v1`, pass `--overwrite` explicitly:

```bash
python analysis/build_report_assets.py all \
  --config analysis/analysis_config.json \
  --output-dir ./analysis_outputs_v1 \
  --overwrite
```

### 6.3 Individual Stages (Orchestrator or Standalone Scripts)

```bash
# 1. Inventory & Collection (`collect` or alias `inventory`)
python analysis/build_report_assets.py collect \
  --config analysis/analysis_config.json \
  --output-dir ./analysis_outputs_v1
# Equivalent standalone CLI:
python analysis/collect_results.py \
  --config analysis/analysis_config.json \
  --output-dir ./analysis_outputs_v1

# 2. Statistics & Comparability Audit
python analysis/build_report_assets.py statistics \
  --config analysis/analysis_config.json \
  --input-dir ./analysis_outputs_v1 \
  --output-dir ./analysis_outputs_v1 \
  --bootstrap-iters 1000 \
  --bootstrap-seed 42
# Equivalent standalone CLI:
python analysis/compute_statistics.py \
  --config analysis/analysis_config.json \
  --input-dir ./analysis_outputs_v1 \
  --output-dir ./analysis_outputs_v1 \
  --bootstrap-iters 1000 \
  --bootstrap-seed 42

# 3. Headless Figures (PDF, SVG, 300-dpi PNG)
python analysis/build_report_assets.py plots \
  --config analysis/analysis_config.json \
  --input-dir ./analysis_outputs_v1 \
  --output-dir ./analysis_outputs_v1 \
  --formats pdf svg png \
  --dpi 300
# Equivalent standalone CLI:
python analysis/make_figures.py \
  --config analysis/analysis_config.json \
  --input-dir ./analysis_outputs_v1 \
  --output-dir ./analysis_outputs_v1 \
  --formats pdf svg png \
  --dpi 300

# 4. Report & Poster Evidence Notes
python analysis/build_report_assets.py report-notes \
  --config analysis/analysis_config.json \
  --input-dir ./analysis_outputs_v1 \
  --output-dir ./analysis_outputs_v1
```

### 6.4 Optional Isolated Frozen-Checkpoint Evaluation

Use an explicit `--runtime-dir` per experiment so distinct `common/` packages never mix:

```bash
python analysis/build_report_assets.py evaluate \
  --config analysis/analysis_config.json \
  --checkpoint /path/to/work_dirs/exp_F/seed_42/formal/best_model.pth \
  --experiment F \
  --seed 42 \
  --runtime-dir /path/to/experiments_A_to_F_complete \
  --vegas-root /path/to/data/processed/spacenet_vegas \
  --nc-root /path/to/data/processed/nc \
  --cohorts vegas_val vegas_test nc_charlotte \
  --device cpu \
  --tile-size 512 \
  --stride 256 \
  --threshold 0.5 \
  --num-vis-samples 5 \
  --output-dir ./frozen_eval_F_seed42

# Equivalent standalone CLI:
python analysis/evaluate_checkpoints.py \
  --config analysis/analysis_config.json \
  --checkpoint /path/to/work_dirs/exp_F/seed_42/formal/best_model.pth \
  --experiment F \
  --seed 42 \
  --runtime-dir /path/to/experiments_A_to_F_complete \
  --vegas-root /path/to/data/processed/spacenet_vegas \
  --nc-root /path/to/data/processed/nc \
  --cohorts vegas_val vegas_test nc_charlotte \
  --device cpu \
  --output-dir ./frozen_eval_F_seed42
```

### 6.5 Synthetic Contract Test Suite

```bash
cd analysis
python -m unittest test_analysis.py -v
```

---

## 7. Output Dictionary

| Output Artifact | Produced By | Description & Key Schema Fields |
| --- | --- | --- |
| `source_inventory.json` | `collect_results.py` | Complete provenance inventory: `status` (`no_runs_collected`, `excluded_runs_only`, `runs_collected`), `scanned_roots`, `missing_roots`, `discovered_files` (with SHA-256), `duplicate_audit`, `cross_source_merge_conflicts`, `availability_matrix` (by experiment & seed), `lineage_audit` (`simclr_C_D`, `adaptation_B_Bcontinued_F`), `runs`, `canonical_runs`, `schema_adapters`, `disclosures`. |
| `data_audit.json` | `collect_results.py` | Dataset and manifest verification: `vegas` and `nc` (`split_csv_exists`, `split_csv_sha256`, `split_csv_valid`, `on_disk_image_counts`, `on_disk_raw_mask_counts`, `on_disk_mmseg_mask_counts`, `mmseg_mask_completeness`, `mmseg_mask_value_audit`, `raw_mask_value_audit`, `block_disjoint_across_splits`, `coordinate_columns`, `spatial_buffer_verified`), `semi_splits` (`l_ratio`, `sha256`, per-seed L/U counts & disjointness), `vegas_stats_json`, `expected_file_manifests`. |
| `run_audit.csv` | `collect_results.py` | One row per discovered/deduplicated run: `run_id`, `source_kind`, `experiment`, `seed`, `mode`, `stage`, `protocol`, `publication_eligible`, `exclusion_reasons`, `warnings`, `override_applied`, `optimizer_verified`, `checkpoint_sha256`, `init_checkpoint_sha256`, `encoder_checkpoint_sha256`, `split_sha256`, `split_hash_matches_manifest`, `history_rows`, `history_last_iter`, `pretrain_history_rows`, `runtime_wall_clock_sec`, `cohorts_evaluated`, `provenance_files`. |
| `metrics_per_seed.csv` | `collect_results.py` | One row per eligible `(experiment, seed, protocol, cohort, metric)`: `value` in `[0, 1]`, `recomputed_value`, `consistent_with_pooled_counts`, `tp`, `fp`, `fn`, `tn`, `samples`, `zero_denominator_policy`, `selected_branch`, `model_selection_source`, provenance hashes, inference settings (`tile_size`, `stride`, `probability_threshold`), `source_file`, `source_pointer`. |
| `per_chip_metrics.csv` | `collect_results.py` | Written only when per-chip counts exist (e.g., F `--eval_only` or `--compare_three_way` or `evaluate_checkpoints.py`): `experiment`, `seed`, `protocol`, `cohort`, `chip_index`, `chip`, `block`, `block_source`, `tp`, `fp`, `fn`, `tn`, `gt_building_pixels`, `pred_building_pixels`, `building_iou`, `building_dice`, `zero_denominator_policy`. |
| `summary_statistics.csv` | `compute_statistics.py` | Aggregated cohort table by `(experiment, protocol, cohort, metric)`: `n`, `expected_n`, `mean`, `sd_sample_ddof1` (blank/`None` when `n=1`), `min`, `max`, `available_seeds`, `missing_seeds`, `cohort_compatible`, `cohort_compatibility_issues`, `reference_note`, `spatial_block_ci_summary`. |
| `comparability_audit.csv` | `compute_statistics.py` | Pairwise audit for each `(comparison, seed, cohort)`: `eligibility` (`eligible`, `ineligible`, `unknown`), `compute_controlled`, `reasons`, `warnings`, and SHA-256 lineage columns (`checkpoint_sha256`, `init_checkpoint_sha256`, `encoder_checkpoint_sha256`, `split_sha256`, `manifest_sha256`). |
| `paired_deltas.csv` | `compute_statistics.py` | `per_seed` rows (`lhs_value`, `rhs_value`, `delta`, `paired_spatial_ci_*`) and `summary` rows (`n_pairs`, `mean_delta`, `sd_sample_delta_ddof1` blank when `n_pairs < 2`, `paired_seeds`, `excluded_or_unmatched_seeds`) computed strictly over `eligible` pairs. |
| `statistics_summary.json` | `compute_statistics.py` | Machine-readable summary including `spatial_block_bootstrap.per_run_cohort`, `per_chip_pooled_consistency_checks`, `anomalies`, `statistical_cautions`, and `disclosures`. |
| `figure_manifest.json` | `make_figures.py` | Provenance record for all 12 figure IDs (`status`: `generated` or `omitted`, `omitted_reason`, `in_poster_subset`, `split`, `protocol`, `n_description`, `uncertainty_definition`, `missing_evidence`, `source_csv`, `source_csv_sha256`, `report_files`, `poster_files`, `caption`). |
| `captions.md` | `make_figures.py` | Publication captions for every generated figure and audit log of omitted figures. |
| `figure_sources/*.csv` | `make_figures.py` | Exact numeric/audit source CSV backing each generated figure. |
| `report_figures/` & `poster_figures/` | `make_figures.py` | Vector `PDF`, `SVG`, and `300-dpi PNG` plots sized for report (`10 pt` base) and compact poster subset (`14 pt` base). |
| `evidence_notes.md` & `limitations.md` | `build_report_assets.py` | Traceable prose, markdown tables, and mandatory disclosures mapped to report sections (Introduction/Methods/Results/Discussion) and poster panels (Motivation/Methods/Results/Limitations). |
| `frozen_eval_summary.json` & `per_chip_eval.csv` | `evaluate_checkpoints.py` | Optional frozen-checkpoint inference output in a separate evaluation output directory. |

---

## 8. Statistical Safeguards and Comparability Rules

1. **Exclusion Defaults:** Smoke runs, overfit runs, incomplete runs (`last_iter < max_iters`), non-finite training losses, runs in directories containing `smoke`/`overfit` in their path, unknown modes/experiments, optimizer/scheduler mismatches (e.g., non-SGD), formal F/B-continued runs initialized from diagnostic B checkpoints, and conflicting duplicate runs are excluded from publication tables and logged in `run_audit.csv`.
2. **Protocol Separation:**
   - `Protocol 1 (Direct Cross-Domain)`: A, B, B-continued, C, D, E (no NC training data; Vegas `val` selection).
   - `Protocol 2 (NC Raleigh Unsupervised Domain Adaptation)`: F (Vegas `L` + unlabeled NC Raleigh; Vegas `val` selection).
   - `Protocol 2b (Target-Validation Durham Selection)`: If any run uses NC Durham labels for model selection or hyperparameter tuning, `collect_results.py` and `compute_statistics.py` isolate it from Protocol 2 and never pool them together.
3. **Pooled Metrics vs. Macro Metrics:** Primary metrics are pooled across all valid (`!= 255`) pixels in a cohort: `building_iou = TP / (TP + FP + FN)`. Macro average per-chip IoU is computed only as a diagnostic check in `statistics_summary.json` and never replaces pooled IoU.
4. **No Missing-Value Zero-Filling & Small-Seed Caution:** Missing seeds or missing groups are never filled with `0.0`. When `n = 1`, `sd_sample_ddof1` is blank/`None`. Do not infer statistical significance from `<= 3` seeds or overlapping error bars.
5. **Spatial Block Bootstrap CIs:** `analysis_core.py::spatial_block_bootstrap_ci` and `paired_spatial_block_bootstrap_ci` require genuine per-chip `tp/fp/fn/tn` counts and audited `split.csv` `block` IDs with `>= 2` blocks. When blocks are absent, `< 2`, or counts are missing, CIs are omitted with an explicit reason (`omitted_reason`); pixel-level bootstrap and chip-level independence fallbacks are prohibited.
6. **Paired Comparison Eligibility:**
   - `B_minus_A`, `C_minus_A`, `D_minus_B`, `D_minus_C` require matching seed, base architecture, `base_channels`, `split_sha256`, inference settings, and training budget (`max_iters`, `batch_size`, `img_size`); `D_minus_C` additionally requires identical `encoder_checkpoint_sha256`.
   - `F_minus_B` and `B_continued_minus_B` are flagged `compute_controlled=False` because F and B-continued add training iterations beyond B.
   - Only `F_minus_B_continued` with matching `init_checkpoint_sha256` (from B), matching `split_sha256`, reset SGD, matching extra budget/batch/crop, matching Mean Teacher hyperparameters (`ema_decay`, `conf_thresh`, `unsup_weight`, `rampup_iters`), `selected_branch == "teacher"`, and matching evaluation manifest/inference settings supports a compute-controlled adaptation claim.
   - Experiment E (100% Vegas labeled) is always annotated as a **reference**, never automatically called an upper bound.

---

## 9. Figures and Report / Poster Guidance

Generated figures (omitted automatically with provenance notes when required evidence is absent):

| Figure ID | Poster Subset | Purpose & Safeguards |
| --- | --- | --- |
| `fig_01_experimental_design` | Yes | Schematic of A–F, B-continued, and Protocol 1/2. Displays `PLANNED DESIGN ONLY — NO FORMAL RESULTS VERIFIED` when no verified runs exist. |
| `fig_02_data_splits` | Yes | Manifest-verified Vegas & NC image/mask counts and per-seed L/U split counts. |
| `fig_03_vegas_val_and_test` | No | SpaceNet Vegas `val` (Panel A) and `vegas_test` (Panel B) kept in separate panels. |
| `fig_04_nc_charlotte` | Yes | NC Charlotte pooled Building IoU (%) and Dice/F1 (%) comparing Protocol 1 (solid) vs Protocol 2 (hatched); Protocol 2b (if present) in a separate Panel C. |
| `fig_05_paired_deltas` | Yes | Paired seed-matched Building IoU effects in percentage points (`B-A`, `C-A`, `D-B`, `D-C`, `F-B*`, `F-B-continued`, `B-continued-B*`), distinguishing compute-controlled pairs from extra-iteration pairs. |
| `fig_06_b_bcontinued_f_fairness` | Yes | Side-by-side `B` / `B-continued` / `F` comparison (Panel A) with per-seed lineage & SGD fairness audit table (Panel B). |
| `fig_07_training_curves` | No | Segmentation loss & Vegas `val` IoU curves vs actual iterations (Teacher solid, Student dashed), with Experiment C SimCLR NT-Xent loss in a separate Panel C. |
| `fig_08_pseudo_label_diagnostics` | No | Mean Teacher `valid_pseudo_ratio` and `building_pseudo_ratio` collapse check. |
| `fig_09_per_chip_distributions` | No | Per-chip IoU distributions (boxplots + jitter) with pooled IoU diamonds and pooled TP/FP/FN composition. |
| `fig_10_runtime_summary` | No | Measured wall-clock runtime strictly from runs with logged timing fields (never estimated). |
| `fig_11_qualitative_nc_panels` | No | Fixed-sample NC Charlotte 5-panel comparisons reusing verified visual assets (no fabricated probability maps). |
| `fig_12_posthoc_failure_cases` | No | Explicitly labeled post-hoc lowest-IoU failure examples (`nc_charlotte_cases/failure_*.png`), never substituted for population metrics. |

---

## 10. Mandatory Disclosures and Limitations

All generated reports (`evidence_notes.md`, `limitations.md`) enforce the following disclosures from `analysis_core.py::MANDATORY_DISCLOSURES`:
1. **Roof Proxy Labels:** Ground-truth masks come from building footprints as roof proxies; this study does not detect solar panels or validate exact roof area or solar capacity.
2. **Normalization Leakage:** Existing SpaceNet preprocessing (`stats.json`) estimated percentile-stretch parameters across all downloaded images prior to splitting; when reusing pre-generated PNGs, this limitation must be disclosed.
3. **Unverified Spatial Buffers:** Disjoint `block` IDs in `split.csv` do not establish physical spatial separation buffers unless explicit coordinate/distance metadata are verified.
4. **Small Subset & Statistical Power:** The ~120-image Vegas development subset (planned 91/20/9) and 3-seed protocol limit statistical power; neither SimCLR nor Mean Teacher is guaranteed to outperform baselines.
5. **Cross-Domain & Annotation Shift:** Vegas and NC differ in geography, imagery, and annotations; quantitative transfer deltas must be interpreted alongside qualitative examples.
6. **Unconfirmed Optimizer Anomaly Root Cause:** Negative AdamW second-moment values and NaN parameters were previously observed in the TPU environment, while the owner reported that SGD tests did not reproduce the NaN failure; the root cause remains unconfirmed and must not be claimed as proven gradient explosion or a confirmed XLA compiler bug.
7. **Experiment E Reference:** Experiment E is a 100%-labeled Vegas reference under the same architecture and budget, not a guaranteed performance upper bound.

---

## 11. Validation Status and Execution Checklist

### Recorded Verification Status (from `VALIDATION.json`, `analysis_test_output.txt`, and `README.md`)

- **Passed (Static / CLI Help Checks Recorded During Consolidation):**
  - Python syntax compilation (`python -m py_compile` / syntax validation) passed for all training scripts (`exp_A`–`exp_F`, `exp_B_continued_control`), `common/*.py`, and all `analysis/*.py` scripts (`VALIDATION.json`).
  - CLI `--help` exited with code `0` for `collect_results.py`, `compute_statistics.py`, and `evaluate_checkpoints.py` (`VALIDATION.json`).
  - Training smoke tests for A–F were reported completed by the experiment owner prior to consolidation, but were not rerun during packaging (`README.md`).
- **Incomplete / Failed in Local Windows Consolidation Environment:**
  - Executing `python -B -m unittest test_analysis.py -v`, `make_figures.py --help`, `build_report_assets.py --help`, and importing `numpy` / `matplotlib` terminated in the local Windows environment with exit code `3228369023` (`VALIDATION.json`, `analysis_test_output.txt`). Only `PIL` (`12.2.0`) imported cleanly in that local environment.
- **Not Executed:**
  - Real-result collection/statistics/plotting on actual formal training outputs, standalone frozen-checkpoint inference via `evaluate_checkpoints.py`, and formal multi-seed TPU training runs have **not** been executed.

### Target Environment Validation Checklist

Before citing any numbers or figures in the project report or poster, execute the following checks in a working Python >= 3.10 environment (`requirements-analysis.txt` installed):

- [ ] Run synthetic unit and end-to-end tests: `cd analysis && python -m unittest test_analysis.py -v` (confirm all tests pass).
- [ ] Run no-result default check: `python analysis/build_report_assets.py all --output-dir /tmp/test_empty_audit` (confirm `PLANNED DESIGN ONLY` schematic and `no_runs_collected` status).
- [ ] Configure `analysis/analysis_config.json` with real `result_roots`, `vegas_root`, `nc_root`, and `split_json` and run `python analysis/build_report_assets.py all --config analysis/analysis_config.json --output-dir ./analysis_outputs`.
- [ ] Inspect `data_audit.json` (confirm `split_csv_valid`, `mmseg_mask_completeness`, `converted_0_1` mask values, and `semi_splits.valid`).
- [ ] Inspect `run_audit.csv` and `source_inventory.json` (confirm all smoke/overfit/incomplete runs are excluded and C/D and B/B-continued/F SHA-256 lineages match).
- [ ] Inspect `comparability_audit.csv` and `paired_deltas.csv` (confirm `F_minus_B_continued` eligibility before making any compute-controlled adaptation claim).
- [ ] Verify all report/poster figures in `report_figures/`, `poster_figures/`, `figure_manifest.json`, and `captions.md` match `summary_statistics.csv` and `paired_deltas.csv`.
