# Reproducible Segmentation Analysis & Reporting Package (`README_REPORT_POSTER.md`)

> **v2 note (experiments_A_to_F_complete_v2, 2026-12-05).** This copy also understands runs from the v2 training
> code (`training_spec = "v2-2026-12-05"`): v2 runs are audited against `expected_protocol_v2`, v1 and v2 runs are
> never published together (`collection_and_audit.publication_training_spec`, default `"auto"`), `mode=tuning`
> runs are excluded, `run_audit.csv` gains v2 columns, and `evaluate_checkpoints.py` gains a `v2_runtime` hash
> profile with GroupNorm-aware model construction. Details (in Chinese): `../README_v2.md`, section 8.
> Statements below about a single 2026-12-03 SGD specification describe v1 runs.

This package provides an auditable, CPU-only statistical reporting and visualization pipeline—plus an isolated optional frozen-checkpoint inference CLI—for the roof-proxy building segmentation project (**Experiments A, B, B-continued, C, D, E, and F**) across **SpaceNet Vegas** and **North Carolina (NC)**.

It is grounded in two complementary sources:
- **Intended scientific protocol:** `Final_Experimental_Plan_UNet_SemiSupervised_and_NC_CrossDomain_Evaluation.txt` (including the 2026-12-03 unified SGD update).
- **Observed source implementations:** the archived scripts and common modules in `MMSegmentation_UNet.zip`, `experiments_BC_final.zip`, `experiments_DE_smoke.zip`, and `experiments_F_smoke.zip`.

Collection, statistical aggregation, figure generation, and report-note generation operate strictly on explicit result directories and dataset manifests using Python, `numpy`, `Pillow`, and `matplotlib`—with **zero imports of PyTorch, `torch_xla`, MMSegmentation, training scripts, or course TPU APIs**.

---

## 1. Source Schema Map (Archives, Writers, JSON Pointers, and Normalized Fields)

Every archived training script writes its own JSON/JSONL/checkpoint structure. `collect_results.py` and `analysis_core.py` map each raw layout into a unified `normalized_runs.json` schema without modifying training outputs or flattening validation scores into test scores.

| Experiment | Archive & Member | Writer Function / Lines | Raw Output Layout (under `seed_<seed>/<mode>/`) | Key Raw Files & JSON Pointers | Normalized Mapping (`normalized_runs.json`) | Selected Branch & Zero-Denom Policy |
|---|---|---|---|---|---|---|
| **A** | `MMSegmentation_UNet.zip!/experiments_tpu_generated/exp_A_supervised_fewshot.py` | `main()` lines 163–317 | `seed_<seed>/<mode>/` | `run_config.json`, `model_config.json`, `history.jsonl` (`iter`, `loss`, `vegas_val`, optional `overfit_train`), `metrics_summary.json` (`best_vegas_building_iou`, `vegas_val_metrics`, `nc_charlotte_protocol1_metrics`, `nc_status`), `latest_model.pth`, `best_model.pth` | `metrics.vegas_val`, `metrics.nc_charlotte`, `best_vegas_building_iou`, `protocol="Protocol 1 (Direct Cross-Domain)"`, `stage="segmentation"` | `single`; pooled `return_zero` (`common/datasets_and_eval.py`) |
| **B** | `experiments_BC_final.zip!/experiments_BC/exp_B_vegas_semisup.py` | `main()` lines 239–445 | `seed_<seed>/<mode>/` | `run_config.json`, `model_config.json`, `history.jsonl` (`iter`, `loss`, `loss_sup`, `loss_unsup`, `w_u`, `valid_pseudo_ratio`, `building_pseudo_ratio`, `vegas_val`, `vegas_val_student`), `metrics_summary.json` (`selected_model="teacher"`, `best_vegas_building_iou`, `vegas_val_metrics`, `nc_charlotte_protocol1_metrics`), `latest_model.pth`, `best_model.pth` | `w_u` normalized to `history[*].lambda_u`; `metrics.vegas_val` (Teacher), `metrics.nc_charlotte`, `selected_branch="teacher"` | `teacher`; pooled `return_zero` |
| **B-continued** | `experiments_BC_final.zip!/experiments_BC/exp_B_continued_control.py` | `main()` lines 214–441 | `seed_<seed>/<mode>/` | Same as **B**, plus `init_checkpoint`, `init_checkpoint_sha256`, `source_b_selected_model`, `source_b_best_iou`, `additional_budget`, `method="mean_teacher_continued_control"` | `init_checkpoint_sha256`, `compute_budget.additional_adaptation_iters`, `metrics.vegas_val`, `metrics.nc_charlotte`, `protocol="Protocol 1 (Direct Cross-Domain)"` | `teacher`; pooled `return_zero` |
| **C** | `experiments_BC_final.zip!/experiments_BC/exp_C_simclr_pretrain_and_fewshot.py` | `run_pretrain_stage()` lines 165–321; `run_finetune_stage()` lines 324–565 | `seed_<seed>/<mode>/{pretrain,finetune}/` | `pretrain/pretrain_config.json`, `pretrain/pretrain_history.jsonl` (`iter`, `loss`, `lr`), `pretrain/simclr_encoder.pth`, `pretrain/latest_pretrain.pth`; `finetune/run_config.json` (`encoder_checkpoint_sha256`), `finetune/model_config.json`, `finetune/history.jsonl`, `finetune/metrics_summary.json` (`vegas_val_metrics`, `nc_charlotte_protocol1_metrics`), `finetune/{latest,best}_model.pth` | `pretrain_history` kept separate from segmentation `history`; `compute_budget.source_pretrain_iters` separate from `segmentation_iters`; `encoder_checkpoint_sha256`; `stage` in `{"both","pretrain_only","finetune_only"}` | `single`; pooled `return_zero` |
| **D** | `experiments_DE_smoke.zip!/experiments_DE_smoke/exp_D_simclr_semisup.py` | `main()` lines 281–529 | `seed_<seed>/<mode>/` | `run_config.json` (`encoder_checkpoint_sha256`, `encoder_pretrain_config`, `method="mean_teacher"`, `architecture="..._simclr_init"`), `history.jsonl` (`w_u`, `valid_pseudo_ratio`, `building_pseudo_ratio`, `vegas_val`, `vegas_val_student`), `metrics_summary.json` (`selected_model="teacher"`, `vegas_val_metrics`, `nc_charlotte_protocol1_metrics`) | `encoder_checkpoint_sha256`, `simclr_pretrain_config`, `w_u` -> `lambda_u`, `metrics.vegas_val`, `metrics.nc_charlotte` | `teacher`; pooled `return_zero` |
| **E** | `experiments_DE_smoke.zip!/experiments_DE_smoke/exp_E_full_supervised.py` | `main()` lines 187–368 | `seed_<seed>/<mode>/` | `run_config.json` (`method="fully_supervised"`, `train_manifest_sha256`, `train_images_count`), `history.jsonl` (`iter`, `loss`, `main_loss`, `aux_loss`, `vegas_val`), `metrics_summary.json` (`vegas_val_metrics`, `nc_charlotte_protocol1_metrics`) | `train_manifest_sha256`, `is_reference_only=true` (never labeled upper bound), `metrics.vegas_val`, `metrics.nc_charlotte` | `single`; pooled `return_zero` |
| **F** | `experiments_F_smoke.zip!/experiments_F_smoke/exp_F_nc_uda.py` | `main()` lines 1138–1404; `run_eval_only_mode()` lines 783–876; `run_three_way_comparison()` lines 891–1135 | `seed_<seed>/<mode>/`, `final_evaluation/`, and optional `three_way_comparison/` | `run_config.json` (`raleigh_manifest_sha256`, `init_checkpoint_sha256`, `method="mean_teacher_nc_uda"`), `history.jsonl` (`lambda_u`, `lr`, `step_wall_sec`, `val_wall_sec`, `elapsed_wall_sec`, `valid_pseudo_ratio`, `building_pseudo_ratio`, `vegas_val`, `vegas_val_student`), `metrics_summary.json` (`total_training_wall_clock_sec`, `nc_charlotte_protocol2_metrics`, embedded `final_eval_only_summary`), `final_evaluation/final_eval_summary.json` (`nc_charlotte_evaluation.metrics`, `nc_charlotte_evaluation.per_chip`, `vegas_test_evaluation.metrics`), `three_way_comparison/three_way_comparison_summary.json` | `raleigh_manifest_sha256`, `init_checkpoint_sha256`, `compute_budget.additional_adaptation_iters`, `compute_budget.total_training_wall_clock_sec`, `metrics.vegas_val`, `metrics.nc_charlotte`, `metrics.vegas_test`, `per_chip.nc_charlotte`, `protocol="Protocol 2 (NC Raleigh Unsupervised Domain Adaptation)"` | `teacher`; pooled `return_zero`; per-chip empty union in F `evaluate_with_per_chip_breakdown` is `1.0` |

### Exact Checkpoint & CLI Notes Observed in Source Scripts
- **All training scripts** enforce `torch.optim.SGD(lr=0.001, momentum=0.0, dampening=0.0, weight_decay=1e-4, nesterov=False, foreach=False)` and polynomial decay `lr(step) = lr0 * (1 - (step - 1) / max_iters)^0.9` with `warmup_iters=0`.
- **Resumption** requires `weights_only=True` and matching `optimizer_config` / `scheduler_config`, rejecting `betas` or `eps` in optimizer `param_groups`.
- **Experiment F** (`exp_F_nc_uda.py`) deliberately sets `nc_charlotte_protocol2_metrics: null` during training (`--smoke_test`, `--overfit_test`, and formal training) and populates Charlotte metrics only via explicit `--eval_only` or `--compare_three_way`.
- **Experiment F's `three_way_comparison_summary.json`** stores `per_seed.<seed>.groups.{B, B_continued, F}` with `status` (`"evaluated"` or `"missing"`), `checkpoint_sha256`, `init_checkpoint_sha256`, `vegas_val_metrics`, `nc_charlotte_evaluation.{metrics, per_chip, charlotte_manifest_sha256}`, and optional `vegas_test_evaluation.metrics`. The collector merges matching `checkpoint_sha256` records and flags conflicting duplicates rather than averaging them.

---

## 2. Package Architecture & File Interfaces

| File | Role | Imports Allowed | Primary Entrypoints / Exports |
|---|---|---|---|
| `analysis_config.example.json` | Example configuration template | JSON data | Paths, expected seeds (`[42, 43, 44]`), `runtime_isolation.runtime_dirs`, `expected_common_sha256_profiles`, `frozen_inference`, `expected_protocol`, `experiment_mappings`, `paired_comparisons`, `statistics`, `qualitative`, `plotting` |
| `analysis_core.py` | Shared schema, hashing, validators, eligibility, bootstrap | Python stdlib only | `load_config`, `validate_config`, `ensure_output_dir`, `SOURCE_SCHEMA_REGISTRY`, `compute_pooled_metrics_from_counts`, `check_metric_consistency`, `summarize_series`, `spatial_block_bootstrap_ci`, `paired_spatial_block_bootstrap_ci`, `assess_run_publication_status`, `evaluate_pair_eligibility`, `deterministic_representative_selection`, `build_mandatory_disclosures` |
| `collect_results.py` | Dataset audit, raw-result adapters, deduplication | Stdlib + `analysis_core` (+ optional `PIL` for PNG pixel/size audit) | `audit_datasets`, `audit_single_dataset`, `audit_semi_splits`, `collect_results`, `collect_and_write`, `main()` |
| `compute_statistics.py` | Per-seed tables, cohort summaries, comparability audit, paired deltas, spatial bootstrap | Stdlib + `analysis_core` | `compute_all_statistics`, `compute_and_write_statistics`, `main()` |
| `make_figures.py` | Headless PDF/SVG/300-dpi PNG figures, source CSVs, manifest, captions | Stdlib + `analysis_core`, `numpy`, `matplotlib` (`Agg`) | `generate_figures`, `main()` |
| `evaluate_checkpoints.py` | **Optional** standalone frozen-model tiled inference CLI (never imported by collection/stats/plotting) | Stdlib + `analysis_core` at top level; lazy `torch`, `numpy`, `PIL`, `matplotlib` inside runtime functions | `verify_runtime_directory`, `load_trusted_checkpoint`, `validate_and_load_eval_manifest`, `predict_full_image_tiled`, `evaluate_checkpoint`, `main()` |
| `build_report_assets.py` | Main orchestrator CLI (`all`, `collect`, `statistics`, `plots`, `report-notes`, and lazy `evaluate` forwarding) | Stdlib + `analysis_core`, `collect_results`, `compute_statistics`, `make_figures` (lazy `evaluate_checkpoints` only on `evaluate`) | `run_all_pipeline`, `generate_report_notes`, `main()` |
| `test_analysis.py` | Synthetic CPU unit & end-to-end contract tests | `unittest`, stdlib, analysis modules (conditional skip for `torch`/`PIL`/`numpy` inference test) | `AnalysisPackageTests` (`python -m unittest test_analysis.py -v`) |
| `requirements-analysis.txt` | CPU analysis package dependencies | `numpy>=1.24,<2.3`, `Pillow>=10.0,<12.0`, `matplotlib>=3.7,<3.11` | Keeps training dependencies (`torch`, `torch_xla`, `mmsegmentation`, `mmcv`) strictly separate |

---

## 3. Verified-Source Discrepancies & Protocol Safeguards

These discrepancies were observed directly across the archived source files and experimental plan; the analysis package preserves and audits them rather than hiding them:

1. **Two Divergent `common/datasets_and_eval.py` Versions Across Archives:**
   - `A_reference` (`MMSegmentation_UNet.zip`, SHA-256 `a90574e5aa36a9fded1f9a94a0d0c91c7cd65a97967a99a26c2eab9819f7ebbc`): `_geometry(image, mask, size)` does **not** accept `return_valid_mask`, and `UnlabeledMeanTeacherDataset` returns only `{"weak_img", "strong_img"}`.
   - `BC_DE_F_runtime` (`experiments_BC_final.zip`, `experiments_DE_smoke.zip`, `experiments_F_smoke.zip`, SHA-256 `c30d660c2e48ceaa81915f2c51b07c66f44c7be63ed5785ce6aaab80bf297504`): `_geometry(..., return_valid_mask=False)` adds `valid_mask` to `UnlabeledMeanTeacherDataset` so border padding (`0` in `valid_mask`) is excluded from pseudo-label confidence filtering.
   - `common/__init__.py` (`0ca866f7...`), `common/unet_model.py` (`427581ab...`), and `common/xla_compat.py` (`72698c5b...`) are identical across all four archives.
   - **Safeguard:** `evaluate_checkpoints.py` never merges `common` versions; it requires an explicit `--runtime_dir` per experiment, verifies exact file SHA-256 hashes against the experiment's `runtime_profile` (`A_reference` vs `BC_DE_F_runtime`), and executes in an isolated subprocess or restored `sys.modules`/`sys.path` namespace.

2. **Known Static Gaps in `BC_runtime` `exp_B_continued_control.py` (`experiments_BC_final.zip`):**
   - Imports `collate_labeled`, `compute_unsupervised_loss`, and `update_teacher_ema` directly from `exp_B_vegas_semisup.py`.
   - `--init_checkpoint` validation checks only `"state_dict" in init_ckpt` without verifying source method, seed, `split_sha256`, or rejecting `latest_model.pth`.
   - Omits `numpy_rng` and DataLoader `generator` state from `--resume` checkpoints.
   - Overfit mode hardcodes `min(4, len(train_l))` samples (unlike F's configurable `--overfit_count` 4–8, default 4).
   - Lacks an `--eval_only` flag and runs NC Charlotte evaluation automatically at the end of formal training.
   - **Safeguard:** `compute_statistics.py` and `analysis_core.py` independently verify `init_checkpoint_sha256`, `split_sha256`, `max_iters`, `val_interval`, `batch_size`, `img_size`, `base_channels`, `optimizer_config`, `scheduler_config`, and Mean Teacher parameters (`ema_decay`, `conf_thresh`, `unsup_weight`, `rampup_iters`) before marking `F_minus_B-continued` `eligible`.

3. **History Field & Zero-Denominator Differences:**
   - Unsupervised loss weight is logged as `w_u` in `B`, `B-continued`, and `D` `history.jsonl`, vs `lambda_u` in `F` `history.jsonl`. `collect_results.py` normalizes both to `lambda_u`.
   - Pooled evaluation (`common/datasets_and_eval.py` `evaluate_segmentation()`) uses `n/d if d else 0.0` (`return_zero`). By contrast, `exp_F_nc_uda.py` `evaluate_with_per_chip_breakdown()` sets per-chip `chip_iou = 1.0` when `tp+fp+fn == 0`. `compute_statistics.py` retains raw reported values alongside pooled-policy (`return_zero`) recomputed values and documents both.

4. **Experiment C Subdirectory & Loss Separation:**
   - `exp_C_simclr_pretrain_and_fewshot.py` writes SimCLR artifacts under `pretrain/` (`pretrain_config.json`, `pretrain_history.jsonl`, `simclr_encoder.pth`) and segmentation artifacts under `finetune/`. `collect_results.py` keeps `pretrain_history` (NT-Xent contrastive loss) and `source_pretrain_iters` strictly separate from segmentation loss and `segmentation_iters`.

5. **Validation vs. Test Separation & Protocol Isolation:**
   - `best_vegas_building_iou` and `vegas_val_metrics` are never flattened into test scores.
   - Any run using NC Durham for model selection is segregated into `Protocol 2-TargetVal (Uses NC Durham Validation Labels)`; any run showing Charlotte selection leakage is rejected as `invalid_charlotte_selection_leakage`.

6. **Optimizer Instability History:**
   - Negative AdamW second-moment values and NaN parameters were observed in earlier TPU runs, while the user reported that NaN did not recur in SGD tests for Experiment A. The root cause remains unconfirmed; generated notes explicitly avoid attributing it to proven gradient explosion or a confirmed XLA compiler defect.

---

## 4. Setup & Environment Separation

### CPU Analysis Environment (Required for Report & Poster Generation)
Create a lightweight Python >= 3.10 environment and install only CPU analysis dependencies:

```bash
python -m venv .venv_analysis
# Linux/macOS: source .venv_analysis/bin/activate
# Windows PowerShell: .venv_analysis\Scripts\Activate.ps1
python -m pip install -r requirements-analysis.txt
```

Dependency installation of `requirements-analysis.txt` was not executed separately during package generation; pin ranges (`numpy>=1.24,<2.3`, `Pillow>=10.0,<12.0`, `matplotlib>=3.7,<3.11`) are specified for standard Python >= 3.10 headless execution.

### Optional Inference Runtime Environment (Only for `evaluate` / `evaluate_checkpoints.py`)
Do **not** mix training dependencies into ordinary collection/plotting workflows. If you explicitly run frozen-checkpoint inference:
- **Target TPU VM:** preserve the course VM's pre-installed matching `torch` / `torch_xla` pair (e.g., `2.6.0`), `mmsegmentation==1.2.2`, `mmengine==0.10.7` (`>=0.5,<1.0`), and a compiled `mmcv>=2.0,<2.2` (never `mmcv-lite`).
- **GPU reference (from the source GPU setup README):** Python 3.10, `PyTorch 2.1.0` / `torchvision 0.16.0` / `CUDA 11.8`, `numpy<2`, matching compiled `mmcv`, `mmsegmentation==1.2.2`, `mmengine==0.10.7`.
- Keep extracted `A_reference` (`MMSegmentation_UNet.zip!/experiments_tpu_generated`) and `BC_DE_F_runtime` (`experiments_BC_final.zip!/experiments_BC`, etc.) in separate directories and pass the appropriate `--runtime_dir`.

### Configuration Setup
Copy `analysis_config.example.json` to `analysis_config.json` and update `paths.result_roots`, `paths.vegas_root`, `paths.nc_root`, and `paths.output_dir`. Leave `paths.result_roots` as `[]` for an audit/design-only run when no training runs exist yet.

---

## 5. Exact CLI Usage Examples

All commands below match the actual `argparse` interfaces in `build_report_assets.py`, `collect_results.py`, `compute_statistics.py`, `make_figures.py`, `evaluate_checkpoints.py`, and `test_analysis.py`.

### 5.1 Default No-Result Execution (Audit + Planned Design Only)
Succeeds even when no runs or datasets exist locally, producing `source_inventory.json`, `data_audit.json`, `run_audit.csv`, empty-cohort tables, `fig01_experimental_design.*` (labeled as **PLANNED DESIGN**), `evidence_notes.md`, and `limitations.md` without fabricating performance numbers:

```bash
python build_report_assets.py all \
    --vegas_root data/processed/spacenet_vegas \
    --nc_root data/processed/nc \
    --output_dir analysis_output_audit
```

### 5.2 Full CPU Analysis Pipeline (`collect` -> `statistics` -> `plots` -> `report-notes`)
```bash
python build_report_assets.py all \
    --config analysis_config.json \
    --result_roots /path/to/work_dirs \
    --vegas_root /path/to/data/processed/spacenet_vegas \
    --nc_root /path/to/data/processed/nc \
    --output_dir analysis_output_v1
```

To replace existing outputs in an already populated analysis directory, pass `--overwrite_analysis` explicitly (writing into `vegas_root`, `nc_root`, `result_roots`, or checkpoint directories is always blocked).

### 5.3 Individual Subcommands
```bash
# 1. Inventory and dataset/manifest audit
python build_report_assets.py collect \
    --config analysis_config.json \
    --result_roots /path/to/work_dirs \
    --output_dir analysis_output_v1

# 2. Statistical aggregation, comparability audit, paired deltas, and spatial block bootstrap
python build_report_assets.py statistics \
    --config analysis_config.json \
    --input_dir analysis_output_v1 \
    --output_dir analysis_output_v1 \
    --overwrite_analysis

# 3. Headless report & poster figure generation (PDF, SVG, 300-dpi PNG + source CSVs)
python build_report_assets.py plots \
    --config analysis_config.json \
    --input_dir analysis_output_v1 \
    --output_dir analysis_output_v1 \
    --overwrite_analysis

# 4. Traceable evidence notes & limitations report
python build_report_assets.py report-notes \
    --config analysis_config.json \
    --input_dir analysis_output_v1 \
    --output_dir analysis_output_v1 \
    --overwrite_analysis
```

Direct module invocations are also supported (`python collect_results.py ...`, `python compute_statistics.py ...`, `python make_figures.py ...`).

### 5.4 Optional Frozen-Checkpoint Evaluation (`evaluate` / `evaluate_checkpoints.py`)
Never triggered automatically by `all`, `collect`, `statistics`, `plots`, or `report-notes`. Always use the experiment's matching `--runtime_dir`:

```bash
# Example: Evaluate Experiment A checkpoint using A_reference runtime_dir
python build_report_assets.py evaluate \
    --experiment A \
    --checkpoint /path/to/work_dirs/exp_A/seed_42/formal/best_model.pth \
    --runtime_dir /path/to/extracted/experiments_tpu_generated \
    --dataset_root /path/to/data/processed/nc \
    --dataset_kind nc \
    --split test \
    --seed 42 \
    --device cpu \
    --tile_size 512 \
    --stride 256 \
    --threshold 0.5 \
    --isolation subprocess \
    --output_dir eval_output_A_seed42

# Example: Evaluate Experiment F checkpoint using BC_DE_F_runtime runtime_dir (CRLF/LF tolerant check if needed)
python evaluate_checkpoints.py \
    --experiment F \
    --checkpoint /path/to/work_dirs/exp_F/seed_42/formal/best_model.pth \
    --runtime_dir /path/to/extracted/experiments_F_smoke \
    --dataset_root /path/to/data/processed/nc \
    --dataset_kind nc \
    --split test \
    --seed 42 \
    --device cpu \
    --isolation subprocess \
    --allow_lf_normalized_hash \
    --output_dir eval_output_F_seed42
```

### 5.5 Synthetic Unit & End-to-End Test Suite
```bash
python -m unittest test_analysis.py -v
```

---

## 6. Output Dictionary (Traceable Artifacts)

| Artifact | Producer | Description & Schema Highlights |
|---|---|---|
| `source_inventory.json` | `collect_results.py` | Configured roots, `schema_registry_reference`, SHA-256 of every discovered file, JSONL line parse failures, duplicate resolution events, three-way merge events, explicit overrides, `availability_matrix` (`verified_formal` / `excluded_or_diagnostic_only` / `missing`), and `runs_summary`. |
| `data_audit.json` | `collect_results.py` | `spacenet_vegas` and `nc` manifest audits (`split.csv` SHA-256, split/city counts, block disjointness, `coordinate_columns`, `spatial_buffer_verified=false`, `masks_mmseg` 0/1 vs raw 0/255 `masks` status, dimension checks), `semi_splits.json` per-seed L/U disjointness & no-mask verification, and `representative_nc_charlotte_samples` selected deterministically prior to metric inspection. |
| `normalized_runs.json` | `collect_results.py` | Full normalized records per discovered run: identity, mode, stage, protocol, `selected_branch`, `model_selection_source`, checkpoint/split/manifest/encoder SHA-256 hashes, separate `compute_budget` fields, `inference_settings`, `metrics`, `per_chip`, `history`, `pretrain_history`, `consistency_checks`, `publication_included`, and `exclusion_reasons`. |
| `run_audit.csv` | `collect_results.py` | Tabular audit of every discovered run, including excluded `smoke`, `overfit`, `incomplete`, `unknown`, and diagnostic-path runs with explicit `exclusion_reasons`. |
| `metrics_per_seed.csv` | `compute_statistics.py` | One row per `(included run, protocol, dataset_cohort, metric)` with `reported_value`, `recomputed_value`, `abs_diff`, `metric_valid`, `consistency_ok`, `tp/fp/fn/tn/samples`, `zero_denom_policy`, and optional within-run `spatial_block_bootstrap` 95% CI (`ci_status`, `ci_reason`, `ci_n_blocks`, `ci_low`, `ci_high`). |
| `summary_statistics.csv` | `compute_statistics.py` | Across-seed cohort summaries (`n`, `mean`, `sd` with `ddof=1`, `min`, `max`, `available_seeds`, `missing_seeds`, `cohort_compatible`) for each compatible `(experiment, protocol, dataset_cohort, metric)`. With `n=1`, `sd` is blank (`None`), never `0`. Missing groups remain explicit (`n=0`). |
| `comparability_audit.csv` | `compute_statistics.py` | Per `(comparison_id, dataset_cohort, seed)` eligibility verdict (`eligible`, `ineligible`, `unknown`) checking shared seed, manifest hash, inference settings, `split_sha256`, `encoder_checkpoint_sha256` (`D_minus_C`), `init_checkpoint_sha256` (`F_minus_B`, `B-continued_minus_B`, `F_minus_B-continued`), and continuation hyperparameters. |
| `paired_deltas.csv` | `compute_statistics.py` | `per_seed` and `summary` rows for **eligible pairs only** (`delta`, `delta_percentage_points`, `n_pairs`, `mean_delta`, `sd_delta` with `ddof=1`, `paired_seeds`, `excluded_or_unmatched_seeds`, and optional paired spatial block bootstrap CI). |
| `per_chip_metrics.csv` | `compute_statistics.py` | Emitted **only** when per-chip `TP/FP/FN/TN` counts exist; includes `block_id`, `block_source`, raw reported per-chip IoU/Dice, and `return_zero` recomputed values. |
| `statistics_summary.json` | `compute_statistics.py` | Run counts, `per_chip_macro_vs_pooled_comparison` (kept strictly distinct from pooled primary IoU), `validation_anomalies`, and statistical inference cautions. |
| `figure_manifest.json` | `make_figures.py` | Machine-readable provenance for `fig01`–`fig11`: `status` (`generated` vs `skipped`), `skip_reason`, `in_poster_subset`, file paths + SHA-256 for PDF/SVG/300-dpi PNG, `source_csv` path + SHA-256, `n_by_group`, `missing_evidence`, and captions. |
| `captions.md` | `make_figures.py` | Ready-to-use English captions stating split, protocol, `n`, uncertainty definition, missing evidence, and mandatory disclosures. |
| `report_figures/` & `poster_figures/` | `make_figures.py` | Vector `.pdf`, `.svg`, and `300`-dpi `.png` outputs plus `report_figures/data/fig*_source.csv`. `poster_figures/` contains the compact poster subset (`fig01`, `fig02`, `fig04`, `fig05`, `fig06`). |
| `evidence_notes.md` & `limitations.md` | `build_report_assets.py` | Traceable prose notes organized for Report (`Introduction`, `Methods`, `Results`, `Discussion`) and Poster (`Motivation`, `Methods`, `Results`, `Limitations`), citing exact table/figure IDs and conditional language when results are absent. |
| `evaluation_results.json`, `per_chip_counts.csv`, `visualizations/` | `evaluate_checkpoints.py` | Created in a separate `--output_dir` only when `evaluate` is explicitly invoked. Records runtime hash verification, manifest hashes, pooled metrics (`null` if all reference masks are absent), per-chip counts, and 5-panel PNGs. |

---

## 7. Figures & Report/Poster Caption Guidance

The table below lists all 11 figures produced by `make_figures.py` when supporting evidence exists. **No figure is ever fabricated from empty results or filled with zero bars.**

| Figure ID | Poster Subset | Condition to Render | Key Statistical & Visual Rules |
|---|---|---|---|
| `fig01_experimental_design` | Yes | Always rendered | Explicitly labeled `PLANNED DESIGN` when 0 formal runs are verified, or `PARTIAL VERIFICATION` when incomplete. |
| `fig02_data_splits` | Yes | Vegas or NC manifests/splits present | Counts read from `split.csv` and `semi_splits.json`; missing splits/seeds labeled `Missing`. |
| `fig03_vegas_val_and_test` | No | Verified formal `vegas_val` or `vegas_test` metrics | Vegas `val` (selection) and Vegas `test` (optional) in separate panels; % scale; error bars = sample SD (`ddof=1`, omitted if `n=1`); Group E hatched as reference. |
| `fig04_nc_charlotte_results` | Yes | Verified formal `nc_charlotte` metrics | Strictly separates Protocol 1 (direct transfer), Protocol 2 (Raleigh UDA), and any separate Durham Target-Val protocol into distinct panels. |
| `fig05_paired_effects` | Yes | >= 1 eligible paired comparison | Horizontal bars in percentage points (`pp`) over eligible pairs only; distinguishes `F - B` (includes extra iters) from `F - B-continued` (compute-controlled UDA). |
| `fig06_three_way_fairness` | Yes | Formal NC Charlotte results for B, B-continued, or F | Left: Charlotte IoU comparison; Right: per-seed lineage & schedule fairness audit matrix (`ELIGIBLE` / `INELIGIBLE` / `UNKNOWN`). |
| `fig07_training_curves` | No | Verified formal `history` or `pretrain_history` | Actual iteration axes; solid Teacher/single vs dashed Student; C SimCLR pretraining loss in a separate panel. |
| `fig08_pseudo_label_dynamics` | No | Mean Teacher `valid_pseudo_ratio` / `building_pseudo_ratio` logged | Plots confidence-filtered non-padded pixel coverage and building pixel fraction (%). |
| `fig09_per_chip_distributions` | No | `per_chip_metrics.csv` present | Boxplots of per-chip IoU vs diamond marker for pooled IoU (`TP/(TP+FP+FN)`), plus TP/FP/FN union share. |
| `fig10_measured_runtime` | No | `total_training_wall_clock_sec` or `elapsed_wall_sec` logged | Plots measured wall-clock minutes only; unlogged runs are omitted, never estimated from iteration counts. |
| `fig11_qualitative_nc_panels` | No | Verified 5-panel PNG assets present | Reuses full-res Image / Reference / Prediction / Overlay / Probability (fixed 0–1 `viridis`) panels for deterministic pre-inspection representative IDs; post-hoc failure cases explicitly labeled. |

---

## 8. Mandatory Scientific & Data-Quality Limitations

All generated reports (`evidence_notes.md`, `limitations.md`, `captions.md`) enforce the following disclosures from the experimental plan:

1. **Roof Proxy Labels Only:** Ground-truth masks come from building footprints as proxies for roof areas. This study does not detect solar panels or establish validated roof area or solar generation capacity.
2. **Percentile-Stretch Leakage:** Existing SpaceNet Vegas preprocessing estimates percentile-stretch parameters over all downloaded imagery rather than strictly on the training split. Reusing pre-generated PNGs without re-estimating on `train` alone must be disclosed.
3. **Unverified Spatial Buffers:** Block-ID disjointness in `split.csv` confirms that blocks do not span multiple splits, but does not verify physical spatial separation buffers unless external coordinates/geometries are checked.
4. **Small Development Subset (~120 Images):** On the ~120-image Vegas development subset (README reference 91/20/9), semi-supervised learning and SimCLR pretraining are not guaranteed to outperform supervised baselines.
5. **Cross-Domain & Annotation Shift:** SpaceNet Vegas and NC (Raleigh, Durham, Charlotte) differ in geography, imaging conditions, and annotation characteristics; quantitative transfer differences should be paired with qualitative failure inspection (small-building misses, road/parking false positives, boundary offsets) without inferring building-instance counts from pixel counts.
6. **Reference Group E & Statistical Inference:** Group E (100% Vegas labeled) is a fully supervised reference, not a guaranteed upper bound. Three random seeds (`42, 43, 44`) quantify seed-to-seed variability; do not claim statistical significance from three seeds or overlapping error bars, and distinguish seed variability from spatial block bootstrap CIs.
7. **Unconfirmed Optimizer Anomaly:** Earlier TPU runs exhibited negative AdamW second-moment values and NaN parameters, which did not recur in user-reported SGD tests for Experiment A; the root cause remains unconfirmed.

---

## 9. Validation Status & Acceptance Checklist

Distinguish strictly between static inspection, synthetic CPU tests, and unexecuted target-machine checks:

- **Static checks completed during package creation:**
  - All delivered modules (`analysis_core.py`, `collect_results.py`, `compute_statistics.py`, `make_figures.py`, `evaluate_checkpoints.py`, `build_report_assets.py`, `test_analysis.py`, `analysis_config.example.json`, `requirements-analysis.txt`) align with the observed source writers/readers across `MMSegmentation_UNet.zip`, `experiments_BC_final.zip`, `experiments_DE_smoke.zip`, and `experiments_F_smoke.zip`.
- **Synthetic CPU tests defined in `test_analysis.py` (run locally in the CPU analysis environment with `python -m unittest test_analysis.py -v`):**
  - Empty-result audit + planned design figure (`fig01_experimental_design`) without fabricated results.
  - Schema adapters for A, B, B-continued, C (`pretrain/` + `finetune/`), D, E, and F (`--eval_only` + `--compare_three_way`).
  - Exclusion of `smoke`, `overfit`, incomplete runs, `unknown` modes, smoke-named paths, malformed JSON/JSONL, and out-of-range/non-finite metrics.
  - Identical-copy deduplication and conflicting-duplicate rejection across overlapping roots.
  - Single-seed `n=1` SD omission (`None` / blank, not `0`), validation/test separation, and pooled vs macro per-chip IoU distinction.
  - Paired comparability eligibility (`split_sha256`, `encoder_checkpoint_sha256`, `init_checkpoint_sha256`, unmatched seeds).
  - Spatial block bootstrap reproducibility and omission when block IDs are absent, chip-fallback, or single-block.
  - No-label, raw 0/255 mask, partial-mask, and image/mask dimension mismatch checks.
  - Headless end-to-end synthetic pipeline producing PDF, SVG, and 300-dpi PNG figures, source CSVs, captions, evidence notes, and limitations (**synthetic fixture outputs must never be presented as real results**).
- **Unexecuted on TPU / MMSegmentation runtime (must be verified on target machine if checkpoint evaluation or formal training is executed):**
  - End-to-end training and formal multi-seed execution of A–F and B-continued on TPU/GPU.
  - `evaluate_checkpoints.py` execution against real `UNetWithFCNHead` checkpoints using installed `mmsegmentation==1.2.2`, `mmengine==0.10.7`, compiled `mmcv>=2.0,<2.2`, and `torch`/`torch_xla`.
  - Installation testing of `requirements-analysis.txt` in a fresh clean environment.
