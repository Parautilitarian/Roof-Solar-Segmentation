"""Orchestrator CLI for CPU-only collection, statistics, figures, and report notes.

Coordinates the complete auditable analysis pipeline for Experiments A, B,
B-continued, C, D, E, and F without importing PyTorch, torch_xla, or MMSeg
during collection, statistical aggregation, plotting, or note generation.

Subcommands:
- `all` (default when no subcommand is given): runs collect -> statistics ->
  plots -> report-notes sequentially into a new analysis output directory.
- `collect` (alias `inventory`): scans configured result roots and datasets,
  producing `source_inventory.json`, `data_audit.json`, `normalized_runs.json`,
  and `run_audit.csv`.
- `statistics` (alias `stats`): computes pooled metrics, consistency checks,
  cohort summaries, comparability audits, paired deltas, and optional spatial
  block bootstrap CIs.
- `plots` (alias `figures`): renders headless PDF/SVG/300-dpi PNG figures,
  per-figure source CSVs, `figure_manifest.json`, and `captions.md`.
- `report-notes` (aliases `notes`, `report_notes`): generates traceable
  `evidence_notes.md` and `limitations.md` for the academic report and poster.
- `evaluate`: optional explicit wrapper forwarding to `evaluate_checkpoints.py`
  (lazily imported ONLY when `evaluate` is explicitly invoked; never invoked
  by `all`, `collect`, `statistics`, `plots`, or `report-notes`).
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from analysis_core import (
    CANONICAL_EXPERIMENTS,
    EXPECTED_COMMON_HASHES,
    EXPECTED_SCHEDULER_CONFIG,
    EXPECTED_SGD_CONFIG,
    METRIC_KEYS,
    SOURCE_SCHEMA_REGISTRY,
    V1_TRAINING_SPEC,
    V2_TRAINING_SPEC,
    build_mandatory_disclosures,
    ensure_output_dir,
    is_finite_number,
    load_config,
)
from collect_results import collect_and_write
from compute_statistics import compute_and_write_statistics
from make_figures import generate_figures


NOTES_OUTPUT_FILENAMES: tuple[str, ...] = (
    "evidence_notes.md",
    "limitations.md",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_json_optional(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_csv_optional(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _parse_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if s == "" or s.lower() in {"none", "null", "nan"}:
        return None
    try:
        f = float(s)
    except ValueError:
        return None
    return f if is_finite_number(f) else None


def _parse_int(val: Any) -> int | None:
    if val is None:
        return None
    s = str(val).strip()
    if s == "" or s.lower() in {"none", "null"}:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def _fmt_float(val: float | None, digits: int = 4) -> str:
    if val is None or not is_finite_number(val):
        return "n/a"
    return f"{float(val):.{digits}f}"


def _fmt_pct(val: float | None, digits: int = 2) -> str:
    if val is None or not is_finite_number(val):
        return "n/a"
    return f"{float(val) * 100.0:.{digits}f}%"


def _guard_output_dir_not_source(cfg: Mapping[str, Any]) -> None:
    """Prevent writing analysis artifacts into dataset roots or training run folders."""
    out_raw = cfg["paths"]["output_dir"]
    out_resolved = Path(out_raw).resolve()

    protected_roots: list[tuple[str, Path]] = []
    for key in ("vegas_root", "nc_root"):
        val = cfg["paths"].get(key)
        if val:
            protected_roots.append((key, Path(val).resolve()))
    for r in cfg["paths"].get("result_roots") or []:
        if r:
            protected_roots.append(("result_root", Path(r).resolve()))

    for label, p in protected_roots:
        if out_resolved == p:
            raise ValueError(
                f"Refusing to write analysis output into {label} ({p}). "
                "Specify a separate --output_dir so training/data artifacts remain untouched."
            )

    training_markers = ("latest_model.pth", "best_model.pth", "simclr_encoder.pth")
    if out_resolved.is_dir() and any((out_resolved / m).exists() for m in training_markers):
        raise ValueError(
            f"Refusing to write analysis output into directory containing training checkpoints: {out_resolved}. "
            "Specify a separate --output_dir."
        )


def _prepare_notes_output_dir(
    output_dir: str | Path,
    input_dir: Path | None,
    overwrite: bool,
) -> Path:
    out = Path(output_dir)
    if out.exists():
        if not out.is_dir():
            raise NotADirectoryError(f"Output path exists and is not a directory: {out}")
        existing_notes = [name for name in NOTES_OUTPUT_FILENAMES if (out / name).exists()]
        if existing_notes and not overwrite:
            raise FileExistsError(
                f"Existing note artifact(s) in {out}: {existing_notes}. "
                "Specify a new --output_dir or pass --overwrite_analysis explicitly."
            )
        same_as_input = input_dir is not None and out.resolve() == input_dir.resolve()
        if not same_as_input and list(out.iterdir()) and not overwrite:
            return ensure_output_dir(out, overwrite=False)
    out.mkdir(parents=True, exist_ok=True)
    return out


def _render_markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    if not rows:
        return ["_No rows available._"]
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        cells = [str(c).replace("\n", " ").replace("|", "/") for c in row]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _build_evidence_notes_markdown(
    cfg: Mapping[str, Any],
    src_dir: Path,
    source_inventory: Mapping[str, Any] | None,
    data_audit: Mapping[str, Any] | None,
    stats_summary: Mapping[str, Any] | None,
    run_audit_rows: Sequence[Mapping[str, str]],
    summary_rows: Sequence[Mapping[str, str]],
    comparability_rows: Sequence[Mapping[str, str]],
    paired_rows: Sequence[Mapping[str, str]],
    per_chip_rows: Sequence[Mapping[str, str]],
    figure_manifest: Mapping[str, Any] | None,
) -> str:
    """Build traceable Markdown evidence notes for the report and poster."""
    generated_at = _utc_now_iso()
    expected_seeds = cfg["seeds"]["expected_seeds"]
    disclosures = build_mandatory_disclosures()

    total_runs = (source_inventory or {}).get("total_runs_discovered", 0)
    included_runs = (source_inventory or {}).get("publication_included_count", 0)
    excluded_runs = (source_inventory or {}).get("publication_excluded_count", 0)
    avail = (source_inventory or {}).get("availability_matrix") or {}

    vegas_audit = (data_audit or {}).get("spacenet_vegas") or {}
    nc_audit = (data_audit or {}).get("nc") or {}
    semi_audit = (data_audit or {}).get("semi_splits") or {}
    rep_sel = (data_audit or {}).get("representative_nc_charlotte_samples") or {}

    figs = (figure_manifest or {}).get("figures") or []
    gen_figs = [f for f in figs if f.get("status") == "generated"]
    skip_figs = [f for f in figs if f.get("status") == "skipped"]
    poster_figs = [f for f in gen_figs if f.get("in_poster_subset")]

    primary_metric = cfg["statistics"].get("primary_metric", "building_iou")

    pub_spec = (source_inventory or {}).get("publication_training_spec") or V1_TRAINING_SPEC
    observed_specs = (source_inventory or {}).get("observed_training_specs") or [pub_spec]
    is_v2 = pub_spec == V2_TRAINING_SPEC
    if is_v2:
        v2p = cfg["expected_protocol_v2"]
        optimizer_lines = [
            f"2. **Unified Optimizer & Schedule (v2 training revision `{V2_TRAINING_SPEC}`, `experiments_A_to_F_complete_v2`):**",
            f"   - Optimizer: `{v2p['optimizer']}` (momentum SGD; AdamW and `betas`/`eps` prohibited; `--resume` requires identical `optimizer_config`, `scheduler_config`, and `v2_training`).",
            f"   - Scheduler: `{v2p['scheduler']}` (`lr(step) = lr0 * warm(step) * (1 - (step - 1) / max_iters)^0.9`, linear warmup from `warmup_start_factor * lr0`; B-continued and F restart warmup and decay at the start of their stage).",
            "   - Supervised loss, normalization, and gradient clipping are recorded per run in `run_config.json[\"v2_training\"]` and in `run_audit.csv` (`loss_type`, `dice_weight`, `norm_type`, `grad_clip_norm`); paired and pooled comparisons require these to match.",
            "   - Configured v2 budget: " + ", ".join(f"`{key}={value}`" for key, value in v2p["formal_budget"].items()) + ". Actual per-run settings are recorded in `run_audit.csv`.",
            f"   - Training-code revision used for publication: `{pub_spec}` (observed: `{observed_specs}`); runs of any other revision are excluded with reason `training_spec_mismatch`. Vegas-val-only `--tuning_run` outputs (`mode=tuning`) are never published.",
        ]
    else:
        optimizer_lines = [
            "2. **Unified Optimizer & Schedule (2026-12-03 SGD Specification):**",
            f"   - Optimizer: `{EXPECTED_SGD_CONFIG}` (AdamW and `betas`/`eps` prohibited; legacy AdamW/unconfigured checkpoints rejected on `--resume`).",
            f"   - Scheduler: `{EXPECTED_SCHEDULER_CONFIG}` (`lr(step) = lr0 * (1 - (step - 1) / max_iters)^0.9`, single update per step).",
            "   - Configured segmentation budget: " + ", ".join(f"`{key}={value}`" for key, value in cfg["expected_protocol"]["formal_budget"].items()) + ". Actual per-run settings are recorded in `run_audit.csv`.",
        ]
        if len(observed_specs) > 1:
            optimizer_lines.append(
                f"   - Training-code revision used for publication: `{pub_spec}` (observed: `{observed_specs}`); other revisions are excluded with reason `training_spec_mismatch`."
            )

    lines: list[str] = [
        "# Reproducible Evidence Notes for Report and Poster",
        "",
        f"- Generated (UTC): `{generated_at}`",
        f"- Analysis source directory: `{src_dir.resolve() if src_dir.exists() else src_dir}`",
        f"- Expected random seeds: `{expected_seeds}`",
        f"- Discovered runs: `{total_runs}` (`{included_runs}` publication-included, `{excluded_runs}` excluded)",
        "",
        "---",
        "",
        "## Part I — Academic Report Evidence Notes",
        "",
        "### 1. Introduction",
        "",
        "1. **Research Objectives (Experimental Plan Section 1):**",
        "   - Evaluate whether Mean Teacher semi-supervised learning (Group B) outperforms few-shot supervised learning (Group A) on SpaceNet Vegas with 20% labeled training data (`L`) and 80% unlabeled training data (`U`).",
        "   - Evaluate whether SimCLR self-supervised encoder pretraining on Vegas `L + U` images improves supervised few-shot segmentation (Group C vs A) and semi-supervised segmentation (Group D vs B and C).",
        "   - Measure direct cross-domain generalization from SpaceNet Vegas to unseen North Carolina cities under **Protocol 1** (Groups A–E and B-continued; no NC training images or labels).",
        "   - Measure whether unsupervised domain adaptation using unlabeled NC Raleigh images (**Protocol 2**, Group F initialized from B's Vegas-selected best checkpoint) improves performance on held-out NC Charlotte relative to direct transfer (B) and a compute-controlled Vegas continuation baseline (B-continued).",
        "2. **Scope Framing:** Labels are derived from building footprints and serve strictly as proxy labels for roofs. This study does not perform solar panel detection, exact roof-plane boundary delineation, or validated roof-area / solar-capacity estimation.",
        "",
        "### 2. Methods (Observed Source Implementation & Protocols)",
        "",
        "1. **Model Architecture (`common/unet_model.py`):**",
        "   - Native MMSegmentation `1.2.2` `EncoderDecoder` with `UNet` backbone (`base_channels=64`, 5 encoder stages, `InterpConv` upsampling, `BN` replacing `SyncBN` for single-process runs), main `FCNHead` (weight `1.0`), and auxiliary `FCNHead` (weight `0.4`, `in_index=3`).",
        "   - Odd spatial inputs are padded to multiples of 16 via `_pad()` and cropped back after forward pass; custom XLA/PyTorch loops compute tensor-only `F.cross_entropy(..., ignore_index=255)` without invoking `mmseg.DataPreprocessor`.",
        *optimizer_lines,
        "3. **Experimental Groups & Source Schema Mapping:**",
    ]
    if is_v2:
        lines.append(
            "   - v2 runs are written by `experiments_A_to_F_complete_v2/exp_*.py` with the same output layouts as the archived writers below; "
            "they add `training_spec` and `v2_training` to `run_config.json` and `lr`, `grad_norm`, and `pseudo_label_alert` to `history.jsonl`."
        )

    schema_rows = []
    for exp in CANONICAL_EXPERIMENTS:
        reg = SOURCE_SCHEMA_REGISTRY[exp]
        schema_rows.append(
            [
                exp,
                f"{reg['archive']}!/{reg['member']}",
                reg["common_profile"],
                reg["selected_branch"],
                reg["output_layout"],
            ]
        )
    lines.extend(
        _render_markdown_table(
            ["Group", "Archived Writer", "Common Profile", "Selected Branch", "Output Layout"],
            schema_rows,
        )
    )
    lines.extend(
        [
            "",
            "4. **Mean Teacher & SimCLR Details:**",
            (
                "   - Mean Teacher (B, B-continued, D, F; v2): Teacher parameters and floating-point BN buffers updated via `no_grad` EMA (default `ema_decay=0.99`), integer buffers copied directly; class-specific pseudo-label thresholds (background `conf_thresh`, building `conf_thresh_building`; defaults 0.95 / 0.8); unsupervised weight is 0 until `unsup_start_iter`, then ramps linearly over `rampup_iters` (defaults: B and D 1500 / 1500, B-continued and F 0 / 1000); a background-only pseudo-label monitor is logged as `pseudo_label_alert`."
                if is_v2
                else "   - Mean Teacher (B, B-continued, D, F): Teacher parameters and floating-point BN buffers updated via `no_grad` EMA (`ema_decay=0.99`), integer buffers copied directly; linear unsupervised loss ramp-up (`unsup_weight * min(1.0, step / rampup_iters)`, default `rampup_iters=1000`, `unsup_weight=1.0`, `conf_thresh=0.95`)."
            ),
            "   - `BC_DE_F_runtime` `UnlabeledMeanTeacherDataset` returns `valid_mask` (`_geometry(..., return_valid_mask=True)`) so border padding (`0` in `valid_mask`) cannot contaminate high-confidence pseudo-labels; `compute_unsupervised_loss` uses static-shape tensor masking with `clamp(num_valid, min=1.0)` so empty valid-pixel batches return `0.0` without NaN.",
            "   - SimCLR (C stage 1 -> C stage 2 & D): `SimCLRModule` wraps `segmentor.backbone.encoder` with a `LayerNorm`-based MLP projector and NT-Xent loss (`temperature=0.5`, `proj_dim=128`); C pretraining loss (`pretrain/pretrain_history.jsonl`) is audited separately from segmentation loss. D requires strict 100% key matching via `load_encoder_weights(..., strict=True)` from C's `simclr_encoder.pth`.",
            "5. **Data Splits, Evaluation & Statistical Rules:**",
            "   - SpaceNet Vegas geographic `train`/`val`/`test` splits and fixed per-seed `20% L / 80% U` manifests (`semi_splits.json`) are preserved across A/B/B-continued/C/D/F; E uses 100% of Vegas `train`.",
            "   - Model selection uses SpaceNet Vegas `val` building IoU only (`Teacher` branch for Mean Teacher groups). NC Durham (`val`) belongs strictly to a separate target-validation protocol if ever used; NC Charlotte (`test`) is held out for final evaluation only.",
            f"   - Frozen inference (`common/datasets_and_eval.py` & `evaluate_checkpoints.py`): full-image sliding window (`tile_size={cfg['frozen_inference']['tile_size']}`, `stride={cfg['frozen_inference']['stride']}`, `batch_size=1`, RGB ImageNet mean/std, threshold `0.5`, ignore label `255`).",
            "   - Primary metric: pooled `building_iou = TP / (TP + FP + FN)` with `return_zero` zero-denominator policy documented from `evaluate_segmentation`. Secondary metrics: pooled `building_dice`/`building_f1`, `building_precision`, `building_recall`, and `miou`. Average per-chip IoU is kept strictly separate from pooled IoU.",
            "   - Across-seed summaries report `n`, mean, and sample SD (`ddof=1`, omitted/blank when `n < 2`). Optional 95% CIs use whole spatial-block resampling (`spatial_block_bootstrap`) when manifest block IDs (>=2 blocks) and per-chip TP/FP/FN/TN counts are present.",
            "",
            "### 3. Results (Strictly Verified Evidence Only)",
            "",
            "#### 3.1 Dataset Audit (`data_audit.json`, `fig02_data_splits`)",
        ]
    )

    if not vegas_audit.get("available") and not nc_audit.get("available"):
        lines.append(
            "- **Dataset availability:** Neither `spacenet_vegas` nor `nc` dataset directories were found at the configured paths (`data_audit.json`). Split counts remain unverified locally."
        )
    else:
        ds_rows = []
        for label, ds in (("SpaceNet Vegas", vegas_audit), ("North Carolina", nc_audit)):
            if not ds.get("available"):
                ds_rows.append([label, "not_found", "-", "-", "-", "unavailable"])
                continue
            mc = ds.get("manifest_counts_by_split") or {}
            od = ds.get("on_disk_counts") or {}
            ub = ds.get("unique_blocks_by_split") or {}
            ds_rows.append(
                [
                    label,
                    f"split.csv valid={ds.get('split_csv_valid')}",
                    f"train={mc.get('train', (od.get('train') or {}).get('images', 0))}, val={mc.get('val', (od.get('val') or {}).get('images', 0))}, test={mc.get('test', (od.get('test') or {}).get('images', 0))}",
                    f"train={ub.get('train', 0)}, val={ub.get('val', 0)}, test={ub.get('test', 0)}",
                    ", ".join(f"{sp}:{(ds.get('mask_audit') or {}).get(sp, {}).get('status', 'absent')}" for sp in ("train", "val", "test")),
                    f"spatial_buffer_verified={ds.get('spatial_buffer_verified')}",
                ]
            )
        lines.extend(
            _render_markdown_table(
                ["Dataset", "Manifest Status", "Split Counts", "Unique Blocks", "Mask Status", "Spatial Buffer"],
                ds_rows,
            )
        )
        if semi_audit.get("available"):
            s_parts = []
            for s in expected_seeds:
                si = (semi_audit.get("seeds") or {}).get(str(s)) or {}
                if si.get("present"):
                    s_parts.append(
                        f"seed {s}: L={si.get('labeled_count')}, U={si.get('unlabeled_count')}, disjoint={si.get('disjoint')}, no_mask_in_U={si.get('unlabeled_has_no_mask_key')}"
                    )
                else:
                    s_parts.append(f"seed {s}: missing")
            lines.append(
                f"- **`semi_splits.json` (`l_ratio={semi_audit.get('l_ratio')}`, sha256 `{str(semi_audit.get('sha256') or '')[:12]}`):** "
                + "; ".join(s_parts)
                + "."
            )
        else:
            lines.append("- **`semi_splits.json`:** Missing at configured path.")

    if rep_sel.get("selected_ids"):
        lines.append(
            f"- **Deterministic qualitative IDs (`{rep_sel.get('selection_rule')}`):** `{rep_sel.get('selected_ids')}`."
        )

    lines.extend(["", "#### 3.2 Experiment Availability & Exclusion Audit (`source_inventory.json`, `run_audit.csv`, `fig01_experimental_design`)"])

    avail_rows = []
    for exp in CANONICAL_EXPERIMENTS:
        row_cells = [exp]
        for s in expected_seeds:
            st = ((avail.get(exp) or {}).get(str(s)) or {}).get("status", "missing")
            row_cells.append(st)
        avail_rows.append(row_cells)
    lines.extend(
        _render_markdown_table(
            ["Experiment"] + [f"Seed {s}" for s in expected_seeds],
            avail_rows,
        )
    )

    excluded_audit = [r for r in run_audit_rows if str(r.get("publication_included", "")).lower() != "true"]
    if excluded_audit:
        lines.append("")
        lines.append("**Excluded runs (smoke, overfit, incomplete, unknown mode, or protocol/audit failures):**")
        excl_tbl = [
            [
                r.get("run_id", ""),
                r.get("experiment", ""),
                r.get("seed", ""),
                r.get("mode", ""),
                r.get("exclusion_reasons", ""),
            ]
            for r in excluded_audit
        ]
        lines.extend(_render_markdown_table(["Run ID", "Exp", "Seed", "Mode", "Exclusion Reasons"], excl_tbl))

    lines.extend(["", "#### 3.3 Quantitative Performance (`metrics_per_seed.csv`, `summary_statistics.csv`, `fig03`, `fig04`, `fig06`)"])

    pop_summary = [
        r
        for r in summary_rows
        if r.get("metric") == primary_metric and (_parse_int(r.get("n")) or 0) > 0
    ]
    if not pop_summary:
        lines.append(
            "- **Status: No verified formal segmentation results available.** Zero runs passed publication eligibility checks (`mode=formal`, complete iterations, SGD/polynomial metadata, consistent pooled metrics). Therefore, no performance claims or performance plots (`fig03`–`fig11`) are reported."
        )
    else:
        sum_tbl = []
        for r in pop_summary:
            exp_lbl = f"{r['experiment']} [Reference Only]" if str(r.get("is_reference_only", "")).lower() == "true" else r["experiment"]
            mean_v = _parse_float(r.get("mean"))
            sd_v = _parse_float(r.get("sd"))
            sum_tbl.append(
                [
                    r.get("dataset_cohort", ""),
                    exp_lbl,
                    r.get("protocol", ""),
                    r.get("n", ""),
                    f"{_fmt_float(mean_v)} ({_fmt_pct(mean_v)})",
                    f"{_fmt_float(sd_v)} ({_fmt_pct(sd_v)})" if sd_v is not None else "n/a (n<2)",
                    r.get("available_seeds", ""),
                    r.get("missing_seeds", "") or "none",
                ]
            )
        lines.extend(
            _render_markdown_table(
                ["Cohort", "Experiment", "Protocol", "n", "Mean IoU", "Sample SD (ddof=1)", "Available Seeds", "Missing Seeds"],
                sum_tbl,
            )
        )

    lines.extend(["", "#### 3.4 Paired Comparisons & Fairness Audit (`comparability_audit.csv`, `paired_deltas.csv`, `fig05`, `fig06`)"])

    elig_paired = [
        r
        for r in paired_rows
        if r.get("row_type") == "summary"
        and r.get("metric") == primary_metric
        and r.get("pair_status") == "eligible_summary"
        and (_parse_int(r.get("n_pairs")) or 0) > 0
    ]
    if not elig_paired:
        lines.append(
            "- **Status: No eligible paired comparisons available.** Paired deltas are computed only when both runs are publication-eligible and share seed, dataset cohort, evaluation manifest, inference settings, split SHA-256, and lineage constraints (shared SimCLR encoder for `D - C`; shared source B checkpoint SHA-256 and matched continuation schedules for `F - B-continued`)."
        )
    else:
        p_tbl = []
        for r in elig_paired:
            md = _parse_float(r.get("mean_delta"))
            sd = _parse_float(r.get("sd_delta"))
            md_pp = _parse_float(r.get("delta_percentage_points"))
            p_tbl.append(
                [
                    r.get("comparison_id", ""),
                    r.get("dataset_cohort", ""),
                    r.get("n_pairs", ""),
                    f"{_fmt_float(md)} ({md_pp:+.2f} pp)" if md_pp is not None else "n/a",
                    _fmt_float(sd) if sd is not None else "n/a (n<2)",
                    r.get("paired_seeds", ""),
                    r.get("excluded_or_unmatched_seeds", "") or "none",
                    r.get("claim_scope", ""),
                ]
            )
        lines.extend(
            _render_markdown_table(
                ["Comparison", "Cohort", "Pairs (n)", "Mean Delta (pp)", "SD Delta (ddof=1)", "Paired Seeds", "Excluded Seeds", "Supported Claim Scope"],
                p_tbl,
            )
        )

    if comparability_rows:
        non_elig = [r for r in comparability_rows if r.get("eligibility_status") != "eligible"]
        if non_elig:
            lines.append("")
            lines.append(
                f"- **Comparability audit summary:** `{len(comparability_rows) - len(non_elig)}` pair-cohort-seed checks marked `eligible`; `{len(non_elig)}` marked `ineligible` or `unknown` in `comparability_audit.csv`."
            )

    lines.extend(["", "#### 3.5 Per-Chip Breakdown & Spatial Block Bootstrap (`per_chip_metrics.csv`, `fig09`)"])
    if not per_chip_rows:
        lines.append(
            "- **Status:** Per-chip TP/FP/FN/TN counts are not available in the collected runs (`per_chip_metrics.csv` not emitted). Spatial block bootstrap 95% CIs are therefore omitted."
        )
    else:
        macro_cmp = (stats_summary or {}).get("per_chip_macro_vs_pooled_comparison") or []
        if macro_cmp:
            m_tbl = [
                [
                    c.get("experiment", ""),
                    c.get("seed", ""),
                    c.get("cohort", ""),
                    c.get("num_chips", ""),
                    _fmt_float(c.get("reported_pooled_building_iou")),
                    _fmt_float(c.get("macro_mean_per_chip_iou_zero_denom")),
                ]
                for c in macro_cmp
            ]
            lines.extend(
                _render_markdown_table(
                    ["Exp", "Seed", "Cohort", "Chips", "Pooled IoU (Primary)", "Macro Per-Chip Mean (Diag)"],
                    m_tbl,
                )
            )

    lines.extend(["", "#### 3.6 Figures Inventory (`figure_manifest.json`, `captions.md`)"])
    if not figs:
        lines.append("- `figure_manifest.json` not found.")
    else:
        fig_tbl = [
            [
                f.get("figure_id", ""),
                f.get("status", ""),
                "yes" if f.get("in_poster_subset") else "no",
                (f.get("source_csv") or {}).get("relative_path", "n/a"),
                f.get("skip_reason") or "generated",
            ]
            for f in figs
        ]
        lines.extend(
            _render_markdown_table(
                ["Figure ID", "Status", "Poster Subset", "Source CSV", "Notes / Skip Reason"],
                fig_tbl,
            )
        )

    lines.extend(
        [
            "",
            "### 4. Discussion",
            "",
            "- **Interpretation of Adaptation vs Extra Compute:** Any `F - B` difference confounds target-domain unlabeled Raleigh imagery with extra Mean Teacher training iterations. Only an `eligible` `F - B-continued` comparison (sharing identical source B checkpoint SHA-256, `semi_splits.json`, SGD/polynomial schedules, and continuation budget) supports a compute-controlled domain-adaptation claim.",
            "- **Reference Group E Framing:** Group E (100% Vegas labeled) serves strictly as a fully supervised reference, not a guaranteed performance upper bound.",
            "- **Uncertainty Distinction:** Across-seed sample SD (`ddof=1`) measures variation across random training initializations/samplers, whereas spatial block bootstrap CIs (when block IDs from `split.csv` are available) measure spatial sampling uncertainty within a fixed held-out test set. Three seeds (`n=3`) do not support formal statistical significance claims.",
            "- **Cross-Domain & Qualitative Evidence:** Quantitative NC Charlotte metrics must be interpreted alongside domain-shift failure cases (missed small buildings, road/parking false positives, boundary offsets) using verified full-resolution panels rather than probability-map confidence alone.",
            "",
            "---",
            "",
            "## Part II — Poster Evidence Notes",
            "",
            "### Motivation",
            "- Roof-proxy building segmentation from aerial imagery supports preliminary solar potential mapping, but manual pixel annotation is costly and models trained in one city (Las Vegas) face domain shift when transferred to unseen regions (North Carolina).",
            "",
            "### Methods",
            (
                f"- Unified MMSegmentation `1.2.2` UNet + FCNHead (`+0.4` aux) trained with v2 momentum SGD (`lr={cfg['expected_protocol_v2']['optimizer'].get('lr')}`, `momentum={cfg['expected_protocol_v2']['optimizer'].get('momentum')}`, linear warmup then polynomial `power=0.9`), comparing 20%-labeled supervised (A), Mean Teacher semi-supervised (B), SimCLR pretraining (C, D), 100%-labeled reference (E), and compute-controlled NC Raleigh Mean Teacher UDA (F vs B-continued)."
                if is_v2
                else "- Unified MMSegmentation `1.2.2` UNet + FCNHead (`+0.4` aux) trained with standardized SGD (`lr=0.001`, polynomial `power=0.9`), comparing 20%-labeled supervised (A), Mean Teacher semi-supervised (B), SimCLR pretraining (C, D), 100%-labeled reference (E), and compute-controlled NC Raleigh Mean Teacher UDA (F vs B-continued)."
            ),
            "- Poster design figure: `poster_figures/fig01_experimental_design.*`; dataset splits: `poster_figures/fig02_data_splits.*` (when local manifests exist).",
            "",
            "### Results",
            (
                "- **Current Evidence Status:** "
                + (
                    f"{included_runs} verified formal run(s) included; poster subset figures generated: {[f['figure_id'] for f in poster_figs]}."
                    if included_runs > 0
                    else "No formal TPU/GPU runs have been verified in the current collection (`0` formal runs included). Poster currently presents the planned experimental design (`fig01_experimental_design`) and audit status without fabricated accuracy bars."
                )
            ),
            "",
            "### Limitations",
        ]
    )
    for key, text in disclosures.items():
        lines.append(f"- **{key}:** {text}")
    lines.append("")
    return "\n".join(lines)


def _build_limitations_markdown(
    cfg: Mapping[str, Any],
    source_inventory: Mapping[str, Any] | None,
    data_audit: Mapping[str, Any] | None,
    stats_summary: Mapping[str, Any] | None,
    run_audit_rows: Sequence[Mapping[str, str]],
) -> str:
    """Build standalone limitations and discrepancy audit report (`limitations.md`)."""
    disclosures = build_mandatory_disclosures()
    generated_at = _utc_now_iso()
    total_runs = (source_inventory or {}).get("total_runs_discovered", 0)
    included_runs = (source_inventory or {}).get("publication_included_count", 0)
    excluded_runs = (source_inventory or {}).get("publication_excluded_count", 0)

    lines: list[str] = [
        "# Scientific Limitations, Data Quality Disclosures, and Source Audit",
        "",
        f"- Generated (UTC): `{generated_at}`",
        f"- Discovered runs: `{total_runs}` (`{included_runs}` publication-included, `{excluded_runs}` excluded)",
        "",
        "## 1. Mandatory Experimental Plan Disclosures",
        "",
        f"1. **Building Footprints as Roof Proxies:** {disclosures['proxy_labels']}",
        f"2. **Percentile Stretching Leakage:** {disclosures['percentile_stretching']}",
        f"3. **Unverified Spatial Buffers:** {disclosures['spatial_buffering']}",
        f"4. **Development Subset Scale (~120 Images):** {disclosures['development_subset_scale']}",
        f"5. **Cross-Domain & Annotation Shift:** {disclosures['domain_and_annotation_shift']}",
        f"6. **Reference Group E Interpretation:** {disclosures['reference_group_e']}",
        f"7. **Small-Seed Statistical Limits:** {disclosures['statistical_inference_limits']}",
        "",
        "## 2. Observed Dataset Audit Findings (`data_audit.json`)",
        "",
    ]

    if not data_audit:
        lines.append("- `data_audit.json` is unavailable.")
    else:
        for ds_key, label in (("spacenet_vegas", "SpaceNet Vegas"), ("nc", "North Carolina")):
            ds = data_audit.get(ds_key) or {}
            if not ds.get("available"):
                lines.append(f"- **{label}:** Dataset root not found locally (`{ds.get('root')}`).")
            else:
                lines.append(
                    f"- **{label}:** `split_csv_valid={ds.get('split_csv_valid')}`, "
                    f"`coordinate_columns={ds.get('coordinate_columns')}`, "
                    f"`spatial_buffer_verified={ds.get('spatial_buffer_verified')}` — {ds.get('spatial_audit_note')}"
                )
                if ds.get("warnings"):
                    lines.append(f"  - Warnings: `{ds['warnings']}`")

    lines.extend(
        [
            "",
            "## 3. Source Implementation Discrepancies & Runtime Isolation Notes",
            "",
            "1. **Divergent `common` Module Versions Across Archives:**",
            f"   - `A_reference` (`MMSegmentation_UNet.zip`) `common/datasets_and_eval.py` (`{EXPECTED_COMMON_HASHES['A_reference']['files']['common/datasets_and_eval.py'][:12]}...`) lacks `return_valid_mask` / `valid_mask` in `UnlabeledMeanTeacherDataset`.",
            f"   - `BC_DE_F_runtime` (`experiments_BC_final.zip`, `experiments_DE_smoke.zip`, `experiments_F_smoke.zip`) `common/datasets_and_eval.py` (`{EXPECTED_COMMON_HASHES['BC_DE_F_runtime']['files']['common/datasets_and_eval.py'][:12]}...`) adds `valid_mask` to prevent padding contamination in Mean Teacher.",
            "   - Therefore, optional checkpoint inference (`evaluate_checkpoints.py`) requires explicit per-experiment `runtime_dir` verification and isolated subprocess/namespace imports, never silently merging `common` versions.",
            "2. **Known Static Gaps in `exp_B_continued_control.py` (`experiments_BC_final.zip`):**",
            "   - Imports `collate_labeled`, `compute_unsupervised_loss`, and `update_teacher_ema` from `exp_B_vegas_semisup.py`.",
            "   - Checks only `'state_dict' in init_ckpt` on `--init_checkpoint` without validating source method/seed/`split_sha256` or rejecting `latest_model.pth`.",
            "   - Omits `numpy_rng` and DataLoader generator states from `--resume` checkpoints.",
            "   - Lacks `--eval_only` and runs NC Charlotte evaluation automatically at the end of formal training (requiring hyperparameters/budgets to be frozen on Vegas `val` beforehand and unified re-evaluation for three-way comparison).",
            "3. **Schema & Zero-Denominator Differences Across Writers:**",
            "   - Unsupervised loss weight is logged as `w_u` in `B`, `B-continued`, and `D` `history.jsonl`, vs `lambda_u` in `F` `history.jsonl` (normalized to `lambda_u`).",
            "   - Experiment `C` writes pretraining artifacts to `pretrain/` (`pretrain_config.json`, `pretrain_history.jsonl`, `simclr_encoder.pth`) and fine-tuning artifacts to `finetune/`.",
            "   - Pooled evaluation (`common/datasets_and_eval.py` `evaluate_segmentation`) returns `0.0` on zero denominator, whereas `exp_F_nc_uda.py` `evaluate_with_per_chip_breakdown` returns `1.0` for per-chip IoU/Dice when a chip has empty union (`tp+fp+fn == 0`). Analysis retains raw reported values alongside pooled-policy recomputations.",
            "4. **Optimizer Instability History (Unconfirmed Root Cause):**",
            "   - Negative AdamW second-moment values and NaN parameters were observed in earlier TPU runs; the user reported that NaN did not recur in SGD tests for Experiment A. The root cause remains unconfirmed and is NOT attributed to proven gradient explosion or a confirmed XLA compiler defect.",
            "5. **Compute & Runtime Accounting:**",
            "   - Source SimCLR pretraining iterations, segmentation iterations, and continuation/adaptation iterations are tracked separately. Equal iteration counts do not imply equal wall-clock time; unlogged wall-clock runtimes are never estimated.",
            "6. **Excluded / Non-Publication Runs & Parse Issues:**",
        ]
    )

    excl = [r for r in run_audit_rows if str(r.get("publication_included", "")).lower() != "true"]
    if not excl:
        lines.append("   - No excluded runs discovered (either 0 runs discovered or all discovered runs passed checks).")
    else:
        for r in excl:
            lines.append(
                f"   - `run_id={r.get('run_id')}` (exp={r.get('experiment')}, seed={r.get('seed')}, mode={r.get('mode')}): `{r.get('exclusion_reasons')}`"
            )

    parse_fails = (source_inventory or {}).get("parse_failures") or []
    if parse_fails:
        lines.append(f"   - Parse failures detected ({len(parse_fails)}): `{parse_fails[:5]}`")

    anomalies = (stats_summary or {}).get("validation_anomalies") or []
    if anomalies:
        lines.append(f"   - Metric validation anomalies detected ({len(anomalies)}): `{anomalies[:5]}`")

    lines.append("")
    return "\n".join(lines)


def generate_report_notes(
    cfg: Mapping[str, Any],
    input_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Read collected/statistical/figure outputs and write evidence_notes.md and limitations.md."""
    src_dir = Path(input_dir) if input_dir is not None else Path(cfg["paths"]["output_dir"])
    out_dir = _prepare_notes_output_dir(
        cfg["paths"]["output_dir"],
        input_dir=src_dir,
        overwrite=bool(cfg["paths"].get("overwrite_analysis", False)),
    )

    source_inventory = _read_json_optional(src_dir / "source_inventory.json")
    data_audit = _read_json_optional(src_dir / "data_audit.json")
    stats_summary = _read_json_optional(src_dir / "statistics_summary.json")
    figure_manifest = _read_json_optional(src_dir / "figure_manifest.json")

    run_audit_rows = _read_csv_optional(src_dir / "run_audit.csv")
    summary_rows = _read_csv_optional(src_dir / "summary_statistics.csv")
    comparability_rows = _read_csv_optional(src_dir / "comparability_audit.csv")
    paired_rows = _read_csv_optional(src_dir / "paired_deltas.csv")
    per_chip_rows = _read_csv_optional(src_dir / "per_chip_metrics.csv")

    evidence_md = _build_evidence_notes_markdown(
        cfg=cfg,
        src_dir=src_dir,
        source_inventory=source_inventory,
        data_audit=data_audit,
        stats_summary=stats_summary,
        run_audit_rows=run_audit_rows,
        summary_rows=summary_rows,
        comparability_rows=comparability_rows,
        paired_rows=paired_rows,
        per_chip_rows=per_chip_rows,
        figure_manifest=figure_manifest,
    )
    limitations_md = _build_limitations_markdown(
        cfg=cfg,
        source_inventory=source_inventory,
        data_audit=data_audit,
        stats_summary=stats_summary,
        run_audit_rows=run_audit_rows,
    )

    ev_path = out_dir / "evidence_notes.md"
    lim_path = out_dir / "limitations.md"
    ev_path.write_text(evidence_md, encoding="utf-8")
    lim_path.write_text(limitations_md, encoding="utf-8")
    return {
        "evidence_notes_path": str(ev_path.resolve()),
        "limitations_path": str(lim_path.resolve()),
    }


def run_all_pipeline(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Run the full CPU-only analysis pipeline (collect -> statistics -> plots -> notes)."""
    _guard_output_dir_not_source(cfg)
    collection = collect_and_write(cfg)
    out_dir = Path(cfg["paths"]["output_dir"])
    stats = compute_and_write_statistics(cfg=cfg, input_dir=out_dir)
    manifest = generate_figures(cfg=cfg, input_dir=out_dir)
    notes = generate_report_notes(cfg=cfg, input_dir=out_dir)
    return {
        "output_dir": str(out_dir.resolve()),
        "collection": collection,
        "statistics": stats,
        "figure_manifest": manifest,
        "notes": notes,
    }


def _add_common_path_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None, help="Path to analysis_config JSON")
    p.add_argument(
        "--output_dir",
        default=None,
        help="New analysis output directory (never overwrites training dirs)",
    )
    p.add_argument(
        "--overwrite_analysis",
        action="store_true",
        help="Explicitly allow replacing existing analysis files in --output_dir",
    )


def _apply_common_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {"paths": {}}
    if getattr(args, "result_roots", None) is not None:
        overrides["paths"]["result_roots"] = list(args.result_roots)
    if getattr(args, "vegas_root", None) is not None:
        overrides["paths"]["vegas_root"] = args.vegas_root
    if getattr(args, "nc_root", None) is not None:
        overrides["paths"]["nc_root"] = args.nc_root
    if getattr(args, "split_json", None) is not None:
        overrides["paths"]["split_json"] = args.split_json
    if getattr(args, "output_dir", None) is not None:
        overrides["paths"]["output_dir"] = args.output_dir
    if getattr(args, "overwrite_analysis", False):
        overrides["paths"]["overwrite_analysis"] = True
    if getattr(args, "follow_symlinks", False):
        overrides["paths"]["follow_symlinks"] = True
    return overrides


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Reproducible CPU-only analysis orchestrator for remote-sensing roof-proxy "
            "segmentation (Experiments A, B, B-continued, C, D, E, F). "
            "Collection, statistics, plotting, and note generation never import PyTorch/XLA/MMSeg "
            "and never invoke model inference or training implicitly."
        )
    )
    _add_common_path_args(p)
    p.add_argument(
        "--result_roots",
        nargs="*",
        default=None,
        help="Explicit result root directories (when running default 'all' without a subcommand)",
    )
    p.add_argument("--vegas_root", default=None, help="Override SpaceNet Vegas dataset root")
    p.add_argument("--nc_root", default=None, help="Override North Carolina dataset root")
    p.add_argument("--split_json", default=None, help="Override semi_splits.json path")
    p.add_argument(
        "--follow_symlinks",
        action="store_true",
        help="Follow directory symlinks while scanning result roots (deduplicated)",
    )

    sub = p.add_subparsers(dest="command")

    # 1. Full pipeline
    p_all = sub.add_parser(
        "all",
        help="Run collect -> statistics -> plots -> report-notes sequentially (CPU-only)",
    )
    _add_common_path_args(p_all)
    p_all.add_argument("--result_roots", nargs="*", default=None)
    p_all.add_argument("--vegas_root", default=None)
    p_all.add_argument("--nc_root", default=None)
    p_all.add_argument("--split_json", default=None)
    p_all.add_argument("--follow_symlinks", action="store_true")

    # 2. Inventory / collect
    p_col = sub.add_parser(
        "collect",
        aliases=["inventory"],
        help="Inventory and normalize raw results + audit Vegas/NC datasets",
    )
    _add_common_path_args(p_col)
    p_col.add_argument("--result_roots", nargs="*", default=None)
    p_col.add_argument("--vegas_root", default=None)
    p_col.add_argument("--nc_root", default=None)
    p_col.add_argument("--split_json", default=None)
    p_col.add_argument("--follow_symlinks", action="store_true")

    # 3. Statistics
    p_stat = sub.add_parser(
        "statistics",
        aliases=["stats"],
        help="Compute pooled metrics, cohort summaries, comparability audit, and paired deltas",
    )
    _add_common_path_args(p_stat)
    p_stat.add_argument(
        "--input_dir",
        default=None,
        help="Directory containing normalized_runs.json and data_audit.json",
    )

    # 4. Plots
    p_plot = sub.add_parser(
        "plots",
        aliases=["figures"],
        help="Generate headless PDF/SVG/300-dpi PNG figures, source CSVs, and captions",
    )
    _add_common_path_args(p_plot)
    p_plot.add_argument(
        "--input_dir",
        default=None,
        help="Directory containing collected/statistical artifacts",
    )

    # 5. Report notes
    p_notes = sub.add_parser(
        "report-notes",
        aliases=["notes", "report_notes"],
        help="Generate evidence_notes.md and limitations.md from audited outputs",
    )
    _add_common_path_args(p_notes)
    p_notes.add_argument(
        "--input_dir",
        default=None,
        help="Directory containing collected, statistical, and figure artifacts",
    )

    # 6. Optional explicit frozen-checkpoint evaluation
    p_eval = sub.add_parser(
        "evaluate",
        help=(
            "Optional explicit frozen-model checkpoint evaluation with strict runtime isolation "
            "(never invoked implicitly by other subcommands)"
        ),
    )
    _add_common_path_args(p_eval)
    p_eval.add_argument("--experiment", required=True, help="Experiment ID (A, B, B-continued, C, D, E, F)")
    p_eval.add_argument("--checkpoint", required=True, help="Path to trusted .pth checkpoint")
    p_eval.add_argument("--runtime_dir", default=None, help="Explicit compatible runtime directory")
    p_eval.add_argument("--dataset_root", default=None, help="Dataset root directory")
    p_eval.add_argument("--dataset_kind", choices=["nc", "vegas"], default="nc")
    p_eval.add_argument("--split", choices=["train", "val", "test"], default="test")
    p_eval.add_argument("--seed", type=int, default=None)
    p_eval.add_argument("--base_channels", type=int, default=None)
    p_eval.add_argument("--device", choices=["cpu", "cuda", "tpu"], default="cpu")
    p_eval.add_argument("--tile_size", type=int, default=None)
    p_eval.add_argument("--stride", type=int, default=None)
    p_eval.add_argument("--threshold", type=float, default=None)
    p_eval.add_argument("--num_vis_samples", type=int, default=None)
    p_eval.add_argument("--isolation", choices=["subprocess", "namespace"], default="subprocess")
    p_eval.add_argument("--allow_diagnostic", action="store_true")
    p_eval.add_argument("--allow_lf_normalized_hash", action="store_true")

    return p


def main(argv: Sequence[str] | None = None) -> Any:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cmd = args.command or "all"

    if cmd == "evaluate":
        # Lazy import strictly inside explicit `evaluate` command only.
        import evaluate_checkpoints

        eval_argv: list[str] = []
        if args.config is not None:
            eval_argv.extend(["--config", args.config])
        eval_argv.extend(["--experiment", args.experiment])
        eval_argv.extend(["--checkpoint", args.checkpoint])
        if args.runtime_dir is not None:
            eval_argv.extend(["--runtime_dir", args.runtime_dir])
        if args.dataset_root is not None:
            eval_argv.extend(["--dataset_root", args.dataset_root])
        eval_argv.extend(["--dataset_kind", args.dataset_kind])
        eval_argv.extend(["--split", args.split])
        if args.seed is not None:
            eval_argv.extend(["--seed", str(args.seed)])
        if args.base_channels is not None:
            eval_argv.extend(["--base_channels", str(args.base_channels)])
        eval_argv.extend(["--device", args.device])
        if args.tile_size is not None:
            eval_argv.extend(["--tile_size", str(args.tile_size)])
        if args.stride is not None:
            eval_argv.extend(["--stride", str(args.stride)])
        if args.threshold is not None:
            eval_argv.extend(["--threshold", str(args.threshold)])
        if args.num_vis_samples is not None:
            eval_argv.extend(["--num_vis_samples", str(args.num_vis_samples)])
        eval_argv.extend(["--isolation", args.isolation])
        if args.output_dir is not None:
            eval_argv.extend(["--output_dir", args.output_dir])
        if args.overwrite_analysis:
            eval_argv.append("--overwrite_analysis")
        if args.allow_diagnostic:
            eval_argv.append("--allow_diagnostic")
        if args.allow_lf_normalized_hash:
            eval_argv.append("--allow_lf_normalized_hash")
        return evaluate_checkpoints.main(eval_argv)

    overrides = _apply_common_overrides(args)
    cfg = load_config(args.config, overrides=overrides if overrides["paths"] else None)

    if cmd == "all":
        res = run_all_pipeline(cfg)
        inv = res["collection"]["source_inventory"]
        man = res["figure_manifest"]
        print(
            f"Completed full analysis pipeline in {res['output_dir']}: "
            f"{inv['publication_included_count']}/{inv['total_runs_discovered']} runs included, "
            f"{man['generated_count']} figure(s) generated ({man['skipped_count']} omitted).",
            flush=True,
        )
        return res

    if cmd in {"collect", "inventory"}:
        _guard_output_dir_not_source(cfg)
        bundle = collect_and_write(cfg)
        inv = bundle["source_inventory"]
        print(
            f"Inventory/collection complete in {cfg['paths']['output_dir']}: "
            f"{inv['publication_included_count']}/{inv['total_runs_discovered']} runs included.",
            flush=True,
        )
        return bundle

    if cmd in {"statistics", "stats"}:
        _guard_output_dir_not_source(cfg)
        stats = compute_and_write_statistics(cfg=cfg, input_dir=getattr(args, "input_dir", None))
        ss = stats["statistics_summary"]
        print(
            f"Statistics complete in {cfg['paths']['output_dir']}: "
            f"{ss['publication_included_runs']} included runs, "
            f"{ss['metrics_per_seed_count']} per-seed metric rows.",
            flush=True,
        )
        return stats

    if cmd in {"plots", "figures"}:
        _guard_output_dir_not_source(cfg)
        manifest = generate_figures(cfg=cfg, input_dir=getattr(args, "input_dir", None))
        print(
            f"Figures complete in {cfg['paths']['output_dir']}: "
            f"{manifest['generated_count']} generated, {manifest['skipped_count']} omitted.",
            flush=True,
        )
        return manifest

    if cmd in {"report-notes", "notes", "report_notes"}:
        _guard_output_dir_not_source(cfg)
        notes = generate_report_notes(cfg=cfg, input_dir=getattr(args, "input_dir", None))
        print(
            f"Report notes complete: {notes['evidence_notes_path']}, {notes['limitations_path']}",
            flush=True,
        )
        return notes

    parser.error(f"Unknown command: {cmd}")
    return None


if __name__ == "__main__":
    main()
