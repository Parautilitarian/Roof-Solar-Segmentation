"""Orchestrator CLI for reproducible CPU analysis, figures, evidence notes, and optional evaluation.

Subcommands:
- collect (alias: inventory): audit datasets, discover & deduplicate runs, export normalized CSV/JSON.
- statistics: compute cohort summaries, comparability audits, paired deltas, and spatial block CIs.
- plots: generate report/poster figures (PDF/SVG/300-dpi PNG), source CSVs, manifest, and captions.
- report-notes: synthesize traceable evidence_notes.md and limitations.md for report & poster.
- all: run collect -> statistics -> plots -> report-notes strictly on CPU (never runs inference/training).
- evaluate: explicit standalone wrapper for evaluate_checkpoints.run_evaluation (never auto-invoked).
"""

from __future__ import annotations

import argparse
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any

try:
    from . import analysis_core as core
    from . import collect_results as collector
    from . import compute_statistics as stats_mod
except ImportError:
    import analysis_core as core
    import collect_results as collector
    import compute_statistics as stats_mod


def _to_float(val: Any) -> float | None:
    if val is None or val == "" or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _to_int(val: Any) -> int | None:
    if val is None or val == "" or isinstance(val, bool):
        return None
    try:
        f = float(val)
        if not math.isfinite(f):
            return None
        return int(f)
    except (TypeError, ValueError):
        return None


def _to_bool(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if val is None or val == "":
        return None
    s = str(val).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return None


def _to_json_obj(val: Any, default: Any = None) -> Any:
    if val is None or val == "":
        return default
    if isinstance(val, (list, dict)):
        return val
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            return default
    return default


def _fmt_pct(val: float | None, decimals: int = 2) -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    return f"{val * 100.0:.{decimals}f}%"


def _fmt_pp(val: float | None, decimals: int = 2) -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    return f"{val * 100.0:+.{decimals}f} pp"


def _fmt_num(val: float | None, decimals: int = 4) -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    return f"{val:.{decimals}f}"


def _load_notes_inputs(
    config: dict[str, Any],
    input_dir: Path | None,
    output_dir: Path,
    source_inventory: dict[str, Any] | None = None,
    data_audit: dict[str, Any] | None = None,
    run_audit_rows: list[dict[str, Any]] | None = None,
    metrics_per_seed_rows: list[dict[str, Any]] | None = None,
    per_chip_rows: list[dict[str, Any]] | None = None,
    summary_statistics_rows: list[dict[str, Any]] | None = None,
    paired_deltas_rows: list[dict[str, Any]] | None = None,
    comparability_audit_rows: list[dict[str, Any]] | None = None,
    statistics_summary: dict[str, Any] | None = None,
    figure_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    search_dir = input_dir if input_dir is not None else output_dir

    inv = source_inventory
    da = data_audit
    ra_rows = run_audit_rows
    mps_rows = metrics_per_seed_rows
    pc_rows = per_chip_rows
    sum_rows = summary_statistics_rows
    pd_rows = paired_deltas_rows
    ca_rows = comparability_audit_rows
    stat_sum = statistics_summary
    fig_mf = figure_manifest

    if inv is None and (search_dir / "source_inventory.json").is_file():
        loaded, err = core.safe_read_json(search_dir / "source_inventory.json")
        if err or not isinstance(loaded, dict):
            raise ValueError(f"Failed to parse source_inventory.json in {search_dir}: {err}")
        inv = loaded
    if da is None and (search_dir / "data_audit.json").is_file():
        loaded, err = core.safe_read_json(search_dir / "data_audit.json")
        if err or not isinstance(loaded, dict):
            raise ValueError(f"Failed to parse data_audit.json in {search_dir}: {err}")
        da = loaded
    if ra_rows is None and (search_dir / "run_audit.csv").is_file():
        ra_rows = core.read_csv_rows(search_dir / "run_audit.csv")
    if mps_rows is None and (search_dir / "metrics_per_seed.csv").is_file():
        mps_rows = core.read_csv_rows(search_dir / "metrics_per_seed.csv")
    if pc_rows is None and (search_dir / "per_chip_metrics.csv").is_file():
        pc_rows = core.read_csv_rows(search_dir / "per_chip_metrics.csv")

    if inv is None or da is None:
        if input_dir is not None and inv is None:
            raise FileNotFoundError(f"Missing source_inventory.json in specified input_dir: {search_dir}")
        col = collector.run_collection(config, output_dir=output_dir, write_outputs=False)
        if inv is None:
            inv = col["source_inventory"]
        if da is None:
            da = col["data_audit"]
        if ra_rows is None:
            ra_rows = col["run_audit_rows"]
        if mps_rows is None:
            mps_rows = col["metrics_per_seed_rows"]
        if pc_rows is None:
            pc_rows = col["per_chip_rows"]
    else:
        if ra_rows is None:
            ra_rows = collector._build_run_audit_rows(inv.get("runs") or [])
        if mps_rows is None or pc_rows is None:
            derived_mps, derived_pc = collector._build_metrics_and_per_chip_rows(
                inv.get("canonical_runs") or [], da
            )
            if mps_rows is None:
                mps_rows = derived_mps
            if pc_rows is None:
                pc_rows = derived_pc

    if sum_rows is None and (search_dir / "summary_statistics.csv").is_file():
        sum_rows = core.read_csv_rows(search_dir / "summary_statistics.csv")
    if pd_rows is None and (search_dir / "paired_deltas.csv").is_file():
        pd_rows = core.read_csv_rows(search_dir / "paired_deltas.csv")
    if ca_rows is None and (search_dir / "comparability_audit.csv").is_file():
        ca_rows = core.read_csv_rows(search_dir / "comparability_audit.csv")
    if stat_sum is None and (search_dir / "statistics_summary.json").is_file():
        loaded, err = core.safe_read_json(search_dir / "statistics_summary.json")
        if err or not isinstance(loaded, dict):
            raise ValueError(f"Failed to parse statistics_summary.json in {search_dir}: {err}")
        stat_sum = loaded

    if sum_rows is None or pd_rows is None or ca_rows is None or stat_sum is None:
        st = stats_mod.run_statistics(
            config,
            input_dir=input_dir,
            output_dir=output_dir,
            write_outputs=False,
            source_inventory=inv,
            data_audit=da,
        )
        if sum_rows is None:
            sum_rows = st["summary_statistics_rows"]
        if pd_rows is None:
            pd_rows = st["paired_deltas_rows"]
        if ca_rows is None:
            ca_rows = st["comparability_audit_rows"]
        if stat_sum is None:
            stat_sum = st["statistics_summary"]

    if fig_mf is None and (search_dir / "figure_manifest.json").is_file():
        loaded, err = core.safe_read_json(search_dir / "figure_manifest.json")
        if not err and isinstance(loaded, dict):
            fig_mf = loaded

    return {
        "source_inventory": inv,
        "data_audit": da,
        "run_audit_rows": ra_rows or [],
        "metrics_per_seed_rows": mps_rows or [],
        "per_chip_rows": pc_rows or [],
        "summary_rows": sum_rows or [],
        "paired_rows": pd_rows or [],
        "comparability_rows": ca_rows or [],
        "statistics_summary": stat_sum or {},
        "figure_manifest": fig_mf,
    }


def _figure_ref_tag(fig_mf: dict[str, Any] | None, fig_id: str) -> str:
    if not isinstance(fig_mf, dict):
        return f"`{fig_id}` (figure_manifest.json not yet generated)"
    for entry in fig_mf.get("figures") or []:
        if entry.get("figure_id") == fig_id:
            if entry.get("status") == "generated":
                return f"`{fig_id}` (generated; CSV: `{entry.get('source_csv')}`)"
            return f"`{fig_id}` (omitted: `{entry.get('omitted_reason')}`)"
    return f"`{fig_id}` (not listed in manifest)"


def _summarize_cohort_table_lines(
    summary_rows: list[dict[str, Any]],
    cohort: str,
    metric: str = "building_iou",
) -> list[str]:
    rows = [
        r
        for r in summary_rows
        if r.get("cohort") == cohort and r.get("metric") == metric
    ]
    rows.sort(
        key=lambda r: (
            core.EXPERIMENTS_ORDER.index(str(r.get("experiment")))
            if str(r.get("experiment")) in core.EXPERIMENTS_ORDER
            else 999,
            str(r.get("protocol") or ""),
        )
    )
    if not rows:
        return [f"_No verified eligible `{metric}` results available for cohort `{cohort}`._"]

    lines = [
        "| Experiment | Protocol | n | Mean | Sample SD (ddof=1) | Min | Max | Available Seeds | Missing Seeds | Notes |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        n_val = _to_int(r.get("n")) or 0
        mean_v = _to_float(r.get("mean"))
        sd_v = _to_float(r.get("sd_sample_ddof1"))
        min_v = _to_float(r.get("min"))
        max_v = _to_float(r.get("max"))
        avail = _to_json_obj(r.get("available_seeds"), r.get("available_seeds"))
        miss = _to_json_obj(r.get("missing_seeds"), r.get("missing_seeds"))
        sd_str = _fmt_num(sd_v) + f" ({_fmt_pct(sd_v)})" if (sd_v is not None and n_val >= 2) else "N/A (n<2)"
        note = str(r.get("reference_note") or "")
        if str(r.get("cohort_compatible")).lower() == "false":
            note = f"INCOMPATIBLE: {r.get('cohort_compatibility_issues')}; {note}".strip("; ")
        lines.append(
            f"| {r.get('experiment')} | {r.get('protocol')} | {n_val} | "
            f"{_fmt_num(mean_v)} ({_fmt_pct(mean_v)}) | {sd_str} | "
            f"{_fmt_num(min_v)} | { _fmt_num(max_v)} | {avail} | {miss} | {note or '-'} |"
        )
    return lines


def _summarize_paired_table_lines(
    paired_rows: list[dict[str, Any]],
    cohort: str,
    metric: str = "building_iou",
) -> list[str]:
    rows = [
        r
        for r in paired_rows
        if r.get("row_type") == "summary"
        and r.get("cohort") == cohort
        and r.get("metric") == metric
    ]
    if not rows:
        return [f"_No paired comparison summary rows recorded for cohort `{cohort}`._"]

    lines = [
        "| Comparison | LHS / RHS Protocols | Eligibility | Compute-Controlled | n_pairs | Mean Delta | Sample SD (ddof=1) | Paired Seeds | Excluded/Unmatched Seeds |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        n_p = _to_int(r.get("n_pairs")) or 0
        md = _to_float(r.get("mean_delta"))
        sdd = _to_float(r.get("sd_sample_delta_ddof1"))
        p_seeds = _to_json_obj(r.get("paired_seeds"), r.get("paired_seeds"))
        ex_seeds = _to_json_obj(r.get("excluded_or_unmatched_seeds"), r.get("excluded_or_unmatched_seeds"))
        sd_str = f"{_fmt_num(sdd)} ({_fmt_pp(sdd)})" if (sdd is not None and n_p >= 2) else "N/A (n<2)"
        md_str = f"{_fmt_num(md)} ({_fmt_pp(md)})" if md is not None else "N/A"
        lines.append(
            f"| {r.get('comparison')} | {r.get('lhs_protocol')} vs {r.get('rhs_protocol')} | "
            f"{r.get('eligibility')} | {r.get('compute_controlled')} | {n_p} | "
            f"{md_str} | {sd_str} | {p_seeds} | {ex_seeds} |"
        )
    return lines


def build_evidence_notes_markdown(
    config: dict[str, Any],
    bundle: dict[str, Any],
) -> str:
    inv = bundle["source_inventory"]
    da = bundle["data_audit"]
    ra_rows = bundle["run_audit_rows"]
    mps_rows = bundle["metrics_per_seed_rows"]
    pc_rows = bundle["per_chip_rows"]
    sum_rows = bundle["summary_rows"]
    pd_rows = bundle["paired_rows"]
    ca_rows = bundle["comparability_rows"]
    stat_sum = bundle["statistics_summary"]
    fig_mf = bundle["figure_manifest"]

    canonical = inv.get("canonical_runs") or []
    inv_status = inv.get("status", "unknown")
    expected_seeds = [int(s) for s in ((config.get("collection") or {}).get("expected_seeds") or [42, 43, 44])]
    verified_exps = sorted(
        {str(r.get("experiment")) for r in canonical if r.get("experiment")},
        key=lambda e: core.EXPERIMENTS_ORDER.index(e) if e in core.EXPERIMENTS_ORDER else 999,
    )
    no_runs = len(canonical) == 0

    vegas = da.get("vegas") or {}
    nc = da.get("nc") or {}
    semi = da.get("semi_splits") or {}
    avail = inv.get("availability_matrix") or {}
    lineage = inv.get("lineage_audit") or {}

    lines: list[str] = [
        "# Evidence Notes for Academic Project Report and Poster",
        "",
        f"- **Generated UTC:** `{core.utc_now_iso()}`",
        f"- **Collection Status:** `{inv_status}` (`raw_records={inv.get('raw_record_count', 0)}`, "
        f"`deduplicated={inv.get('deduplicated_record_count', 0)}`, `canonical_eligible={len(canonical)}`)",
        f"- **Statistics Status:** `{stat_sum.get('status', 'unknown')}` "
        f"(`summary_rows={len(sum_rows)}`, `comparability_rows={len(ca_rows)}`, `paired_delta_rows={len(pd_rows)}`)",
        f"- **Verified Eligible Experiments:** `{verified_exps if verified_exps else 'None'}`",
        f"- **Primary Metric:** Pooled Building IoU = `TP / (TP + FP + FN)` (ignore index `255`).",
        "- **Traceability Sources:** `source_inventory.json`, `data_audit.json`, `run_audit.csv`, "
        "`metrics_per_seed.csv`, `summary_statistics.csv`, `paired_deltas.csv`, `comparability_audit.csv`, "
        "`statistics_summary.json`, `figure_manifest.json`, `captions.md`"
        + (", `per_chip_metrics.csv`" if pc_rows else "")
        + ".",
        "",
    ]

    if no_runs:
        lines.extend(
            [
                "> **NO VERIFIED FORMAL RUNS COLLECTED:** No publication-eligible formal experiment results "
                "were found in the configured `result_roots`. All performance statements below use conditional or "
                "missing-evidence language. Do not report planned comparisons or diagnostic smoke runs as completed accuracy results.",
                "",
            ]
        )

    # 1. Data & Run Availability Audit
    lines.extend(
        [
            "## 1. Data & Experiment Availability Audit",
            "",
            f"Reference artifacts: `data_audit.json`, `source_inventory.json`, `run_audit.csv`, {_figure_ref_tag(fig_mf, 'fig_02_data_splits')}.",
            "",
        ]
    )

    if vegas.get("exists"):
        vc = vegas.get("on_disk_image_counts") or {}
        vm = vegas.get("on_disk_mmseg_mask_counts") or {}
        vcomp = vegas.get("mmseg_mask_completeness") or {}
        lines.append(
            f"- **SpaceNet Vegas (`{vegas.get('root')}`):** On-disk RGB PNGs train/val/test = "
            f"`{vc.get('train', 0)}/{vc.get('val', 0)}/{vc.get('test', 0)}`; "
            f"`masks_mmseg` (0/1) counts = `{vm.get('train', 0)}/{vm.get('val', 0)}/{vm.get('test', 0)}` "
            f"(completeness: `{vcomp}`); `split.csv` valid = `{vegas.get('split_csv_valid')}`, "
            f"blocks disjoint = `{vegas.get('block_disjoint_across_splits')}`, "
            f"`spatial_buffer_verified={vegas.get('spatial_buffer_verified')}`."
        )
    else:
        lines.append("- **SpaceNet Vegas:** Dataset root not configured or missing on disk (`vegas.exists=false`); split counts remain unverified locally (planned development subset: ~120 images, 91/20/9).")

    if nc.get("exists"):
        ncc = nc.get("on_disk_image_counts") or {}
        ncm = nc.get("on_disk_mmseg_mask_counts") or {}
        ncomp = nc.get("mmseg_mask_completeness") or {}
        lines.append(
            f"- **North Carolina (`{nc.get('root')}`):** On-disk RGB PNGs Raleigh(train)/Durham(val)/Charlotte(test) = "
            f"`{ncc.get('train', 0)}/{ncc.get('val', 0)}/{ncc.get('test', 0)}`; "
            f"`masks_mmseg` counts = `{ncm.get('train', 0)}/{ncm.get('val', 0)}/{ncm.get('test', 0)}` "
            f"(completeness: `{ncomp}`); `split.csv` valid = `{nc.get('split_csv_valid')}`, "
            f"blocks disjoint = `{nc.get('block_disjoint_across_splits')}`, "
            f"`spatial_buffer_verified={nc.get('spatial_buffer_verified')}`."
        )
    else:
        lines.append("- **North Carolina:** Dataset root not configured or missing on disk (`nc.exists=false`); city split counts (Raleigh/Durham/Charlotte) and Charlotte reference-mask availability remain unverified locally.")

    if semi.get("exists"):
        lines.append(
            f"- **Semi-Supervised L/U Manifest (`{semi.get('path')}`):** `valid={semi.get('valid')}`, "
            f"`l_ratio={semi.get('l_ratio')}`, `sha256={semi.get('sha256')}`, "
            f"seed counts = `{ {k: (v.get('labeled_count'), v.get('unlabeled_count')) for k, v in (semi.get('seeds') or {}).items()} }`."
        )
    else:
        lines.append("- **Semi-Supervised L/U Manifest:** `semi_splits.json` missing or unconfigured.")

    lines.extend(
        [
            "",
            "### Experiment-by-Seed Availability Matrix",
            "",
            "| Experiment | " + " | ".join(f"Seed {s}" for s in expected_seeds) + " |",
            "| --- | " + " | ".join("---" for _ in expected_seeds) + " |",
        ]
    )
    for exp in core.EXPERIMENTS_ORDER:
        erow = avail.get(exp) or {}
        cells = []
        for s in expected_seeds:
            cell = erow.get(str(s)) or {"status": "missing"}
            st = cell.get("status", "missing")
            if st == "eligible":
                cohs = ",".join(cell.get("cohorts_available") or [])
                cells.append(f"eligible ({cohs or 'no_evals'})")
            elif st == "excluded":
                rs = ",".join(cell.get("exclusion_reasons") or [])
                cells.append(f"excluded ({rs})")
            else:
                cells.append("missing")
        lines.append(f"| {exp} | " + " | ".join(cells) + " |")

    excluded_rows = [r for r in ra_rows if str(r.get("publication_eligible")).lower() != "true"]
    if excluded_rows:
        lines.extend(["", "### Excluded / Non-Publication Runs (Audited in `run_audit.csv`)", ""])
        for er in excluded_rows:
            lines.append(
                f"- `{er.get('run_id')}` (exp=`{er.get('experiment')}`, seed=`{er.get('seed')}`, "
                f"mode=`{er.get('mode')}`, stage=`{er.get('stage')}`): excluded due to "
                f"`{er.get('exclusion_reasons')}` (dir: `{er.get('run_dir')}`)."
            )

    dup_audit = inv.get("duplicate_audit") or []
    cross_conflicts = inv.get("cross_source_merge_conflicts") or []
    if dup_audit or cross_conflicts:
        lines.extend(["", "### Deduplication & Conflict Audit", ""])
        for da_item in dup_audit:
            lines.append(
                f"- Duplicate group `{da_item.get('dedup_key')}` (count={da_item.get('count')}): "
                f"`{da_item.get('resolution')}` (conflicts={da_item.get('conflict_reasons')})."
            )
        for cc in cross_conflicts:
            lines.append(
                f"- Cross-source conflict for `{cc.get('experiment')}` seed `{cc.get('seed')}`: "
                f"`{cc.get('conflict_type')}` -> `{cc.get('resolution')}`."
            )

    # 2. Report Section Support
    lines.extend(
        [
            "",
            "## 2. Support for Academic Project Report",
            "",
            "### 2.1 Introduction",
            "",
            f"- **Research Questions ({_figure_ref_tag(fig_mf, 'fig_01_experimental_design')}):** "
            "(1) Whether Mean Teacher semi-supervised learning (`B`) outperforms 20%-labeled supervised training (`A`) "
            "on SpaceNet Vegas; (2) whether SimCLR self-supervised pretraining (`C`, `D`) further improves few-shot "
            "or semi-supervised segmentation; (3) how Vegas-trained models (`A`–`E`, `B-continued`) generalize directly "
            "to unseen North Carolina (NC) regions under Protocol 1; and (4) whether unsupervised domain adaptation (`F`) "
            "using unlabeled NC Raleigh imagery improves held-out NC Charlotte segmentation compared with direct transfer (`B`) "
            "and compute-controlled continuation (`B-continued`).",
            "- **Scope Boundary:** Reference masks are derived from building footprints as proxy labels for roof areas; "
            "the pipeline does not detect solar panels or validate exact roof geometry or solar generation capacity.",
            "- **Literature Citation Policy:** No external literature citations are synthesized by this automated analysis; "
            "add verified bibliography entries manually where appropriate.",
            "",
            "### 2.2 Methods",
            "",
            f"- **Architecture & Training Stack ({_figure_ref_tag(fig_mf, 'fig_01_experimental_design')}):** "
            "Native MMSegmentation `1.2.2` `EncoderDecoder` with `UNet` backbone (`base_channels=64`, 5 encoder stages, "
            "`InterpConv` upsampling, single-process `BN` replacing `SyncBN`) + main `FCNHead` + `0.4`-weighted auxiliary "
            "`FCNHead` (`common/unet_model.py::UNetWithFCNHead`), paired with custom PyTorch/XLA training loops (not MMEngine Runner).",
            "- **Unified SGD Optimizer Specification (2026-12-03 update):** All segmentation stages (`A`–`F`, `B-continued`) "
            "and SimCLR pretraining (`C`) use `torch.optim.SGD` (`lr=0.001`, `momentum=0.0`, `dampening=0.0`, "
            "`weight_decay=0.0001`, `nesterov=False`, `foreach=False`) with per-step polynomial decay "
            "`lr(step) = lr0 * (1 - (step - 1) / max_iters)^0.9`, no warmup, `512x512` crops, `batch_size=4` per branch, "
            "`max_iters=4000`, and `val_interval=200`. When starting `C` finetuning, `D`, `F`, or `B-continued` from "
            "pretraining or `B` weights, only model weights are transferred and a fresh SGD optimizer and reset schedule are created.",
            "- **Mean Teacher & SimCLR Design:** In `B`, `B-continued`, `D`, and `F`, only the Student uses SGD while the Teacher "
            "is updated in `eval()` mode via EMA (`ema_decay=0.99`) on floating-point parameters/buffers and direct copy on integer "
            "buffers. Unlabeled consistency applies confidence thresholding (`conf_thresh=0.95`) intersected with non-padding "
            "`valid_mask`, linear ramp-up (`rampup_iters=1000`, `unsup_weight=1.0`), and static zero-valid-pixel guarding. "
            "In `C`/`D`, SimCLR pretrains only the native UNet encoder (`2000` iters) on unlabeled Vegas train images (`L+U`), "
            "and its NT-Xent contrastive loss (`pretrain/pretrain_history.jsonl`) is audited separately from segmentation loss.",
            "- **Geographic Splits & Evaluation Protocols:** Fixed Vegas geographic `train/val/test` splits (`data_audit.json`, "
            f"{_figure_ref_tag(fig_mf, 'fig_02_data_splits')}) and fixed per-seed 20% `L` / 80% `U` partitions (`semi_splits.json`) "
            "are preserved. Original `0/255` masks are converted to `0/1` (`masks_mmseg/`), reserving `255` for ignore/padding. "
            "Protocol 1 (`A`, `B`, `B-continued`, `C`, `D`, `E`) uses no NC imagery during training and selects checkpoints on Vegas `val`. "
            "Protocol 2 (`F`) uses unlabeled NC Raleigh (`images/train`) for adaptation while still selecting checkpoints on Vegas `val`; "
            "if Durham (`images/val`) labels are used for selection, it is isolated as Protocol 2b (`Target-Validation Durham Selection`). "
            "NC Charlotte (`images/test`) is reserved strictly for final held-out evaluation.",
            "- **Statistical & Fairness Protocol:** Primary metric is pooled building IoU = `TP/(TP+FP+FN)`; secondary metrics are "
            "pooled Dice/F1, precision, recall, and mIoU (`common/datasets_and_eval.py::evaluate_segmentation`, returning `0.0` on "
            "zero denominator, whereas `exp_F_nc_uda.py` per-chip breakdown returns `1.0` when `tp+fp+fn==0`). Within each compatible "
            "cohort, across-seed mean and sample SD (`ddof=1`, omitted when `n=1`) are reported. Paired deltas are computed only for "
            "eligible seed/manifest/inference-matched pairs (`comparability_audit.csv`, `paired_deltas.csv`). Optional spatial block "
            "bootstrap CIs resample whole `split.csv` blocks (never pixels or chip-level fallbacks) and require `>=2` blocks.",
            "",
            "### 2.3 Results",
            "",
            f"#### SpaceNet Vegas Validation & Held-Out Test (`summary_statistics.csv`, {_figure_ref_tag(fig_mf, 'fig_03_vegas_val_and_test')})",
            "",
        ]
    )
    lines.extend(_summarize_cohort_table_lines(sum_rows, "vegas_val", "building_iou"))
    lines.append("")
    lines.extend(_summarize_cohort_table_lines(sum_rows, "vegas_test", "building_iou"))

    lines.extend(
        [
            "",
            f"#### North Carolina Charlotte Held-Out Evaluation (`summary_statistics.csv`, {_figure_ref_tag(fig_mf, 'fig_04_nc_charlotte')})",
            "",
        ]
    )
    lines.extend(_summarize_cohort_table_lines(sum_rows, "nc_charlotte", "building_iou"))
    durham_sum = [r for r in sum_rows if r.get("cohort") == "nc_durham" and r.get("metric") == "building_iou"]
    if durham_sum:
        lines.extend(["", "##### NC Durham Target-Validation Cohort (Reported Separately)", ""])
        lines.extend(_summarize_cohort_table_lines(sum_rows, "nc_durham", "building_iou"))

    lines.extend(
        [
            "",
            f"#### Paired Effects & Compute-Controlled Adaptation Audit (`paired_deltas.csv`, `comparability_audit.csv`, "
            f"{_figure_ref_tag(fig_mf, 'fig_05_paired_deltas')}, {_figure_ref_tag(fig_mf, 'fig_06_b_bcontinued_f_fairness')})",
            "",
            "##### SpaceNet Vegas Val Paired Comparisons",
            "",
        ]
    )
    lines.extend(_summarize_paired_table_lines(pd_rows, "vegas_val", "building_iou"))
    lines.extend(["", "##### NC Charlotte Held-Out Paired Comparisons", ""])
    lines.extend(_summarize_paired_table_lines(pd_rows, "nc_charlotte", "building_iou"))

    lines.extend(["", "##### Lineage & Compute-Control Verification (`source_inventory.json::lineage_audit`)", ""])
    cd_lin = lineage.get("simclr_C_D") or {}
    bf_lin = lineage.get("adaptation_B_Bcontinued_F") or {}
    for seed in expected_seeds:
        skey = str(seed)
        cd_s = cd_lin.get(skey) or {}
        bf_s = bf_lin.get(skey) or {}
        lines.append(
            f"- **Seed {seed}:** C/D SimCLR encoder sharing = `{cd_s.get('status', 'incomplete_pair')}`; "
            f"B/B-continued/F checkpoint lineage = `{bf_s.get('status', 'incomplete_trio')}`."
        )

    lines.extend(
        [
            "",
            "#### Training Curves, Pseudo-Labels, Per-Chip Breakdown, Runtime & Qualitative Panels",
            "",
            f"- **Training & Validation Curves:** {_figure_ref_tag(fig_mf, 'fig_07_training_curves')}.",
            f"- **Mean Teacher Pseudo-Label Diagnostics:** {_figure_ref_tag(fig_mf, 'fig_08_pseudo_label_diagnostics')}.",
            f"- **Per-Chip IoU Distributions vs Pooled IoU:** {_figure_ref_tag(fig_mf, 'fig_09_per_chip_distributions')} "
            f"(`per_chip_rows={len(pc_rows)}`; macro per-chip mean IoU is diagnostic only and never replaces pooled IoU).",
            f"- **Measured Runtime Logs:** {_figure_ref_tag(fig_mf, 'fig_10_runtime_summary')} "
            "(wall-clock time is never estimated from iteration counts).",
            f"- **Qualitative NC Comparisons:** {_figure_ref_tag(fig_mf, 'fig_11_qualitative_nc_panels')} and "
            f"post-hoc failure examples {_figure_ref_tag(fig_mf, 'fig_12_posthoc_failure_cases')}.",
            "",
            "### 2.4 Discussion",
            "",
        ]
    )
    if no_runs:
        lines.extend(
            [
                "- Because no formal runs have been collected and verified yet, no empirical claims can be made regarding "
                "whether semi-supervised learning (`B` vs `A`), SimCLR pretraining (`C` vs `A`, `D` vs `B`/`C`), or "
                "NC Raleigh domain adaptation (`F` vs `B`/`B-continued`) improves segmentation accuracy.",
                "- Once formal multi-seed runs (`42, 43, 44`) complete and pass audit, interpret `F - B` cautiously as "
                "combined adaptation plus extra training iterations, and rely on eligible `F - B-continued` pairs to "
                "isolate the effect of unlabeled NC Raleigh data under matched compute.",
            ]
        )
    else:
        lines.extend(
            [
                "- Interpret cross-domain differences alongside `comparability_audit.csv`, `paired_deltas.csv`, and "
                "qualitative NC panels (`fig_11_qualitative_nc_panels`, `fig_12_posthoc_failure_cases`).",
                "- Even where `n=3` seeds are available, do not infer statistical significance from small seed counts or "
                "overlapping error bars; distinguish across-seed training variance (`summary_statistics.csv`) from within-seed "
                "spatial block sampling uncertainty (`statistics_summary.json::spatial_block_bootstrap`).",
                "- Experiment `E` (100% Vegas labeled) serves strictly as a fully labeled reference under the same budget, "
                "not a guaranteed performance upper bound.",
            ]
        )
    lines.append(
        "- **Optimizer Anomaly Status:** Negative AdamW second-moment values and NaN parameters were previously observed "
        "in the TPU environment, while the experiment owner reported the issue did not recur in SGD tests; the root cause "
        "remains unconfirmed and must not be claimed as proven gradient explosion or a confirmed XLA compiler defect."
    )

    # 3. Poster Section Support
    lines.extend(
        [
            "",
            "## 3. Support for Academic Poster",
            "",
            "### 3.1 Motivation",
            "- Pixel-wise building footprint segmentation in new cities (North Carolina) is bottlenecked by scarce labels and geographic/imaging domain shift when training solely on SpaceNet Vegas.",
            "- We evaluate whether limited-label Vegas supervision (20% L) can be enhanced via Mean Teacher semi-supervised learning (`B`), SimCLR pretraining (`C`, `D`), and unlabeled NC Raleigh domain adaptation (`F`) compared against a compute-matched control (`B-continued`) and a 100%-Vegas reference (`E`).",
            "",
            "### 3.2 Methods",
            f"- **Design & Data:** {_figure_ref_tag(fig_mf, 'fig_01_experimental_design')}, {_figure_ref_tag(fig_mf, 'fig_02_data_splits')}.",
            "- Native MMSeg 1.2.2 U-Net + FCNHead (`0.4` aux head), unified `SGD(lr=0.001, momentum=0, wd=1e-4)` with polynomial decay, Vegas `val` checkpoint selection, and full-image sliding-window evaluation (`512`, stride `256`).",
            "",
            "### 3.3 Results",
            f"- **Primary Poster Figures:** {_figure_ref_tag(fig_mf, 'fig_04_nc_charlotte')}, {_figure_ref_tag(fig_mf, 'fig_05_paired_deltas')}, {_figure_ref_tag(fig_mf, 'fig_06_b_bcontinued_f_fairness')}.",
            (
                "- **Current Status:** Pending formal run collection (`no_runs_collected` / `excluded_runs_only`); display only the planned design and verified data manifest counts until formal runs are audited."
                if no_runs
                else f"- **Current Status:** `{len(canonical)}` canonical eligible formal runs across `{verified_exps}`; cite exact `n`, sample SD (`ddof=1` for `n>=2`), and pair eligibility from `summary_statistics.csv` and `paired_deltas.csv`."
            ),
            "",
            "### 3.4 Limitations",
            "- See `limitations.md` for full mandatory disclosures: building footprints as roof proxy labels (no solar panel detection or validated roof area/solar capacity), percentile-stretch normalization leakage on pre-generated PNGs, unverified spatial distance buffers, small ~120-image subset / 3-seed power, cross-domain shift, and unconfirmed AdamW/TPU NaN root cause.",
            "",
            "## 4. Figure Manifest Index",
            "",
        ]
    )

    if isinstance(fig_mf, dict) and fig_mf.get("figures"):
        lines.extend(
            [
                "| Figure ID | Status | Poster Subset | Source CSV | Reason / Missing Evidence |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for fe in fig_mf["figures"]:
            lines.append(
                f"| `{fe.get('figure_id')}` | `{fe.get('status')}` | `{fe.get('in_poster_subset')}` | "
                f"`{fe.get('source_csv') or '-'}` | {fe.get('omitted_reason') or fe.get('missing_evidence') or '-'} |"
            )
    else:
        lines.append("_Figure manifest not yet generated; run `plots` or `all` subcommand to produce `figure_manifest.json` and `captions.md`._")

    lines.append("")
    return "\n".join(lines)


def build_limitations_markdown(
    config: dict[str, Any],
    bundle: dict[str, Any],
) -> str:
    inv = bundle["source_inventory"]
    da = bundle["data_audit"]
    stat_sum = bundle["statistics_summary"]
    vegas = da.get("vegas") or {}
    nc = da.get("nc") or {}
    canonical = inv.get("canonical_runs") or []
    all_runs = inv.get("runs") or []

    v_coord = vegas.get("coordinate_columns") or []
    n_coord = nc.get("coordinate_columns") or []

    lines: list[str] = [
        "# Limitations, Disclosures, and Verification Boundaries",
        "",
        f"- **Generated UTC:** `{core.utc_now_iso()}`",
        f"- **Collection Status:** `{inv.get('status', 'unknown')}` (`canonical_eligible={len(canonical)}`, `total_discovered={len(all_runs)}`)",
        "",
        "## 1. Mandatory Scientific & Data Disclosures",
        "",
        f"1. **Building Footprints as Roof Proxies (No Solar Validation):** {core.MANDATORY_DISCLOSURES['proxy_labels']}",
        f"2. **Percentile-Stretching Normalization Leakage:** {core.MANDATORY_DISCLOSURES['percentile_stretching']} "
        f"(Vegas `stats.json` present on disk: `{bool((da.get('vegas_stats_json') or {}).get('present'))}`).",
        f"3. **Unverified Spatial Separation Buffers:** {core.MANDATORY_DISCLOSURES['spatial_buffers']} "
        f"(Observed local audit: Vegas `spatial_buffer_verified={vegas.get('spatial_buffer_verified')}`, "
        f"`coordinate_columns={v_coord}`; NC `spatial_buffer_verified={nc.get('spatial_buffer_verified')}`, "
        f"`coordinate_columns={n_coord}`).",
        f"4. **Small Development Subset & Seed Count:** {core.MANDATORY_DISCLOSURES['subset_scale']}",
        f"5. **Cross-Domain & Annotation Shift:** {core.MANDATORY_DISCLOSURES['domain_and_annotation_shift']}",
        f"6. **Optimizer Anomaly Root Cause Unconfirmed:** {core.MANDATORY_DISCLOSURES['optimizer_anomaly_status']}",
        f"7. **Reference Group E Interpretation:** {core.MANDATORY_DISCLOSURES['reference_group_e']}",
        "",
        "## 2. Protocol, Statistical, and Compute-Control Boundaries",
        "",
        "- **F - B vs F - B-continued:** `F - B` confounds NC domain adaptation with additional Mean Teacher iterations beyond `B`. "
        "Only an eligible `F - B-continued` pair sharing the exact Experiment `B` `best_model.pth` SHA-256, reset SGD optimizer, "
        "matching extra iterations/batch sizes/crops/EMA/ramp-up/thresholds, and Vegas `val` selection supports a compute-controlled "
        "adaptation claim.",
        "- **Zero-Denominator & Pooled vs Macro Policy:** Primary metrics use pooled pixel sums `TP/(TP+FP+FN)` where "
        "`common/datasets_and_eval.py::evaluate_segmentation` returns `0.0` on a zero denominator, whereas `exp_F_nc_uda.py`'s per-chip "
        "breakdown assigns `1.0` when `tp+fp+fn==0`. Average per-chip IoU is diagnostic only and never substituted for pooled IoU.",
        "- **Statistical Significance & Uncertainty:** Sample SD (`ddof=1`) is omitted when `n=1`. Spatial block bootstrap CIs "
        "(when `per_chip` pixel counts and `>=2` `split.csv` spatial blocks are available) measure within-seed spatial block sampling "
        "uncertainty, which is distinct from across-seed random initialization/sampling variance. Statistical significance must not be "
        "inferred from `<=3` seeds or overlapping error bars.",
        "- **Runtime Accounting:** Equal iteration counts do not imply equal wall-clock time or XLA compilation overhead; wall-clock "
        "runtime is reported only when measured logs exist and is never estimated.",
        "",
        "## 3. Current Audit & Execution Gaps",
        "",
    ]

    if not canonical:
        lines.append(
            "- **No Eligible Formal Runs:** `source_inventory.json` contains zero publication-eligible formal runs; "
            "quantitative performance tables and accuracy claims remain unverified."
        )
    else:
        missing_exps = [
            exp
            for exp, seeds_map in (inv.get("availability_matrix") or {}).items()
            if not any(cell.get("status") == "eligible" for cell in seeds_map.values())
        ]
        if missing_exps:
            lines.append(f"- **Missing Experiments:** No eligible formal runs found for `{missing_exps}`.")

    if not vegas.get("exists"):
        lines.append("- **Vegas Data Audit Incomplete:** Configured `vegas_root` was missing or null during this analysis run.")
    if not nc.get("exists"):
        lines.append("- **NC Data Audit Incomplete:** Configured `nc_root` was missing or null during this analysis run.")
    else:
        nc_test_comp = (nc.get("mmseg_mask_completeness") or {}).get("test")
        if nc_test_comp and nc_test_comp != "complete":
            lines.append(f"- **NC Charlotte Reference Masks Status:** `masks_mmseg/test` completeness is `{nc_test_comp}`.")

    anomalies = stat_sum.get("anomalies") or []
    if anomalies:
        lines.append(f"- **Statistical/Consistency Anomalies Logged ({len(anomalies)}):** Inspect `statistics_summary.json::anomalies`.")

    lines.extend(
        [
            "- **CPU Analysis Separation:** This analysis pipeline inspects saved outputs on CPU without running PyTorch/XLA "
            "training or modifying training scripts. Optional checkpoint inference is isolated in `evaluate_checkpoints.py` and "
            "requires explicit compatible per-experiment runtime directories.",
            "",
        ]
    )
    return "\n".join(lines)


def run_report_notes(
    config: dict[str, Any],
    input_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    overwrite: bool | None = None,
    write_outputs: bool = True,
    source_inventory: dict[str, Any] | None = None,
    data_audit: dict[str, Any] | None = None,
    run_audit_rows: list[dict[str, Any]] | None = None,
    metrics_per_seed_rows: list[dict[str, Any]] | None = None,
    per_chip_rows: list[dict[str, Any]] | None = None,
    summary_statistics_rows: list[dict[str, Any]] | None = None,
    paired_deltas_rows: list[dict[str, Any]] | None = None,
    comparability_audit_rows: list[dict[str, Any]] | None = None,
    statistics_summary: dict[str, Any] | None = None,
    figure_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate evidence_notes.md and limitations.md traceable to collected & statistical outputs."""
    cfg = deepcopy(config)
    out_path = core.resolve_optional_path(output_dir if output_dir is not None else cfg.get("output_dir"))
    if out_path is None:
        out_path = Path("./analysis_outputs").resolve()
    in_path = core.resolve_optional_path(input_dir)
    ow = bool(cfg.get("overwrite_output", False) if overwrite is None else overwrite)

    if write_outputs:
        out_path = core.guard_output_dir(out_path, cfg, overwrite=ow, stage="report-notes")

    bundle = _load_notes_inputs(
        cfg,
        in_path,
        out_path,
        source_inventory=source_inventory,
        data_audit=data_audit,
        run_audit_rows=run_audit_rows,
        metrics_per_seed_rows=metrics_per_seed_rows,
        per_chip_rows=per_chip_rows,
        summary_statistics_rows=summary_statistics_rows,
        paired_deltas_rows=paired_deltas_rows,
        comparability_audit_rows=comparability_audit_rows,
        statistics_summary=statistics_summary,
        figure_manifest=figure_manifest,
    )

    evidence_md = build_evidence_notes_markdown(cfg, bundle)
    limitations_md = build_limitations_markdown(cfg, bundle)

    written_files: list[str] = []
    if write_outputs:
        ev_path = out_path / "evidence_notes.md"
        lim_path = out_path / "limitations.md"
        ev_tmp = ev_path.with_name(ev_path.name + ".tmp")
        lim_tmp = lim_path.with_name(lim_path.name + ".tmp")
        ev_tmp.write_text(evidence_md, encoding="utf-8")
        lim_tmp.write_text(limitations_md, encoding="utf-8")
        import os

        os.replace(ev_tmp, ev_path)
        os.replace(lim_tmp, lim_path)
        written_files.extend([str(ev_path), str(lim_path)])

    return {
        "output_dir": str(out_path),
        "evidence_notes_markdown": evidence_md,
        "limitations_markdown": limitations_md,
        "written_files": written_files,
    }


def run_all(
    config: dict[str, Any],
    output_dir: str | Path | None = None,
    overwrite: bool | None = None,
    bootstrap_iters: int | None = None,
    bootstrap_seed: int | None = None,
    formats: list[str] | None = None,
    png_dpi: int | None = None,
) -> dict[str, Any]:
    """Run CPU-only collect -> statistics -> plots -> report-notes pipeline.

    Never invokes checkpoint inference or training.
    """
    cfg = deepcopy(config)
    out_path = core.resolve_optional_path(output_dir if output_dir is not None else cfg.get("output_dir"))
    if out_path is None:
        out_path = Path("./analysis_outputs").resolve()
    ow = bool(cfg.get("overwrite_output", False) if overwrite is None else overwrite)

    # Pre-check all stage markers so `all` fails cleanly before partial writes if overwrite=False.
    for stg in ("all", "collect", "statistics", "plots", "report-notes"):
        core.guard_output_dir(out_path, cfg, overwrite=ow, stage=stg)

    col_res = collector.run_collection(cfg, output_dir=out_path, overwrite=ow, write_outputs=True)
    stat_res = stats_mod.run_statistics(
        cfg,
        output_dir=out_path,
        overwrite=ow,
        write_outputs=True,
        bootstrap_iters=bootstrap_iters,
        bootstrap_seed=bootstrap_seed,
        source_inventory=col_res["source_inventory"],
        data_audit=col_res["data_audit"],
    )

    try:
        from . import make_figures as plotter
    except ImportError:
        import make_figures as plotter

    plot_res = plotter.run_plotting(
        cfg,
        output_dir=out_path,
        overwrite=ow,
        write_outputs=True,
        formats=formats,
        png_dpi=png_dpi,
        source_inventory=col_res["source_inventory"],
        data_audit=col_res["data_audit"],
        summary_statistics_rows=stat_res["summary_statistics_rows"],
        paired_deltas_rows=stat_res["paired_deltas_rows"],
        comparability_audit_rows=stat_res["comparability_audit_rows"],
        per_chip_rows=col_res["per_chip_rows"],
        metrics_per_seed_rows=col_res["metrics_per_seed_rows"],
    )
    notes_res = run_report_notes(
        cfg,
        output_dir=out_path,
        overwrite=ow,
        write_outputs=True,
        source_inventory=col_res["source_inventory"],
        data_audit=col_res["data_audit"],
        run_audit_rows=col_res["run_audit_rows"],
        metrics_per_seed_rows=col_res["metrics_per_seed_rows"],
        per_chip_rows=col_res["per_chip_rows"],
        summary_statistics_rows=stat_res["summary_statistics_rows"],
        paired_deltas_rows=stat_res["paired_deltas_rows"],
        comparability_audit_rows=stat_res["comparability_audit_rows"],
        statistics_summary=stat_res["statistics_summary"],
        figure_manifest=plot_res["figure_manifest"],
    )

    all_written = (
        list(col_res["written_files"])
        + list(stat_res["written_files"])
        + list(plot_res["written_files"])
        + list(notes_res["written_files"])
    )
    return {
        "output_dir": str(out_path),
        "collection": col_res,
        "statistics": stat_res,
        "plots": plot_res,
        "report_notes": notes_res,
        "written_files": all_written,
    }


def _apply_collection_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if getattr(args, "result_roots", None) is not None:
        cfg["paths"]["result_roots"] = list(args.result_roots)
    if getattr(args, "vegas_root", None) is not None:
        cfg["paths"]["vegas_root"] = args.vegas_root
    if getattr(args, "nc_root", None) is not None:
        cfg["paths"]["nc_root"] = args.nc_root
    if getattr(args, "split_json", None) is not None:
        cfg["paths"]["split_json"] = args.split_json
    if getattr(args, "include_diagnostic", False):
        cfg["collection"]["include_diagnostic_runs"] = True
    if getattr(args, "allow_unverified_protocols", False):
        cfg["collection"]["allow_unverified_protocols"] = True
    return cfg


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--config",
        default=None,
        help="Path to analysis_config.json (defaults to built-in empty/template configuration)",
    )
    p.add_argument("--output-dir", default=None, help="Override output directory for analysis artifacts")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly allow replacing existing analysis outputs in output_dir",
    )


def _add_collection_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--result-roots", nargs="*", default=None, help="Override configured result_roots")
    p.add_argument("--vegas-root", default=None, help="Override SpaceNet Vegas dataset root")
    p.add_argument("--nc-root", default=None, help="Override North Carolina dataset root")
    p.add_argument("--split-json", default=None, help="Override semi_splits.json path")
    p.add_argument(
        "--include-diagnostic",
        action="store_true",
        help="Include smoke/overfit runs in publication outputs (excluded by default)",
    )
    p.add_argument(
        "--allow-unverified-protocols",
        action="store_true",
        help="Allow runs with unverifiable protocols (excluded by default)",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Reproducible analysis pipeline for roof-footprint segmentation experiments A–F and B-continued. "
            "CPU collection/statistics/plots/notes never invoke model training or checkpoint inference."
        )
    )
    sub = p.add_subparsers(dest="command", required=True)

    # 1. all
    p_all = sub.add_parser("all", help="Run CPU collect -> statistics -> plots -> report-notes pipeline")
    _add_common_args(p_all)
    _add_collection_args(p_all)
    p_all.add_argument("--bootstrap-iters", type=int, default=None, help="Spatial block bootstrap iterations")
    p_all.add_argument("--bootstrap-seed", type=int, default=None, help="Spatial block bootstrap random seed")
    p_all.add_argument("--formats", nargs="+", default=None, help="Figure formats (default: pdf svg png)")
    p_all.add_argument("--dpi", type=int, default=None, help="PNG DPI (default: 300)")

    # 2. collect / inventory
    p_col = sub.add_parser("collect", aliases=["inventory"], help="Collect, audit, deduplicate, and normalize runs")
    _add_common_args(p_col)
    _add_collection_args(p_col)

    # 3. statistics
    p_stat = sub.add_parser("statistics", help="Compute summary statistics, comparability audits, and paired deltas")
    _add_common_args(p_stat)
    p_stat.add_argument("--input-dir", default=None, help="Directory with source_inventory.json and data_audit.json")
    p_stat.add_argument("--bootstrap-iters", type=int, default=None, help="Spatial block bootstrap iterations")
    p_stat.add_argument("--bootstrap-seed", type=int, default=None, help="Spatial block bootstrap random seed")

    # 4. plots
    p_plot = sub.add_parser("plots", help="Generate report and poster figures, source CSVs, manifest, and captions")
    _add_common_args(p_plot)
    p_plot.add_argument("--input-dir", default=None, help="Directory with collected/statistical outputs")
    p_plot.add_argument("--formats", nargs="+", default=None, help="Figure formats (default: pdf svg png)")
    p_plot.add_argument("--dpi", type=int, default=None, help="PNG DPI (default: 300)")

    # 5. report-notes
    p_notes = sub.add_parser(
        "report-notes",
        aliases=["report_notes"],
        help="Generate traceable evidence_notes.md and limitations.md for report and poster",
    )
    _add_common_args(p_notes)
    p_notes.add_argument("--input-dir", default=None, help="Directory with collected/statistical/figure outputs")

    # 6. evaluate (optional, explicit only)
    p_eval = sub.add_parser(
        "evaluate",
        help="Explicitly run isolated frozen-checkpoint tiled inference via evaluate_checkpoints.py",
    )
    _add_common_args(p_eval)
    p_eval.add_argument("--checkpoint", required=True, help="Path to locally trusted .pth checkpoint")
    p_eval.add_argument(
        "--experiment",
        default=None,
        choices=list(core.EXPERIMENTS_ORDER),
        help="Experiment identifier (inferred from sibling files if omitted)",
    )
    p_eval.add_argument("--seed", type=int, default=None, help="Expected random seed")
    p_eval.add_argument("--runtime-dir", default=None, help="Explicit compatible runtime directory for this experiment")
    p_eval.add_argument("--vegas-root", default=None, help="SpaceNet Vegas dataset root")
    p_eval.add_argument("--nc-root", default=None, help="North Carolina dataset root")
    p_eval.add_argument(
        "--cohorts",
        nargs="+",
        default=None,
        choices=["vegas_val", "vegas_test", "nc_durham", "nc_charlotte"],
        help="Cohorts to evaluate",
    )
    p_eval.add_argument("--device", choices=["cpu", "cuda", "tpu"], default=None, help="Inference device (default: cpu)")
    p_eval.add_argument("--base-channels", type=int, default=None, help="UNet base channels (default: 64)")
    p_eval.add_argument("--tile-size", type=int, default=None, help="Sliding-window tile size (default: 512)")
    p_eval.add_argument("--stride", type=int, default=None, help="Sliding-window stride (default: 256)")
    p_eval.add_argument("--threshold", type=float, default=None, help="Probability threshold (default: 0.5)")
    p_eval.add_argument("--num-vis-samples", type=int, default=None, help="Number of qualitative samples")
    p_eval.add_argument("--sample-ids", nargs="+", default=None, help="Deterministic sample IDs for qualitative panels")
    p_eval.add_argument(
        "--no-isolated-subprocess",
        action="store_true",
        help="Run in current process instead of spawning a clean isolated subprocess",
    )

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = core.load_analysis_config(args.config)
    ow = True if args.overwrite else None

    if args.command == "all":
        _apply_collection_overrides(cfg, args)
        res = run_all(
            cfg,
            output_dir=args.output_dir,
            overwrite=ow,
            bootstrap_iters=args.bootstrap_iters,
            bootstrap_seed=args.bootstrap_seed,
            formats=args.formats,
            png_dpi=args.dpi,
        )
        inv = res["collection"]["source_inventory"]
        mf = res["plots"]["figure_manifest"]
        print(
            f"[build_report_assets:all] status={inv['status']} | canonical_runs={inv['canonical_eligible_count']} | "
            f"figures_generated={mf['generated_count']} | figures_omitted={mf['omitted_count']} | "
            f"output_dir={res['output_dir']}",
            flush=True,
        )
        return 0

    if args.command in ("collect", "inventory"):
        _apply_collection_overrides(cfg, args)
        res = collector.run_collection(cfg, output_dir=args.output_dir, overwrite=ow, write_outputs=True)
        inv = res["source_inventory"]
        print(
            f"[build_report_assets:collect] status={inv['status']} | raw={inv['raw_record_count']} | "
            f"canonical_eligible={inv['canonical_eligible_count']} | output_dir={res['output_dir']}",
            flush=True,
        )
        return 0

    if args.command == "statistics":
        res = stats_mod.run_statistics(
            cfg,
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            overwrite=ow,
            write_outputs=True,
            bootstrap_iters=args.bootstrap_iters,
            bootstrap_seed=args.bootstrap_seed,
        )
        counts = res["statistics_summary"]["counts"]
        print(
            f"[build_report_assets:statistics] status={res['statistics_summary']['status']} | "
            f"summary_rows={counts['summary_rows']} | eligible_pairs={counts['eligible_pair_cohort_seeds']} | "
            f"output_dir={res['output_dir']}",
            flush=True,
        )
        return 0

    if args.command == "plots":
        try:
            from . import make_figures as plotter
        except ImportError:
            import make_figures as plotter

        res = plotter.run_plotting(
            cfg,
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            overwrite=ow,
            write_outputs=True,
            formats=args.formats,
            png_dpi=args.dpi,
        )
        mf = res["figure_manifest"]
        print(
            f"[build_report_assets:plots] generated={mf['generated_count']} | omitted={mf['omitted_count']} | "
            f"output_dir={res['output_dir']}",
            flush=True,
        )
        return 0

    if args.command in ("report-notes", "report_notes"):
        res = run_report_notes(
            cfg,
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            overwrite=ow,
            write_outputs=True,
        )
        print(
            f"[build_report_assets:report-notes] written={len(res['written_files'])} | "
            f"output_dir={res['output_dir']}",
            flush=True,
        )
        return 0

    if args.command == "evaluate":
        try:
            from . import evaluate_checkpoints as evaluator
        except ImportError:
            import evaluate_checkpoints as evaluator

        out_dir = args.output_dir or str(Path(cfg.get("output_dir") or "./analysis_outputs") / "frozen_evaluation")
        summary = evaluator.run_evaluation(
            config=cfg,
            checkpoint_path=args.checkpoint,
            output_dir=out_dir,
            experiment=args.experiment,
            seed=args.seed,
            runtime_dir=args.runtime_dir,
            vegas_root=args.vegas_root,
            nc_root=args.nc_root,
            cohorts=args.cohorts,
            device=args.device,
            base_channels=args.base_channels,
            tile_size=args.tile_size,
            stride=args.stride,
            threshold=args.threshold,
            num_vis_samples=args.num_vis_samples,
            sample_ids=args.sample_ids,
            overwrite=ow,
            isolated_subprocess=not args.no_isolated_subprocess,
        )
        print(
            f"[build_report_assets:evaluate] experiment={summary.get('experiment')} | "
            f"seed={summary.get('seed')} | cohorts={list((summary.get('cohorts') or {}).keys())} | "
            f"output_dir={out_dir}",
            flush=True,
        )
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
