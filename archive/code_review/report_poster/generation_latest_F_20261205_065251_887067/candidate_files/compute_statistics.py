"""Cohort statistical summaries, paired comparisons, comparability audits, and spatial block bootstrap CIs.

CPU-only implementation using Python standard library modules and analysis_core.
Never imports training scripts, PyTorch, torch_xla, or MMSegmentation, and never
infers statistical significance from small seed counts or overlapping error bars.
"""

from __future__ import annotations

import argparse
import math
from copy import deepcopy
from pathlib import Path
from typing import Any

try:
    from . import analysis_core as core
except ImportError:
    import analysis_core as core


SUMMARY_STATISTICS_FIELDNAMES: list[str] = [
    "experiment",
    "display_name",
    "protocol",
    "cohort",
    "cohort_label",
    "dataset",
    "split",
    "city",
    "metric",
    "aggregation_unit",
    "n",
    "expected_n",
    "mean",
    "sd_sample_ddof1",
    "min",
    "max",
    "available_seeds",
    "missing_seeds",
    "cohort_compatible",
    "cohort_compatibility_issues",
    "selected_branches",
    "model_selection_sources",
    "zero_denominator_policy",
    "reference_note",
    "spatial_block_ci_summary",
]

COMPARABILITY_AUDIT_FIELDNAMES: list[str] = [
    "comparison",
    "lhs_experiment",
    "rhs_experiment",
    "seed",
    "cohort",
    "lhs_protocol",
    "rhs_protocol",
    "eligibility",
    "compute_controlled",
    "reasons",
    "warnings",
    "lhs_checkpoint_sha256",
    "rhs_checkpoint_sha256",
    "lhs_init_checkpoint_sha256",
    "rhs_init_checkpoint_sha256",
    "lhs_encoder_checkpoint_sha256",
    "rhs_encoder_checkpoint_sha256",
    "lhs_split_sha256",
    "rhs_split_sha256",
    "lhs_manifest_sha256",
    "rhs_manifest_sha256",
]

PAIRED_DELTAS_FIELDNAMES: list[str] = [
    "row_type",
    "comparison",
    "lhs_experiment",
    "rhs_experiment",
    "lhs_protocol",
    "rhs_protocol",
    "cohort",
    "metric",
    "seed",
    "eligibility",
    "compute_controlled",
    "lhs_value",
    "rhs_value",
    "delta",
    "n_pairs",
    "mean_delta",
    "sd_sample_delta_ddof1",
    "min_delta",
    "max_delta",
    "paired_seeds",
    "excluded_or_unmatched_seeds",
    "paired_spatial_ci_computed",
    "paired_spatial_ci_low",
    "paired_spatial_ci_high",
    "paired_spatial_ci_num_blocks",
    "paired_spatial_ci_omitted_reason",
    "uncertainty_note",
    "warnings",
]

DEFAULT_AUDIT_COHORTS: tuple[str, ...] = ("vegas_val", "nc_charlotte")
COHORT_ORDER: tuple[str, ...] = ("vegas_val", "vegas_test", "nc_charlotte", "nc_durham")


def _sort_cohort_key(cohort: str) -> tuple[int, str]:
    if cohort in COHORT_ORDER:
        return (COHORT_ORDER.index(cohort), cohort)
    return (999, cohort)


def _sort_experiment_key(exp: str) -> tuple[int, str]:
    if exp in core.EXPERIMENTS_ORDER:
        return (core.EXPERIMENTS_ORDER.index(exp), exp)
    return (999, exp)


def _is_valid_unit_metric(value: Any) -> bool:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    fval = float(value)
    return math.isfinite(fval) and (-1e-12 <= fval <= 1.0 + 1e-12)


def _clamp_unit_metric(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _manifest_block_lookup_for_cohort(
    data_audit: dict[str, Any],
    dataset: str | None,
    split: str | None,
    cohort: str,
) -> tuple[dict[str, str], bool, str | None]:
    """Return verified manifest block lookup strictly from audited split.csv metadata."""
    ds_key: str | None = None
    if dataset == "nc" or cohort.startswith("nc_"):
        ds_key = "nc"
    elif dataset == "spacenet_vegas" or cohort.startswith("vegas_"):
        ds_key = "vegas"

    if ds_key is None:
        return {}, False, "unknown_dataset_for_manifest_block_lookup"

    ds_audit = data_audit.get(ds_key) or {}
    if not ds_audit.get("split_csv_exists"):
        return {}, False, f"manifest_not_audited_for_{ds_key}_cannot_verify_spatial_blocks"

    inferred_split = split
    if not inferred_split:
        if "val" in cohort or "durham" in cohort:
            inferred_split = "val"
        elif "test" in cohort or "charlotte" in cohort:
            inferred_split = "test"
        else:
            inferred_split = "train"

    block_map = (ds_audit.get("chip_block_map_by_split") or {}).get(inferred_split) or {}
    if not block_map:
        return {}, True, "missing_manifest_spatial_block_ids"
    return {str(k): str(v) for k, v in block_map.items()}, True, None


def _sanitize_per_chip_rows_with_manifest(
    raw_chips: list[dict[str, Any]] | None,
    block_lookup: dict[str, str],
    manifest_audited: bool,
) -> tuple[list[dict[str, Any]], str | None]:
    """Strip unverified/chip-fallback block IDs so bootstrap never falls back to chip independence."""
    if not raw_chips:
        return [], "no_per_chip_rows"
    if not manifest_audited:
        return [], "manifest_not_audited_cannot_verify_spatial_blocks"
    if not block_lookup:
        return [], "missing_manifest_spatial_block_ids"

    sanitized: list[dict[str, Any]] = []
    for row in raw_chips:
        if not isinstance(row, dict):
            continue
        chip_name = str(row.get("name") or row.get("chip") or "")
        chip_stem = Path(chip_name).stem
        manifest_block = block_lookup.get(chip_stem)
        row_copy = deepcopy(row)
        # Never allow raw chip-level fallback block IDs through when manifest lacks a block for this chip.
        row_copy["block"] = manifest_block if manifest_block else ""
        sanitized.append(row_copy)
    if not sanitized:
        return [], "no_valid_per_chip_rows"
    return sanitized, None


def _compute_run_cohort_spatial_ci(
    run: dict[str, Any],
    cohort: str,
    ev: dict[str, Any],
    data_audit: dict[str, Any],
    bootstrap_iters: int,
    bootstrap_seed: int,
    ci_level: float,
    min_blocks: int,
) -> dict[str, Any]:
    raw_chips = (run.get("per_chip_by_cohort") or {}).get(cohort)
    block_lookup, manifest_audited, lookup_err = _manifest_block_lookup_for_cohort(
        data_audit,
        ev.get("dataset"),
        ev.get("split"),
        cohort,
    )
    sanitized, san_err = _sanitize_per_chip_rows_with_manifest(raw_chips, block_lookup, manifest_audited)
    if san_err:
        return {
            "computed": False,
            "omitted_reason": lookup_err if (san_err == "missing_manifest_spatial_block_ids" and lookup_err) else san_err,
            "num_blocks": 0,
            "metrics": {},
        }
    return core.spatial_block_bootstrap_ci(
        sanitized,
        block_lookup=block_lookup,
        bootstrap_iters=bootstrap_iters,
        seed=bootstrap_seed,
        ci_level=ci_level,
        min_blocks=min_blocks,
    )


def _check_per_chip_vs_pooled(
    raw_chips: list[dict[str, Any]] | None,
    ev: dict[str, Any],
    experiment: str,
    seed: int,
    cohort: str,
) -> dict[str, Any] | None:
    if not raw_chips:
        return None
    tp = fp = fn = tn = 0
    chip_ious: list[float] = []
    missing_counts = False
    for chip in raw_chips:
        if not isinstance(chip, dict):
            continue
        ctp, cfp, cfn, ctn = chip.get("tp"), chip.get("fp"), chip.get("fn"), chip.get("tn")
        if all(isinstance(v, int) and not isinstance(v, bool) for v in (ctp, cfp, cfn, ctn)):
            tp += int(ctp)
            fp += int(cfp)
            fn += int(cfn)
            tn += int(ctn)
        else:
            missing_counts = True
        ciou = chip.get("building_iou")
        if _is_valid_unit_metric(ciou):
            chip_ious.append(_clamp_unit_metric(float(ciou)))

    pooled_counts = (ev.get("validation") or {}).get("counts") or {}
    pooled_reported = ((ev.get("validation") or {}).get("reported") or {}).get("building_iou")
    counts_match: bool | None = None
    recomputed_pooled_iou: float | None = None
    if not missing_counts and (tp + fp + fn + tn) > 0:
        recomputed = core.compute_pooled_metrics_from_counts(tp, fp, fn, tn, zero_denom_value=0.0)
        recomputed_pooled_iou = recomputed.get("building_iou")
        if all(pooled_counts.get(k) is not None for k in ("tp", "fp", "fn", "tn")):
            counts_match = (tp, fp, fn, tn) == (
                int(pooled_counts["tp"]),
                int(pooled_counts["fp"]),
                int(pooled_counts["fn"]),
                int(pooled_counts["tn"]),
            )
    macro_chip_iou = (sum(chip_ious) / len(chip_ious)) if chip_ious else None
    return {
        "experiment": experiment,
        "seed": seed,
        "cohort": cohort,
        "chip_count": len(raw_chips),
        "per_chip_counts_match_pooled": counts_match,
        "pooled_iou_reported": pooled_reported,
        "pooled_iou_recomputed_from_chips": recomputed_pooled_iou,
        "macro_per_chip_iou_diagnostic_only": macro_chip_iou,
        "note": (
            "Primary metrics use pooled pixel counts TP/(TP+FP+FN); macro per-chip mean IoU "
            "is diagnostic only and must never substitute for pooled IoU."
        ),
    }


def _check_cohort_compatibility(entries: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    issues: list[str] = []
    if len(entries) <= 1:
        return True, issues

    def _distinct(vals: list[Any]) -> set[Any]:
        return {v for v in vals if v is not None and v != ""}

    arches = _distinct([e["run"].get("base_architecture") for e in entries])
    if len(arches) > 1:
        issues.append(f"mixed_base_architectures:{sorted(arches)}")
    bcs = _distinct([e["run"].get("base_channels") for e in entries])
    if len(bcs) > 1:
        issues.append(f"mixed_base_channels:{sorted(bcs)}")

    for ikey in ("tile_size", "stride", "probability_threshold"):
        vals = _distinct([(e["run"].get("inference_settings") or {}).get(ikey) for e in entries])
        if len(vals) > 1:
            issues.append(f"mixed_inference_{ikey}:{sorted(vals)}")

    manifests = _distinct([e["ev"].get("manifest_sha256") for e in entries])
    if len(manifests) > 1:
        issues.append("mixed_evaluation_manifest_sha256")

    datasets = _distinct([e["ev"].get("dataset") for e in entries])
    splits = _distinct([e["ev"].get("split") for e in entries])
    cities = _distinct([e["ev"].get("city") for e in entries])
    if len(datasets) > 1 or len(splits) > 1 or len(cities) > 1:
        issues.append("mixed_dataset_split_or_city_within_cohort")

    return len(issues) == 0, issues


def compute_cohort_summaries(
    canonical_runs: list[dict[str, Any]],
    expected_seeds: list[int],
    data_audit: dict[str, Any],
    bootstrap_iters: int = 1000,
    bootstrap_seed: int = 42,
    ci_level: float = 0.95,
    min_blocks: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute mean, sample SD (ddof=1), counts, and spatial block CIs per compatible cohort."""
    anomalies: list[dict[str, Any]] = []
    per_chip_checks: list[dict[str, Any]] = []
    spatial_ci_by_run_cohort: dict[tuple[str, int, str], dict[str, Any]] = {}

    # Group eligible canonical evaluations strictly by (experiment, protocol, cohort)
    # so Protocol 1, Protocol 2, and Protocol 2b (Durham target-validation) are never mixed.
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for run in canonical_runs:
        if not run.get("publication_eligible"):
            continue
        exp = str(run.get("experiment") or "")
        seed = run.get("seed")
        if not exp or seed is None:
            continue
        seed_int = int(seed)
        for coh, ev in sorted((run.get("evaluations") or {}).items()):
            val = ev.get("validation") or {}
            if not val.get("valid"):
                anomalies.append(
                    {
                        "experiment": exp,
                        "seed": seed_int,
                        "cohort": coh,
                        "type": "invalid_validation_result",
                        "errors": val.get("errors", []),
                    }
                )
                continue
            protocol = str(ev.get("protocol") or run.get("protocol") or "UNKNOWN")
            ci_res = _compute_run_cohort_spatial_ci(
                run,
                coh,
                ev,
                data_audit,
                bootstrap_iters=bootstrap_iters,
                bootstrap_seed=bootstrap_seed,
                ci_level=ci_level,
                min_blocks=min_blocks,
            )
            spatial_ci_by_run_cohort[(exp, seed_int, coh)] = ci_res
            pc_chk = _check_per_chip_vs_pooled(
                (run.get("per_chip_by_cohort") or {}).get(coh),
                ev,
                exp,
                seed_int,
                coh,
            )
            if pc_chk is not None:
                per_chip_checks.append(pc_chk)
                if pc_chk.get("per_chip_counts_match_pooled") is False:
                    anomalies.append(
                        {
                            "experiment": exp,
                            "seed": seed_int,
                            "cohort": coh,
                            "type": "per_chip_sum_mismatch_with_pooled_counts",
                        }
                    )
            grouped.setdefault((exp, protocol, coh), []).append(
                {
                    "run": run,
                    "seed": seed_int,
                    "ev": ev,
                    "ci": ci_res,
                }
            )

    summary_rows: list[dict[str, Any]] = []
    sorted_keys = sorted(
        grouped.keys(),
        key=lambda k: (_sort_experiment_key(k[0]), _sort_cohort_key(k[2]), k[1]),
    )

    for exp, protocol, coh in sorted_keys:
        entries = sorted(grouped[(exp, protocol, coh)], key=lambda e: e["seed"])
        compatible, compat_issues = _check_cohort_compatibility(entries)
        if not compatible:
            anomalies.append(
                {
                    "experiment": exp,
                    "protocol": protocol,
                    "cohort": coh,
                    "type": "incompatible_cohort_metadata",
                    "issues": compat_issues,
                }
            )

        sample_ev = entries[0]["ev"]
        branches = sorted({str(e["run"].get("selected_branch") or "") for e in entries if e["run"].get("selected_branch")})
        sel_sources = sorted(
            {str(e["run"].get("model_selection_source") or "") for e in entries if e["run"].get("model_selection_source")}
        )
        ref_note = (
            "Fully labeled 100% Vegas reference under same architecture/budget; not a guaranteed upper bound."
            if exp == "E"
            else ""
        )

        for mkey in core.METRIC_KEYS:
            valid_values: list[float] = []
            avail_seeds: list[int] = []
            per_seed_ci_summary: list[dict[str, Any]] = []

            for e in entries:
                s = e["seed"]
                reported = (e["ev"].get("validation") or {}).get("reported") or {}
                raw_val = reported.get(mkey)
                if raw_val is None:
                    continue
                if not _is_valid_unit_metric(raw_val):
                    anomalies.append(
                        {
                            "experiment": exp,
                            "seed": s,
                            "cohort": coh,
                            "metric": mkey,
                            "type": "non_finite_or_out_of_range_metric",
                            "raw_value": raw_val,
                        }
                    )
                    continue
                valid_values.append(_clamp_unit_metric(float(raw_val)))
                avail_seeds.append(s)
                ci_entry = e["ci"]
                if ci_entry.get("computed"):
                    m_ci = (ci_entry.get("metrics") or {}).get(mkey) or {}
                    per_seed_ci_summary.append(
                        {
                            "seed": s,
                            "uncertainty_type": "spatial_block_sampling_ci",
                            "computed": True,
                            "num_blocks": ci_entry.get("num_blocks"),
                            "ci_level": ci_entry.get("ci_level"),
                            "ci_low": m_ci.get("ci_low"),
                            "ci_high": m_ci.get("ci_high"),
                        }
                    )
                else:
                    per_seed_ci_summary.append(
                        {
                            "seed": s,
                            "uncertainty_type": "spatial_block_sampling_ci",
                            "computed": False,
                            "omitted_reason": ci_entry.get("omitted_reason"),
                        }
                    )

            if not avail_seeds:
                continue

            stats = core.summarize_values(valid_values)
            missing_seeds = [s for s in expected_seeds if s not in avail_seeds]

            summary_rows.append(
                {
                    "experiment": exp,
                    "display_name": core.EXPERIMENT_DISPLAY_NAMES.get(exp, exp),
                    "protocol": protocol,
                    "cohort": coh,
                    "cohort_label": core.COHORT_LABELS.get(coh, coh),
                    "dataset": sample_ev.get("dataset"),
                    "split": sample_ev.get("split"),
                    "city": sample_ev.get("city"),
                    "metric": mkey,
                    "aggregation_unit": "across_seeds_pooled_cohort_metric",
                    "n": stats["n"],
                    "expected_n": len(expected_seeds),
                    "mean": stats["mean"],
                    # Explicitly None (blank in CSV) when n == 1; never defaults to 0.
                    "sd_sample_ddof1": stats["sd_sample"],
                    "min": stats["min"],
                    "max": stats["max"],
                    "available_seeds": avail_seeds,
                    "missing_seeds": missing_seeds,
                    "cohort_compatible": compatible,
                    "cohort_compatibility_issues": "; ".join(compat_issues),
                    "selected_branches": "; ".join(branches),
                    "model_selection_sources": "; ".join(sel_sources),
                    "zero_denominator_policy": "0.0_when_denominator_zero_per_common_datasets_and_eval",
                    "reference_note": ref_note,
                    "spatial_block_ci_summary": per_seed_ci_summary,
                }
            )

    return summary_rows, spatial_ci_by_run_cohort, per_chip_checks, anomalies


def _collect_excluded_reasons_for_missing_run(
    all_runs: list[dict[str, Any]],
    exp: str,
    seed: int,
) -> list[str]:
    reasons: list[str] = []
    for r in all_runs:
        if r.get("experiment") == exp and r.get("seed") == seed and not r.get("publication_eligible"):
            reasons.extend(r.get("exclusion_reasons") or ["excluded_non_eligible"])
    return sorted(set(reasons))


def _compute_paired_spatial_ci(
    lhs_run: dict[str, Any],
    rhs_run: dict[str, Any],
    cohort: str,
    data_audit: dict[str, Any],
    bootstrap_iters: int,
    bootstrap_seed: int,
    ci_level: float,
    min_blocks: int,
) -> dict[str, Any]:
    lhs_ev = (lhs_run.get("evaluations") or {}).get(cohort) or {}
    rhs_ev = (rhs_run.get("evaluations") or {}).get(cohort) or {}
    lhs_chips_raw = (lhs_run.get("per_chip_by_cohort") or {}).get(cohort)
    rhs_chips_raw = (rhs_run.get("per_chip_by_cohort") or {}).get(cohort)
    if not lhs_chips_raw or not rhs_chips_raw:
        return {
            "computed": False,
            "omitted_reason": "missing_per_chip_rows_for_pair",
            "num_blocks": 0,
            "metrics": {},
        }

    block_lookup, manifest_audited, lookup_err = _manifest_block_lookup_for_cohort(
        data_audit,
        lhs_ev.get("dataset") or rhs_ev.get("dataset"),
        lhs_ev.get("split") or rhs_ev.get("split"),
        cohort,
    )
    lhs_san, l_err = _sanitize_per_chip_rows_with_manifest(lhs_chips_raw, block_lookup, manifest_audited)
    rhs_san, r_err = _sanitize_per_chip_rows_with_manifest(rhs_chips_raw, block_lookup, manifest_audited)
    if l_err or r_err:
        reason = lookup_err or l_err or r_err
        return {
            "computed": False,
            "omitted_reason": reason,
            "num_blocks": 0,
            "metrics": {},
        }

    return core.paired_spatial_block_bootstrap_ci(
        lhs_san,
        rhs_san,
        block_lookup=block_lookup,
        bootstrap_iters=bootstrap_iters,
        seed=bootstrap_seed,
        ci_level=ci_level,
        min_blocks=min_blocks,
    )


def compute_comparability_and_paired_deltas(
    canonical_runs: list[dict[str, Any]],
    all_runs: list[dict[str, Any]],
    paired_comparisons: list[dict[str, Any]],
    expected_seeds: list[int],
    data_audit: dict[str, Any],
    bootstrap_iters: int = 1000,
    bootstrap_seed: int = 42,
    ci_level: float = 0.95,
    min_blocks: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Audit pairwise comparability and compute paired deltas exclusively for eligible pairs."""
    by_exp_seed: dict[tuple[str, int], dict[str, Any]] = {}
    observed_cohorts: set[str] = set(DEFAULT_AUDIT_COHORTS)
    observed_seeds: set[int] = set(expected_seeds)

    for run in canonical_runs:
        if not run.get("publication_eligible"):
            continue
        exp = run.get("experiment")
        seed = run.get("seed")
        if exp is None or seed is None:
            continue
        seed_int = int(seed)
        by_exp_seed[(str(exp), seed_int)] = run
        observed_seeds.add(seed_int)
        for coh in (run.get("evaluations") or {}).keys():
            observed_cohorts.add(coh)

    audit_cohorts = sorted(observed_cohorts, key=_sort_cohort_key)
    audit_seeds = sorted(observed_seeds)

    comparability_rows: list[dict[str, Any]] = []
    paired_delta_rows: list[dict[str, Any]] = []
    paired_anomalies: list[dict[str, Any]] = []

    for comp in paired_comparisons:
        comp_name = str(comp["name"])
        lhs_exp = str(comp["lhs"])
        rhs_exp = str(comp["rhs"])

        for coh in audit_cohorts:
            per_seed_eligible_by_proto: dict[tuple[str, str], list[dict[str, Any]]] = {}
            all_pair_outcomes: list[dict[str, Any]] = []

            for seed in audit_seeds:
                lhs_run = by_exp_seed.get((lhs_exp, seed))
                rhs_run = by_exp_seed.get((rhs_exp, seed))
                audit = core.audit_pair_comparability(lhs_run, rhs_run, comp_name, coh)

                reasons = list(audit.get("reasons") or [])
                warnings = list(audit.get("warnings") or [])
                if lhs_run is None:
                    ex_l = _collect_excluded_reasons_for_missing_run(all_runs, lhs_exp, seed)
                    if ex_l:
                        reasons.append("lhs_excluded:" + ",".join(ex_l))
                if rhs_run is None:
                    ex_r = _collect_excluded_reasons_for_missing_run(all_runs, rhs_exp, seed)
                    if ex_r:
                        reasons.append("rhs_excluded:" + ",".join(ex_r))

                lhs_ev = (lhs_run.get("evaluations") or {}).get(coh) if lhs_run else None
                rhs_ev = (rhs_run.get("evaluations") or {}).get(coh) if rhs_run else None
                lhs_proto = (
                    str(lhs_ev.get("protocol") or lhs_run.get("protocol"))
                    if (lhs_ev and lhs_run)
                    else (str(lhs_run.get("protocol")) if lhs_run else "UNKNOWN")
                )
                rhs_proto = (
                    str(rhs_ev.get("protocol") or rhs_run.get("protocol"))
                    if (rhs_ev and rhs_run)
                    else (str(rhs_run.get("protocol")) if rhs_run else "UNKNOWN")
                )

                if core.PROTOCOL_2_DURHAM in (lhs_proto, rhs_proto):
                    warnings.append("uses_durham_target_validation_protocol_2b")

                comparability_rows.append(
                    {
                        "comparison": comp_name,
                        "lhs_experiment": lhs_exp,
                        "rhs_experiment": rhs_exp,
                        "seed": seed,
                        "cohort": coh,
                        "lhs_protocol": lhs_proto,
                        "rhs_protocol": rhs_proto,
                        "eligibility": audit["eligibility"],
                        "compute_controlled": bool(audit["compute_controlled"]),
                        "reasons": "; ".join(reasons),
                        "warnings": "; ".join(warnings),
                        "lhs_checkpoint_sha256": lhs_run.get("checkpoint_sha256") if lhs_run else "",
                        "rhs_checkpoint_sha256": rhs_run.get("checkpoint_sha256") if rhs_run else "",
                        "lhs_init_checkpoint_sha256": lhs_run.get("init_checkpoint_sha256") if lhs_run else "",
                        "rhs_init_checkpoint_sha256": rhs_run.get("init_checkpoint_sha256") if rhs_run else "",
                        "lhs_encoder_checkpoint_sha256": lhs_run.get("encoder_checkpoint_sha256") if lhs_run else "",
                        "rhs_encoder_checkpoint_sha256": rhs_run.get("encoder_checkpoint_sha256") if rhs_run else "",
                        "lhs_split_sha256": lhs_run.get("split_sha256") if lhs_run else "",
                        "rhs_split_sha256": rhs_run.get("split_sha256") if rhs_run else "",
                        "lhs_manifest_sha256": lhs_ev.get("manifest_sha256") if lhs_ev else "",
                        "rhs_manifest_sha256": rhs_ev.get("manifest_sha256") if rhs_ev else "",
                    }
                )

                outcome_rec = {
                    "seed": seed,
                    "eligibility": audit["eligibility"],
                    "compute_controlled": bool(audit["compute_controlled"]),
                    "lhs_protocol": lhs_proto,
                    "rhs_protocol": rhs_proto,
                    "warnings": warnings,
                }
                all_pair_outcomes.append(outcome_rec)

                if audit["eligibility"] == "eligible" and lhs_run is not None and rhs_run is not None:
                    paired_ci = _compute_paired_spatial_ci(
                        lhs_run,
                        rhs_run,
                        coh,
                        data_audit,
                        bootstrap_iters=bootstrap_iters,
                        bootstrap_seed=bootstrap_seed,
                        ci_level=ci_level,
                        min_blocks=min_blocks,
                    )
                    proto_pair = (lhs_proto, rhs_proto)
                    per_seed_eligible_by_proto.setdefault(proto_pair, []).append(
                        {
                            "seed": seed,
                            "lhs_run": lhs_run,
                            "rhs_run": rhs_run,
                            "lhs_ev": lhs_ev,
                            "rhs_ev": rhs_ev,
                            "compute_controlled": bool(audit["compute_controlled"]),
                            "warnings": warnings,
                            "paired_ci": paired_ci,
                        }
                    )

            # Emit per-seed and summary paired delta rows separated strictly by (lhs_protocol, rhs_protocol)
            if not per_seed_eligible_by_proto:
                # Document 0 eligible pairs and excluded/unmatched seeds for standard cohorts.
                if coh in DEFAULT_AUDIT_COHORTS or any(
                    by_exp_seed.get((lhs_exp, s)) is not None or by_exp_seed.get((rhs_exp, s)) is not None
                    for s in audit_seeds
                ):
                    for mkey in core.METRIC_KEYS:
                        paired_delta_rows.append(
                            {
                                "row_type": "summary",
                                "comparison": comp_name,
                                "lhs_experiment": lhs_exp,
                                "rhs_experiment": rhs_exp,
                                "lhs_protocol": "NONE_ELIGIBLE",
                                "rhs_protocol": "NONE_ELIGIBLE",
                                "cohort": coh,
                                "metric": mkey,
                                "seed": "SUMMARY",
                                "eligibility": "ineligible",
                                "compute_controlled": comp_name not in ("F_minus_B", "B_continued_minus_B"),
                                "lhs_value": None,
                                "rhs_value": None,
                                "delta": None,
                                "n_pairs": 0,
                                "mean_delta": None,
                                "sd_sample_delta_ddof1": None,
                                "min_delta": None,
                                "max_delta": None,
                                "paired_seeds": [],
                                "excluded_or_unmatched_seeds": list(audit_seeds),
                                "paired_spatial_ci_computed": "",
                                "paired_spatial_ci_low": None,
                                "paired_spatial_ci_high": None,
                                "paired_spatial_ci_num_blocks": None,
                                "paired_spatial_ci_omitted_reason": "no_eligible_pairs",
                                "uncertainty_note": (
                                    "Across-seed SD requires >=2 eligible pairs; do not infer statistical "
                                    "significance from 3 seeds or overlapping error bars."
                                ),
                                "warnings": "no_eligible_pairs",
                            }
                        )
                continue

            for (lhs_proto, rhs_proto), eligible_entries in sorted(per_seed_eligible_by_proto.items()):
                eligible_entries = sorted(eligible_entries, key=lambda e: e["seed"])
                for mkey in core.METRIC_KEYS:
                    deltas: list[float] = []
                    paired_seeds: list[int] = []
                    all_warnings: list[str] = []

                    for e in eligible_entries:
                        seed = e["seed"]
                        l_raw = ((e["lhs_ev"].get("validation") or {}).get("reported") or {}).get(mkey)
                        r_raw = ((e["rhs_ev"].get("validation") or {}).get("reported") or {}).get(mkey)
                        if not (_is_valid_unit_metric(l_raw) and _is_valid_unit_metric(r_raw)):
                            paired_anomalies.append(
                                {
                                    "comparison": comp_name,
                                    "seed": seed,
                                    "cohort": coh,
                                    "metric": mkey,
                                    "type": "invalid_metric_for_paired_delta",
                                }
                            )
                            continue
                        l_val = _clamp_unit_metric(float(l_raw))
                        r_val = _clamp_unit_metric(float(r_raw))
                        delta_val = l_val - r_val
                        deltas.append(delta_val)
                        paired_seeds.append(seed)
                        all_warnings.extend(e["warnings"])

                        pci = e["paired_ci"]
                        pci_computed = bool(pci.get("computed"))
                        m_pci = (pci.get("metrics") or {}).get(mkey) or {}
                        paired_delta_rows.append(
                            {
                                "row_type": "per_seed",
                                "comparison": comp_name,
                                "lhs_experiment": lhs_exp,
                                "rhs_experiment": rhs_exp,
                                "lhs_protocol": lhs_proto,
                                "rhs_protocol": rhs_proto,
                                "cohort": coh,
                                "metric": mkey,
                                "seed": seed,
                                "eligibility": "eligible",
                                "compute_controlled": e["compute_controlled"],
                                "lhs_value": l_val,
                                "rhs_value": r_val,
                                "delta": delta_val,
                                "n_pairs": None,
                                "mean_delta": None,
                                "sd_sample_delta_ddof1": None,
                                "min_delta": None,
                                "max_delta": None,
                                "paired_seeds": None,
                                "excluded_or_unmatched_seeds": None,
                                "paired_spatial_ci_computed": pci_computed,
                                "paired_spatial_ci_low": m_pci.get("delta_ci_low") if pci_computed else None,
                                "paired_spatial_ci_high": m_pci.get("delta_ci_high") if pci_computed else None,
                                "paired_spatial_ci_num_blocks": pci.get("num_blocks") if pci_computed else None,
                                "paired_spatial_ci_omitted_reason": "" if pci_computed else pci.get("omitted_reason"),
                                "uncertainty_note": (
                                    "Paired spatial block CI captures within-seed spatial block sampling "
                                    "uncertainty using identical sampled blocks for both models."
                                ),
                                "warnings": "; ".join(sorted(set(e["warnings"]))),
                            }
                        )

                    excluded_seeds = [s for s in audit_seeds if s not in paired_seeds]
                    dstats = core.summarize_values(deltas)
                    comp_ctrl = all(e["compute_controlled"] for e in eligible_entries)
                    paired_delta_rows.append(
                        {
                            "row_type": "summary",
                            "comparison": comp_name,
                            "lhs_experiment": lhs_exp,
                            "rhs_experiment": rhs_exp,
                            "lhs_protocol": lhs_proto,
                            "rhs_protocol": rhs_proto,
                            "cohort": coh,
                            "metric": mkey,
                            "seed": "SUMMARY",
                            "eligibility": "eligible" if dstats["n"] >= 1 else "ineligible",
                            "compute_controlled": comp_ctrl,
                            "lhs_value": None,
                            "rhs_value": None,
                            "delta": None,
                            "n_pairs": dstats["n"],
                            "mean_delta": dstats["mean"],
                            # Sample SD of paired differences is missing (None/blank) when n_pairs < 2.
                            "sd_sample_delta_ddof1": dstats["sd_sample"],
                            "min_delta": dstats["min"],
                            "max_delta": dstats["max"],
                            "paired_seeds": paired_seeds,
                            "excluded_or_unmatched_seeds": excluded_seeds,
                            "paired_spatial_ci_computed": "",
                            "paired_spatial_ci_low": None,
                            "paired_spatial_ci_high": None,
                            "paired_spatial_ci_num_blocks": None,
                            "paired_spatial_ci_omitted_reason": "",
                            "uncertainty_note": (
                                "Summary SD (ddof=1) reflects across-seed variation of paired differences; "
                                "do not infer statistical significance from <=3 seeds."
                            ),
                            "warnings": "; ".join(sorted(set(all_warnings))),
                        }
                    )

    return comparability_rows, paired_delta_rows, paired_anomalies


def _load_collection_inputs(
    config: dict[str, Any],
    input_dir: Path | None,
    output_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    search_dir = input_dir if input_dir is not None else output_dir
    inv_path = search_dir / "source_inventory.json"
    da_path = search_dir / "data_audit.json"

    if inv_path.is_file():
        inv, inv_err = core.safe_read_json(inv_path)
        if inv_err or not isinstance(inv, dict):
            raise ValueError(f"Failed to read {inv_path}: {inv_err}")
        if da_path.is_file():
            da, da_err = core.safe_read_json(da_path)
            if da_err or not isinstance(da, dict):
                raise ValueError(f"Failed to read {da_path}: {da_err}")
        else:
            da = core.build_data_audit(config)
        return inv, da

    if input_dir is not None:
        raise FileNotFoundError(f"Missing source_inventory.json in specified input_dir: {search_dir}")

    try:
        from . import collect_results as collector
    except ImportError:
        import collect_results as collector

    collected = collector.run_collection(config, output_dir=output_dir, write_outputs=False)
    return collected["source_inventory"], collected["data_audit"]


def run_statistics(
    config: dict[str, Any],
    input_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    overwrite: bool | None = None,
    write_outputs: bool = True,
    bootstrap_iters: int | None = None,
    bootstrap_seed: int | None = None,
    source_inventory: dict[str, Any] | None = None,
    data_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute cohort statistics, comparability audit, paired deltas, and spatial block CIs."""
    cfg = deepcopy(config)
    out_path = core.resolve_optional_path(output_dir if output_dir is not None else cfg.get("output_dir"))
    if out_path is None:
        out_path = Path("./analysis_outputs").resolve()
    in_path = core.resolve_optional_path(input_dir)
    ow = bool(cfg.get("overwrite_output", False) if overwrite is None else overwrite)

    if write_outputs:
        out_path = core.guard_output_dir(out_path, cfg, overwrite=ow, stage="statistics")

    if source_inventory is None or data_audit is None:
        loaded_inv, loaded_da = _load_collection_inputs(cfg, in_path, out_path)
        if source_inventory is None:
            source_inventory = loaded_inv
        if data_audit is None:
            data_audit = loaded_da

    coll_cfg = cfg.get("collection", {})
    stats_cfg = cfg.get("statistics", {})
    expected_seeds = [int(s) for s in coll_cfg.get("expected_seeds", [42, 43, 44])]
    boot_enabled = bool(stats_cfg.get("bootstrap_enabled", True))
    boot_iters = int(
        bootstrap_iters
        if bootstrap_iters is not None
        else (stats_cfg.get("bootstrap_iters", 1000) if boot_enabled else 0)
    )
    boot_seed = int(bootstrap_seed if bootstrap_seed is not None else stats_cfg.get("bootstrap_seed", 42))
    ci_level = float(stats_cfg.get("ci_level", 0.95))
    min_blocks = int(stats_cfg.get("min_blocks_for_ci", 2))
    paired_comparisons = list(
        stats_cfg.get("paired_comparisons") or core.DEFAULT_ANALYSIS_CONFIG["statistics"]["paired_comparisons"]
    )

    canonical_runs = list(source_inventory.get("canonical_runs") or [])
    all_runs = list(source_inventory.get("runs") or [])

    summary_rows, spatial_ci_by_run_cohort, per_chip_checks, summary_anomalies = compute_cohort_summaries(
        canonical_runs=canonical_runs,
        expected_seeds=expected_seeds,
        data_audit=data_audit,
        bootstrap_iters=boot_iters,
        bootstrap_seed=boot_seed,
        ci_level=ci_level,
        min_blocks=min_blocks,
    )

    comparability_rows, paired_delta_rows, paired_anomalies = compute_comparability_and_paired_deltas(
        canonical_runs=canonical_runs,
        all_runs=all_runs,
        paired_comparisons=paired_comparisons,
        expected_seeds=expected_seeds,
        data_audit=data_audit,
        bootstrap_iters=boot_iters,
        bootstrap_seed=boot_seed,
        ci_level=ci_level,
        min_blocks=min_blocks,
    )

    all_anomalies = summary_anomalies + paired_anomalies
    eligible_pairs_count = sum(1 for r in comparability_rows if r.get("eligibility") == "eligible")

    statistics_summary: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at_utc": core.utc_now_iso(),
        "status": "statistics_computed" if summary_rows else "no_eligible_runs",
        "primary_metric": stats_cfg.get("primary_metric", "building_iou"),
        "secondary_metrics": list(stats_cfg.get("secondary_metrics") or []),
        "expected_seeds": expected_seeds,
        "sample_sd_ddof": 1,
        "min_n_for_sd": 2,
        "zero_denominator_policy": deepcopy(stats_cfg.get("zero_denominator_policy") or {}),
        "spatial_block_bootstrap": {
            "enabled": boot_enabled and boot_iters > 0,
            "bootstrap_iters": boot_iters,
            "bootstrap_seed": boot_seed,
            "ci_level": ci_level,
            "min_blocks_for_ci": min_blocks,
            "per_run_cohort": {
                f"{exp}|seed_{seed}|{coh}": ci_obj
                for (exp, seed, coh), ci_obj in sorted(spatial_ci_by_run_cohort.items())
            },
        },
        "per_chip_pooled_consistency_checks": per_chip_checks,
        "anomalies": all_anomalies,
        "counts": {
            "canonical_runs": len(canonical_runs),
            "summary_rows": len(summary_rows),
            "comparability_rows": len(comparability_rows),
            "eligible_pair_cohort_seeds": eligible_pairs_count,
            "paired_delta_rows": len(paired_delta_rows),
        },
        "statistical_cautions": [
            "Primary metric is pooled building IoU = TP/(TP+FP+FN); macro per-chip IoU is never substituted.",
            "When n=1, sample SD (ddof=1) is null/missing rather than 0.0.",
            "Spatial block bootstrap CIs resample whole geographic manifest blocks (never individual pixels) "
            "and represent spatial sampling uncertainty, distinct from variation across random training seeds.",
            "Do not infer statistical significance from three random seeds or overlapping error bars.",
            "Experiment F - B includes extra training beyond B; only an eligible F - B-continued comparison "
            "supports a compute-controlled NC domain-adaptation claim.",
            "Experiment E is a fully labeled 100% Vegas reference, not a guaranteed performance upper bound.",
        ],
        "disclosures": deepcopy(core.MANDATORY_DISCLOSURES),
    }

    written_files: list[str] = []
    if write_outputs:
        sum_csv = out_path / "summary_statistics.csv"
        pd_csv = out_path / "paired_deltas.csv"
        ca_csv = out_path / "comparability_audit.csv"
        ss_json = out_path / "statistics_summary.json"

        core.write_csv(sum_csv, SUMMARY_STATISTICS_FIELDNAMES, summary_rows)
        core.write_csv(pd_csv, PAIRED_DELTAS_FIELDNAMES, paired_delta_rows)
        core.write_csv(ca_csv, COMPARABILITY_AUDIT_FIELDNAMES, comparability_rows)
        core.write_json(ss_json, statistics_summary)
        written_files.extend([str(sum_csv), str(pd_csv), str(ca_csv), str(ss_json)])

    return {
        "output_dir": str(out_path),
        "summary_statistics_rows": summary_rows,
        "paired_deltas_rows": paired_delta_rows,
        "comparability_audit_rows": comparability_rows,
        "statistics_summary": statistics_summary,
        "written_files": written_files,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Compute cohort summary statistics, comparability audits, paired effects, "
            "and spatial block bootstrap CIs from collected experiment outputs (CPU-only)."
        )
    )
    p.add_argument(
        "--config",
        default=None,
        help="Path to analysis_config.json (defaults to built-in template configuration)",
    )
    p.add_argument(
        "--input-dir",
        default=None,
        help="Directory containing source_inventory.json and data_audit.json (defaults to --output-dir)",
    )
    p.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for summary_statistics.csv, paired_deltas.csv, and comparability_audit.csv",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly allow replacing existing statistics outputs in output_dir",
    )
    p.add_argument(
        "--bootstrap-iters",
        type=int,
        default=None,
        help="Override spatial block bootstrap iterations (0 disables bootstrap CIs)",
    )
    p.add_argument(
        "--bootstrap-seed",
        type=int,
        default=None,
        help="Override random seed for spatial block bootstrap",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = core.load_analysis_config(args.config)
    res = run_statistics(
        cfg,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        overwrite=True if args.overwrite else None,
        write_outputs=True,
        bootstrap_iters=args.bootstrap_iters,
        bootstrap_seed=args.bootstrap_seed,
    )
    counts = res["statistics_summary"]["counts"]
    print(
        f"[compute_statistics] status={res['statistics_summary']['status']} | "
        f"summary_rows={counts['summary_rows']} | comparability_rows={counts['comparability_rows']} | "
        f"eligible_pairs={counts['eligible_pair_cohort_seeds']} | paired_delta_rows={counts['paired_delta_rows']} | "
        f"output_dir={res['output_dir']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
