"""Statistical aggregation, comparability auditing, paired effects, and spatial block bootstrap CLI.

Consumes normalized outputs produced by collect_results.py (`normalized_runs.json`
and optional `data_audit.json`) without importing PyTorch, torch_xla, or MMSeg.

Outputs written to the analysis output directory:
- metrics_per_seed.csv
- summary_statistics.csv
- comparability_audit.csv
- paired_deltas.csv
- per_chip_metrics.csv (only when per-chip counts are available)
- statistics_summary.json
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from analysis_core import (
    CANONICAL_EXPERIMENTS,
    METRIC_KEYS,
    assess_run_publication_status,
    check_metric_consistency,
    compute_pooled_metrics_from_counts,
    ensure_output_dir,
    evaluate_pair_eligibility,
    is_finite_number,
    load_config,
    paired_spatial_block_bootstrap_ci,
    resolve_publication_training_spec,
    run_training_spec,
    sha256_json_canonical,
    spatial_block_bootstrap_ci,
    summarize_series,
    v2_core_training,
    validate_metric_value,
    with_resolved_training_spec,
)


STATS_OUTPUT_FILENAMES: tuple[str, ...] = (
    "metrics_per_seed.csv",
    "summary_statistics.csv",
    "comparability_audit.csv",
    "paired_deltas.csv",
    "per_chip_metrics.csv",
    "statistics_summary.json",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fmt_csv_val(val: Any) -> Any:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    return val


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt_csv_val(row.get(k)) for k in fieldnames})


def _prepare_stats_output_dir(
    output_dir: str | Path,
    input_dir: Path | None,
    overwrite: bool,
) -> Path:
    out = Path(output_dir)
    if out.exists():
        if not out.is_dir():
            raise NotADirectoryError(f"Output path exists and is not a directory: {out}")
        existing_stats = [name for name in STATS_OUTPUT_FILENAMES if (out / name).exists()]
        if existing_stats and not overwrite:
            raise FileExistsError(
                f"Existing statistics output file(s) in {out}: {existing_stats}. "
                "Specify a new --output_dir or pass --overwrite_analysis explicitly."
            )
        same_as_input = input_dir is not None and out.resolve() == input_dir.resolve()
        if not same_as_input and list(out.iterdir()) and not overwrite:
            return ensure_output_dir(out, overwrite=False)
    out.mkdir(parents=True, exist_ok=True)
    return out


def _enrich_per_chip_with_manifest_blocks(
    per_chip_rows: Sequence[Mapping[str, Any]],
    dataset_cohort: str,
    data_audit: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Enrich per-chip rows with spatial block IDs from data_audit.json when available."""
    if not per_chip_rows:
        return []
    ds_key = "nc" if dataset_cohort.startswith("nc_") else "spacenet_vegas"
    chip_to_block = ((data_audit or {}).get(ds_key) or {}).get("chip_to_block") or {}

    enriched: list[dict[str, Any]] = []
    for rec in per_chip_rows:
        row = deepcopy(dict(rec))
        chip_name = str(row.get("chip") or "").strip()
        if not chip_name and row.get("name"):
            chip_name = f"{row['name']}.png"
            row["chip"] = chip_name
        if chip_name in chip_to_block:
            row["block_id"] = str(chip_to_block[chip_name])
            row["block_source"] = "manifest_split_csv"
        enriched.append(row)
    return enriched


def _cohort_compatibility_signature(run: Mapping[str, Any], cohort: str) -> tuple[str, dict[str, Any]]:
    """Build a deterministic compatibility signature for pooling across seeds."""
    arch = str(run.get("architecture") or "unknown")
    if arch.startswith("mmseg_1.2.2_unet_fcn_bn_aux0.4"):
        arch_family = "mmseg_1.2.2_unet_fcn_bn_aux0.4"
    elif arch.startswith("mmseg_1.2.2_unet_fcn_gn") and arch.endswith("_simclr_init"):
        arch_family = arch[: -len("_simclr_init")]
    else:
        arch_family = arch
    inf = run.get("inference_settings") or {}
    tile_size = inf.get("tile_size") or run.get("img_size")
    stride = inf.get("stride") or (tile_size // 2 if isinstance(tile_size, int) else None)
    details = {
        "architecture_family": arch_family,
        "base_channels": run.get("base_channels"),
        "img_size": run.get("img_size"),
        "batch_size": run.get("batch_size"),
        "max_iters": run.get("max_iters"),
        "model_selection_source": run.get("model_selection_source"),
        "split_sha256": run.get("split_sha256"),
        "train_manifest_sha256": run.get("train_manifest_sha256") if run.get("experiment") == "E" else None,
        "raleigh_manifest_sha256": run.get("raleigh_manifest_sha256") if run.get("experiment") == "F" else None,
        "eval_manifest_sha256": (run.get("eval_manifests") or {}).get(cohort),
        "inference_tile_size": tile_size,
        "inference_stride": stride,
        "inference_threshold": inf.get("probability_threshold", 0.5),
        "full_image_sliding_window": inf.get("full_image_sliding_window", True),
        "training_spec": run_training_spec(run),
        "v2_core_training": v2_core_training(run),
    }
    return sha256_json_canonical(details)[:12], details


def _signature_diff_reasons(sig_a: Mapping[str, Any], sig_b: Mapping[str, Any]) -> list[str]:
    diffs: list[str] = []
    for k in sorted(set(sig_a.keys()) | set(sig_b.keys())):
        if sig_a.get(k) != sig_b.get(k):
            diffs.append(f"{k}:{sig_a.get(k)!r} vs {sig_b.get(k)!r}")
    return diffs


def _compute_run_cohort_bootstrap(
    run: Mapping[str, Any],
    cohort: str,
    metric: str,
    cfg: Mapping[str, Any],
    data_audit: Mapping[str, Any] | None,
) -> dict[str, Any]:
    boot_cfg = cfg["statistics"]["bootstrap"]
    if not boot_cfg.get("enabled", True) or int(boot_cfg.get("n_iters", 0)) < 1:
        return {
            "status": "omitted",
            "reason": "bootstrap_disabled",
            "n_blocks": 0,
            "n_iters": int(boot_cfg.get("n_iters", 0)),
            "ci_low": None,
            "ci_high": None,
        }

    raw_per_chip = (run.get("per_chip") or {}).get(cohort)
    if not raw_per_chip:
        return {
            "status": "omitted",
            "reason": "no_per_chip_counts",
            "n_blocks": 0,
            "n_iters": int(boot_cfg.get("n_iters", 0)),
            "ci_low": None,
            "ci_high": None,
        }

    enriched = _enrich_per_chip_with_manifest_blocks(raw_per_chip, cohort, data_audit)
    zero_policy = cfg["frozen_inference"].get("zero_denominator_policy", "return_zero")
    return spatial_block_bootstrap_ci(
        per_chip_rows=enriched,
        metric=metric,
        n_iters=int(boot_cfg.get("n_iters", 1000)),
        seed=int(boot_cfg.get("seed", 42)),
        confidence_level=float(boot_cfg.get("confidence_level", 0.95)),
        zero_denom_policy=zero_policy,
    )


def _select_representative_run_for_audit(
    runs: Sequence[Mapping[str, Any]],
    experiment: str,
    seed: int,
    cfg: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    """Pick the best candidate run for comparability auditing (included formal first)."""
    candidates = [
        r for r in runs if r.get("experiment") == experiment and r.get("seed") == seed
    ]
    if not candidates:
        return None
    included = [
        r
        for r in candidates
        if r.get("publication_included") and assess_run_publication_status(r, cfg)[0]
    ]
    if included:
        return sorted(included, key=lambda r: str(r.get("run_id")))[0]

    mode_rank = {"formal": 0, "overfit": 1, "smoke": 2, "unknown": 3}
    candidates_sorted = sorted(
        candidates,
        key=lambda r: (
            mode_rank.get(str(r.get("mode", "unknown")).lower(), 9),
            str(r.get("run_id")),
        ),
    )
    return candidates_sorted[0]


def compute_all_statistics(
    runs_doc: Mapping[str, Any],
    cfg: Mapping[str, Any],
    data_audit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute per-seed tables, cohort summaries, comparability audit, paired deltas, and per-chip records."""
    all_runs = list(runs_doc.get("runs") or [])
    # Use the training-code revision resolved at collection time (or resolve it now) so
    # publication checks here match collect_results exactly.
    if cfg["collection_and_audit"].get("publication_training_spec", "auto") == "auto" and runs_doc.get(
        "publication_training_spec"
    ):
        publication_training_spec = str(runs_doc["publication_training_spec"])
    else:
        publication_training_spec = resolve_publication_training_spec(all_runs, cfg)
    cfg = with_resolved_training_spec(cfg, publication_training_spec)
    zero_policy = cfg["frozen_inference"].get("zero_denominator_policy", "return_zero")
    expected_seeds: list[int] = list(cfg["seeds"]["expected_seeds"])
    ddof = int(cfg["statistics"].get("sample_sd_ddof", 1))
    boot_cfg = cfg["statistics"]["bootstrap"]

    # Enforce publication inclusion rules deterministically
    included_runs: list[dict[str, Any]] = []
    excluded_runs_count = 0
    for r in all_runs:
        pub_ok, _ = assess_run_publication_status(r, cfg)
        if r.get("publication_included") and pub_ok:
            included_runs.append(deepcopy(dict(r)))
        else:
            excluded_runs_count += 1

    # 1. Per-seed metrics table & per-chip table
    metrics_per_seed_rows: list[dict[str, Any]] = []
    per_chip_rows: list[dict[str, Any]] = []
    per_chip_macro_summary: list[dict[str, Any]] = []
    validation_anomalies: list[dict[str, Any]] = []

    # Cache bootstrap results per (run_id, cohort, metric)
    boot_cache: dict[tuple[str, str, str], dict[str, Any]] = {}

    for run in included_runs:
        exp = str(run["experiment"])
        seed = int(run["seed"])
        protocol = str(run.get("protocol") or "unknown")
        run_id = str(run["run_id"])
        metrics_by_cohort = run.get("metrics") or {}

        for cohort in sorted(metrics_by_cohort.keys()):
            raw_m = metrics_by_cohort[cohort]
            if not isinstance(raw_m, Mapping):
                continue
            consistency = check_metric_consistency(raw_m, zero_denom_policy=zero_policy)
            recomputed = consistency.get("recomputed") or {}
            tp = raw_m.get("tp")
            fp = raw_m.get("fp")
            fn = raw_m.get("fn")
            tn = raw_m.get("tn")
            samples = raw_m.get("samples")

            for metric in METRIC_KEYS:
                rep_raw = raw_m.get(metric)
                rep_val, val_issues = validate_metric_value(metric, rep_raw, allow_none=True)
                rec_val = recomputed.get(metric) if recomputed else None
                if val_issues:
                    validation_anomalies.append(
                        {
                            "run_id": run_id,
                            "experiment": exp,
                            "seed": seed,
                            "cohort": cohort,
                            "metric": metric,
                            "raw_value": rep_raw,
                            "issues": val_issues,
                        }
                    )

                boot_res = _compute_run_cohort_bootstrap(run, cohort, metric, cfg, data_audit)
                boot_cache[(run_id, cohort, metric)] = boot_res

                abs_diff = (
                    abs(rep_val - float(rec_val))
                    if (rep_val is not None and rec_val is not None and is_finite_number(rec_val))
                    else None
                )
                metric_valid = (rep_val is not None) and (not val_issues) and (consistency.get("consistent") is not False)

                metrics_per_seed_rows.append(
                    {
                        "run_id": run_id,
                        "experiment": exp,
                        "seed": seed,
                        "mode": run.get("mode"),
                        "protocol": protocol,
                        "dataset_cohort": cohort,
                        "selected_branch": run.get("selected_branch"),
                        "model_selection_source": run.get("model_selection_source"),
                        "metric": metric,
                        "reported_value": rep_val,
                        "recomputed_value": rec_val,
                        "abs_diff": abs_diff,
                        "metric_valid": metric_valid,
                        "consistency_checked": consistency.get("checked"),
                        "consistency_ok": consistency.get("consistent"),
                        "consistency_reasons": ";".join(consistency.get("reasons") or []),
                        "validation_issues": ";".join(val_issues),
                        "zero_denom_policy": zero_policy,
                        "tp": tp,
                        "fp": fp,
                        "fn": fn,
                        "tn": tn,
                        "samples": samples,
                        "ci_status": boot_res.get("status"),
                        "ci_reason": boot_res.get("reason") or "",
                        "ci_method": boot_res.get("method") or "",
                        "ci_n_blocks": boot_res.get("n_blocks"),
                        "ci_n_iters": boot_res.get("n_iters"),
                        "ci_low": boot_res.get("ci_low"),
                        "ci_high": boot_res.get("ci_high"),
                        "split_sha256": run.get("split_sha256") or "",
                        "checkpoint_sha256": run.get("checkpoint_sha256") or "",
                        "eval_manifest_sha256": (run.get("eval_manifests") or {}).get(cohort, ""),
                    }
                )

            # Extract per-chip records if available for this cohort
            raw_pc = (run.get("per_chip") or {}).get(cohort)
            if raw_pc:
                enriched_pc = _enrich_per_chip_with_manifest_blocks(raw_pc, cohort, data_audit)
                chip_ious_zero: list[float] = []
                chip_tp_sum, chip_fp_sum, chip_fn_sum, chip_tn_sum = 0, 0, 0, 0
                counts_complete = True

                for rec in enriched_pc:
                    c_tp = rec.get("tp")
                    c_fp = rec.get("fp")
                    c_fn = rec.get("fn")
                    c_tn = rec.get("tn")
                    rec_metrics: dict[str, Any] = {}
                    if all(
                        isinstance(x, int) and not isinstance(x, bool) and x >= 0
                        for x in (c_tp, c_fp, c_fn, c_tn)
                    ):
                        chip_tp_sum += int(c_tp)
                        chip_fp_sum += int(c_fp)
                        chip_fn_sum += int(c_fn)
                        chip_tn_sum += int(c_tn)
                        rec_metrics = compute_pooled_metrics_from_counts(
                            int(c_tp), int(c_fp), int(c_fn), int(c_tn), zero_denom_policy=zero_policy
                        )
                        if rec_metrics.get("building_iou") is not None:
                            chip_ious_zero.append(float(rec_metrics["building_iou"]))
                    else:
                        counts_complete = False

                    per_chip_rows.append(
                        {
                            "run_id": run_id,
                            "experiment": exp,
                            "seed": seed,
                            "protocol": protocol,
                            "dataset_cohort": cohort,
                            "chip_index": rec.get("index"),
                            "name": rec.get("name"),
                            "chip": rec.get("chip"),
                            "block_id": rec.get("block_id") or "",
                            "block_source": rec.get("block_source") or "missing",
                            "tp": c_tp,
                            "fp": c_fp,
                            "fn": c_fn,
                            "tn": c_tn,
                            "gt_building_pixels": rec.get("gt_building_pixels"),
                            "pred_building_pixels": rec.get("pred_building_pixels"),
                            "reported_building_iou": rec.get("building_iou"),
                            "recomputed_building_iou_zero_denom": rec_metrics.get("building_iou"),
                            "reported_building_dice": rec.get("building_dice"),
                            "recomputed_building_dice_zero_denom": rec_metrics.get("building_dice"),
                            "recomputed_building_precision": rec_metrics.get("building_precision"),
                            "recomputed_building_recall": rec_metrics.get("building_recall"),
                            "source_per_chip_zero_denom_policy": (
                                "return_one_if_empty_union (exp_F_nc_uda.py evaluate_with_per_chip_breakdown)"
                            ),
                        }
                    )

                pooled_from_chips = (
                    compute_pooled_metrics_from_counts(
                        chip_tp_sum, chip_fp_sum, chip_fn_sum, chip_tn_sum, zero_denom_policy=zero_policy
                    )
                    if counts_complete
                    else None
                )
                macro_summary = summarize_series(chip_ious_zero, ddof=1) if chip_ious_zero else {"n": 0, "mean": None, "sd": None}
                per_chip_macro_summary.append(
                    {
                        "run_id": run_id,
                        "experiment": exp,
                        "seed": seed,
                        "cohort": cohort,
                        "num_chips": len(enriched_pc),
                        "pooled_building_iou_from_chip_sums": pooled_from_chips["building_iou"] if pooled_from_chips else None,
                        "reported_pooled_building_iou": raw_m.get("building_iou"),
                        "macro_mean_per_chip_iou_zero_denom": macro_summary.get("mean"),
                        "macro_sd_per_chip_iou_zero_denom": macro_summary.get("sd"),
                        "note": "Primary metric is pooled building IoU = TP/(TP+FP+FN); macro per-chip mean is shown separately for diagnostic comparison only.",
                    }
                )

    # 2. Cohort summaries across seeds
    has_vegas_test = any("vegas_test" in (r.get("metrics") or {}) for r in included_runs)
    default_cohorts = ["vegas_val", "nc_charlotte"] + (["vegas_test"] if has_vegas_test else [])

    # Group included runs by (experiment, protocol, dataset_cohort, compat_sig)
    cohort_groups: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    observed_triples: set[tuple[str, str, str]] = set()
    sig_details_by_triple: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = {}

    for run in included_runs:
        exp = str(run["experiment"])
        protocol = str(run.get("protocol") or "unknown")
        for cohort in sorted((run.get("metrics") or {}).keys()):
            triple = (exp, protocol, cohort)
            observed_triples.add(triple)
            sig_hash, sig_details = _cohort_compatibility_signature(run, cohort)
            sig_details_by_triple.setdefault(triple, {})[sig_hash] = sig_details
            gkey = (exp, protocol, cohort, sig_hash)
            grp = cohort_groups.setdefault(
                gkey,
                {
                    "experiment": exp,
                    "protocol": protocol,
                    "dataset_cohort": cohort,
                    "cohort_signature": sig_hash,
                    "signature_details": sig_details,
                    "runs": [],
                },
            )
            grp["runs"].append(run)

    # Add missing canonical cohorts with n=0 so absent groups remain explicit and never default to zero
    for exp in CANONICAL_EXPERIMENTS:
        exp_proto = cfg["experiment_mappings"][exp]["expected_protocol"]
        for cohort in default_cohorts:
            if not any(t[0] == exp and t[2] == cohort for t in observed_triples):
                gkey = (exp, exp_proto, cohort, "missing")
                cohort_groups[gkey] = {
                    "experiment": exp,
                    "protocol": exp_proto,
                    "dataset_cohort": cohort,
                    "cohort_signature": "missing",
                    "signature_details": {},
                    "runs": [],
                }

    summary_stat_rows: list[dict[str, Any]] = []
    sorted_group_keys = sorted(
        cohort_groups.keys(),
        key=lambda k: (
            CANONICAL_EXPERIMENTS.index(k[0]) if k[0] in CANONICAL_EXPERIMENTS else 999,
            k[2],
            k[1],
            k[3],
        ),
    )

    for gkey in sorted_group_keys:
        grp = cohort_groups[gkey]
        exp = grp["experiment"]
        protocol = grp["protocol"]
        cohort = grp["dataset_cohort"]
        sig_hash = grp["cohort_signature"]
        grp_runs = grp["runs"]

        triple = (exp, protocol, cohort)
        all_sigs = sig_details_by_triple.get(triple, {})
        cohort_compatible = len(all_sigs) <= 1
        incompat_reasons: list[str] = []
        if len(all_sigs) > 1:
            ref_sig = next(iter(all_sigs.values()))
            for other_hash, other_sig in all_sigs.items():
                if other_sig is not ref_sig:
                    incompat_reasons.extend(_signature_diff_reasons(ref_sig, other_sig))
            incompat_reasons = list(dict.fromkeys(incompat_reasons))

        run_by_seed: dict[int, dict[str, Any]] = {}
        for r in grp_runs:
            run_by_seed[int(r["seed"])] = r

        observed_seeds = sorted(run_by_seed.keys())
        union_expected = sorted(set(expected_seeds) | set(observed_seeds))
        missing_seeds = [s for s in union_expected if s not in run_by_seed]
        is_reference_only = bool(cfg["experiment_mappings"].get(exp, {}).get("is_reference_only", False))

        for metric in METRIC_KEYS:
            valid_vals: list[float] = []
            valid_seeds: list[int] = []
            invalid_seeds: list[int] = []

            for s in observed_seeds:
                r = run_by_seed[s]
                raw_m = (r.get("metrics") or {}).get(cohort) or {}
                consistency = check_metric_consistency(raw_m, zero_denom_policy=zero_policy)
                val, issues = validate_metric_value(metric, raw_m.get(metric), allow_none=True)
                if val is not None and not issues and consistency.get("consistent") is not False:
                    valid_vals.append(val)
                    valid_seeds.append(s)
                else:
                    invalid_seeds.append(s)

            stats = summarize_series(valid_vals, ddof=ddof)
            summary_stat_rows.append(
                {
                    "experiment": exp,
                    "protocol": protocol,
                    "dataset_cohort": cohort,
                    "cohort_signature": sig_hash,
                    "cohort_compatible": cohort_compatible,
                    "incompatibility_reasons": ";".join(incompat_reasons),
                    "is_reference_only": is_reference_only,
                    "metric": metric,
                    "n": stats["n"],
                    "mean": stats["mean"],
                    "sd": stats["sd"],
                    "sd_definition": "sample_sd_ddof1_missing_if_n_lt_2",
                    "min": stats["min"],
                    "max": stats["max"],
                    "available_seeds": ";".join(str(s) for s in valid_seeds),
                    "missing_seeds": ";".join(str(s) for s in sorted(set(missing_seeds) | set(invalid_seeds))),
                    "invalid_or_inconsistent_seeds": ";".join(str(s) for s in invalid_seeds),
                    "zero_denom_policy": zero_policy,
                    "architecture_family": grp["signature_details"].get("architecture_family", ""),
                    "model_selection_source": grp["signature_details"].get("model_selection_source", ""),
                }
            )

    # 3. Comparability audit and paired deltas
    comp_specs = cfg["collection_and_audit"].get("paired_comparisons") or []
    all_observed_seeds = sorted(
        {
            int(r["seed"])
            for r in all_runs
            if isinstance(r.get("seed"), int) and not isinstance(r.get("seed"), bool)
        }
    )
    audit_seeds = sorted(set(expected_seeds) | set(all_observed_seeds))
    audit_cohorts = ["vegas_val", "nc_charlotte"] + (["vegas_test"] if has_vegas_test else [])

    comparability_rows: list[dict[str, Any]] = []
    paired_delta_rows: list[dict[str, Any]] = []

    for comp in comp_specs:
        comp_id = comp["comparison_id"]
        lhs_exp = comp["lhs"]
        rhs_exp = comp["rhs"]
        claim_scope = comp.get("claim_scope", "")

        for cohort in audit_cohorts:
            eligible_pairs_by_seed: dict[int, tuple[Mapping[str, Any], Mapping[str, Any]]] = {}
            excluded_or_unmatched_seeds: list[int] = []
            ineligible_reasons_pool: list[str] = []

            for seed in audit_seeds:
                lhs_run = _select_representative_run_for_audit(all_runs, lhs_exp, seed, cfg)
                rhs_run = _select_representative_run_for_audit(all_runs, rhs_exp, seed, cfg)
                elig = evaluate_pair_eligibility(lhs_run, rhs_run, comp, cohort, cfg=cfg)

                l_eval_man = (lhs_run.get("eval_manifests") or {}).get(cohort) if lhs_run else None
                r_eval_man = (rhs_run.get("eval_manifests") or {}).get(cohort) if rhs_run else None
                eval_man_match: bool | None = (
                    (l_eval_man == r_eval_man) if (l_eval_man and r_eval_man) else None
                )

                l_split = lhs_run.get("split_sha256") if lhs_run else None
                r_split = rhs_run.get("split_sha256") if rhs_run else None
                split_match: bool | None = (
                    (l_split == r_split) if (l_split and r_split) else None
                )

                l_init = lhs_run.get("init_checkpoint_sha256") if lhs_run else None
                r_init = rhs_run.get("init_checkpoint_sha256") if rhs_run else None
                l_ckpt = lhs_run.get("checkpoint_sha256") if lhs_run else None
                r_ckpt = rhs_run.get("checkpoint_sha256") if rhs_run else None
                l_enc = lhs_run.get("encoder_checkpoint_sha256") if lhs_run else None
                r_enc = rhs_run.get("encoder_checkpoint_sha256") if rhs_run else None

                shared_source_b_ckpt: bool | None = None
                if comp_id == "F_minus_B-continued":
                    shared_source_b_ckpt = (l_init == r_init) if (l_init and r_init) else None
                elif comp_id in {"F_minus_B", "B-continued_minus_B"}:
                    shared_source_b_ckpt = (l_init == r_ckpt) if (l_init and r_ckpt) else None

                shared_simclr_encoder: bool | None = None
                if comp_id == "D_minus_C":
                    shared_simclr_encoder = (l_enc == r_enc) if (l_enc and r_enc) else None

                comparability_rows.append(
                    {
                        "comparison_id": comp_id,
                        "lhs_experiment": lhs_exp,
                        "rhs_experiment": rhs_exp,
                        "dataset_cohort": cohort,
                        "seed": seed,
                        "claim_scope": claim_scope,
                        "eligibility_status": elig["status"],
                        "reasons": ";".join(elig.get("reasons") or []),
                        "lhs_run_id": lhs_run.get("run_id") if lhs_run else "",
                        "rhs_run_id": rhs_run.get("run_id") if rhs_run else "",
                        "lhs_mode": lhs_run.get("mode") if lhs_run else "missing",
                        "rhs_mode": rhs_run.get("mode") if rhs_run else "missing",
                        "lhs_publication_included": lhs_run.get("publication_included") if lhs_run else False,
                        "rhs_publication_included": rhs_run.get("publication_included") if rhs_run else False,
                        "lhs_protocol": lhs_run.get("protocol") if lhs_run else "missing",
                        "rhs_protocol": rhs_run.get("protocol") if rhs_run else "missing",
                        "lhs_selected_branch": lhs_run.get("selected_branch") if lhs_run else "missing",
                        "rhs_selected_branch": rhs_run.get("selected_branch") if rhs_run else "missing",
                        "lhs_model_selection_source": lhs_run.get("model_selection_source") if lhs_run else "missing",
                        "rhs_model_selection_source": rhs_run.get("model_selection_source") if rhs_run else "missing",
                        "split_sha256_match": split_match,
                        "eval_manifest_sha256_match": eval_man_match,
                        "shared_source_b_checkpoint": shared_source_b_ckpt,
                        "shared_simclr_encoder": shared_simclr_encoder,
                        "lhs_checkpoint_sha256": l_ckpt or "",
                        "rhs_checkpoint_sha256": r_ckpt or "",
                        "lhs_init_checkpoint_sha256": l_init or "",
                        "rhs_init_checkpoint_sha256": r_init or "",
                        "lhs_encoder_checkpoint_sha256": l_enc or "",
                        "rhs_encoder_checkpoint_sha256": r_enc or "",
                        "lhs_max_iters": lhs_run.get("max_iters") if lhs_run else None,
                        "rhs_max_iters": rhs_run.get("max_iters") if rhs_run else None,
                    }
                )

                if elig["status"] == "eligible" and lhs_run is not None and rhs_run is not None:
                    eligible_pairs_by_seed[seed] = (lhs_run, rhs_run)
                else:
                    excluded_or_unmatched_seeds.append(seed)
                    ineligible_reasons_pool.extend(
                        f"seed_{seed}:{r}" for r in (elig.get("reasons") or [])
                    )

            # Compute paired deltas ONLY for eligible pairs
            for metric in METRIC_KEYS:
                deltas_for_metric: list[float] = []
                paired_seeds_for_metric: list[int] = []
                metric_excluded_seeds: list[int] = list(excluded_or_unmatched_seeds)

                for seed in sorted(eligible_pairs_by_seed.keys()):
                    lhs_run, rhs_run = eligible_pairs_by_seed[seed]
                    l_raw = ((lhs_run.get("metrics") or {}).get(cohort) or {}).get(metric)
                    r_raw = ((rhs_run.get("metrics") or {}).get(cohort) or {}).get(metric)
                    l_val, l_issues = validate_metric_value(metric, l_raw, allow_none=True)
                    r_val, r_issues = validate_metric_value(metric, r_raw, allow_none=True)
                    l_chk = check_metric_consistency(
                        (lhs_run.get("metrics") or {}).get(cohort), zero_denom_policy=zero_policy
                    )
                    r_chk = check_metric_consistency(
                        (rhs_run.get("metrics") or {}).get(cohort), zero_denom_policy=zero_policy
                    )

                    if (
                        l_val is None
                        or r_val is None
                        or l_issues
                        or r_issues
                        or l_chk.get("consistent") is False
                        or r_chk.get("consistent") is False
                    ):
                        metric_excluded_seeds.append(seed)
                        continue

                    delta = float(l_val) - float(r_val)
                    deltas_for_metric.append(delta)
                    paired_seeds_for_metric.append(seed)

                    # Paired spatial block bootstrap CI when per-chip counts and manifest block IDs exist
                    if not boot_cfg.get("enabled", True) or int(boot_cfg.get("n_iters", 0)) < 1:
                        p_boot: dict[str, Any] = {
                            "status": "omitted",
                            "reason": "bootstrap_disabled",
                            "method": "",
                            "n_blocks": 0,
                            "ci_low": None,
                            "ci_high": None,
                        }
                    else:
                        l_pc = (lhs_run.get("per_chip") or {}).get(cohort) or []
                        r_pc = (rhs_run.get("per_chip") or {}).get(cohort) or []
                        if not l_pc or not r_pc:
                            p_boot = {
                                "status": "omitted",
                                "reason": "missing_per_chip_counts_for_paired_bootstrap",
                                "method": "",
                                "n_blocks": 0,
                                "ci_low": None,
                                "ci_high": None,
                            }
                        else:
                            l_enr = _enrich_per_chip_with_manifest_blocks(l_pc, cohort, data_audit)
                            r_enr = _enrich_per_chip_with_manifest_blocks(r_pc, cohort, data_audit)
                            p_boot = paired_spatial_block_bootstrap_ci(
                                lhs_per_chip_rows=l_enr,
                                rhs_per_chip_rows=r_enr,
                                metric=metric,
                                n_iters=int(boot_cfg.get("n_iters", 1000)),
                                seed=int(boot_cfg.get("seed", 42)),
                                confidence_level=float(boot_cfg.get("confidence_level", 0.95)),
                                zero_denom_policy=zero_policy,
                            )

                    paired_delta_rows.append(
                        {
                            "comparison_id": comp_id,
                            "lhs_experiment": lhs_exp,
                            "rhs_experiment": rhs_exp,
                            "dataset_cohort": cohort,
                            "claim_scope": claim_scope,
                            "row_type": "per_seed",
                            "seed": seed,
                            "pair_status": "eligible",
                            "eligibility_reasons": "",
                            "metric": metric,
                            "lhs_value": l_val,
                            "rhs_value": r_val,
                            "delta": delta,
                            "delta_percentage_points": delta * 100.0,
                            "n_pairs": 1,
                            "mean_delta": delta,
                            "sd_delta": None,
                            "sd_definition": "sample_sd_ddof1_missing_if_n_lt_2",
                            "paired_seeds": str(seed),
                            "excluded_or_unmatched_seeds": "",
                            "ci_status": p_boot.get("status"),
                            "ci_reason": p_boot.get("reason") or "",
                            "ci_method": p_boot.get("method") or "",
                            "ci_n_blocks": p_boot.get("n_blocks"),
                            "ci_low": p_boot.get("ci_low"),
                            "ci_high": p_boot.get("ci_high"),
                        }
                    )

                d_summary = summarize_series(deltas_for_metric, ddof=ddof)
                summary_status = "eligible_summary" if d_summary["n"] > 0 else "no_eligible_pairs"
                paired_delta_rows.append(
                    {
                        "comparison_id": comp_id,
                        "lhs_experiment": lhs_exp,
                        "rhs_experiment": rhs_exp,
                        "dataset_cohort": cohort,
                        "claim_scope": claim_scope,
                        "row_type": "summary",
                        "seed": "",
                        "pair_status": summary_status,
                        "eligibility_reasons": ";".join(list(dict.fromkeys(ineligible_reasons_pool))),
                        "metric": metric,
                        "lhs_value": None,
                        "rhs_value": None,
                        "delta": None,
                        "delta_percentage_points": (
                            float(d_summary["mean"]) * 100.0
                            if d_summary["mean"] is not None
                            else None
                        ),
                        "n_pairs": d_summary["n"],
                        "mean_delta": d_summary["mean"],
                        "sd_delta": d_summary["sd"],
                        "sd_definition": "sample_sd_ddof1_missing_if_n_lt_2",
                        "paired_seeds": ";".join(str(s) for s in sorted(paired_seeds_for_metric)),
                        "excluded_or_unmatched_seeds": ";".join(
                            str(s) for s in sorted(set(metric_excluded_seeds))
                        ),
                        "ci_status": "not_applicable_to_seed_aggregate",
                        "ci_reason": "spatial_bootstrap_applies_to_within_run_spatial_blocks_not_across_seeds",
                        "ci_method": "",
                        "ci_n_blocks": None,
                        "ci_low": None,
                        "ci_high": None,
                    }
                )

    statistics_summary: dict[str, Any] = {
        "schema_version": cfg["schema_version"],
        "generated_at_utc": _utc_now_iso(),
        "total_runs_in_input": len(all_runs),
        "publication_included_runs": len(included_runs),
        "publication_excluded_runs": excluded_runs_count,
        "publication_training_spec": publication_training_spec,
        "expected_seeds": expected_seeds,
        "zero_denominator_policy": zero_policy,
        "sample_sd_ddof": ddof,
        "per_chip_available": len(per_chip_rows) > 0,
        "per_chip_macro_vs_pooled_comparison": per_chip_macro_summary,
        "validation_anomalies": validation_anomalies,
        "metrics_per_seed_count": len(metrics_per_seed_rows),
        "summary_statistics_count": len(summary_stat_rows),
        "comparability_audit_count": len(comparability_rows),
        "paired_deltas_count": len(paired_delta_rows),
        "statistical_caution": (
            "A single seed cannot estimate seed-to-seed variability. With multiple seeds, do not infer "
            "statistical significance solely from a small seed count or overlapping error bars. "
            "Spatial block bootstrap CIs reflect spatial sampling uncertainty within a single "
            "evaluation set, distinct from random-seed training variability."
        ),
    }

    return {
        "metrics_per_seed_rows": metrics_per_seed_rows,
        "summary_stat_rows": summary_stat_rows,
        "comparability_rows": comparability_rows,
        "paired_delta_rows": paired_delta_rows,
        "per_chip_rows": per_chip_rows,
        "statistics_summary": statistics_summary,
    }


METRICS_PER_SEED_FIELDS: tuple[str, ...] = (
    "run_id",
    "experiment",
    "seed",
    "mode",
    "protocol",
    "dataset_cohort",
    "selected_branch",
    "model_selection_source",
    "metric",
    "reported_value",
    "recomputed_value",
    "abs_diff",
    "metric_valid",
    "consistency_checked",
    "consistency_ok",
    "consistency_reasons",
    "validation_issues",
    "zero_denom_policy",
    "tp",
    "fp",
    "fn",
    "tn",
    "samples",
    "ci_status",
    "ci_reason",
    "ci_method",
    "ci_n_blocks",
    "ci_n_iters",
    "ci_low",
    "ci_high",
    "split_sha256",
    "checkpoint_sha256",
    "eval_manifest_sha256",
)

SUMMARY_STATISTICS_FIELDS: tuple[str, ...] = (
    "experiment",
    "protocol",
    "dataset_cohort",
    "cohort_signature",
    "cohort_compatible",
    "incompatibility_reasons",
    "is_reference_only",
    "metric",
    "n",
    "mean",
    "sd",
    "sd_definition",
    "min",
    "max",
    "available_seeds",
    "missing_seeds",
    "invalid_or_inconsistent_seeds",
    "zero_denom_policy",
    "architecture_family",
    "model_selection_source",
)

COMPARABILITY_AUDIT_FIELDS: tuple[str, ...] = (
    "comparison_id",
    "lhs_experiment",
    "rhs_experiment",
    "dataset_cohort",
    "seed",
    "claim_scope",
    "eligibility_status",
    "reasons",
    "lhs_run_id",
    "rhs_run_id",
    "lhs_mode",
    "rhs_mode",
    "lhs_publication_included",
    "rhs_publication_included",
    "lhs_protocol",
    "rhs_protocol",
    "lhs_selected_branch",
    "rhs_selected_branch",
    "lhs_model_selection_source",
    "rhs_model_selection_source",
    "split_sha256_match",
    "eval_manifest_sha256_match",
    "shared_source_b_checkpoint",
    "shared_simclr_encoder",
    "lhs_checkpoint_sha256",
    "rhs_checkpoint_sha256",
    "lhs_init_checkpoint_sha256",
    "rhs_init_checkpoint_sha256",
    "lhs_encoder_checkpoint_sha256",
    "rhs_encoder_checkpoint_sha256",
    "lhs_max_iters",
    "rhs_max_iters",
)

PAIRED_DELTAS_FIELDS: tuple[str, ...] = (
    "comparison_id",
    "lhs_experiment",
    "rhs_experiment",
    "dataset_cohort",
    "claim_scope",
    "row_type",
    "seed",
    "pair_status",
    "eligibility_reasons",
    "metric",
    "lhs_value",
    "rhs_value",
    "delta",
    "delta_percentage_points",
    "n_pairs",
    "mean_delta",
    "sd_delta",
    "sd_definition",
    "paired_seeds",
    "excluded_or_unmatched_seeds",
    "ci_status",
    "ci_reason",
    "ci_method",
    "ci_n_blocks",
    "ci_low",
    "ci_high",
)

PER_CHIP_FIELDS: tuple[str, ...] = (
    "run_id",
    "experiment",
    "seed",
    "protocol",
    "dataset_cohort",
    "chip_index",
    "name",
    "chip",
    "block_id",
    "block_source",
    "tp",
    "fp",
    "fn",
    "tn",
    "gt_building_pixels",
    "pred_building_pixels",
    "reported_building_iou",
    "recomputed_building_iou_zero_denom",
    "reported_building_dice",
    "recomputed_building_dice_zero_denom",
    "recomputed_building_precision",
    "recomputed_building_recall",
    "source_per_chip_zero_denom_policy",
)


def compute_and_write_statistics(
    cfg: Mapping[str, Any],
    input_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Read normalized collection artifacts, compute statistics, and write CSV/JSON outputs."""
    src_dir = Path(input_dir) if input_dir is not None else Path(cfg["paths"]["output_dir"])
    runs_path = src_dir / "normalized_runs.json"
    if not runs_path.is_file():
        raise FileNotFoundError(
            f"normalized_runs.json not found in {src_dir}. Run inventory/collection first."
        )
    runs_doc = json.loads(runs_path.read_text(encoding="utf-8-sig"))

    data_audit_path = src_dir / "data_audit.json"
    data_audit = (
        json.loads(data_audit_path.read_text(encoding="utf-8-sig"))
        if data_audit_path.is_file()
        else None
    )

    out_dir = _prepare_stats_output_dir(
        cfg["paths"]["output_dir"],
        input_dir=src_dir,
        overwrite=bool(cfg["paths"].get("overwrite_analysis", False)),
    )

    results = compute_all_statistics(runs_doc=runs_doc, cfg=cfg, data_audit=data_audit)

    _write_csv(out_dir / "metrics_per_seed.csv", METRICS_PER_SEED_FIELDS, results["metrics_per_seed_rows"])
    _write_csv(out_dir / "summary_statistics.csv", SUMMARY_STATISTICS_FIELDS, results["summary_stat_rows"])
    _write_csv(out_dir / "comparability_audit.csv", COMPARABILITY_AUDIT_FIELDS, results["comparability_rows"])
    _write_csv(out_dir / "paired_deltas.csv", PAIRED_DELTAS_FIELDS, results["paired_delta_rows"])
    if results["per_chip_rows"]:
        _write_csv(out_dir / "per_chip_metrics.csv", PER_CHIP_FIELDS, results["per_chip_rows"])
    (out_dir / "statistics_summary.json").write_text(
        json.dumps(results["statistics_summary"], indent=2), encoding="utf-8"
    )
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compute cohort statistics, comparability audits, paired effects, and spatial block bootstrap CIs."
    )
    p.add_argument("--config", default=None, help="Path to analysis_config JSON")
    p.add_argument(
        "--input_dir",
        default=None,
        help="Directory containing normalized_runs.json and data_audit.json (defaults to config output_dir)",
    )
    p.add_argument("--output_dir", default=None, help="Output directory for statistical CSV/JSON files")
    p.add_argument(
        "--overwrite_analysis",
        action="store_true",
        help="Allow overwriting existing statistical artifacts in output_dir",
    )
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    overrides: dict[str, Any] = {"paths": {}}
    if args.output_dir is not None:
        overrides["paths"]["output_dir"] = args.output_dir
    if args.overwrite_analysis:
        overrides["paths"]["overwrite_analysis"] = True

    cfg = load_config(args.config, overrides=overrides if overrides["paths"] else None)
    results = compute_and_write_statistics(cfg=cfg, input_dir=args.input_dir)
    ss = results["statistics_summary"]
    print(
        f"Computed statistics for {ss['publication_included_runs']} included run(s) "
        f"({ss['publication_excluded_runs']} excluded); "
        f"per_seed_rows={ss['metrics_per_seed_count']}, "
        f"paired_rows={ss['paired_deltas_count']}, "
        f"per_chip_available={ss['per_chip_available']}.",
        flush=True,
    )
    return results


if __name__ == "__main__":
    main()
