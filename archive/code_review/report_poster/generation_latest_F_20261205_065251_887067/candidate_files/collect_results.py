"""Version-aware result inventory, schema adapters, data/run audits, and normalized exports.

CPU-only collector using Python standard library modules (plus optional Pillow via
analysis_core for mask value auditing). Never imports training scripts, PyTorch,
torch_xla, or MMSegmentation, and never invokes checkpoint inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any

try:
    from . import analysis_core as core
except ImportError:
    import analysis_core as core


SCHEMA_ADAPTER_DOCUMENTATION: dict[str, Any] = {
    "description": (
        "Documented mapping from raw experiment outputs to normalized analysis schema. "
        "Adapters read only existing JSON/JSONL/CSV/manifest artifacts without assuming all "
        "experiments share Experiment F's nested schema."
    ),
    "experiments": {
        "A": {
            "source_reference": "experiments_A_to_F_complete/exp_A_supervised_fewshot.py::main",
            "directory_layout": "<work_dir>/seed_<seed>/<mode>/",
            "files": {
                "run_config": "run_config.json",
                "model_config": "model_config.json",
                "history": "history.jsonl (rows: iter, loss, vegas_val, optional overfit_train)",
                "summary": "metrics_summary.json",
            },
            "summary_pointers": {
                "experiment": "/experiment ('A')",
                "seed": "/seed",
                "mode": "/mode ('smoke'|'overfit'|'formal')",
                "best_val_iou_reported": "/best_vegas_building_iou",
                "vegas_val": "/vegas_val_metrics",
                "nc_charlotte": "/nc_charlotte_protocol1_metrics (null if no reference masks; omitted in diagnostics)",
            },
            "selected_branch": "single_model (random-init MMSeg UNet+FCNHead)",
            "model_selection": "Vegas val building_iou",
        },
        "B": {
            "source_reference": "experiments_A_to_F_complete/exp_B_vegas_semisup.py::main",
            "directory_layout": "<work_dir>/seed_<seed>/<mode>/",
            "files": {
                "run_config": "run_config.json (method='mean_teacher')",
                "model_config": "model_config.json",
                "history": (
                    "history.jsonl (rows: iter, loss, loss_sup, loss_unsup, w_u, "
                    "valid_pseudo_ratio, building_pseudo_ratio, vegas_val, vegas_val_student)"
                ),
                "summary": "metrics_summary.json",
            },
            "summary_pointers": {
                "experiment": "/experiment ('B')",
                "selected_model": "/selected_model ('teacher')",
                "best_val_iou_reported": "/best_vegas_building_iou",
                "vegas_val": "/vegas_val_metrics",
                "nc_charlotte": "/nc_charlotte_protocol1_metrics",
            },
            "checkpoint_metadata": "state_dict == teacher_state_dict; student_state_dict stored separately",
            "selected_branch": "teacher (EMA of student)",
            "model_selection": "Vegas val Teacher building_iou",
        },
        "B-continued": {
            "source_reference": "experiments_A_to_F_complete/exp_B_continued_control.py::main",
            "directory_layout": "<work_dir>/seed_<seed>/<mode>/",
            "files": {
                "run_config": (
                    "run_config.json (method='mean_teacher_continued_control', "
                    "init_checkpoint_sha256, additional_budget)"
                ),
                "model_config": "model_config.json",
                "history": "history.jsonl (same fields as Experiment B)",
                "summary": "metrics_summary.json",
            },
            "summary_pointers": {
                "experiment": "/experiment ('B-continued')",
                "init_checkpoint_sha256": "/init_checkpoint_sha256",
                "selected_model": "/selected_model ('teacher')",
                "best_val_iou_reported": "/best_vegas_building_iou",
                "vegas_val": "/vegas_val_metrics",
                "nc_charlotte": "/nc_charlotte_protocol1_metrics",
            },
            "selected_branch": "teacher",
            "model_selection": "Vegas val Teacher building_iou",
        },
        "C": {
            "source_reference": (
                "experiments_A_to_F_complete/exp_C_simclr_pretrain_and_fewshot.py::"
                "run_pretrain_stage & run_finetune_stage"
            ),
            "directory_layout": "<work_dir>/seed_<seed>/<mode>/{pretrain,finetune}/",
            "files": {
                "pretrain_config": "pretrain/pretrain_config.json (stage='pretrain', simclr_iters, simclr_lr)",
                "pretrain_history": "pretrain/pretrain_history.jsonl (rows: iter, loss, lr; NT-Xent loss kept separate)",
                "pretrain_export": "pretrain/simclr_encoder.pth (encoder_state_dict)",
                "finetune_config": "finetune/run_config.json (stage='finetune', encoder_checkpoint_sha256)",
                "finetune_history": "finetune/history.jsonl (rows: iter, loss, vegas_val)",
                "finetune_summary": "finetune/metrics_summary.json",
            },
            "summary_pointers": {
                "experiment": "/experiment ('C')",
                "best_val_iou_reported": "/best_vegas_building_iou",
                "vegas_val": "/vegas_val_metrics",
                "nc_charlotte": "/nc_charlotte_protocol1_metrics",
            },
            "selected_branch": "single_model (SimCLR encoder init + random decoder/head)",
            "model_selection": "Vegas val building_iou (finetune stage)",
        },
        "D": {
            "source_reference": "experiments_A_to_F_complete/exp_D_simclr_semisup.py::main",
            "directory_layout": "<work_dir>/seed_<seed>/<mode>/",
            "files": {
                "run_config": (
                    "run_config.json (method='mean_teacher', "
                    "architecture='mmseg_1.2.2_unet_fcn_bn_aux0.4_simclr_init', "
                    "encoder_checkpoint_sha256)"
                ),
                "model_config": "model_config.json",
                "history": "history.jsonl (same fields as Experiment B)",
                "summary": "metrics_summary.json",
            },
            "summary_pointers": {
                "experiment": "/experiment ('D')",
                "selected_model": "/selected_model ('teacher')",
                "best_val_iou_reported": "/best_vegas_building_iou",
                "vegas_val": "/vegas_val_metrics",
                "nc_charlotte": "/nc_charlotte_protocol1_metrics",
            },
            "selected_branch": "teacher",
            "model_selection": "Vegas val Teacher building_iou",
        },
        "E": {
            "source_reference": "experiments_A_to_F_complete/exp_E_full_supervised.py::main",
            "directory_layout": "<work_dir>/seed_<seed>/<mode>/",
            "files": {
                "run_config": "run_config.json (method='fully_supervised', train_manifest_sha256)",
                "model_config": "model_config.json",
                "history": "history.jsonl (rows: iter, loss, main_loss, aux_loss, vegas_val)",
                "summary": "metrics_summary.json",
            },
            "summary_pointers": {
                "experiment": "/experiment ('E')",
                "best_val_iou_reported": "/best_vegas_building_iou",
                "vegas_val": "/vegas_val_metrics",
                "nc_charlotte": "/nc_charlotte_protocol1_metrics",
            },
            "selected_branch": "single_model (100% Vegas train reference)",
            "model_selection": "Vegas val building_iou",
        },
        "F": {
            "source_reference": (
                "experiments_A_to_F_complete/exp_F_nc_uda.py::"
                "main, run_eval_only_mode & run_three_way_comparison"
            ),
            "directory_layout": (
                "<work_dir>/seed_<seed>/<mode>/ (training), "
                ".../final_evaluation/ (--eval_only), "
                "<work_dir>/three_way_comparison/ (--compare_three_way)"
            ),
            "files": {
                "run_config": (
                    "run_config.json (method='mean_teacher_nc_uda', init_checkpoint_sha256, "
                    "raleigh_manifest_sha256, vegas_split_csv_sha256, nc_split_csv_sha256)"
                ),
                "history": (
                    "history.jsonl (rows: iter, loss, loss_sup, loss_unsup, lambda_u, lr, "
                    "valid_pseudo_ratio, building_pseudo_ratio, step_wall_sec, val_wall_sec, "
                    "elapsed_wall_sec, vegas_val, vegas_val_student)"
                ),
                "training_summary": "metrics_summary.json (nc_charlotte_protocol2_metrics=null until --eval_only)",
                "eval_only_summary": "final_evaluation/final_eval_summary.json",
                "three_way_summary": "three_way_comparison/three_way_comparison_summary.json",
            },
            "summary_pointers": {
                "training_vegas_val": "/vegas_val_metrics",
                "eval_only_nc_charlotte": "/nc_charlotte_evaluation/metrics",
                "eval_only_per_chip": "/nc_charlotte_evaluation/per_chip",
                "eval_only_vegas_test": "/vegas_test_evaluation/metrics",
                "three_way_group_nc_charlotte": "/per_seed/<seed>/groups/{B,B_continued,F}/nc_charlotte_evaluation/metrics",
                "three_way_group_per_chip": "/per_seed/<seed>/groups/{B,B_continued,F}/nc_charlotte_evaluation/per_chip",
            },
            "selected_branch": "teacher",
            "model_selection": "SpaceNet Vegas val (Teacher building_iou)",
        },
        "frozen_eval_cli": {
            "source_reference": "analysis/evaluate_checkpoints.py",
            "files": {"summary": "frozen_eval_summary.json"},
            "summary_pointers": {
                "cohort_metrics": "/cohorts/<cohort>/metrics",
                "cohort_per_chip": "/cohorts/<cohort>/per_chip",
            },
        },
    },
    "zero_denominator_policies": {
        "pooled_evaluation": (
            "common/datasets_and_eval.py::evaluate_segmentation returns 0.0 when denominator == 0."
        ),
        "per_chip_F_breakdown": (
            "exp_F_nc_uda.py::evaluate_with_per_chip_breakdown sets per-chip building_iou=1.0 "
            "and building_dice=1.0 when tp+fp+fn == 0."
        ),
    },
}


RUN_AUDIT_FIELDNAMES: list[str] = [
    "run_id",
    "source_kind",
    "experiment",
    "seed",
    "mode",
    "stage",
    "protocol",
    "publication_eligible",
    "exclusion_reasons",
    "warnings",
    "override_applied",
    "run_dir",
    "selected_branch",
    "model_selection_source",
    "architecture",
    "base_channels",
    "img_size",
    "batch_size",
    "max_iters",
    "val_interval",
    "optimizer_verified",
    "optimizer_issues",
    "checkpoint_sha256",
    "init_checkpoint_sha256",
    "encoder_checkpoint_sha256",
    "split_sha256",
    "split_hash_matches_manifest",
    "train_manifest_sha256",
    "raleigh_manifest_sha256",
    "best_vegas_building_iou_reported",
    "best_iter",
    "history_rows",
    "history_last_iter",
    "pretrain_history_rows",
    "runtime_wall_clock_sec",
    "cohorts_evaluated",
    "provenance_files",
]


METRICS_PER_SEED_FIELDNAMES: list[str] = [
    "experiment",
    "display_name",
    "seed",
    "mode",
    "protocol",
    "cohort",
    "dataset",
    "split",
    "city",
    "metric",
    "value",
    "recomputed_value",
    "consistent_with_pooled_counts",
    "tp",
    "fp",
    "fn",
    "tn",
    "samples",
    "zero_denominator_policy",
    "selected_branch",
    "model_selection_source",
    "checkpoint_sha256",
    "init_checkpoint_sha256",
    "encoder_checkpoint_sha256",
    "split_sha256",
    "manifest_sha256",
    "tile_size",
    "stride",
    "probability_threshold",
    "source_file",
    "source_pointer",
    "spatial_block_bootstrap_ci",
    "publication_eligible",
]


PER_CHIP_METRICS_FIELDNAMES: list[str] = [
    "experiment",
    "seed",
    "protocol",
    "cohort",
    "chip_index",
    "chip",
    "block",
    "block_source",
    "tp",
    "fp",
    "fn",
    "tn",
    "gt_building_pixels",
    "pred_building_pixels",
    "building_iou",
    "building_dice",
    "zero_denominator_policy",
    "checkpoint_sha256",
    "manifest_sha256",
    "source_file",
]


def _compute_expected_file_manifests(config: dict[str, Any]) -> dict[str, Any]:
    """Compute manifest SHA256 hashes from filenames and byte sizes without reading pixels."""
    paths_cfg = config.get("paths", {})
    vegas_root = core.resolve_optional_path(paths_cfg.get("vegas_root"))
    nc_root = core.resolve_optional_path(paths_cfg.get("nc_root"))

    manifests: dict[str, Any] = {
        "vegas_train_manifest_sha256": None,
        "nc_raleigh_manifest_sha256": None,
        "nc_charlotte_manifest_sha256": None,
    }
    if vegas_root is not None and (vegas_root / "images" / "train").is_dir():
        train_pngs = sorted((vegas_root / "images" / "train").glob("*.png"))
        if train_pngs:
            txt = "\n".join(f"{p.name},{p.stat().st_size}" for p in train_pngs)
            manifests["vegas_train_manifest_sha256"] = core.sha256_text(txt)

    if nc_root is not None:
        if (nc_root / "images" / "train").is_dir():
            r_pngs = sorted((nc_root / "images" / "train").glob("*.png"))
            if r_pngs:
                txt = "\n".join(f"images/train/{p.name}:{p.stat().st_size}" for p in r_pngs)
                manifests["nc_raleigh_manifest_sha256"] = core.sha256_text(txt)
        if (nc_root / "images" / "test").is_dir():
            c_pngs = sorted((nc_root / "images" / "test").glob("*.png"))
            if c_pngs:
                txt = "\n".join(f"images/test/{p.name}:{p.stat().st_size}" for p in c_pngs)
                manifests["nc_charlotte_manifest_sha256"] = core.sha256_text(txt)

    return manifests


def _extract_standalone_final_eval_record(eval_path: Path) -> dict[str, Any]:
    """Adapt an F final_eval_summary.json when scanned directly without parent training files."""
    doc, err = core.safe_read_json(eval_path)
    if err or not isinstance(doc, dict):
        rec = core._make_empty_normalized_run(
            eval_path.parent, "F", None, "unknown", "eval_only", "eval_only_json"
        )
        rec["parse_errors"].append(f"{eval_path.name}:{err}")
        rec["exclusion_reasons"].append("parse_errors_present")
        return rec

    cfg = doc.get("source_checkpoint_config") if isinstance(doc.get("source_checkpoint_config"), dict) else {}
    exp = core.normalize_experiment_name(cfg.get("experiment")) or "F"
    seed = doc.get("seed") if isinstance(doc.get("seed"), int) else cfg.get("seed")
    mode = core.infer_mode(None, cfg, eval_path.parent)
    rec = core._make_empty_normalized_run(
        eval_path.parent, exp, seed, mode, "eval_only", "eval_only_cli"
    )
    rec["provenance_files"] = {eval_path.name: core.sha256_file(eval_path)}
    rec["checkpoint_sha256"] = doc.get("evaluated_checkpoint_sha256")
    rec["init_checkpoint_sha256"] = cfg.get("init_checkpoint_sha256")
    rec["split_sha256"] = cfg.get("split_sha256")
    rec["raleigh_manifest_sha256"] = cfg.get("raleigh_manifest_sha256")
    rec["selected_branch"] = doc.get("selected_model") or "teacher"
    rec["model_selection_source"] = doc.get("model_selection_split") or "SpaceNet Vegas val (Teacher building_iou)"
    rec["protocol"] = doc.get("protocol") or core.PROTOCOL_2
    rec["architecture"] = cfg.get("architecture") or "mmseg_1.2.2_unet_fcn_bn_aux0.4"
    rec["base_architecture"] = core.base_architecture_family(rec["architecture"])
    rec["base_channels"] = cfg.get("base_channels")
    rec["img_size"] = cfg.get("img_size") or (doc.get("evaluation_config") or {}).get("tile_size")
    rec["batch_size"] = cfg.get("batch_size")
    rec["max_iters"] = cfg.get("max_iters")
    rec["val_interval"] = cfg.get("val_interval")
    rec["inference_settings"] = deepcopy(doc.get("evaluation_config") or {})

    if isinstance(doc.get("vegas_val_metrics"), dict):
        v_chk = core.validate_metric_dict(doc["vegas_val_metrics"], f"{exp}_seed{seed}_eval_only_vegas_val")
        rec["evaluations"]["vegas_val"] = {
            "cohort": "vegas_val",
            "dataset": "spacenet_vegas",
            "split": "val",
            "city": "las_vegas",
            "protocol": rec["protocol"],
            "manifest_sha256": None,
            "source_pointer": "/vegas_val_metrics",
            "source_file": str(eval_path),
            "validation": v_chk,
        }

    nc_eval = doc.get("nc_charlotte_evaluation")
    if isinstance(nc_eval, dict):
        if nc_eval.get("metrics") is not None:
            c_chk = core.validate_metric_dict(nc_eval["metrics"], f"{exp}_seed{seed}_eval_only_nc_charlotte")
            rec["evaluations"]["nc_charlotte"] = {
                "cohort": "nc_charlotte",
                "dataset": "nc",
                "split": "test",
                "city": "charlotte",
                "protocol": nc_eval.get("protocol") or rec["protocol"],
                "manifest_sha256": nc_eval.get("charlotte_manifest_sha256"),
                "source_pointer": "/nc_charlotte_evaluation/metrics",
                "source_file": str(eval_path),
                "spatial_block_bootstrap_ci": nc_eval.get("spatial_block_bootstrap_ci"),
                "validation": c_chk,
            }
        else:
            rec["warnings"].append("nc_charlotte_evaluation_metrics_null")
        if isinstance(nc_eval.get("per_chip"), list):
            rec["per_chip_by_cohort"]["nc_charlotte"] = nc_eval["per_chip"]

    vt_eval = doc.get("vegas_test_evaluation")
    if isinstance(vt_eval, dict) and isinstance(vt_eval.get("metrics"), dict):
        vt_chk = core.validate_metric_dict(vt_eval["metrics"], f"{exp}_seed{seed}_eval_only_vegas_test")
        rec["evaluations"]["vegas_test"] = {
            "cohort": "vegas_test",
            "dataset": "spacenet_vegas",
            "split": "test",
            "city": "las_vegas",
            "protocol": rec["protocol"],
            "manifest_sha256": None,
            "source_pointer": "/vegas_test_evaluation/metrics",
            "source_file": str(eval_path),
            "validation": vt_chk,
        }

    if mode != "formal":
        rec["exclusion_reasons"].append(f"non_formal_mode:{mode}")
    if seed is None:
        rec["exclusion_reasons"].append("missing_seed")
    for coh, ev in rec["evaluations"].items():
        if not ev["validation"]["valid"]:
            rec["exclusion_reasons"].append(f"invalid_metrics_{coh}")
    rec["dedup_key"] = f"{exp}|{seed}|{mode}|eval_only"
    rec["publication_eligible"] = len(rec["exclusion_reasons"]) == 0
    return rec


def _supplement_orphaned_final_evals(
    discovery: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Capture final_eval_summary.json files if scanned without a parent training directory."""
    existing_eval_sources = {
        str(Path(ev.get("source_file")).resolve())
        for r in discovery.get("runs", [])
        for ev in r.get("evaluations", {}).values()
        if ev.get("source_file")
    }
    extra_records: list[dict[str, Any]] = []
    for fentry in discovery.get("discovered_files", []):
        p = Path(fentry["path"])
        if p.name == "final_eval_summary.json" and str(p.resolve()) not in existing_eval_sources:
            extra_records.append(_extract_standalone_final_eval_record(p))

    if not extra_records:
        return discovery

    coll_cfg = config.get("collection", {})
    include_diag = bool(coll_cfg.get("include_diagnostic_runs", False))
    allow_unverified = bool(coll_cfg.get("allow_unverified_protocols", False))
    for rec in extra_records:
        if include_diag and rec["mode"] in ("smoke", "overfit"):
            rec["exclusion_reasons"] = [
                r for r in rec["exclusion_reasons"] if not r.startswith("non_formal_mode:")
            ]
        if allow_unverified and "unverifiable_protocol" in rec["exclusion_reasons"]:
            rec["exclusion_reasons"] = [
                r for r in rec["exclusion_reasons"] if r != "unverifiable_protocol"
            ]
        rec["publication_eligible"] = len(rec["exclusion_reasons"]) == 0

    all_runs = list(discovery["runs"]) + extra_records
    deduped, dup_audit = core.deduplicate_runs(all_runs)
    updated = dict(discovery)
    updated["raw_record_count"] = int(discovery["raw_record_count"]) + len(extra_records)
    updated["deduplicated_record_count"] = len(deduped)
    updated["duplicate_audit"] = dup_audit
    updated["runs"] = deduped
    return updated


def _audit_run_against_data_and_history(
    rec: dict[str, Any],
    data_audit: dict[str, Any],
    expected_manifests: dict[str, Any],
) -> None:
    """Verify split/manifest hashes and consistency between best val IoU, history, and final val."""
    semi_sha = data_audit.get("semi_splits", {}).get("sha256")
    rec_split = rec.get("split_sha256")
    if rec.get("experiment") == "E":
        rec["split_hash_matches_manifest"] = "not_applicable_full_vegas"
    elif semi_sha and rec_split:
        matches = rec_split == semi_sha
        rec["split_hash_matches_manifest"] = bool(matches)
        if not matches:
            rec["warnings"].append("split_sha256_differs_from_configured_semi_splits")
    else:
        rec["split_hash_matches_manifest"] = "unknown"

    exp_vegas_manifest = expected_manifests.get("vegas_train_manifest_sha256")
    if rec.get("experiment") == "E" and exp_vegas_manifest and rec.get("train_manifest_sha256"):
        if rec["train_manifest_sha256"] != exp_vegas_manifest:
            rec["warnings"].append("vegas_train_manifest_sha256_differs_from_disk")

    exp_raleigh_manifest = expected_manifests.get("nc_raleigh_manifest_sha256")
    if rec.get("experiment") == "F" and exp_raleigh_manifest and rec.get("raleigh_manifest_sha256"):
        if rec["raleigh_manifest_sha256"] != exp_raleigh_manifest:
            rec["warnings"].append("raleigh_manifest_sha256_differs_from_disk")

    exp_charlotte_manifest = expected_manifests.get("nc_charlotte_manifest_sha256")
    nc_ev = rec.get("evaluations", {}).get("nc_charlotte")
    if isinstance(nc_ev, dict) and exp_charlotte_manifest and nc_ev.get("manifest_sha256"):
        if nc_ev["manifest_sha256"] != exp_charlotte_manifest:
            rec["warnings"].append("charlotte_manifest_sha256_differs_from_disk")

    # Verify reported best_vegas_building_iou against history max and vegas_val_metrics
    rep_best = rec.get("best_vegas_building_iou_reported")
    hist = rec.get("history")
    vegas_val_ev = rec.get("evaluations", {}).get("vegas_val")
    if isinstance(rep_best, (int, float)) and math.isfinite(float(rep_best)):
        if isinstance(hist, dict) and isinstance(hist.get("max_vegas_val_iou"), (int, float)):
            if abs(float(rep_best) - float(hist["max_vegas_val_iou"])) > 1e-6:
                rec["warnings"].append(
                    f"best_vegas_iou_differs_from_history_max:{rep_best}!={hist['max_vegas_val_iou']}"
                )
        if isinstance(vegas_val_ev, dict):
            val_iou = vegas_val_ev.get("validation", {}).get("reported", {}).get("building_iou")
            if isinstance(val_iou, (int, float)) and abs(float(rep_best) - float(val_iou)) > 1e-6:
                rec["warnings"].append(
                    f"best_vegas_iou_differs_from_vegas_val_metrics:{rep_best}!={val_iou}"
                )

    # Flag if F or B-continued used a diagnostic source B checkpoint in a formal run
    cfg_path = Path(rec["run_dir"]) / "run_config.json"
    if rec.get("experiment") in ("F", "B-continued") and rec.get("mode") == "formal" and cfg_path.is_file():
        rcfg, err = core.safe_read_json(cfg_path)
        if not err and isinstance(rcfg, dict):
            if rcfg.get("source_b_is_diagnostic") is True:
                rec["exclusion_reasons"].append("formal_run_initialized_from_diagnostic_B_checkpoint")
                rec["publication_eligible"] = False
            src_b_cfg = rcfg.get("source_b_config")
            if isinstance(src_b_cfg, dict) and (src_b_cfg.get("smoke_test") or src_b_cfg.get("overfit_test")):
                if "formal_run_initialized_from_diagnostic_B_checkpoint" not in rec["exclusion_reasons"]:
                    rec["exclusion_reasons"].append("formal_run_initialized_from_diagnostic_B_checkpoint")
                    rec["publication_eligible"] = False

    # Flag protocol 2b if Durham labels are indicated in model selection
    sel_src = str(rec.get("model_selection_source") or "").lower()
    if "durham" in sel_src and rec.get("protocol") == core.PROTOCOL_2:
        rec["protocol"] = core.PROTOCOL_2_DURHAM
        rec["warnings"].append("reclassified_to_protocol_2b_durham_target_validation")


def _reconcile_canonical_runs(runs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Merge multi-source records per (experiment, seed) and reject conflicting metrics."""
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for rec in runs:
        if not rec.get("publication_eligible"):
            continue
        exp = rec.get("experiment")
        seed = rec.get("seed")
        if exp is None or seed is None:
            continue
        grouped.setdefault((str(exp), int(seed)), []).append(rec)

    conflicts: list[dict[str, Any]] = []
    conflicted_keys: set[tuple[str, int]] = set()

    for key, items in sorted(grouped.items()):
        if len(items) <= 1:
            continue
        ckpts = {r.get("checkpoint_sha256") for r in items if r.get("checkpoint_sha256")}
        if len(ckpts) > 1:
            conflicted_keys.add(key)
            conflicts.append(
                {
                    "experiment": key[0],
                    "seed": key[1],
                    "conflict_type": "checkpoint_sha256_mismatch_across_sources",
                    "checkpoint_sha256s": sorted(ckpts),
                    "run_dirs": [r.get("run_dir") for r in items],
                    "resolution": "rejected_from_canonical_runs",
                }
            )
            continue

        # Check cohort metric agreement across multiple evaluation sources for the same checkpoint
        cohort_sigs: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        for r in items:
            for coh, ev in r.get("evaluations", {}).items():
                sig = {
                    "reported": ev.get("validation", {}).get("reported"),
                    "counts": ev.get("validation", {}).get("counts"),
                }
                cohort_sigs.setdefault(coh, []).append((str(r.get("source_kind")), sig))
        for coh, entries in cohort_sigs.items():
            first_sig = entries[0][1]
            for src_kind, other_sig in entries[1:]:
                if other_sig != first_sig:
                    conflicted_keys.add(key)
                    conflicts.append(
                        {
                            "experiment": key[0],
                            "seed": key[1],
                            "cohort": coh,
                            "conflict_type": "metric_mismatch_across_sources",
                            "sources": [e[0] for e in entries],
                            "run_dirs": [r.get("run_dir") for r in items],
                            "resolution": "rejected_from_canonical_runs",
                        }
                    )
                    break

    filtered_runs = [
        r for r in runs if (str(r.get("experiment")), int(r["seed"])) not in conflicted_keys
        if r.get("seed") is not None
    ]
    preferred = core._prefer_canonical_runs_for_comparison(filtered_runs)
    canonical_list = [
        preferred[k]
        for k in sorted(
            preferred.keys(),
            key=lambda kv: (
                core.EXPERIMENTS_ORDER.index(kv[0]) if kv[0] in core.EXPERIMENTS_ORDER else 999,
                kv[1],
            ),
        )
    ]
    return canonical_list, conflicts


def _build_lineage_audit(
    canonical_runs: list[dict[str, Any]],
    expected_seeds: list[int],
) -> dict[str, Any]:
    by_exp_seed = {(r["experiment"], int(r["seed"])): r for r in canonical_runs if r.get("seed") is not None}
    simclr_cd: dict[str, Any] = {}
    b_f_bc: dict[str, Any] = {}

    for seed in expected_seeds:
        c_run = by_exp_seed.get(("C", seed))
        d_run = by_exp_seed.get(("D", seed))
        c_enc = c_run.get("encoder_checkpoint_sha256") if c_run else None
        d_enc = d_run.get("encoder_checkpoint_sha256") if d_run else None
        if c_run and d_run:
            if c_enc and d_enc:
                cd_status = "matched" if c_enc == d_enc else "mismatch"
            else:
                cd_status = "unknown_missing_hash"
        else:
            cd_status = "incomplete_pair"
        simclr_cd[str(seed)] = {
            "status": cd_status,
            "c_encoder_sha256": c_enc,
            "d_encoder_sha256": d_enc,
        }

        b_run = by_exp_seed.get(("B", seed))
        bc_run = by_exp_seed.get(("B-continued", seed))
        f_run = by_exp_seed.get(("F", seed))
        b_ckpt = b_run.get("checkpoint_sha256") if b_run else None
        bc_init = bc_run.get("init_checkpoint_sha256") if bc_run else None
        f_init = f_run.get("init_checkpoint_sha256") if f_run else None
        if bc_run and f_run:
            if bc_init and f_init:
                if bc_init != f_init:
                    bf_status = "mismatch_bc_vs_f_init"
                elif b_ckpt and f_init != b_ckpt:
                    bf_status = "mismatch_init_vs_b_checkpoint"
                elif b_ckpt:
                    bf_status = "matched_all_three"
                else:
                    bf_status = "matched_bc_f_init_b_ckpt_hash_unknown"
            else:
                bf_status = "unknown_missing_init_hash"
        else:
            bf_status = "incomplete_trio"
        b_f_bc[str(seed)] = {
            "status": bf_status,
            "b_checkpoint_sha256": b_ckpt,
            "b_continued_init_sha256": bc_init,
            "f_init_sha256": f_init,
        }

    return {"simclr_C_D": simclr_cd, "adaptation_B_Bcontinued_F": b_f_bc}


def _build_availability_matrix(
    runs: list[dict[str, Any]],
    canonical_runs: list[dict[str, Any]],
    expected_seeds: list[int],
) -> dict[str, Any]:
    canonical_map = {(r["experiment"], int(r["seed"])): r for r in canonical_runs if r.get("seed") is not None}
    excluded_map: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for r in runs:
        if r.get("experiment") and r.get("seed") is not None and not r.get("publication_eligible"):
            excluded_map.setdefault((str(r["experiment"]), int(r["seed"])), []).append(r)

    matrix: dict[str, Any] = {}
    for exp in core.EXPERIMENTS_ORDER:
        exp_row: dict[str, Any] = {}
        for seed in expected_seeds:
            skey = str(seed)
            can = canonical_map.get((exp, seed))
            if can is not None:
                cohorts = sorted(can.get("evaluations", {}).keys())
                nc_null = any(w.startswith("nc_charlotte_protocol1_metrics_null") for w in can.get("warnings", []))
                exp_row[skey] = {
                    "status": "eligible",
                    "run_dir": can.get("run_dir"),
                    "protocol": can.get("protocol"),
                    "cohorts_available": cohorts,
                    "nc_charlotte_status": "no_reference_masks_qualitative_only" if nc_null else (
                        "evaluated" if "nc_charlotte" in cohorts else "not_evaluated"
                    ),
                    "exclusion_reasons": [],
                    "warnings": can.get("warnings", []),
                }
            elif (exp, seed) in excluded_map:
                ex_runs = excluded_map[(exp, seed)]
                exp_row[skey] = {
                    "status": "excluded",
                    "run_dir": ex_runs[0].get("run_dir"),
                    "protocol": ex_runs[0].get("protocol"),
                    "cohorts_available": [],
                    "exclusion_reasons": sorted({reason for er in ex_runs for reason in er.get("exclusion_reasons", [])}),
                    "warnings": sorted({w for er in ex_runs for w in er.get("warnings", [])}),
                }
            else:
                exp_row[skey] = {
                    "status": "missing",
                    "run_dir": None,
                    "protocol": None,
                    "cohorts_available": [],
                    "exclusion_reasons": ["run_not_found"],
                    "warnings": [],
                }
        matrix[exp] = exp_row
    return matrix


def _build_run_audit_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for r in runs:
        opt_chk = r.get("optimizer_check") or {}
        hist = r.get("history")
        pt_hist = r.get("pretrain_history")
        rows.append(
            {
                "run_id": r.get("run_id"),
                "source_kind": r.get("source_kind"),
                "experiment": r.get("experiment") or "UNKNOWN",
                "seed": r.get("seed"),
                "mode": r.get("mode"),
                "stage": r.get("stage"),
                "protocol": r.get("protocol") or "UNKNOWN",
                "publication_eligible": bool(r.get("publication_eligible")),
                "exclusion_reasons": "; ".join(r.get("exclusion_reasons", [])),
                "warnings": "; ".join(r.get("warnings", [])),
                "override_applied": json.dumps(r["override_applied"], sort_keys=True) if r.get("override_applied") else "",
                "run_dir": r.get("run_dir"),
                "selected_branch": r.get("selected_branch"),
                "model_selection_source": r.get("model_selection_source"),
                "architecture": r.get("architecture"),
                "base_channels": r.get("base_channels"),
                "img_size": r.get("img_size"),
                "batch_size": r.get("batch_size"),
                "max_iters": r.get("max_iters"),
                "val_interval": r.get("val_interval"),
                "optimizer_verified": opt_chk.get("verified") if opt_chk else "",
                "optimizer_issues": "; ".join(opt_chk.get("issues", [])) if isinstance(opt_chk.get("issues"), list) else "",
                "checkpoint_sha256": r.get("checkpoint_sha256"),
                "init_checkpoint_sha256": r.get("init_checkpoint_sha256"),
                "encoder_checkpoint_sha256": r.get("encoder_checkpoint_sha256"),
                "split_sha256": r.get("split_sha256"),
                "split_hash_matches_manifest": r.get("split_hash_matches_manifest"),
                "train_manifest_sha256": r.get("train_manifest_sha256"),
                "raleigh_manifest_sha256": r.get("raleigh_manifest_sha256"),
                "best_vegas_building_iou_reported": r.get("best_vegas_building_iou_reported"),
                "best_iter": r.get("best_iter"),
                "history_rows": hist.get("row_count") if isinstance(hist, dict) else 0,
                "history_last_iter": hist.get("last_iter") if isinstance(hist, dict) else "",
                "pretrain_history_rows": pt_hist.get("row_count") if isinstance(pt_hist, dict) else 0,
                "runtime_wall_clock_sec": r.get("runtime_wall_clock_sec"),
                "cohorts_evaluated": "; ".join(sorted((r.get("evaluations") or {}).keys())),
                "provenance_files": r.get("provenance_files") or {},
            }
        )
    return rows


def _build_metrics_and_per_chip_rows(
    canonical_runs: list[dict[str, Any]],
    data_audit: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metric_rows: list[dict[str, Any]] = []
    per_chip_rows: list[dict[str, Any]] = []

    vegas_blocks = data_audit.get("vegas", {}).get("chip_block_map_by_split", {}) or {}
    nc_blocks = data_audit.get("nc", {}).get("chip_block_map_by_split", {}) or {}

    for rec in canonical_runs:
        exp = rec.get("experiment")
        seed = rec.get("seed")
        mode = rec.get("mode")
        inf = rec.get("inference_settings") or {}
        evals = rec.get("evaluations") or {}

        for coh in sorted(evals.keys()):
            ev = evals[coh]
            val = ev.get("validation") or {}
            if not val.get("valid"):
                continue
            reported = val.get("reported") or {}
            recomputed = val.get("recomputed") or {}
            counts = val.get("counts") or {}
            ci_obj = ev.get("spatial_block_bootstrap_ci")
            protocol = ev.get("protocol") or rec.get("protocol")

            for mkey in core.METRIC_KEYS:
                mval = reported.get(mkey)
                if mval is None:
                    continue
                metric_rows.append(
                    {
                        "experiment": exp,
                        "display_name": core.EXPERIMENT_DISPLAY_NAMES.get(str(exp), str(exp)),
                        "seed": seed,
                        "mode": mode,
                        "protocol": protocol,
                        "cohort": coh,
                        "dataset": ev.get("dataset"),
                        "split": ev.get("split"),
                        "city": ev.get("city"),
                        "metric": mkey,
                        "value": mval,
                        "recomputed_value": recomputed.get(mkey),
                        "consistent_with_pooled_counts": val.get("consistent_with_pooled_counts"),
                        "tp": counts.get("tp"),
                        "fp": counts.get("fp"),
                        "fn": counts.get("fn"),
                        "tn": counts.get("tn"),
                        "samples": counts.get("samples"),
                        "zero_denominator_policy": "0.0_when_denominator_zero_per_common_datasets_and_eval",
                        "selected_branch": rec.get("selected_branch"),
                        "model_selection_source": rec.get("model_selection_source"),
                        "checkpoint_sha256": rec.get("checkpoint_sha256"),
                        "init_checkpoint_sha256": rec.get("init_checkpoint_sha256"),
                        "encoder_checkpoint_sha256": rec.get("encoder_checkpoint_sha256"),
                        "split_sha256": rec.get("split_sha256"),
                        "manifest_sha256": ev.get("manifest_sha256"),
                        "tile_size": inf.get("tile_size") or rec.get("img_size"),
                        "stride": inf.get("stride"),
                        "probability_threshold": inf.get("probability_threshold", 0.5),
                        "source_file": ev.get("source_file"),
                        "source_pointer": ev.get("source_pointer"),
                        "spatial_block_bootstrap_ci": json.dumps(ci_obj, sort_keys=True) if ci_obj else "",
                        "publication_eligible": True,
                    }
                )

            # Extract per-chip rows for this cohort if present
            pc_list = (rec.get("per_chip_by_cohort") or {}).get(coh)
            if isinstance(pc_list, list) and pc_list:
                dataset_name = ev.get("dataset")
                split_name = ev.get("split") or ("test" if "test" in coh or "charlotte" in coh else "val")
                if dataset_name == "nc":
                    manifest_block_map = nc_blocks.get(split_name, {})
                    manifest_audited = bool(data_audit.get("nc", {}).get("split_csv_exists"))
                elif dataset_name == "spacenet_vegas":
                    manifest_block_map = vegas_blocks.get(split_name, {})
                    manifest_audited = bool(data_audit.get("vegas", {}).get("split_csv_exists"))
                else:
                    manifest_block_map = {}
                    manifest_audited = False

                sum_tp = sum_fp = sum_fn = sum_tn = 0
                all_counts_present = True
                for chip_rec in pc_list:
                    if not isinstance(chip_rec, dict):
                        continue
                    chip_name = str(chip_rec.get("name") or chip_rec.get("chip") or "")
                    chip_stem = Path(chip_name).stem
                    raw_block = chip_rec.get("block")
                    if chip_stem in manifest_block_map:
                        blk_val = manifest_block_map[chip_stem]
                        blk_src = "manifest_split_csv"
                    elif manifest_audited:
                        # Manifest was audited and lacked a block column; do not fall back to chip-level IDs
                        blk_val = ""
                        blk_src = "missing_in_manifest"
                    elif raw_block and str(raw_block) not in (chip_name, chip_stem, f"{chip_stem}.png"):
                        blk_val = str(raw_block)
                        blk_src = "per_chip_record_manifest_not_audited"
                    else:
                        blk_val = ""
                        blk_src = "missing_or_chip_fallback_only"

                    tp = chip_rec.get("tp")
                    fp = chip_rec.get("fp")
                    fn = chip_rec.get("fn")
                    tn = chip_rec.get("tn")
                    if all(isinstance(v, int) for v in (tp, fp, fn, tn)):
                        sum_tp += int(tp)
                        sum_fp += int(fp)
                        sum_fn += int(fn)
                        sum_tn += int(tn)
                    else:
                        all_counts_present = False

                    per_chip_rows.append(
                        {
                            "experiment": exp,
                            "seed": seed,
                            "protocol": protocol,
                            "cohort": coh,
                            "chip_index": chip_rec.get("index"),
                            "chip": chip_name,
                            "block": blk_val,
                            "block_source": blk_src,
                            "tp": tp,
                            "fp": fp,
                            "fn": fn,
                            "tn": tn,
                            "gt_building_pixels": chip_rec.get("gt_building_pixels"),
                            "pred_building_pixels": chip_rec.get("pred_building_pixels"),
                            "building_iou": chip_rec.get("building_iou"),
                            "building_dice": chip_rec.get("building_dice"),
                            "zero_denominator_policy": "1.0_when_tp_fp_fn_zero_per_exp_F_nc_uda",
                            "checkpoint_sha256": rec.get("checkpoint_sha256"),
                            "manifest_sha256": ev.get("manifest_sha256"),
                            "source_file": ev.get("source_file"),
                        }
                    )

                if all_counts_present and counts.get("tp") is not None:
                    if (sum_tp, sum_fp, sum_fn, sum_tn) != (
                        counts["tp"],
                        counts["fp"],
                        counts["fn"],
                        counts["tn"],
                    ):
                        rec["warnings"].append(
                            f"per_chip_sum_mismatch_{coh}:({sum_tp},{sum_fp},{sum_fn},{sum_tn})"
                            f"!=({counts['tp']},{counts['fp']},{counts['fn']},{counts['tn']})"
                        )

    return metric_rows, per_chip_rows


def run_collection(
    config: dict[str, Any],
    output_dir: str | Path | None = None,
    overwrite: bool | None = None,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Execute inventory, data audit, run adaptation, deduplication, and normalized CSV/JSON export."""
    cfg = deepcopy(config)
    out_path = core.resolve_optional_path(output_dir if output_dir is not None else cfg.get("output_dir"))
    if out_path is None:
        out_path = Path("./analysis_outputs").resolve()
    ow = bool(cfg.get("overwrite_output", False) if overwrite is None else overwrite)

    if write_outputs:
        out_path = core.guard_output_dir(out_path, cfg, overwrite=ow, stage="collect")

    data_audit = core.build_data_audit(cfg)
    expected_manifests = _compute_expected_file_manifests(cfg)
    data_audit["expected_file_manifests"] = expected_manifests

    discovery = core.discover_and_adapt_runs(cfg)
    discovery = _supplement_orphaned_final_evals(discovery, cfg)

    runs = discovery.get("runs", [])
    for rec in runs:
        _audit_run_against_data_and_history(rec, data_audit, expected_manifests)

    canonical_runs, cross_source_conflicts = _reconcile_canonical_runs(runs)
    expected_seeds = [int(s) for s in cfg.get("collection", {}).get("expected_seeds", [42, 43, 44])]
    availability_matrix = _build_availability_matrix(runs, canonical_runs, expected_seeds)
    lineage_audit = _build_lineage_audit(canonical_runs, expected_seeds)

    run_audit_rows = _build_run_audit_rows(runs)
    metric_rows, per_chip_rows = _build_metrics_and_per_chip_rows(canonical_runs, data_audit)

    # Rebuild run_audit_rows in case per-chip consistency check appended a warning
    run_audit_rows = _build_run_audit_rows(runs)

    source_inventory: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at_utc": core.utc_now_iso(),
        "config_path": cfg.get("_config_path"),
        "status": "runs_collected" if canonical_runs else ("excluded_runs_only" if runs else "no_runs_collected"),
        "collection_policy": deepcopy(cfg.get("collection", {})),
        "scanned_roots": discovery.get("scanned_roots", []),
        "missing_roots": discovery.get("missing_roots", []),
        "discovered_files": discovery.get("discovered_files", []),
        "raw_record_count": discovery.get("raw_record_count", 0),
        "deduplicated_record_count": discovery.get("deduplicated_record_count", 0),
        "canonical_eligible_count": len(canonical_runs),
        "duplicate_audit": discovery.get("duplicate_audit", []),
        "cross_source_merge_conflicts": cross_source_conflicts,
        "availability_matrix": availability_matrix,
        "lineage_audit": lineage_audit,
        "runs": runs,
        "canonical_runs": canonical_runs,
        "schema_adapters": deepcopy(SCHEMA_ADAPTER_DOCUMENTATION),
        "disclosures": deepcopy(core.MANDATORY_DISCLOSURES),
        "notes": [
            "Manual overrides (if configured) remain traceable in run_audit.csv and never turn missing evidence into verified facts.",
            "Experiment C SimCLR pretraining loss (pretrain_history) is stored separately from segmentation training loss (history).",
            "Training iterations, repeated checkpoints, and image tiles are never treated as independent experimental repetitions.",
            "Vegas validation IoU used for checkpoint selection is kept strictly separate from held-out Vegas test and NC Charlotte test cohorts.",
        ],
    }

    written_files: list[str] = []
    if write_outputs:
        inv_path = out_path / "source_inventory.json"
        da_path = out_path / "data_audit.json"
        ra_path = out_path / "run_audit.csv"
        mps_path = out_path / "metrics_per_seed.csv"
        pcm_path = out_path / "per_chip_metrics.csv"

        core.write_json(inv_path, source_inventory)
        core.write_json(da_path, data_audit)
        core.write_csv(ra_path, RUN_AUDIT_FIELDNAMES, run_audit_rows)
        core.write_csv(mps_path, METRICS_PER_SEED_FIELDNAMES, metric_rows)
        written_files.extend([str(inv_path), str(da_path), str(ra_path), str(mps_path)])

        if per_chip_rows:
            core.write_csv(pcm_path, PER_CHIP_METRICS_FIELDNAMES, per_chip_rows)
            written_files.append(str(pcm_path))
        elif pcm_path.exists() and ow:
            pcm_path.unlink()

    return {
        "output_dir": str(out_path),
        "source_inventory": source_inventory,
        "data_audit": data_audit,
        "run_audit_rows": run_audit_rows,
        "metrics_per_seed_rows": metric_rows,
        "per_chip_rows": per_chip_rows,
        "written_files": written_files,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Collect, audit, deduplicate, and normalize A/B/B-continued/C/D/E/F experiment outputs (CPU-only)."
    )
    p.add_argument(
        "--config",
        default=None,
        help="Path to analysis_config.json (defaults to built-in empty/template configuration)",
    )
    p.add_argument("--output-dir", default=None, help="Override output directory for analysis artifacts")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly allow replacing existing analysis files in output_dir",
    )
    p.add_argument(
        "--result-roots",
        nargs="*",
        default=None,
        help="Optional override for configured result_roots",
    )
    p.add_argument("--vegas-root", default=None, help="Optional override for SpaceNet Vegas dataset root")
    p.add_argument("--nc-root", default=None, help="Optional override for North Carolina dataset root")
    p.add_argument("--split-json", default=None, help="Optional override for semi_splits.json path")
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
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = core.load_analysis_config(args.config)
    if args.result_roots is not None:
        cfg["paths"]["result_roots"] = list(args.result_roots)
    if args.vegas_root is not None:
        cfg["paths"]["vegas_root"] = args.vegas_root
    if args.nc_root is not None:
        cfg["paths"]["nc_root"] = args.nc_root
    if args.split_json is not None:
        cfg["paths"]["split_json"] = args.split_json
    if args.include_diagnostic:
        cfg["collection"]["include_diagnostic_runs"] = True
    if args.allow_unverified_protocols:
        cfg["collection"]["allow_unverified_protocols"] = True

    res = run_collection(
        cfg,
        output_dir=args.output_dir,
        overwrite=True if args.overwrite else None,
        write_outputs=True,
    )
    inv = res["source_inventory"]
    print(
        f"[collect_results] status={inv['status']} | raw={inv['raw_record_count']} | "
        f"deduped={inv['deduplicated_record_count']} | canonical_eligible={inv['canonical_eligible_count']} | "
        f"metric_rows={len(res['metrics_per_seed_rows'])} | per_chip_rows={len(res['per_chip_rows'])} | "
        f"output_dir={res['output_dir']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
