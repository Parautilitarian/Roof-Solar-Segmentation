"""Shared configuration, provenance, normalized schema, validators, metrics, and compatibility rules.

CPU-only implementation using Python standard library modules so result collection,
auditing, and statistical summarization run without PyTorch, torch_xla, or MMSegmentation.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


EXPERIMENTS_ORDER: tuple[str, ...] = (
    "A",
    "B",
    "B-continued",
    "C",
    "D",
    "E",
    "F",
)

EXPERIMENT_DISPLAY_NAMES: dict[str, str] = {
    "A": "A: Few-Shot Supervised (20% Vegas L)",
    "B": "B: Mean Teacher Semi-Supervised (Vegas L+U)",
    "B-continued": "B-continued: Vegas Continuation Control",
    "C": "C: SimCLR + Few-Shot Supervised",
    "D": "D: SimCLR + Mean Teacher (Vegas L+U)",
    "E": "E: Full Supervised Reference (100% Vegas)",
    "F": "F: NC Unsupervised Domain Adaptation",
}

EXPERIMENT_RAW_MAP: dict[str, str] = {
    "A": "A",
    "EXP_A": "A",
    "B": "B",
    "EXP_B": "B",
    "B-CONTINUED": "B-continued",
    "B_CONTINUED": "B-continued",
    "EXP_B_CONTINUED": "B-continued",
    "C": "C",
    "EXP_C": "C",
    "D": "D",
    "EXP_D": "D",
    "E": "E",
    "EXP_E": "E",
    "F": "F",
    "EXP_F": "F",
}

METRIC_KEYS: tuple[str, ...] = (
    "building_iou",
    "building_dice",
    "building_f1",
    "building_precision",
    "building_recall",
    "miou",
)

COUNT_KEYS: tuple[str, ...] = ("tp", "fp", "fn", "tn", "samples")

COHORT_LABELS: dict[str, str] = {
    "vegas_val": "SpaceNet Vegas Val (Model Selection)",
    "vegas_test": "SpaceNet Vegas Held-Out Test",
    "nc_charlotte": "NC Charlotte Held-Out Test",
    "nc_durham": "NC Durham Validation",
}

PROTOCOL_1 = "Protocol 1 (Direct Cross-Domain)"
PROTOCOL_2 = "Protocol 2 (NC Raleigh Unsupervised Domain Adaptation)"
PROTOCOL_2_DURHAM = "Protocol 2b (Target-Validation Durham Selection)"

EXPECTED_BC_COMMON_SHA256: dict[str, str] = {
    "common/__init__.py": "0ca866f70fdb457aeeea3e709b1fd01458af5eb2cbe3d997ce2ebf47ade5bca0",
    "common/unet_model.py": "427581abefa71b59f8a1ab087aed5692ac172c9ef3de104ffb56de58f3915048",
    "common/datasets_and_eval.py": "c30d660c2e48ceaa81915f2c51b07c66f44c7be63ed5785ce6aaab80bf297504",
    "common/xla_compat.py": "72698c5b6f3379e45fe6e9997ad5ecd541f329d6e55ce937866bdb9163446dc5",
}

EXPECTED_TRAINING_SCRIPTS_SHA256: dict[str, str] = {
    "exp_A_supervised_fewshot.py": "c7c9287c356c271f81484762ad8b1df379824ace687c9b50d3de4f97bb2da7e0",
    "exp_B_vegas_semisup.py": "af0c59737385e364653d0b67dccfce25d3eca913440d337176818fb03ca4e1be",
    "exp_B_continued_control.py": "650a192a38bab233eb1f3c3a128a1d779a0400313eb2f7b0743e6c36c8c35a9c",
    "exp_C_simclr_pretrain_and_fewshot.py": "b45f40eccaebf14489988ebd71351f4f40529229ea4c64731821ea5cb5da41aa",
    "exp_D_simclr_semisup.py": "bed04d3fa22da7b4a60fd5d119a6d2e372b4706fb5d9c8d75a734211669ffeb7",
    "exp_E_full_supervised.py": "75f33754cb862d07d1d09e65abe87895f1c7add6ac126cb570638e1fcb4b0ea9",
    "exp_F_nc_uda.py": "9d5e82912fd74ea86d356199e54ca20d342b1877d6d9c0d942009bb6984a209f",
}

COORDINATE_COLUMN_NAMES: frozenset[str] = frozenset(
    {
        "x",
        "y",
        "lat",
        "lon",
        "lng",
        "minx",
        "miny",
        "maxx",
        "maxy",
        "bounds",
        "geometry",
        "crs",
        "epsg",
        "utm_x",
        "utm_y",
    }
)

MANDATORY_DISCLOSURES: dict[str, str] = {
    "proxy_labels": (
        "Ground-truth masks are derived from building footprints as proxy labels for roof areas; "
        "this study does not detect solar panels or validate exact roof plane geometry or solar capacity."
    ),
    "percentile_stretching": (
        "Existing SpaceNet preprocessing estimates percentile-stretch parameters across all downloaded imagery "
        "before splitting; if pre-generated PNGs are used without re-estimating statistics strictly on the "
        "training split, this potential normalization leakage must be disclosed."
    ),
    "spatial_buffers": (
        "Geographic block disjointness in split.csv does not by itself verify physical spatial separation buffers "
        "between train, validation, and test blocks unless explicit coordinate/distance metadata are verified."
    ),
    "subset_scale": (
        "The ~120-image SpaceNet Vegas development subset (planned 91/20/9 train/val/test) is small; "
        "under limited sample sizes, neither SimCLR pretraining nor Mean Teacher semi-supervised learning "
        "is guaranteed to improve over supervised baselines, and statistical power with 3 seeds is limited."
    ),
    "domain_and_annotation_shift": (
        "SpaceNet Vegas and North Carolina (Raleigh/Durham/Charlotte) differ in geography, imaging conditions, "
        "and annotation conventions; cross-domain transfer results must be interpreted alongside qualitative error analyses."
    ),
    "optimizer_anomaly_status": (
        "Negative AdamW second-moment values and NaN parameters were previously observed in the TPU environment, "
        "whereas SGD runs were reported by the owner not to reproduce the NaN failure; the underlying root cause "
        "remains unconfirmed and must not be attributed to proven gradient explosion or a confirmed XLA compiler bug."
    ),
    "reference_group_e": (
        "Experiment E (100% Vegas labeled training) is a fully labeled reference under the same architecture and "
        "budget, not a guaranteed upper bound on cross-domain or even in-domain performance."
    ),
}

DEFAULT_ANALYSIS_CONFIG: dict[str, Any] = {
    "config_version": "1.0.0",
    "output_dir": "./analysis_outputs",
    "overwrite_output": False,
    "paths": {
        "result_roots": [],
        "vegas_root": None,
        "nc_root": None,
        "split_json": None,
    },
    "collection": {
        "expected_seeds": [42, 43, 44],
        "expected_l_ratio": 0.2,
        "include_modes": ["formal"],
        "exclude_modes": ["smoke", "overfit", "unknown"],
        "include_diagnostic_runs": False,
        "allow_unverified_protocols": False,
        "follow_symlinks": False,
        "deduplication_policy": "reject_conflicting_keep_canonical",
        "manual_overrides": [],
    },
    "expected_training_protocol": {
        "base_channels": 64,
        "img_size": 512,
        "batch_size": 4,
        "max_iters": 4000,
        "val_interval": 200,
        "simclr_iters": 2000,
        "evaluation_mode": "full_image_sliding_window",
        "optimizer_config": {
            "name": "SGD",
            "lr": 0.001,
            "momentum": 0.0,
            "dampening": 0.0,
            "weight_decay": 0.0001,
            "nesterov": False,
            "foreach": False,
        },
        "scheduler_config": {
            "name": "polynomial",
            "power": 0.9,
            "warmup_iters": 0,
        },
        "mean_teacher": {
            "ema_decay": 0.99,
            "conf_thresh": 0.95,
            "unsup_weight": 1.0,
            "rampup_iters": 1000,
            "rampup_type": "linear",
            "selected_model": "teacher",
        },
    },
    "experiment_mappings": {},
    "runtime_mappings": {
        "bc_common_reference_sha256": deepcopy(EXPECTED_BC_COMMON_SHA256),
        "experiments": {},
    },
    "frozen_inference": {
        "device": "cpu",
        "base_channels": 64,
        "tile_size": 512,
        "stride": 256,
        "padding_value_image": 0,
        "padding_value_mask": 255,
        "probability_threshold": 0.5,
        "batch_size": 1,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "strict_load": True,
        "weights_only": True,
        "num_vis_samples": 5,
        "fixed_qualitative_sample_ids": [],
        "qualitative_selection_rule": "deterministic_sorted_filename_first_n_before_scoring",
        "require_full_mask_completeness": True,
        "reject_raw_unconverted_masks": True,
    },
    "statistics": {
        "primary_metric": "building_iou",
        "secondary_metrics": [
            "building_dice",
            "building_f1",
            "building_precision",
            "building_recall",
            "miou",
        ],
        "ignore_index": 255,
        "zero_denominator_policy": {
            "pooled_evaluation": "0.0_when_denominator_zero_per_common_datasets_and_eval",
            "per_chip_F_breakdown": "1.0_when_tp_fp_fn_zero_per_exp_F_nc_uda",
        },
        "sample_sd_ddof": 1,
        "min_n_for_sd": 2,
        "bootstrap_enabled": True,
        "bootstrap_iters": 1000,
        "bootstrap_seed": 42,
        "ci_level": 0.95,
        "min_blocks_for_ci": 2,
        "paired_comparisons": [
            {"name": "B_minus_A", "lhs": "B", "rhs": "A"},
            {"name": "C_minus_A", "lhs": "C", "rhs": "A"},
            {"name": "D_minus_B", "lhs": "D", "rhs": "B"},
            {"name": "D_minus_C", "lhs": "D", "rhs": "C"},
            {"name": "F_minus_B", "lhs": "F", "rhs": "B"},
            {"name": "F_minus_B_continued", "lhs": "F", "rhs": "B-continued"},
            {"name": "B_continued_minus_B", "lhs": "B-continued", "rhs": "B"},
        ],
    },
    "plotting": {
        "formats": ["pdf", "svg", "png"],
        "png_dpi": 300,
        "font_family": "DejaVu Sans",
        "report_font_size": 10,
        "poster_font_size": 14,
        "percentage_scale": True,
        "report_figures_subdir": "report_figures",
        "poster_figures_subdir": "poster_figures",
        "palette": {
            "A": "#56B4E9",
            "B": "#0072B2",
            "B-continued": "#009E73",
            "C": "#E69F00",
            "D": "#D55E00",
            "E": "#7F7F7F",
            "F": "#CC79A7",
        },
        "poster_figure_subset": [
            "fig_01_experimental_design",
            "fig_02_data_splits",
            "fig_04_nc_charlotte",
            "fig_05_paired_deltas",
            "fig_06_b_bcontinued_f_fairness",
        ],
    },
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def deep_merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_dict(merged[key], val)
        else:
            merged[key] = deepcopy(val)
    return merged


def load_analysis_config(config_path: str | Path | None = None) -> dict[str, Any]:
    if config_path is None:
        return deepcopy(DEFAULT_ANALYSIS_CONFIG)
    p = Path(config_path)
    if not p.is_file():
        raise FileNotFoundError(f"Analysis configuration file not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError(f"Analysis configuration must be a JSON object: {p}")
    cfg = deep_merge_dict(DEFAULT_ANALYSIS_CONFIG, raw)
    cfg["_config_path"] = str(p.resolve())
    return cfg


def resolve_optional_path(value: str | Path | None, base_dir: Path | None = None) -> Path | None:
    if value is None or value == "":
        return None
    p = Path(value)
    if not p.is_absolute() and base_dir is not None:
        return (base_dir / p).resolve()
    return p.resolve()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def lf_sha256_file(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def safe_read_json(path: Path) -> tuple[Any | None, str | None]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except Exception as exc:
        return None, f"read_error: {exc}"
    try:
        return json.loads(text), None
    except Exception as exc:
        return None, f"json_parse_error: {exc}"


def safe_read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8-sig")
    except Exception as exc:
        errors.append({"line": None, "error": f"read_error: {exc}"})
        return rows, errors
    for idx, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                errors.append({"line": idx, "error": "expected_json_object"})
            else:
                obj["_line"] = idx
                rows.append(obj)
        except Exception as exc:
            errors.append({"line": idx, "error": f"json_parse_error: {exc}"})
    return rows, errors


def get_json_pointer(obj: Any, pointer: str, default: Any = None) -> Any:
    if pointer in ("", "/"):
        return obj
    if not pointer.startswith("/"):
        raise ValueError(f"Invalid JSON pointer (must start with '/'): {pointer!r}")
    cur = obj
    for raw_part in pointer.lstrip("/").split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list):
            try:
                idx = int(part)
                cur = cur[idx]
            except (ValueError, IndexError):
                return default
        else:
            return default
    return cur


def _paths_overlap_or_nested(a: Path, b: Path) -> bool:
    ar, br = a.resolve(), b.resolve()
    return ar == br or ar.is_relative_to(br) or br.is_relative_to(ar)


def guard_output_dir(
    output_dir: Path,
    config: dict[str, Any],
    overwrite: bool = False,
    stage: str = "all",
) -> Path:
    """Ensure analysis outputs never write into training/data roots and require --overwrite to replace."""
    out = Path(output_dir).resolve()
    paths_cfg = config.get("paths", {})
    protected_roots: list[Path] = []
    for key in ("vegas_root", "nc_root", "split_json"):
        p = resolve_optional_path(paths_cfg.get(key))
        if p is not None:
            protected_roots.append(p.parent if p.is_file() else p)
    for r in paths_cfg.get("result_roots", []) or []:
        rp = resolve_optional_path(r)
        if rp is not None:
            protected_roots.append(rp)

    for prot in protected_roots:
        if out == prot or out.is_relative_to(prot):
            raise ValueError(
                f"Refusing to write analysis outputs inside protected data/result root: {out} (root={prot}). "
                "Specify a separate analysis output directory."
            )

    if out.exists() and not out.is_dir():
        raise ValueError(f"Output path exists and is not a directory: {out}")

    stage_markers = {
        "all": ["source_inventory.json", "data_audit.json", "run_audit.csv", "metrics_per_seed.csv"],
        "collect": ["source_inventory.json", "data_audit.json", "run_audit.csv"],
        "statistics": ["summary_statistics.csv", "paired_deltas.csv", "comparability_audit.csv"],
        "plots": ["figure_manifest.json", "captions.md"],
        "report-notes": ["evidence_notes.md", "limitations.md"],
    }
    if out.exists() and not overwrite:
        markers = stage_markers.get(stage, [])
        existing_markers = [m for m in markers if (out / m).exists()]
        if existing_markers:
            raise FileExistsError(
                f"Existing analysis outputs found in {out} ({existing_markers}). "
                "Use a new --output-dir or pass --overwrite (or set overwrite_output=true) to replace existing analysis."
            )
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    os.replace(tmp, path)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            serialized = {}
            for k in fieldnames:
                v = row.get(k)
                if isinstance(v, (dict, list, tuple)):
                    serialized[k] = json.dumps(v, sort_keys=True)
                elif v is None:
                    serialized[k] = ""
                else:
                    serialized[k] = v
            writer.writerow(serialized)
    os.replace(tmp, path)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def normalize_experiment_name(raw_value: Any) -> str | None:
    if raw_value is None:
        return None
    cleaned = str(raw_value).strip().upper()
    if cleaned in EXPERIMENT_RAW_MAP:
        return EXPERIMENT_RAW_MAP[cleaned]
    return None


def infer_experiment_from_config(cfg: dict[str, Any] | None, path_hint: Path | None = None) -> tuple[str | None, str]:
    """Infer experiment identifier strictly from explicit fields or unmistakable structural signatures."""
    if isinstance(cfg, dict):
        exp = normalize_experiment_name(cfg.get("experiment"))
        if exp is not None:
            return exp, "config.experiment"
        method = cfg.get("method")
        arch = str(cfg.get("architecture") or "")
        if method == "mean_teacher_nc_uda" or "raleigh_manifest_sha256" in cfg:
            return "F", "config.method_or_raleigh_manifest"
        if method == "mean_teacher_continued_control":
            return "B-continued", "config.method"
        if method == "fully_supervised" or "train_manifest_sha256" in cfg:
            return "E", "config.method_or_train_manifest"
        if method == "mean_teacher":
            if "simclr_init" in arch or cfg.get("encoder_checkpoint_sha256") or cfg.get("pretrained_encoder"):
                return "D", "config.method_and_simclr_init"
            return "B", "config.method"
        if cfg.get("stage") in ("pretrain", "finetune") or "simclr" in arch or "simclr_iters" in cfg:
            return "C", "config.stage_or_simclr_arch"
        if arch == "mmseg_1.2.2_unet_fcn_bn_aux0.4" and "train_labeled" in cfg and "train_unlabeled" not in cfg:
            return "A", "config.arch_and_train_labeled_only"
    if path_hint is not None:
        parts_upper = [p.upper() for p in path_hint.parts]
        for token in parts_upper:
            if token in ("EXP_B_CONTINUED", "B_CONTINUED", "B-CONTINUED"):
                return "B-continued", "path_hint"
        for letter in ("A", "B", "C", "D", "E", "F"):
            if f"EXP_{letter}" in parts_upper or f"EXP-{letter}" in parts_upper:
                return letter, "path_hint"
    return None, "unknown"


def base_architecture_family(arch: str | None) -> str | None:
    if not arch:
        return None
    if arch == "mmseg_1.2.2_unet_fcn_bn_aux0.4_simclr_init":
        return "mmseg_1.2.2_unet_fcn_bn_aux0.4"
    return arch


def is_diagnostic_path(path: Path) -> tuple[bool, str | None]:
    lowered_parts = [p.lower() for p in path.parts]
    for token in lowered_parts:
        if token == "smoke" or "smoke" in token:
            return True, "smoke"
        if token == "overfit" or "overfit" in token:
            return True, "overfit"
    return False, None


def infer_mode(summary: dict[str, Any] | None, cfg: dict[str, Any] | None, run_dir: Path) -> str:
    if isinstance(summary, dict) and summary.get("mode"):
        m = str(summary["mode"]).strip().lower()
        if m in ("smoke", "overfit", "formal"):
            return m
    if isinstance(cfg, dict):
        if cfg.get("smoke_test") is True:
            return "smoke"
        if cfg.get("overfit_test") is True:
            return "overfit"
        if cfg.get("mode"):
            m = str(cfg["mode"]).strip().lower()
            if m in ("smoke", "overfit", "formal"):
                return m
        if cfg.get("smoke_test") is False and cfg.get("overfit_test") is False:
            # Check path for diagnostic words (e.g., an archive named smoke)
            diag, kind = is_diagnostic_path(run_dir)
            if diag and kind:
                return kind
            return "formal"
    diag, kind = is_diagnostic_path(run_dir)
    if diag and kind:
        return kind
    if run_dir.name.lower() == "formal":
        return "formal"
    return "unknown"


def compute_pooled_metrics_from_counts(
    tp: int,
    fp: int,
    fn: int,
    tn: int,
    zero_denom_value: float | None = 0.0,
) -> dict[str, Any]:
    """Compute pooled segmentation metrics strictly from pixel confusion counts.

    Documented source zero-denominator policy:
      - common/datasets_and_eval.py::evaluate_segmentation uses 0.0 when denominator == 0.
      - exp_F_nc_uda.py::evaluate_with_per_chip_breakdown per-chip metrics use 1.0 when tp+fp+fn == 0.
    """
    flags: list[str] = []

    def safe_ratio(num: int, den: int, label: str) -> float | None:
        if den == 0:
            flags.append(f"zero_denominator:{label}")
            return zero_denom_value
        return num / den

    iou = safe_ratio(tp, tp + fp + fn, "building_iou")
    bg_iou = safe_ratio(tn, tn + fp + fn, "background_iou")
    dice = safe_ratio(2 * tp, 2 * tp + fp + fn, "building_dice")
    prec = safe_ratio(tp, tp + fp, "building_precision")
    rec = safe_ratio(tp, tp + fn, "building_recall")
    miou = ((iou + bg_iou) / 2.0) if (iou is not None and bg_iou is not None) else zero_denom_value

    return {
        "building_iou": iou,
        "building_dice": dice,
        "building_f1": dice,
        "building_precision": prec,
        "building_recall": rec,
        "miou": miou,
        "background_iou": bg_iou,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "zero_denominator_flags": flags,
    }


def validate_metric_dict(
    raw_metrics: dict[str, Any] | None,
    context: str = "",
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Validate metric finiteness, [0, 1] bounds, and pooled count consistency without inventing values."""
    if raw_metrics is None:
        return {
            "present": False,
            "valid": False,
            "errors": [f"{context}: metrics_null"],
            "warnings": [],
            "reported": {},
            "recomputed": {},
            "counts": {},
            "consistent_with_pooled_counts": None,
        }
    if not isinstance(raw_metrics, dict):
        return {
            "present": True,
            "valid": False,
            "errors": [f"{context}: expected dict, got {type(raw_metrics).__name__}"],
            "warnings": [],
            "reported": {},
            "recomputed": {},
            "counts": {},
            "consistent_with_pooled_counts": False,
        }

    errors: list[str] = []
    warnings: list[str] = []
    reported: dict[str, float | None] = {}
    counts: dict[str, int | None] = {}

    for key in METRIC_KEYS:
        if key in raw_metrics and raw_metrics[key] is not None:
            val = raw_metrics[key]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                errors.append(f"{context}: non_numeric_{key}={val!r}")
                reported[key] = None
            else:
                fval = float(val)
                if not math.isfinite(fval):
                    errors.append(f"{context}: non_finite_{key}={val!r}")
                    reported[key] = None
                elif fval < -1e-12 or fval > 1.0 + 1e-12:
                    errors.append(f"{context}: out_of_range_{key}={fval}")
                    reported[key] = None
                else:
                    reported[key] = max(0.0, min(1.0, fval))
        else:
            reported[key] = None

    if reported.get("building_dice") is not None and reported.get("building_f1") is not None:
        if abs(reported["building_dice"] - reported["building_f1"]) > tol:
            errors.append(
                f"{context}: dice_f1_mismatch ({reported['building_dice']} vs {reported['building_f1']})"
            )

    has_all_counts = True
    for ckey in ("tp", "fp", "fn", "tn"):
        cval = raw_metrics.get(ckey)
        if cval is None or isinstance(cval, bool) or not isinstance(cval, (int, float)):
            has_all_counts = False
            counts[ckey] = None
        else:
            ival = int(cval)
            if ival != cval or ival < 0:
                errors.append(f"{context}: invalid_count_{ckey}={cval!r}")
                has_all_counts = False
                counts[ckey] = None
            else:
                counts[ckey] = ival
    sval = raw_metrics.get("samples")
    if sval is not None and not isinstance(sval, bool) and isinstance(sval, (int, float)) and int(sval) == sval and int(sval) >= 0:
        counts["samples"] = int(sval)
    else:
        counts["samples"] = None

    recomputed: dict[str, Any] = {}
    consistent: bool | None = None
    if has_all_counts:
        tp = int(counts["tp"])  # type: ignore[arg-type]
        fp = int(counts["fp"])  # type: ignore[arg-type]
        fn = int(counts["fn"])  # type: ignore[arg-type]
        tn = int(counts["tn"])  # type: ignore[arg-type]
        if tp + fp + fn + tn == 0:
            errors.append(f"{context}: zero_valid_pixels_total")
            consistent = False
        else:
            recomputed = compute_pooled_metrics_from_counts(tp, fp, fn, tn, zero_denom_value=0.0)
            if recomputed["zero_denominator_flags"]:
                warnings.extend(f"{context}:{f}" for f in recomputed["zero_denominator_flags"])
            consistent = True
            for key in METRIC_KEYS:
                rep_v = reported.get(key)
                rec_v = recomputed.get(key)
                if rep_v is not None and rec_v is not None and abs(rep_v - rec_v) > tol:
                    errors.append(
                        f"{context}: pooled_consistency_mismatch_{key} "
                        f"(reported={rep_v:.8f}, recomputed={rec_v:.8f})"
                    )
                    consistent = False
    else:
        warnings.append(f"{context}: counts_missing_cannot_reverify_pooled")

    if reported.get("building_iou") is None:
        errors.append(f"{context}: missing_primary_metric_building_iou")

    return {
        "present": True,
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "reported": reported,
        "recomputed": recomputed,
        "counts": counts,
        "consistent_with_pooled_counts": consistent,
    }


def _inspect_mask_values_sample(mask_paths: list[Path], max_check: int = 200) -> dict[str, Any]:
    """Inspect mask pixel values using Pillow if available, distinguishing 0/1 from 0/255."""
    if not mask_paths:
        return {"checked": 0, "status": "none_present", "unique_values": []}
    try:
        from PIL import Image
    except ImportError:
        return {"checked": 0, "status": "pillow_unavailable", "unique_values": []}

    unique_vals: set[int] = set()
    invalid_files: list[str] = []
    checked = 0
    for mp in mask_paths[:max_check]:
        try:
            with Image.open(mp) as im:
                extrema = im.getextrema()
                if isinstance(extrema, tuple) and len(extrema) == 2 and all(isinstance(x, int) for x in extrema):
                    colors = im.getcolors(maxcolors=256)
                    if colors is not None:
                        vals = {int(c[1]) for c in colors}
                    else:
                        vals = {int(extrema[0]), int(extrema[1])}
                else:
                    invalid_files.append(f"{mp.name}:non_single_channel")
                    continue
                unique_vals.update(vals)
                checked += 1
        except Exception as exc:
            invalid_files.append(f"{mp.name}:{exc}")

    sorted_vals = sorted(unique_vals)
    if invalid_files:
        status = "read_or_channel_error"
    elif unique_vals.issubset({0, 1}):
        status = "converted_0_1"
    elif unique_vals.issubset({0, 255}):
        status = "raw_0_255"
    elif unique_vals.issubset({0, 1, 255}):
        status = "mixed_0_1_255"
    else:
        status = "invalid_mask_values"
    return {
        "checked": checked,
        "status": status,
        "unique_values": sorted_vals,
        "invalid_files": invalid_files,
    }


def _audit_geographic_root(root: Path, nc: bool = False) -> dict[str, Any]:
    audit: dict[str, Any] = {
        "root": str(root),
        "exists": root.is_dir(),
        "nc": nc,
        "split_csv_exists": False,
        "split_csv_sha256": None,
        "split_csv_valid": False,
        "errors": [],
        "warnings": [],
        "split_counts": {},
        "city_counts": {},
        "unique_block_counts": {},
        "block_disjoint_across_splits": None,
        "coordinate_columns": [],
        "spatial_buffer_verified": False,
        "on_disk_image_counts": {},
        "on_disk_raw_mask_counts": {},
        "on_disk_mmseg_mask_counts": {},
        "mmseg_mask_completeness": {},
        "mmseg_mask_value_audit": {},
        "raw_mask_value_audit": {},
        "chip_block_map_by_split": {},
    }
    if not root.is_dir():
        audit["errors"].append(f"Dataset directory does not exist: {root}")
        return audit

    split_csv = root / "split.csv"
    if split_csv.is_file():
        audit["split_csv_exists"] = True
        audit["split_csv_sha256"] = sha256_file(split_csv)
    else:
        audit["errors"].append(f"Missing split.csv in {root}")

    city_expected = {"train": "raleigh", "val": "durham", "test": "charlotte"}
    for split in ("train", "val", "test"):
        img_dir = root / "images" / split
        raw_dir = root / "masks" / split
        mm_dir = root / "masks_mmseg" / split
        imgs = sorted(img_dir.glob("*.png")) if img_dir.is_dir() else []
        raws = sorted(raw_dir.glob("*.png")) if raw_dir.is_dir() else []
        mms = sorted(mm_dir.glob("*.png")) if mm_dir.is_dir() else []
        audit["on_disk_image_counts"][split] = len(imgs)
        audit["on_disk_raw_mask_counts"][split] = len(raws)
        audit["on_disk_mmseg_mask_counts"][split] = len(mms)

        img_names = {p.name for p in imgs}
        mm_names = {p.name for p in mms}
        raw_names = {p.name for p in raws}
        if not imgs:
            completeness = "no_images"
        elif mm_names == img_names:
            completeness = "complete"
        elif len(mm_names) == 0 and len(raw_names) > 0:
            completeness = "unconverted_raw_masks_only"
        elif len(mm_names) == 0:
            completeness = "missing_all_masks"
        else:
            completeness = "partial_masks"
        audit["mmseg_mask_completeness"][split] = completeness
        if completeness in ("partial_masks", "unconverted_raw_masks_only"):
            audit["warnings"].append(f"{root.name}/{split}: {completeness}")
        audit["mmseg_mask_value_audit"][split] = _inspect_mask_values_sample(mms)
        if raws:
            audit["raw_mask_value_audit"][split] = _inspect_mask_values_sample(raws)

    if not split_csv.is_file():
        return audit

    with split_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if not rows:
        audit["errors"].append("split.csv is empty")
        return audit

    coord_cols = [c for c in fieldnames if c.lower() in COORDINATE_COLUMN_NAMES]
    audit["coordinate_columns"] = coord_cols
    if coord_cols:
        audit["warnings"].append(
            f"Coordinate columns {coord_cols} present in split.csv; spatial buffer distance still requires explicit geometric verification."
        )
    else:
        audit["warnings"].append(
            "No coordinate or bounding-box columns in split.csv; physical spatial separation buffers cannot be verified."
        )

    seen_chips: set[str] = set()
    declared: set[tuple[str, str]] = set()
    blocks_by_split: dict[str, set[str]] = {}
    chip_block_map: dict[str, dict[str, str]] = {}

    for row in rows:
        split = (row.get("split") or "").strip()
        chip = (row.get("chip") or "").strip()
        city = (row.get("city") or "").strip()
        block = (row.get("block") or "").strip()
        if split not in city_expected:
            audit["errors"].append(f"Invalid split in split.csv: {row}")
            continue
        if not chip or Path(chip).name != chip:
            audit["errors"].append(f"Invalid chip name in split.csv: {row}")
            continue
        if chip in seen_chips:
            audit["errors"].append(f"Duplicate chip in split.csv: {chip}")
            continue
        seen_chips.add(chip)
        declared.add((split, chip))
        audit["split_counts"][split] = audit["split_counts"].get(split, 0) + 1
        if city:
            city_key = f"{split}:{city.lower()}"
            audit["city_counts"][city_key] = audit["city_counts"].get(city_key, 0) + 1
        if nc and city.lower() != city_expected[split]:
            audit["errors"].append(f"NC city/split mismatch: split={split}, city={city}, chip={chip}")
        if block:
            blocks_by_split.setdefault(split, set()).add(block)
            chip_block_map.setdefault(split, {})[Path(chip).stem] = block

    overlap_found = False
    splits_present = sorted(blocks_by_split.keys())
    for i in range(len(splits_present)):
        for j in range(i + 1, len(splits_present)):
            inter = blocks_by_split[splits_present[i]] & blocks_by_split[splits_present[j]]
            if inter:
                overlap_found = True
                audit["errors"].append(
                    f"Block overlap between {splits_present[i]} and {splits_present[j]}: {sorted(inter)}"
                )

    actual = {
        (s, p.name)
        for s in ("train", "val", "test")
        for p in ((root / "images" / s).glob("*.png") if (root / "images" / s).is_dir() else [])
    }
    if declared != actual:
        missing_on_disk = sorted(declared - actual)
        extra_on_disk = sorted(actual - declared)
        audit["errors"].append(
            f"split.csv and on-disk images disagree (missing_on_disk={len(missing_on_disk)}, extra_on_disk={len(extra_on_disk)})"
        )

    audit["unique_block_counts"] = {k: len(v) for k, v in blocks_by_split.items()}
    audit["block_disjoint_across_splits"] = not overlap_found
    audit["chip_block_map_by_split"] = chip_block_map
    audit["split_csv_valid"] = len(audit["errors"]) == 0
    return audit


def _audit_semi_splits(
    vegas_root: Path | None,
    split_json_path: Path | None,
    expected_seeds: list[int],
    expected_l_ratio: float,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "path": str(split_json_path) if split_json_path else None,
        "exists": False,
        "sha256": None,
        "valid": False,
        "l_ratio": None,
        "seeds": {},
        "errors": [],
    }
    if split_json_path is None or not split_json_path.is_file():
        out["errors"].append("semi_splits.json missing or not configured")
        return out

    out["exists"] = True
    out["sha256"] = sha256_file(split_json_path)
    doc, err = safe_read_json(split_json_path)
    if err or not isinstance(doc, dict):
        out["errors"].append(f"Failed to parse semi_splits.json: {err}")
        return out

    l_ratio = doc.get("l_ratio")
    out["l_ratio"] = l_ratio
    if not isinstance(l_ratio, (int, float)) or abs(float(l_ratio) - expected_l_ratio) > 1e-8:
        out["errors"].append(f"Expected l_ratio={expected_l_ratio}, got {l_ratio!r}")

    seeds_obj = doc.get("seeds")
    if not isinstance(seeds_obj, dict):
        out["errors"].append("semi_splits.json missing 'seeds' dict")
        return out

    train_pool: set[str] | None = None
    if vegas_root is not None and (vegas_root / "images" / "train").is_dir():
        train_pool = {f"images/train/{p.name}" for p in (vegas_root / "images" / "train").glob("*.png")}

    for s_key, part in seeds_obj.items():
        if not isinstance(part, dict):
            out["errors"].append(f"Seed {s_key} entry is not a dict")
            continue
        labeled = part.get("labeled") or []
        unlabeled = part.get("unlabeled") or []
        s_errors: list[str] = []
        l_imgs: list[str] = []
        u_imgs: list[str] = []
        for rec in labeled:
            if not isinstance(rec, dict) or "image" not in rec or "mask" not in rec:
                s_errors.append("invalid_labeled_record")
            else:
                l_imgs.append(str(rec["image"]))
        for rec in unlabeled:
            if not isinstance(rec, dict) or set(rec.keys()) != {"image"}:
                s_errors.append("unlabeled_record_must_only_have_image_key")
            else:
                u_imgs.append(str(rec["image"]))
        overlap = set(l_imgs) & set(u_imgs)
        if overlap:
            s_errors.append(f"overlap_between_L_and_U:{len(overlap)}")
        if len(l_imgs) != len(set(l_imgs)) or len(u_imgs) != len(set(u_imgs)):
            s_errors.append("duplicate_entries_in_L_or_U")
        if train_pool is not None and set(l_imgs) | set(u_imgs) != train_pool:
            s_errors.append("L_union_U_mismatch_with_vegas_images_train")
        out["seeds"][str(s_key)] = {
            "labeled_count": len(labeled),
            "unlabeled_count": len(unlabeled),
            "total_train_count": len(labeled) + len(unlabeled),
            "valid": len(s_errors) == 0,
            "errors": s_errors,
        }
        out["errors"].extend(f"seed_{s_key}:{e}" for e in s_errors)

    for exp_seed in expected_seeds:
        if str(exp_seed) not in out["seeds"]:
            out["errors"].append(f"Missing expected seed {exp_seed} in semi_splits.json")

    out["valid"] = len(out["errors"]) == 0
    return out


def build_data_audit(config: dict[str, Any]) -> dict[str, Any]:
    paths_cfg = config.get("paths", {})
    coll_cfg = config.get("collection", {})
    vegas_root = resolve_optional_path(paths_cfg.get("vegas_root"))
    nc_root = resolve_optional_path(paths_cfg.get("nc_root"))
    split_json = resolve_optional_path(paths_cfg.get("split_json"))
    if split_json is None and vegas_root is not None:
        candidate = vegas_root / "semi_splits.json"
        if candidate.is_file():
            split_json = candidate

    vegas_audit = (
        _audit_geographic_root(vegas_root, nc=False)
        if vegas_root is not None
        else {"root": None, "exists": False, "errors": ["vegas_root not configured"], "warnings": []}
    )
    nc_audit = (
        _audit_geographic_root(nc_root, nc=True)
        if nc_root is not None
        else {"root": None, "exists": False, "errors": ["nc_root not configured"], "warnings": []}
    )
    semi_audit = _audit_semi_splits(
        vegas_root,
        split_json,
        expected_seeds=[int(s) for s in coll_cfg.get("expected_seeds", [42, 43, 44])],
        expected_l_ratio=float(coll_cfg.get("expected_l_ratio", 0.2)),
    )

    stats_json_audit: dict[str, Any] = {"present": False, "path": None}
    if vegas_root is not None and (vegas_root / "stats.json").is_file():
        sp = vegas_root / "stats.json"
        sdoc, serr = safe_read_json(sp)
        stats_json_audit = {
            "present": True,
            "path": str(sp),
            "sha256": sha256_file(sp),
            "parse_error": serr,
            "content_keys": sorted(sdoc.keys()) if isinstance(sdoc, dict) else None,
        }

    return {
        "generated_at_utc": utc_now_iso(),
        "vegas": vegas_audit,
        "nc": nc_audit,
        "semi_splits": semi_audit,
        "vegas_stats_json": stats_json_audit,
        "disclosures": deepcopy(MANDATORY_DISCLOSURES),
    }


def _collect_provenance_hashes(run_dir: Path) -> dict[str, Any]:
    hashes: dict[str, str] = {}
    for fname in (
        "run_config.json",
        "model_config.json",
        "metrics_summary.json",
        "history.jsonl",
        "pretrain_config.json",
        "pretrain_history.jsonl",
        "best_model.pth",
        "latest_model.pth",
        "simclr_encoder.pth",
    ):
        p = run_dir / fname
        if p.is_file():
            hashes[fname] = sha256_file(p)
    return hashes


def _extract_optimizer_check(cfg: dict[str, Any] | None, expected_proto: dict[str, Any]) -> dict[str, Any]:
    exp_opt = expected_proto.get("optimizer_config", {})
    exp_sched = expected_proto.get("scheduler_config", {})
    if not isinstance(cfg, dict):
        return {"verified": False, "reason": "missing_config"}
    opt = cfg.get("optimizer_config")
    sched = cfg.get("scheduler_config")
    issues: list[str] = []
    if not isinstance(opt, dict):
        issues.append("missing_optimizer_config")
    else:
        for k, v in exp_opt.items():
            if opt.get(k) != v:
                issues.append(f"optimizer_{k}_mismatch:{opt.get(k)!r}!={v!r}")
    if not isinstance(sched, dict):
        issues.append("missing_scheduler_config")
    else:
        for k, v in exp_sched.items():
            if sched.get(k) != v:
                issues.append(f"scheduler_{k}_mismatch:{sched.get(k)!r}!={v!r}")
    return {"verified": len(issues) == 0, "issues": issues, "optimizer_config": opt, "scheduler_config": sched}


def _parse_history_file(history_path: Path, is_pretrain: bool = False) -> dict[str, Any]:
    rows, errors = safe_read_jsonl(history_path)
    normalized_rows: list[dict[str, Any]] = []
    max_val_iou: float | None = None
    best_val_iter: int | None = None
    has_non_finite = False

    for r in rows:
        it = r.get("iter")
        loss = r.get("loss")
        if isinstance(loss, (int, float)) and not math.isfinite(float(loss)):
            has_non_finite = True
        if is_pretrain:
            normalized_rows.append(
                {
                    "iter": it,
                    "loss": loss,
                    "lr": r.get("lr"),
                    "line": r.get("_line"),
                }
            )
            continue

        val_teacher = r.get("vegas_val")
        val_student = r.get("vegas_val_student")
        t_iou = val_teacher.get("building_iou") if isinstance(val_teacher, dict) else None
        s_iou = val_student.get("building_iou") if isinstance(val_student, dict) else None
        if isinstance(t_iou, (int, float)) and math.isfinite(float(t_iou)):
            if max_val_iou is None or float(t_iou) > max_val_iou:
                max_val_iou = float(t_iou)
                best_val_iter = int(it) if isinstance(it, int) else None
        lambda_u = r.get("lambda_u") if "lambda_u" in r else r.get("w_u")
        normalized_rows.append(
            {
                "iter": it,
                "loss": loss,
                "loss_sup": r.get("loss_sup"),
                "loss_unsup": r.get("loss_unsup"),
                "main_loss": r.get("main_loss"),
                "aux_loss": r.get("aux_loss"),
                "lambda_u": lambda_u,
                "lr": r.get("lr"),
                "valid_pseudo_ratio": r.get("valid_pseudo_ratio"),
                "building_pseudo_ratio": r.get("building_pseudo_ratio"),
                "vegas_val_teacher_iou": t_iou,
                "vegas_val_student_iou": s_iou,
                "step_wall_sec": r.get("step_wall_sec"),
                "val_wall_sec": r.get("val_wall_sec"),
                "elapsed_wall_sec": r.get("elapsed_wall_sec"),
                "line": r.get("_line"),
            }
        )

    return {
        "path": str(history_path),
        "sha256": sha256_file(history_path),
        "row_count": len(normalized_rows),
        "parse_errors": errors,
        "rows": normalized_rows,
        "last_iter": normalized_rows[-1]["iter"] if normalized_rows else None,
        "max_vegas_val_iou": max_val_iou,
        "best_vegas_val_iter": best_val_iter,
        "has_non_finite_loss": has_non_finite,
    }


def _make_empty_normalized_run(
    run_dir: Path,
    experiment: str | None,
    seed: int | None,
    mode: str,
    stage: str,
    source_kind: str,
) -> dict[str, Any]:
    return {
        "run_id": f"{experiment or 'UNKNOWN'}|seed_{seed if seed is not None else 'NA'}|{mode}|{stage}|{sha256_text(str(run_dir))[:10]}",
        "dedup_key": None,
        "source_kind": source_kind,
        "run_dir": str(run_dir),
        "experiment": experiment,
        "seed": seed,
        "mode": mode,
        "stage": stage,
        "protocol": None,
        "selected_branch": None,
        "model_selection_source": None,
        "architecture": None,
        "base_architecture": None,
        "base_channels": None,
        "img_size": None,
        "batch_size": None,
        "max_iters": None,
        "val_interval": None,
        "split_sha256": None,
        "train_manifest_sha256": None,
        "raleigh_manifest_sha256": None,
        "encoder_checkpoint_sha256": None,
        "init_checkpoint_sha256": None,
        "checkpoint_sha256": None,
        "inference_settings": {},
        "optimizer_check": {},
        "mean_teacher_config": {},
        "compute_budget": {},
        "runtime_wall_clock_sec": None,
        "best_vegas_building_iou_reported": None,
        "best_iter": None,
        "evaluations": {},
        "per_chip_by_cohort": {},
        "history": None,
        "pretrain_history": None,
        "provenance_files": {},
        "parse_errors": [],
        "exclusion_reasons": [],
        "warnings": [],
        "publication_eligible": False,
        "override_applied": None,
    }


def _extract_standard_run_record(
    run_dir: Path,
    config: dict[str, Any],
    source_kind: str,
    stage: str = "segmentation",
) -> dict[str, Any]:
    """Adapt standard A/B/B-continued/C-finetune/D/E/F training directories."""
    expected_proto = config.get("expected_training_protocol", {})
    summary_path = run_dir / "metrics_summary.json"
    run_cfg_path = run_dir / "run_config.json"
    history_path = run_dir / "history.jsonl"
    eval_only_path = run_dir / "final_evaluation" / "final_eval_summary.json"

    summary, sum_err = safe_read_json(summary_path) if summary_path.is_file() else (None, "missing_metrics_summary.json")
    run_cfg, rcfg_err = safe_read_json(run_cfg_path) if run_cfg_path.is_file() else (None, "missing_run_config.json")
    eval_only_doc, eonly_err = safe_read_json(eval_only_path) if eval_only_path.is_file() else (None, None)

    cfg = run_cfg if isinstance(run_cfg, dict) else (summary.get("config") if isinstance(summary, dict) else None)
    exp = None
    exp_src = "unknown"
    if isinstance(summary, dict) and summary.get("experiment"):
        exp = normalize_experiment_name(summary.get("experiment"))
        exp_src = "metrics_summary.experiment"
    if exp is None:
        exp, exp_src = infer_experiment_from_config(cfg, run_dir)

    seed = None
    if isinstance(summary, dict) and isinstance(summary.get("seed"), int):
        seed = summary["seed"]
    elif isinstance(cfg, dict) and isinstance(cfg.get("seed"), int):
        seed = cfg["seed"]

    mode = infer_mode(summary if isinstance(summary, dict) else None, cfg, run_dir)
    rec = _make_empty_normalized_run(run_dir, exp, seed, mode, stage, source_kind)
    rec["provenance_files"] = _collect_provenance_hashes(run_dir)
    rec["provenance_files"]["experiment_inferred_from"] = exp_src

    if sum_err and summary_path.is_file():
        rec["parse_errors"].append(f"metrics_summary.json:{sum_err}")
    if rcfg_err and run_cfg_path.is_file():
        rec["parse_errors"].append(f"run_config.json:{rcfg_err}")
    if eonly_err and eval_only_path.is_file():
        rec["parse_errors"].append(f"final_eval_summary.json:{eonly_err}")

    if history_path.is_file():
        hist = _parse_history_file(history_path, is_pretrain=False)
        rec["history"] = hist
        if hist["parse_errors"]:
            rec["parse_errors"].append(f"history.jsonl:{len(hist['parse_errors'])}_parse_errors")
        if hist["has_non_finite_loss"]:
            rec["exclusion_reasons"].append("non_finite_training_loss_in_history")

    # Populate config metadata
    if isinstance(cfg, dict):
        arch = cfg.get("architecture")
        rec["architecture"] = arch
        rec["base_architecture"] = base_architecture_family(arch)
        rec["base_channels"] = cfg.get("base_channels")
        rec["img_size"] = cfg.get("img_size")
        rec["batch_size"] = cfg.get("batch_size")
        rec["max_iters"] = cfg.get("max_iters")
        rec["val_interval"] = cfg.get("val_interval")
        rec["split_sha256"] = cfg.get("split_sha256")
        rec["train_manifest_sha256"] = cfg.get("train_manifest_sha256")
        rec["raleigh_manifest_sha256"] = cfg.get("raleigh_manifest_sha256")
        rec["encoder_checkpoint_sha256"] = cfg.get("encoder_checkpoint_sha256")
        rec["init_checkpoint_sha256"] = cfg.get("init_checkpoint_sha256")
        rec["optimizer_check"] = _extract_optimizer_check(cfg, expected_proto)
        rec["inference_settings"] = {
            "evaluation": cfg.get("evaluation"),
            "tile_size": cfg.get("img_size"),
            "stride": cfg.get("eval_stride") or (cfg.get("img_size") // 2 if isinstance(cfg.get("img_size"), int) else None),
            "probability_threshold": 0.5,
            "batch_size": 1,
        }
        if exp in ("B", "B-continued", "D", "F"):
            rec["mean_teacher_config"] = {
                "ema_decay": cfg.get("ema_decay"),
                "conf_thresh": cfg.get("conf_thresh"),
                "unsup_weight": cfg.get("unsup_weight"),
                "rampup_iters": cfg.get("rampup_iters"),
                "rampup_type": cfg.get("rampup_type", "linear"),
            }
        rec["compute_budget"] = {
            "max_iters": cfg.get("max_iters"),
            "batch_size": cfg.get("batch_size"),
            "img_size": cfg.get("img_size"),
            "train_labeled": cfg.get("train_labeled") or cfg.get("train_labeled_count") or cfg.get("train_images_count"),
            "train_unlabeled": cfg.get("train_unlabeled") or cfg.get("train_unlabeled_raleigh_count"),
            "additional_budget": cfg.get("additional_budget"),
        }

    # Best checkpoint hash if present on disk
    best_ckpt = run_dir / "best_model.pth"
    if best_ckpt.is_file():
        rec["checkpoint_sha256"] = sha256_file(best_ckpt)

    # Selected branch and protocol
    if exp in ("A", "C", "E"):
        rec["selected_branch"] = "single_model"
        rec["model_selection_source"] = "SpaceNet Vegas val (building_iou)"
        rec["protocol"] = PROTOCOL_1
    elif exp in ("B", "B-continued", "D"):
        rec["selected_branch"] = (
            summary.get("selected_model") if isinstance(summary, dict) and summary.get("selected_model") else "teacher"
        )
        rec["model_selection_source"] = "SpaceNet Vegas val (Teacher building_iou)"
        rec["protocol"] = PROTOCOL_1
    elif exp == "F":
        rec["selected_branch"] = (
            summary.get("selected_model") if isinstance(summary, dict) and summary.get("selected_model") else "teacher"
        )
        rec["model_selection_source"] = (
            summary.get("model_selection_split")
            if isinstance(summary, dict) and summary.get("model_selection_split")
            else "SpaceNet Vegas val (Teacher building_iou)"
        )
        rec["protocol"] = PROTOCOL_2
        if isinstance(summary, dict) and isinstance(summary.get("total_training_wall_clock_sec"), (int, float)):
            rec["runtime_wall_clock_sec"] = float(summary["total_training_wall_clock_sec"])
        if isinstance(summary, dict) and summary.get("init_checkpoint_sha256") and not rec["init_checkpoint_sha256"]:
            rec["init_checkpoint_sha256"] = summary.get("init_checkpoint_sha256")
    elif isinstance(summary, dict) and summary.get("protocol"):
        rec["protocol"] = str(summary.get("protocol"))

    # Also copy init_checkpoint_sha256 from summary if missing from config
    if isinstance(summary, dict) and summary.get("init_checkpoint_sha256") and not rec["init_checkpoint_sha256"]:
        rec["init_checkpoint_sha256"] = summary["init_checkpoint_sha256"]

    # Check if Experiment C has sibling pretrain stage
    if exp == "C" and run_dir.name == "finetune":
        pretrain_dir = run_dir.parent / "pretrain"
        pt_hist_path = pretrain_dir / "pretrain_history.jsonl"
        pt_cfg_path = pretrain_dir / "pretrain_config.json"
        if pt_hist_path.is_file():
            rec["pretrain_history"] = _parse_history_file(pt_hist_path, is_pretrain=True)
        if pt_cfg_path.is_file():
            pt_cfg, _ = safe_read_json(pt_cfg_path)
            if isinstance(pt_cfg, dict):
                rec["compute_budget"]["simclr_pretrain_iters"] = pt_cfg.get("simclr_iters")
                rec["compute_budget"]["simclr_lr"] = pt_cfg.get("simclr_lr")
        if (pretrain_dir / "simclr_encoder.pth").is_file() and not rec["encoder_checkpoint_sha256"]:
            rec["encoder_checkpoint_sha256"] = sha256_file(pretrain_dir / "simclr_encoder.pth")

    # Extract metrics cleanly, separating Vegas val from held-out tests
    if isinstance(summary, dict):
        if "best_vegas_building_iou" in summary:
            rec["best_vegas_building_iou_reported"] = summary["best_vegas_building_iou"]
        if "best_iter" in summary:
            rec["best_iter"] = summary["best_iter"]

        if isinstance(summary.get("vegas_val_metrics"), dict):
            v_check = validate_metric_dict(summary["vegas_val_metrics"], f"{exp}_seed{seed}_vegas_val")
            rec["evaluations"]["vegas_val"] = {
                "cohort": "vegas_val",
                "dataset": "spacenet_vegas",
                "split": "val",
                "city": "las_vegas",
                "protocol": rec["protocol"],
                "manifest_sha256": None,
                "source_pointer": "/vegas_val_metrics",
                "source_file": str(summary_path),
                "validation": v_check,
            }

        # Protocol 1 Charlotte metrics (A, B, B-continued, C, D, E)
        if "nc_charlotte_protocol1_metrics" in summary:
            nc1 = summary["nc_charlotte_protocol1_metrics"]
            if nc1 is not None:
                c_check = validate_metric_dict(nc1, f"{exp}_seed{seed}_nc_charlotte_p1")
                rec["evaluations"]["nc_charlotte"] = {
                    "cohort": "nc_charlotte",
                    "dataset": "nc",
                    "split": "test",
                    "city": "charlotte",
                    "protocol": PROTOCOL_1,
                    "manifest_sha256": None,
                    "source_pointer": "/nc_charlotte_protocol1_metrics",
                    "source_file": str(summary_path),
                    "validation": c_check,
                }
            else:
                rec["warnings"].append(f"nc_charlotte_protocol1_metrics_null:{summary.get('nc_status', 'no_masks')}")

        # Protocol 2 Charlotte metrics (F)
        if "nc_charlotte_protocol2_metrics" in summary and summary["nc_charlotte_protocol2_metrics"] is not None:
            nc2 = summary["nc_charlotte_protocol2_metrics"]
            c_check = validate_metric_dict(nc2, f"{exp}_seed{seed}_nc_charlotte_p2")
            rec["evaluations"]["nc_charlotte"] = {
                "cohort": "nc_charlotte",
                "dataset": "nc",
                "split": "test",
                "city": "charlotte",
                "protocol": PROTOCOL_2,
                "manifest_sha256": None,
                "source_pointer": "/nc_charlotte_protocol2_metrics",
                "source_file": str(summary_path),
                "validation": c_check,
            }

        # Embedded final_eval_only_summary in F metrics_summary.json
        if isinstance(summary.get("final_eval_only_summary"), dict) and not isinstance(eval_only_doc, dict):
            eval_only_doc = summary["final_eval_only_summary"]
            eval_only_path = summary_path

    # Override/enrich from F's explicit final_eval_summary.json when present
    if isinstance(eval_only_doc, dict):
        if eval_only_doc.get("evaluated_checkpoint_sha256"):
            rec["checkpoint_sha256"] = eval_only_doc["evaluated_checkpoint_sha256"]
        if isinstance(eval_only_doc.get("evaluation_config"), dict):
            rec["inference_settings"] = deepcopy(eval_only_doc["evaluation_config"])
        if isinstance(eval_only_doc.get("vegas_val_metrics"), dict):
            v_check = validate_metric_dict(eval_only_doc["vegas_val_metrics"], f"{exp}_seed{seed}_eval_only_vegas_val")
            rec["evaluations"]["vegas_val"] = {
                "cohort": "vegas_val",
                "dataset": "spacenet_vegas",
                "split": "val",
                "city": "las_vegas",
                "protocol": eval_only_doc.get("protocol") or rec["protocol"],
                "manifest_sha256": None,
                "source_pointer": "/vegas_val_metrics",
                "source_file": str(eval_only_path),
                "validation": v_check,
            }
        nc_eval = eval_only_doc.get("nc_charlotte_evaluation")
        if isinstance(nc_eval, dict):
            if nc_eval.get("metrics") is not None:
                c_check = validate_metric_dict(nc_eval["metrics"], f"{exp}_seed{seed}_eval_only_nc_charlotte")
                rec["evaluations"]["nc_charlotte"] = {
                    "cohort": "nc_charlotte",
                    "dataset": "nc",
                    "split": "test",
                    "city": "charlotte",
                    "protocol": nc_eval.get("protocol") or eval_only_doc.get("protocol") or PROTOCOL_2,
                    "manifest_sha256": nc_eval.get("charlotte_manifest_sha256"),
                    "source_pointer": "/nc_charlotte_evaluation/metrics",
                    "source_file": str(eval_only_path),
                    "spatial_block_bootstrap_ci": nc_eval.get("spatial_block_bootstrap_ci"),
                    "validation": c_check,
                }
            if isinstance(nc_eval.get("per_chip"), list):
                rec["per_chip_by_cohort"]["nc_charlotte"] = nc_eval["per_chip"]
        vt_eval = eval_only_doc.get("vegas_test_evaluation")
        if isinstance(vt_eval, dict) and isinstance(vt_eval.get("metrics"), dict):
            vt_check = validate_metric_dict(vt_eval["metrics"], f"{exp}_seed{seed}_vegas_test")
            rec["evaluations"]["vegas_test"] = {
                "cohort": "vegas_test",
                "dataset": "spacenet_vegas",
                "split": "test",
                "city": "las_vegas",
                "protocol": eval_only_doc.get("protocol") or rec["protocol"],
                "manifest_sha256": None,
                "source_pointer": "/vegas_test_evaluation/metrics",
                "source_file": str(eval_only_path),
                "validation": vt_check,
            }

    # Check completeness & eligibility exclusions
    if summary is None:
        rec["exclusion_reasons"].append("missing_or_invalid_metrics_summary")
    if rec["history"] is None:
        rec["warnings"].append("missing_history_jsonl")
    elif isinstance(rec["max_iters"], int) and rec["history"]["last_iter"] is not None:
        if int(rec["history"]["last_iter"]) < int(rec["max_iters"]):
            rec["exclusion_reasons"].append(
                f"incomplete_training_iters:{rec['history']['last_iter']}<{rec['max_iters']}"
            )
    if mode != "formal":
        rec["exclusion_reasons"].append(f"non_formal_mode:{mode}")
    if exp is None:
        rec["exclusion_reasons"].append("unknown_experiment")
    if seed is None:
        rec["exclusion_reasons"].append("missing_seed")
    if not rec["protocol"]:
        rec["exclusion_reasons"].append("unverifiable_protocol")
    if rec["parse_errors"]:
        rec["exclusion_reasons"].append("parse_errors_present")
    if rec["optimizer_check"] and not rec["optimizer_check"].get("verified", False):
        rec["exclusion_reasons"].append(
            "optimizer_or_scheduler_mismatch:" + ",".join(rec["optimizer_check"].get("issues", []))
        )

    for coh, ev in rec["evaluations"].items():
        if not ev["validation"]["valid"]:
            rec["exclusion_reasons"].append(f"invalid_metrics_{coh}")

    # Deduplication key: experiment + seed + mode + stage + checkpoint/summary provenance
    rec["dedup_key"] = f"{exp}|{seed}|{mode}|{stage}"
    rec["publication_eligible"] = len(rec["exclusion_reasons"]) == 0
    return rec


def _extract_c_pretrain_only_record(pretrain_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    pt_cfg_path = pretrain_dir / "pretrain_config.json"
    pt_hist_path = pretrain_dir / "pretrain_history.jsonl"
    pt_cfg, cfg_err = safe_read_json(pt_cfg_path) if pt_cfg_path.is_file() else (None, "missing_pretrain_config.json")
    seed = pt_cfg.get("seed") if isinstance(pt_cfg, dict) else None
    mode = infer_mode(None, pt_cfg if isinstance(pt_cfg, dict) else None, pretrain_dir)
    rec = _make_empty_normalized_run(pretrain_dir, "C", seed, mode, "pretrain", "c_pretrain")
    rec["provenance_files"] = _collect_provenance_hashes(pretrain_dir)
    if cfg_err:
        rec["parse_errors"].append(cfg_err)
    if pt_hist_path.is_file():
        rec["pretrain_history"] = _parse_history_file(pt_hist_path, is_pretrain=True)
    if isinstance(pt_cfg, dict):
        rec["architecture"] = pt_cfg.get("architecture")
        rec["base_architecture"] = base_architecture_family(pt_cfg.get("architecture"))
        rec["base_channels"] = pt_cfg.get("base_channels")
        rec["img_size"] = pt_cfg.get("img_size")
        rec["batch_size"] = pt_cfg.get("batch_size")
        rec["max_iters"] = pt_cfg.get("simclr_iters")
        rec["split_sha256"] = pt_cfg.get("split_sha256")
        rec["optimizer_check"] = _extract_optimizer_check(
            {"optimizer_config": pt_cfg.get("optimizer_config"), "scheduler_config": pt_cfg.get("scheduler_config")},
            {"optimizer_config": {"name": "SGD"}, "scheduler_config": {"name": "polynomial"}},
        )
    if (pretrain_dir / "simclr_encoder.pth").is_file():
        rec["encoder_checkpoint_sha256"] = sha256_file(pretrain_dir / "simclr_encoder.pth")
    rec["protocol"] = PROTOCOL_1
    rec["exclusion_reasons"].append("pretrain_stage_only_no_segmentation_eval")
    rec["dedup_key"] = f"C|{seed}|{mode}|pretrain"
    rec["publication_eligible"] = False
    return rec


def _extract_three_way_comparison_records(comp_path: Path, config: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract normalized records from exp_F_nc_uda.py --compare_three_way JSON."""
    doc, err = safe_read_json(comp_path)
    if err or not isinstance(doc, dict):
        rec = _make_empty_normalized_run(comp_path.parent, "F", None, "unknown", "three_way_comparison", "three_way_json")
        rec["parse_errors"].append(f"three_way_comparison_summary.json:{err}")
        rec["exclusion_reasons"].append("parse_errors_present")
        return [rec]

    records: list[dict[str, Any]] = []
    eval_cfg = doc.get("evaluation_config", {})
    per_seed = doc.get("per_seed", {})
    group_map = {"B": "B", "B_continued": "B-continued", "F": "F"}

    for seed_str, seed_entry in per_seed.items():
        if not isinstance(seed_entry, dict):
            continue
        seed = seed_entry.get("seed")
        if seed is None and seed_str.isdigit():
            seed = int(seed_str)
        groups = seed_entry.get("groups", {})
        for raw_g, norm_g in group_map.items():
            grec = groups.get(raw_g)
            if not isinstance(grec, dict) or grec.get("status") != "evaluated":
                continue
            mode = "formal"
            diag, kind = is_diagnostic_path(comp_path)
            if diag and kind:
                mode = kind
            rec = _make_empty_normalized_run(
                comp_path.parent / f"seed_{seed}" / raw_g,
                norm_g,
                seed,
                mode,
                "three_way_eval",
                "three_way_comparison",
            )
            rec["provenance_files"] = {
                "three_way_comparison_summary.json": sha256_file(comp_path),
                "source_file": str(comp_path),
            }
            rec["checkpoint_sha256"] = grec.get("checkpoint_sha256")
            rec["init_checkpoint_sha256"] = grec.get("init_checkpoint_sha256")
            rec["split_sha256"] = grec.get("split_sha256") or eval_cfg.get("split_sha256")
            rec["selected_branch"] = grec.get("selected_model") or "teacher"
            rec["model_selection_source"] = grec.get("model_selection_split") or "SpaceNet Vegas val (Teacher building_iou)"
            rec["protocol"] = grec.get("protocol") or (PROTOCOL_2 if norm_g == "F" else PROTOCOL_1)
            rec["architecture"] = "mmseg_1.2.2_unet_fcn_bn_aux0.4"
            rec["base_architecture"] = "mmseg_1.2.2_unet_fcn_bn_aux0.4"
            rec["inference_settings"] = deepcopy(eval_cfg)
            rec["img_size"] = eval_cfg.get("tile_size")

            if isinstance(grec.get("vegas_val_metrics"), dict):
                v_chk = validate_metric_dict(grec["vegas_val_metrics"], f"3way_{norm_g}_s{seed}_vegas_val")
                rec["evaluations"]["vegas_val"] = {
                    "cohort": "vegas_val",
                    "dataset": "spacenet_vegas",
                    "split": "val",
                    "city": "las_vegas",
                    "protocol": rec["protocol"],
                    "manifest_sha256": None,
                    "source_pointer": f"/per_seed/{seed_str}/groups/{raw_g}/vegas_val_metrics",
                    "source_file": str(comp_path),
                    "validation": v_chk,
                }
            nc_eval = grec.get("nc_charlotte_evaluation")
            if isinstance(nc_eval, dict):
                if nc_eval.get("metrics") is not None:
                    c_chk = validate_metric_dict(nc_eval["metrics"], f"3way_{norm_g}_s{seed}_nc_charlotte")
                    rec["evaluations"]["nc_charlotte"] = {
                        "cohort": "nc_charlotte",
                        "dataset": "nc",
                        "split": "test",
                        "city": "charlotte",
                        "protocol": nc_eval.get("protocol") or rec["protocol"],
                        "manifest_sha256": nc_eval.get("charlotte_manifest_sha256"),
                        "source_pointer": f"/per_seed/{seed_str}/groups/{raw_g}/nc_charlotte_evaluation/metrics",
                        "source_file": str(comp_path),
                        "spatial_block_bootstrap_ci": nc_eval.get("spatial_block_bootstrap_ci"),
                        "validation": c_chk,
                    }
                if isinstance(nc_eval.get("per_chip"), list):
                    rec["per_chip_by_cohort"]["nc_charlotte"] = nc_eval["per_chip"]
            vt_eval = grec.get("vegas_test_evaluation")
            if isinstance(vt_eval, dict) and isinstance(vt_eval.get("metrics"), dict):
                vt_chk = validate_metric_dict(vt_eval["metrics"], f"3way_{norm_g}_s{seed}_vegas_test")
                rec["evaluations"]["vegas_test"] = {
                    "cohort": "vegas_test",
                    "dataset": "spacenet_vegas",
                    "split": "test",
                    "city": "las_vegas",
                    "protocol": rec["protocol"],
                    "manifest_sha256": None,
                    "source_pointer": f"/per_seed/{seed_str}/groups/{raw_g}/vegas_test_evaluation/metrics",
                    "source_file": str(comp_path),
                    "validation": vt_chk,
                }
            if mode != "formal":
                rec["exclusion_reasons"].append(f"non_formal_mode:{mode}")
            for coh, ev in rec["evaluations"].items():
                if not ev["validation"]["valid"]:
                    rec["exclusion_reasons"].append(f"invalid_metrics_{coh}")
            rec["dedup_key"] = f"{norm_g}|{seed}|{mode}|three_way_eval"
            rec["publication_eligible"] = len(rec["exclusion_reasons"]) == 0
            records.append(rec)
    return records


def _extract_frozen_eval_record(eval_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Extract normalized record from standalone evaluate_checkpoints.py JSON output."""
    doc, err = safe_read_json(eval_path)
    if err or not isinstance(doc, dict):
        rec = _make_empty_normalized_run(eval_path.parent, None, None, "unknown", "frozen_eval", "frozen_eval_json")
        rec["parse_errors"].append(f"{eval_path.name}:{err}")
        rec["exclusion_reasons"].append("parse_errors_present")
        return rec

    exp = normalize_experiment_name(doc.get("experiment"))
    seed = doc.get("seed")
    mode = str(doc.get("mode") or "formal").lower()
    diag, kind = is_diagnostic_path(eval_path)
    if diag and kind:
        mode = kind
    rec = _make_empty_normalized_run(eval_path.parent, exp, seed, mode, "frozen_eval", "frozen_eval_cli")
    rec["provenance_files"] = {eval_path.name: sha256_file(eval_path)}
    rec["checkpoint_sha256"] = doc.get("checkpoint_sha256")
    rec["init_checkpoint_sha256"] = doc.get("init_checkpoint_sha256")
    rec["encoder_checkpoint_sha256"] = doc.get("encoder_checkpoint_sha256")
    rec["split_sha256"] = doc.get("split_sha256")
    rec["selected_branch"] = doc.get("selected_branch")
    rec["model_selection_source"] = doc.get("model_selection_source")
    rec["protocol"] = doc.get("protocol")
    rec["architecture"] = doc.get("architecture")
    rec["base_architecture"] = base_architecture_family(doc.get("architecture"))
    rec["base_channels"] = doc.get("base_channels")
    rec["inference_settings"] = deepcopy(doc.get("evaluation_config") or {})

    cohorts = doc.get("cohorts") or {}
    for coh_key, coh_doc in cohorts.items():
        if not isinstance(coh_doc, dict):
            continue
        if coh_doc.get("metrics") is not None:
            chk = validate_metric_dict(coh_doc["metrics"], f"frozen_{exp}_s{seed}_{coh_key}")
            rec["evaluations"][coh_key] = {
                "cohort": coh_key,
                "dataset": coh_doc.get("dataset"),
                "split": coh_doc.get("split"),
                "city": coh_doc.get("city"),
                "protocol": coh_doc.get("protocol") or rec["protocol"],
                "manifest_sha256": coh_doc.get("manifest_sha256"),
                "source_pointer": f"/cohorts/{coh_key}/metrics",
                "source_file": str(eval_path),
                "validation": chk,
            }
        if isinstance(coh_doc.get("per_chip"), list):
            rec["per_chip_by_cohort"][coh_key] = coh_doc["per_chip"]

    if mode != "formal":
        rec["exclusion_reasons"].append(f"non_formal_mode:{mode}")
    if exp is None:
        rec["exclusion_reasons"].append("unknown_experiment")
    if seed is None:
        rec["exclusion_reasons"].append("missing_seed")
    if not rec["protocol"]:
        rec["exclusion_reasons"].append("unverifiable_protocol")
    for coh, ev in rec["evaluations"].items():
        if not ev["validation"]["valid"]:
            rec["exclusion_reasons"].append(f"invalid_metrics_{coh}")
    rec["dedup_key"] = f"{exp}|{seed}|{mode}|frozen_eval"
    rec["publication_eligible"] = len(rec["exclusion_reasons"]) == 0
    return rec


def discover_and_adapt_runs(config: dict[str, Any]) -> dict[str, Any]:
    """Scan only explicitly configured result_roots, adapt raw outputs, and deduplicate with conflict detection."""
    paths_cfg = config.get("paths", {})
    coll_cfg = config.get("collection", {})
    follow_symlinks = bool(coll_cfg.get("follow_symlinks", False))
    include_diagnostic = bool(coll_cfg.get("include_diagnostic_runs", False))
    allow_unverified = bool(coll_cfg.get("allow_unverified_protocols", False))
    manual_overrides = coll_cfg.get("manual_overrides", []) or []

    result_roots_raw = paths_cfg.get("result_roots", []) or []
    scanned_roots: list[str] = []
    missing_roots: list[str] = []
    seen_dirs: set[Path] = set()
    raw_records: list[dict[str, Any]] = []
    discovered_files: list[dict[str, Any]] = []

    for r_raw in result_roots_raw:
        r_path = resolve_optional_path(r_raw)
        if r_path is None:
            continue
        if not r_path.exists():
            missing_roots.append(str(r_path))
            continue
        scanned_roots.append(str(r_path))

        for dirpath_str, dirnames, filenames in os.walk(r_path, followlinks=follow_symlinks):
            dirpath = Path(dirpath_str)
            # Prune symlinked directories when follow_symlinks=False
            if not follow_symlinks:
                dirnames[:] = [d for d in dirnames if not (dirpath / d).is_symlink()]
            resolved_dir = dirpath.resolve()
            if resolved_dir in seen_dirs:
                continue
            seen_dirs.add(resolved_dir)

            fset = set(filenames)
            for fname in sorted(fset):
                if fname.endswith((".json", ".jsonl")):
                    fp = dirpath / fname
                    discovered_files.append(
                        {
                            "path": str(fp),
                            "resolved_path": str(fp.resolve()),
                            "sha256": sha256_file(fp) if fp.is_file() else None,
                        }
                    )

            # 1. Three-way comparison output
            if "three_way_comparison_summary.json" in fset:
                raw_records.extend(
                    _extract_three_way_comparison_records(dirpath / "three_way_comparison_summary.json", config)
                )

            # 2. Standalone frozen evaluation output
            if "frozen_eval_summary.json" in fset:
                raw_records.append(_extract_frozen_eval_record(dirpath / "frozen_eval_summary.json", config))

            # 3. C pretrain stage directory
            if "pretrain_config.json" in fset or "pretrain_history.jsonl" in fset:
                raw_records.append(_extract_c_pretrain_only_record(dirpath, config))

            # 4. Standard segmentation run directory (avoid double-counting final_evaluation subdir)
            if dirpath.name == "final_evaluation" and "final_eval_summary.json" in fset:
                continue
            if "metrics_summary.json" in fset or "run_config.json" in fset or "history.jsonl" in fset:
                # Avoid treating C's pretrain subdir as segmentation if only pretrain files exist
                stage = "finetune" if dirpath.name == "finetune" else "segmentation"
                raw_records.append(
                    _extract_standard_run_record(dirpath, config, source_kind="training_run", stage=stage)
                )

    # Apply explicit manual overrides (traceable only; never fabricates missing evidence)
    override_by_dir: dict[str, dict[str, Any]] = {}
    for ov in manual_overrides:
        if isinstance(ov, dict) and ov.get("run_dir"):
            override_by_dir[str(Path(ov["run_dir"]).resolve())] = ov

    for rec in raw_records:
        r_resolved = str(Path(rec["run_dir"]).resolve())
        if r_resolved in override_by_dir:
            ov = override_by_dir[r_resolved]
            rec["override_applied"] = deepcopy(ov)
            if ov.get("protocol"):
                rec["protocol"] = str(ov["protocol"])
            if ov.get("exclude") is True:
                rec["exclusion_reasons"].append(f"manual_override_excluded:{ov.get('reason', 'unspecified')}")
        if include_diagnostic and rec["mode"] in ("smoke", "overfit"):
            rec["exclusion_reasons"] = [
                r for r in rec["exclusion_reasons"] if not r.startswith("non_formal_mode:")
            ]
        if allow_unverified and "unverifiable_protocol" in rec["exclusion_reasons"]:
            rec["exclusion_reasons"] = [
                r for r in rec["exclusion_reasons"] if r != "unverifiable_protocol"
            ]
        rec["publication_eligible"] = len(rec["exclusion_reasons"]) == 0

    # Deduplication across overlapping roots / repeated copies
    deduped_records, duplicate_audit = deduplicate_runs(raw_records)

    return {
        "generated_at_utc": utc_now_iso(),
        "scanned_roots": scanned_roots,
        "missing_roots": missing_roots,
        "discovered_files": discovered_files,
        "raw_record_count": len(raw_records),
        "deduplicated_record_count": len(deduped_records),
        "duplicate_audit": duplicate_audit,
        "runs": deduped_records,
    }


def _runs_metrics_signature(rec: dict[str, Any]) -> dict[str, Any]:
    sig: dict[str, Any] = {}
    for coh, ev in sorted(rec.get("evaluations", {}).items()):
        sig[coh] = {
            "reported": ev.get("validation", {}).get("reported"),
            "counts": ev.get("validation", {}).get("counts"),
            "protocol": ev.get("protocol"),
        }
    return sig


def deduplicate_runs(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deduplicate identical runs by (experiment, seed, mode, stage, provenance).

    Conflicting duplicates with the same dedup_key and different checkpoints or metric values
    are rejected from publication rather than silently averaged.
    """
    by_key: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        key = rec.get("dedup_key") or rec["run_id"]
        by_key.setdefault(key, []).append(rec)

    kept: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []

    for key, group in sorted(by_key.items()):
        if len(group) == 1:
            kept.append(group[0])
            continue

        # Partition by identical provenance + metrics signature
        first = group[0]
        first_sig = _runs_metrics_signature(first)
        first_ckpt = first.get("checkpoint_sha256")
        first_sum_hash = first.get("provenance_files", {}).get("metrics_summary.json")

        identical_copies = True
        conflict_reasons: list[str] = []
        for other in group[1:]:
            other_sig = _runs_metrics_signature(other)
            other_ckpt = other.get("checkpoint_sha256")
            other_sum_hash = other.get("provenance_files", {}).get("metrics_summary.json")
            if first_ckpt and other_ckpt and first_ckpt != other_ckpt:
                identical_copies = False
                conflict_reasons.append("checkpoint_sha256_conflict")
            if first_sig != other_sig:
                identical_copies = False
                conflict_reasons.append("metric_values_conflict")
            if first_sum_hash and other_sum_hash and first_sum_hash != other_sum_hash and first_sig != other_sig:
                identical_copies = False
                conflict_reasons.append("summary_sha256_and_metrics_conflict")

        if identical_copies:
            canonical = deepcopy(first)
            canonical["warnings"].append(f"deduplicated_{len(group)}_identical_copies")
            kept.append(canonical)
            audit.append(
                {
                    "dedup_key": key,
                    "count": len(group),
                    "resolution": "kept_canonical_identical_copy",
                    "kept_run_dir": canonical["run_dir"],
                    "dropped_run_dirs": [g["run_dir"] for g in group[1:]],
                    "conflict_reasons": [],
                }
            )
        else:
            # Reject conflicting duplicates from publication; never silently average!
            for g in group:
                g_copy = deepcopy(g)
                g_copy["exclusion_reasons"].append(
                    "conflicting_duplicate_run:" + ",".join(sorted(set(conflict_reasons)))
                )
                g_copy["publication_eligible"] = False
                kept.append(g_copy)
            audit.append(
                {
                    "dedup_key": key,
                    "count": len(group),
                    "resolution": "rejected_all_conflicting_duplicates",
                    "kept_run_dir": None,
                    "dropped_run_dirs": [g["run_dir"] for g in group],
                    "conflict_reasons": sorted(set(conflict_reasons)),
                }
            )

    return kept, audit


def _percentile_linear(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        raise ValueError("Cannot compute percentile of empty list")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def summarize_values(values: list[float]) -> dict[str, Any]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(clean)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "sd_sample": None,
            "sd_population": None,
            "min": None,
            "max": None,
        }
    mean = sum(clean) / n
    sd_sample = math.sqrt(sum((x - mean) ** 2 for x in clean) / (n - 1)) if n >= 2 else None
    sd_pop = math.sqrt(sum((x - mean) ** 2 for x in clean) / n)
    return {
        "n": n,
        "mean": mean,
        "sd_sample": sd_sample,
        "sd_population": sd_pop,
        "min": min(clean),
        "max": max(clean),
    }


def spatial_block_bootstrap_ci(
    per_chip_rows: list[dict[str, Any]],
    block_lookup: dict[str, str] | None = None,
    bootstrap_iters: int = 1000,
    seed: int = 42,
    ci_level: float = 0.95,
    min_blocks: int = 2,
) -> dict[str, Any]:
    """Compute spatial block bootstrap CIs by resampling whole geographic blocks and recomputing pooled metrics.

    Requires genuine per-chip TP/FP/FN/TN and explicit manifest block IDs. Never resamples pixels
    and never falls back silently to chip-level independence when block metadata are missing.
    """
    if not per_chip_rows:
        return {"computed": False, "omitted_reason": "no_per_chip_rows", "num_blocks": 0, "metrics": {}}
    if bootstrap_iters < 1:
        return {"computed": False, "omitted_reason": "bootstrap_iters_less_than_1", "num_blocks": 0, "metrics": {}}

    blocks: dict[str, list[int]] = {}
    for row in per_chip_rows:
        for ck in ("tp", "fp", "fn", "tn"):
            if row.get(ck) is None:
                return {
                    "computed": False,
                    "omitted_reason": f"missing_per_chip_count:{ck}",
                    "num_blocks": 0,
                    "metrics": {},
                }
        chip_name = str(row.get("name") or row.get("chip") or "")
        chip_stem = Path(chip_name).stem
        blk = None
        if block_lookup and chip_stem in block_lookup:
            blk = block_lookup[chip_stem]
        elif row.get("block"):
            blk = str(row["block"])
        if not blk:
            return {
                "computed": False,
                "omitted_reason": "missing_manifest_spatial_block_ids",
                "num_blocks": 0,
                "metrics": {},
            }
        agg = blocks.setdefault(blk, [0, 0, 0, 0])
        agg[0] += int(row["tp"])
        agg[1] += int(row["fp"])
        agg[2] += int(row["fn"])
        agg[3] += int(row["tn"])

    block_keys = sorted(blocks.keys())
    n_blocks = len(block_keys)
    if n_blocks < min_blocks:
        return {
            "computed": False,
            "omitted_reason": f"insufficient_spatial_blocks:{n_blocks}<{min_blocks}",
            "num_blocks": n_blocks,
            "metrics": {},
        }

    block_tuples = [blocks[k] for k in block_keys]
    rng = random.Random(seed)
    samples_by_metric: dict[str, list[float]] = {m: [] for m in METRIC_KEYS}

    for _ in range(bootstrap_iters):
        tp = fp = fn = tn = 0
        for _ in range(n_blocks):
            btp, bfp, bfn, btn = block_tuples[rng.randrange(n_blocks)]
            tp += btp
            fp += bfp
            fn += bfn
            tn += btn
        pooled = compute_pooled_metrics_from_counts(tp, fp, fn, tn, zero_denom_value=None)
        for m in METRIC_KEYS:
            val = pooled.get(m)
            if val is not None and math.isfinite(float(val)):
                samples_by_metric[m].append(float(val))

    alpha = (1.0 - ci_level) * 100.0
    lo_pct = alpha / 2.0
    hi_pct = 100.0 - alpha / 2.0
    out_metrics: dict[str, Any] = {}
    for m in METRIC_KEYS:
        vals = sorted(samples_by_metric[m])
        if len(vals) >= 2:
            out_metrics[m] = {
                "ci_low": _percentile_linear(vals, lo_pct),
                "ci_high": _percentile_linear(vals, hi_pct),
                "valid_draws": len(vals),
            }
        else:
            out_metrics[m] = {"ci_low": None, "ci_high": None, "valid_draws": len(vals)}

    return {
        "computed": True,
        "omitted_reason": None,
        "method": "spatial_block_bootstrap",
        "num_blocks": n_blocks,
        "bootstrap_iters": bootstrap_iters,
        "seed": seed,
        "ci_level": ci_level,
        "metrics": out_metrics,
    }


def paired_spatial_block_bootstrap_ci(
    lhs_chips: list[dict[str, Any]],
    rhs_chips: list[dict[str, Any]],
    block_lookup: dict[str, str] | None = None,
    bootstrap_iters: int = 1000,
    seed: int = 42,
    ci_level: float = 0.95,
    min_blocks: int = 2,
) -> dict[str, Any]:
    """Compute paired spatial block bootstrap CI using identical sampled blocks for both models."""
    if not lhs_chips or not rhs_chips:
        return {"computed": False, "omitted_reason": "missing_per_chip_rows_for_pair", "num_blocks": 0, "metrics": {}}

    def _group_blocks(rows: list[dict[str, Any]]) -> tuple[dict[str, list[int]] | None, set[str], str | None]:
        blocks: dict[str, list[int]] = {}
        chips_seen: set[str] = set()
        for row in rows:
            for ck in ("tp", "fp", "fn", "tn"):
                if row.get(ck) is None:
                    return None, chips_seen, f"missing_per_chip_count:{ck}"
            chip_stem = Path(str(row.get("name") or row.get("chip") or "")).stem
            if not chip_stem:
                return None, chips_seen, "missing_chip_name"
            chips_seen.add(chip_stem)
            blk = block_lookup.get(chip_stem) if block_lookup else None
            if not blk and row.get("block"):
                blk = str(row["block"])
            if not blk:
                return None, chips_seen, "missing_manifest_spatial_block_ids"
            agg = blocks.setdefault(blk, [0, 0, 0, 0])
            agg[0] += int(row["tp"])
            agg[1] += int(row["fp"])
            agg[2] += int(row["fn"])
            agg[3] += int(row["tn"])
        return blocks, chips_seen, None

    l_blocks, l_chips, l_err = _group_blocks(lhs_chips)
    r_blocks, r_chips, r_err = _group_blocks(rhs_chips)
    if l_err or l_blocks is None:
        return {"computed": False, "omitted_reason": f"lhs:{l_err}", "num_blocks": 0, "metrics": {}}
    if r_err or r_blocks is None:
        return {"computed": False, "omitted_reason": f"rhs:{r_err}", "num_blocks": 0, "metrics": {}}
    if l_chips != r_chips:
        return {"computed": False, "omitted_reason": "chip_set_mismatch_between_paired_models", "num_blocks": 0, "metrics": {}}
    if set(l_blocks.keys()) != set(r_blocks.keys()):
        return {"computed": False, "omitted_reason": "block_set_mismatch_between_paired_models", "num_blocks": 0, "metrics": {}}

    block_keys = sorted(l_blocks.keys())
    n_blocks = len(block_keys)
    if n_blocks < min_blocks:
        return {
            "computed": False,
            "omitted_reason": f"insufficient_spatial_blocks:{n_blocks}<{min_blocks}",
            "num_blocks": n_blocks,
            "metrics": {},
        }

    l_list = [l_blocks[k] for k in block_keys]
    r_list = [r_blocks[k] for k in block_keys]
    rng = random.Random(seed)
    delta_samples: dict[str, list[float]] = {m: [] for m in METRIC_KEYS}

    for _ in range(bootstrap_iters):
        ltp = lfp = lfn = ltn = 0
        rtp = rfp = rfn = rtn = 0
        for _ in range(n_blocks):
            idx = rng.randrange(n_blocks)
            a0, a1, a2, a3 = l_list[idx]
            b0, b1, b2, b3 = r_list[idx]
            ltp += a0
            lfp += a1
            lfn += a2
            ltn += a3
            rtp += b0
            rfp += b1
            rfn += b2
            rtn += b3
        l_pooled = compute_pooled_metrics_from_counts(ltp, lfp, lfn, ltn, zero_denom_value=None)
        r_pooled = compute_pooled_metrics_from_counts(rtp, rfp, rfn, rtn, zero_denom_value=None)
        for m in METRIC_KEYS:
            lv = l_pooled.get(m)
            rv = r_pooled.get(m)
            if lv is not None and rv is not None and math.isfinite(float(lv)) and math.isfinite(float(rv)):
                delta_samples[m].append(float(lv) - float(rv))

    alpha = (1.0 - ci_level) * 100.0
    lo_pct = alpha / 2.0
    hi_pct = 100.0 - alpha / 2.0
    out_metrics: dict[str, Any] = {}
    for m in METRIC_KEYS:
        vals = sorted(delta_samples[m])
        if len(vals) >= 2:
            out_metrics[m] = {
                "delta_ci_low": _percentile_linear(vals, lo_pct),
                "delta_ci_high": _percentile_linear(vals, hi_pct),
                "valid_draws": len(vals),
            }
        else:
            out_metrics[m] = {"delta_ci_low": None, "delta_ci_high": None, "valid_draws": len(vals)}

    return {
        "computed": True,
        "omitted_reason": None,
        "method": "paired_spatial_block_bootstrap",
        "num_blocks": n_blocks,
        "bootstrap_iters": bootstrap_iters,
        "seed": seed,
        "ci_level": ci_level,
        "metrics": out_metrics,
    }


def _prefer_canonical_runs_for_comparison(runs: list[dict[str, Any]]) -> dict[tuple[str, int], dict[str, Any]]:
    """Select one canonical publication-eligible run per (experiment, seed).

    If both a training run and a frozen/three-way evaluation exist for the same (experiment, seed),
    merge frozen evaluation cohorts into a unified view ONLY when checkpoint_sha256 matches (or
    training summary didn't record checkpoint_sha256 because .pth wasn't on disk), while flagging
    any checkpoint mismatch as an incompatibility.
    """
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for rec in runs:
        if not rec.get("publication_eligible"):
            continue
        exp = rec.get("experiment")
        seed = rec.get("seed")
        if exp is None or seed is None:
            continue
        grouped.setdefault((str(exp), int(seed)), []).append(rec)

    selected: dict[tuple[str, int], dict[str, Any]] = {}
    for key, items in grouped.items():
        # Prefer training_run as base metadata, enriched with frozen_eval or three_way_comparison if consistent
        items_sorted = sorted(
            items,
            key=lambda r: (
                0 if r.get("source_kind") == "training_run" else 1 if r.get("source_kind") == "frozen_eval_cli" else 2,
                r.get("run_dir", ""),
            ),
        )
        base = deepcopy(items_sorted[0])
        for extra in items_sorted[1:]:
            b_ckpt = base.get("checkpoint_sha256")
            e_ckpt = extra.get("checkpoint_sha256")
            if b_ckpt and e_ckpt and b_ckpt != e_ckpt:
                base["warnings"].append(
                    f"checkpoint_sha256_mismatch_across_sources:{b_ckpt[:12]}!={e_ckpt[:12]}"
                )
                continue
            if e_ckpt and not b_ckpt:
                base["checkpoint_sha256"] = e_ckpt
            if extra.get("init_checkpoint_sha256") and not base.get("init_checkpoint_sha256"):
                base["init_checkpoint_sha256"] = extra["init_checkpoint_sha256"]
            if extra.get("split_sha256") and not base.get("split_sha256"):
                base["split_sha256"] = extra["split_sha256"]
            for coh, ev in extra.get("evaluations", {}).items():
                if coh not in base["evaluations"]:
                    base["evaluations"][coh] = deepcopy(ev)
                elif ev.get("manifest_sha256") and not base["evaluations"][coh].get("manifest_sha256"):
                    base["evaluations"][coh] = deepcopy(ev)
            for coh, pc in extra.get("per_chip_by_cohort", {}).items():
                if coh not in base["per_chip_by_cohort"]:
                    base["per_chip_by_cohort"][coh] = deepcopy(pc)
        selected[key] = base
    return selected


def audit_pair_comparability(
    lhs_run: dict[str, Any] | None,
    rhs_run: dict[str, Any] | None,
    comparison_name: str,
    cohort: str,
) -> dict[str, Any]:
    """Determine pair eligibility ('eligible', 'ineligible', or 'unknown') with explicit reasons."""
    if lhs_run is None or rhs_run is None:
        missing_side = []
        if lhs_run is None:
            missing_side.append("lhs_missing")
        if rhs_run is None:
            missing_side.append("rhs_missing")
        return {
            "comparison": comparison_name,
            "cohort": cohort,
            "eligibility": "ineligible",
            "compute_controlled": False,
            "reasons": missing_side,
            "warnings": [],
        }

    reasons: list[str] = []
    warnings: list[str] = []
    unknown_reasons: list[str] = []

    if not lhs_run.get("publication_eligible") or not rhs_run.get("publication_eligible"):
        reasons.append("one_or_both_runs_not_publication_eligible")

    if lhs_run.get("seed") != rhs_run.get("seed"):
        reasons.append(f"seed_mismatch:{lhs_run.get('seed')}!={rhs_run.get('seed')}")

    lhs_ev = lhs_run.get("evaluations", {}).get(cohort)
    rhs_ev = rhs_run.get("evaluations", {}).get(cohort)
    if lhs_ev is None or rhs_ev is None:
        reasons.append(f"missing_cohort_evaluation:{cohort}")
    else:
        if not lhs_ev["validation"]["valid"] or not rhs_ev["validation"]["valid"]:
            reasons.append("invalid_cohort_metrics")
        lm = lhs_ev.get("manifest_sha256")
        rm = rhs_ev.get("manifest_sha256")
        if lm and rm:
            if lm != rm:
                reasons.append("evaluation_manifest_sha256_mismatch")
        elif lm or rm:
            unknown_reasons.append("partial_evaluation_manifest_sha256")

    # Architecture family and base_channels
    l_arch = lhs_run.get("base_architecture")
    r_arch = rhs_run.get("base_architecture")
    if l_arch and r_arch:
        if l_arch != r_arch:
            reasons.append(f"architecture_mismatch:{l_arch}!={r_arch}")
    else:
        unknown_reasons.append("missing_architecture_metadata")

    l_bc = lhs_run.get("base_channels")
    r_bc = rhs_run.get("base_channels")
    if l_bc is not None and r_bc is not None and l_bc != r_bc:
        reasons.append(f"base_channels_mismatch:{l_bc}!={r_bc}")

    # Inference settings consistency
    l_inf = lhs_run.get("inference_settings") or {}
    r_inf = rhs_run.get("inference_settings") or {}
    for ikey in ("tile_size", "stride", "probability_threshold"):
        lv, rv = l_inf.get(ikey), r_inf.get(ikey)
        if lv is not None and rv is not None and lv != rv:
            reasons.append(f"inference_{ikey}_mismatch:{lv}!={rv}")

    # Split hash consistency (A/B/B-continued/C/D/F share Vegas 20% L/U split)
    if lhs_run.get("experiment") != "E" and rhs_run.get("experiment") != "E":
        ls = lhs_run.get("split_sha256")
        rs = rhs_run.get("split_sha256")
        if ls and rs:
            if ls != rs:
                reasons.append("split_sha256_mismatch")
        else:
            unknown_reasons.append("missing_split_sha256")

    # Comparison-specific requirements
    compute_controlled = True
    if comparison_name in ("B_minus_A", "C_minus_A", "D_minus_B", "D_minus_C"):
        for bkey in ("max_iters", "batch_size", "img_size"):
            lv = lhs_run.get("compute_budget", {}).get(bkey)
            rv = rhs_run.get("compute_budget", {}).get(bkey)
            if lv is not None and rv is not None and lv != rv:
                reasons.append(f"budget_{bkey}_mismatch:{lv}!={rv}")
        if comparison_name == "D_minus_C":
            le = lhs_run.get("encoder_checkpoint_sha256")
            re_ = rhs_run.get("encoder_checkpoint_sha256")
            if le and re_:
                if le != re_:
                    reasons.append("simclr_encoder_sha256_mismatch_between_C_and_D")
            else:
                unknown_reasons.append("missing_simclr_encoder_sha256")
        elif comparison_name in ("C_minus_A", "D_minus_B"):
            simclr_run = lhs_run if lhs_run.get("experiment") in ("C", "D") else rhs_run
            if not simclr_run.get("encoder_checkpoint_sha256"):
                unknown_reasons.append("missing_simclr_encoder_sha256")

    elif comparison_name == "F_minus_B":
        compute_controlled = False
        warnings.append("F_includes_extra_training_iterations_beyond_B_not_compute_controlled")
        f_init = lhs_run.get("init_checkpoint_sha256")
        b_ckpt = rhs_run.get("checkpoint_sha256")
        if f_init and b_ckpt:
            if f_init != b_ckpt:
                reasons.append("F_init_checkpoint_sha256_does_not_match_B_checkpoint_sha256")
        else:
            unknown_reasons.append("cannot_verify_F_init_matches_B_checkpoint_sha256")

    elif comparison_name == "B_continued_minus_B":
        compute_controlled = False
        warnings.append("B_continued_includes_extra_training_iterations_beyond_B")
        bc_init = lhs_run.get("init_checkpoint_sha256")
        b_ckpt = rhs_run.get("checkpoint_sha256")
        if bc_init and b_ckpt:
            if bc_init != b_ckpt:
                reasons.append("B_continued_init_checkpoint_sha256_does_not_match_B_checkpoint_sha256")
        else:
            unknown_reasons.append("cannot_verify_B_continued_init_matches_B_checkpoint_sha256")

    elif comparison_name == "F_minus_B_continued":
        f_init = lhs_run.get("init_checkpoint_sha256")
        bc_init = rhs_run.get("init_checkpoint_sha256")
        if f_init and bc_init:
            if f_init != bc_init:
                reasons.append("F_and_B_continued_init_checkpoint_sha256_mismatch")
        else:
            unknown_reasons.append("missing_init_checkpoint_sha256_for_F_or_B_continued")

        for bkey in ("max_iters", "batch_size", "img_size"):
            lv = lhs_run.get("compute_budget", {}).get(bkey)
            rv = rhs_run.get("compute_budget", {}).get(bkey)
            if lv is not None and rv is not None:
                if lv != rv:
                    reasons.append(f"F_vs_B_continued_{bkey}_mismatch:{lv}!={rv}")
            else:
                unknown_reasons.append(f"missing_budget_{bkey}")

        l_mt = lhs_run.get("mean_teacher_config") or {}
        r_mt = rhs_run.get("mean_teacher_config") or {}
        for mtkey in ("ema_decay", "conf_thresh", "unsup_weight", "rampup_iters"):
            lv, rv = l_mt.get(mtkey), r_mt.get(mtkey)
            if lv is not None and rv is not None:
                if lv != rv:
                    reasons.append(f"F_vs_B_continued_{mtkey}_mismatch:{lv}!={rv}")
            else:
                unknown_reasons.append(f"missing_mean_teacher_{mtkey}")

        if lhs_run.get("selected_branch") != "teacher" or rhs_run.get("selected_branch") != "teacher":
            reasons.append("both_F_and_B_continued_must_select_teacher_branch")

    if reasons:
        eligibility = "ineligible"
    elif unknown_reasons:
        eligibility = "unknown"
        reasons.extend(unknown_reasons)
    else:
        eligibility = "eligible"

    return {
        "comparison": comparison_name,
        "cohort": cohort,
        "eligibility": eligibility,
        "compute_controlled": compute_controlled,
        "reasons": reasons,
        "warnings": warnings,
    }
