"""Version-aware raw-result adapters, inventory, dataset audit, and collection CLI.

Collects experimental outputs from SpaceNet Vegas / North Carolina roof-proxy
segmentation experiments (A, B, B-continued, C, D, E, F) without importing
training scripts, PyTorch, torch_xla, or MMSegmentation.

All raw file schemas, JSON pointers, history fields, checkpoint hashes,
duplicate resolutions, exclusions, and dataset manifest checks are logged in
auditable outputs:
- source_inventory.json
- data_audit.json
- normalized_runs.json
- run_audit.csv
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

try:
    from PIL import Image
except ImportError:  # pragma: no cover - optional for minimal stdlib-only envs
    Image = None  # type: ignore[assignment]

from analysis_core import (
    CANONICAL_EXPERIMENTS,
    COUNT_KEYS,
    METRIC_KEYS,
    SOURCE_SCHEMA_REGISTRY,
    assess_run_publication_status,
    build_mandatory_disclosures,
    canonicalize_experiment_name,
    check_archive_or_path_smoke,
    check_metric_consistency,
    deterministic_representative_selection,
    ensure_output_dir,
    get_json_pointer,
    infer_experiment_from_metadata,
    infer_run_mode,
    is_finite_number,
    load_config,
    make_empty_run_record,
    normalize_model_selection_source,
    normalize_protocol_label,
    normalize_selected_branch,
    resolve_publication_training_spec,
    run_training_spec,
    sha256_file,
    sha256_json_canonical,
    sha256_text,
    validate_metric_value,
    with_resolved_training_spec,
)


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


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_relpath(path: Path, root: Path | None) -> str:
    if root is None:
        return path.as_posix()
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _read_json_with_provenance(
    path: Path,
    role: str,
    root: Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Read and parse a JSON file safely, recording hash and parse status."""
    rel = _safe_relpath(path, root)
    entry: dict[str, Any] = {
        "path": str(path.resolve()),
        "relative_path": rel,
        "role": role,
        "size_bytes": None,
        "sha256": None,
        "parse_status": "missing",
        "error": None,
    }
    if not path.is_file():
        return None, entry
    try:
        entry["size_bytes"] = path.stat().st_size
        entry["sha256"] = sha256_file(path)
        raw_text = path.read_text(encoding="utf-8-sig")
        doc = json.loads(raw_text)
        entry["parse_status"] = "ok"
        return doc, entry
    except Exception as exc:
        entry["parse_status"] = "parse_error"
        entry["error"] = f"{type(exc).__name__}: {exc}"
        return None, entry


def _read_jsonl_with_provenance(
    path: Path,
    role: str,
    root: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Read a JSONL file line by line, retaining line locations and parse errors."""
    rel = _safe_relpath(path, root)
    entry: dict[str, Any] = {
        "path": str(path.resolve()),
        "relative_path": rel,
        "role": role,
        "size_bytes": None,
        "sha256": None,
        "parse_status": "missing",
        "line_count": 0,
        "valid_line_count": 0,
        "error": None,
    }
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    if not path.is_file():
        return rows, failures, entry
    try:
        entry["size_bytes"] = path.stat().st_size
        entry["sha256"] = sha256_file(path)
        text = path.read_text(encoding="utf-8-sig")
    except Exception as exc:
        entry["parse_status"] = "read_error"
        entry["error"] = f"{type(exc).__name__}: {exc}"
        failures.append(
            {
                "file": str(path.resolve()),
                "role": role,
                "line": None,
                "error": entry["error"],
            }
        )
        return rows, failures, entry

    lines = text.splitlines()
    entry["line_count"] = len(lines)
    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object, got {type(obj).__name__}")
            obj["_source_line"] = line_no
            rows.append(obj)
        except Exception as exc:
            failures.append(
                {
                    "file": str(path.resolve()),
                    "role": role,
                    "line": line_no,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    entry["valid_line_count"] = len(rows)
    entry["parse_status"] = "ok" if not failures else "partial_parse_error"
    if failures:
        entry["error"] = f"{len(failures)} malformed JSONL line(s)"
    return rows, failures, entry


def _record_binary_file_provenance(
    path: Path,
    role: str,
    root: Path | None = None,
) -> dict[str, Any]:
    """Record hash and size of a checkpoint or binary artifact without loading it."""
    rel = _safe_relpath(path, root)
    entry: dict[str, Any] = {
        "path": str(path.resolve()),
        "relative_path": rel,
        "role": role,
        "size_bytes": None,
        "sha256": None,
        "parse_status": "missing",
        "error": None,
    }
    if not path.is_file():
        return entry
    try:
        entry["size_bytes"] = path.stat().st_size
        entry["sha256"] = sha256_file(path)
        entry["parse_status"] = "not_parsed_binary_checkpoint"
    except Exception as exc:
        entry["parse_status"] = "read_error"
        entry["error"] = f"{type(exc).__name__}: {exc}"
    return entry


def _inspect_png_mask_values_and_size(path: Path) -> tuple[tuple[int, int] | None, list[int] | None, str | None]:
    """Inspect PNG dimensions and unique pixel values using Pillow when available."""
    if Image is None:
        return None, None, "pillow_not_installed"
    try:
        with Image.open(path) as im:
            size = (int(im.width), int(im.height))
            if im.mode not in {"L", "1", "P", "I"}:
                return size, None, f"unexpected_mask_mode:{im.mode}"
            hist = im.histogram()
            if hist:
                vals = [i for i, count in enumerate(hist) if count > 0]
            else:
                vals = sorted(set(im.getdata()))
            return size, vals, None
    except Exception as exc:
        return None, None, f"{type(exc).__name__}: {exc}"


def _inspect_png_image_size(path: Path) -> tuple[tuple[int, int] | None, str | None]:
    if Image is None:
        return None, "pillow_not_installed"
    try:
        with Image.open(path) as im:
            return (int(im.width), int(im.height)), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def audit_single_dataset(
    root: Path,
    dataset_name: str,
    nc: bool = False,
) -> dict[str, Any]:
    """Audit split.csv, image/mask completeness, label encodings, and block metadata."""
    audit: dict[str, Any] = {
        "dataset": dataset_name,
        "root": str(root),
        "resolved_root": str(root.resolve()) if root.exists() else None,
        "available": False,
        "status": "not_found",
        "split_csv_path": None,
        "split_csv_sha256": None,
        "split_csv_valid": False,
        "split_csv_errors": [],
        "fieldnames": [],
        "coordinate_columns": [],
        "spatial_buffer_verified": False,
        "spatial_audit_note": (
            "Block disjointness in split.csv does not establish physical spatial buffer distances."
        ),
        "manifest_counts_by_split": {},
        "manifest_counts_by_city": {},
        "unique_blocks_by_split": {},
        "has_manifest_blocks": False,
        "block_disjoint_across_splits": None,
        "chip_to_block": {},
        "chip_to_split": {},
        "chip_to_city": {},
        "on_disk_counts": {},
        "mask_audit": {},
        "stats_json": {
            "present": False,
            "path": None,
            "sha256": None,
        },
        "warnings": [],
    }

    if not root.exists() or not root.is_dir():
        return audit

    audit["available"] = True
    audit["status"] = "present"

    stats_path = root / "stats.json"
    if stats_path.is_file():
        audit["stats_json"] = {
            "present": True,
            "path": str(stats_path.resolve()),
            "sha256": sha256_file(stats_path),
        }

    split_csv = root / "split.csv"
    city_map = {"train": "raleigh", "val": "durham", "test": "charlotte"}

    if not split_csv.is_file():
        audit["split_csv_errors"].append("missing_split_csv")
        audit["warnings"].append("split.csv is missing; manifest counts could not be verified.")
    else:
        audit["split_csv_path"] = str(split_csv.resolve())
        audit["split_csv_sha256"] = sha256_file(split_csv)
        try:
            with split_csv.open(encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                fieldnames = list(reader.fieldnames or [])
                rows = list(reader)
            audit["fieldnames"] = fieldnames
            coord_cols = [c for c in fieldnames if c.lower() in COORDINATE_COLUMN_NAMES]
            audit["coordinate_columns"] = coord_cols
            if coord_cols:
                audit["spatial_audit_note"] = (
                    f"Coordinate columns {coord_cols} found in split.csv; physical buffer "
                    "distances still require external geometric verification."
                )
            else:
                audit["spatial_audit_note"] = (
                    "No coordinate/bounding-box columns exist in split.csv; physical spatial "
                    "buffer distance cannot be verified from manifest metadata."
                )

            if not rows:
                audit["split_csv_errors"].append("empty_split_csv")
            else:
                seen_chips: set[str] = set()
                declared_pairs: set[tuple[str, str]] = set()
                blocks_by_split: dict[str, set[str]] = {}
                split_counts: dict[str, int] = {}
                city_counts: dict[str, int] = {}
                block_to_split: dict[str, str] = {}
                block_overlap_errors: list[str] = []

                for row in rows:
                    sp = (row.get("split") or "").strip()
                    chip = (row.get("chip") or "").strip()
                    city = (row.get("city") or "").strip()
                    block = (row.get("block") or "").strip()
                    if sp not in city_map:
                        audit["split_csv_errors"].append(f"invalid_split:{sp!r}:chip={chip!r}")
                        continue
                    if not chip or Path(chip).name != chip:
                        audit["split_csv_errors"].append(f"invalid_chip_name:{chip!r}")
                        continue
                    if chip in seen_chips:
                        audit["split_csv_errors"].append(f"duplicate_chip:{chip}")
                        continue
                    seen_chips.add(chip)
                    declared_pairs.add((sp, chip))
                    split_counts[sp] = split_counts.get(sp, 0) + 1
                    audit["chip_to_split"][chip] = sp
                    if city:
                        city_counts[city.lower()] = city_counts.get(city.lower(), 0) + 1
                        audit["chip_to_city"][chip] = city.lower()
                    if nc and city.lower() != city_map[sp]:
                        audit["split_csv_errors"].append(
                            f"nc_city_split_mismatch:split={sp}:city={city!r}:chip={chip}"
                        )
                    if block:
                        blocks_by_split.setdefault(sp, set()).add(block)
                        audit["chip_to_block"][chip] = block
                        if block in block_to_split and block_to_split[block] != sp:
                            block_overlap_errors.append(
                                f"block_crosses_splits:{block}:{block_to_split[block]} vs {sp}"
                            )
                        else:
                            block_to_split[block] = sp

                audit["manifest_counts_by_split"] = split_counts
                audit["manifest_counts_by_city"] = city_counts
                audit["unique_blocks_by_split"] = {k: len(v) for k, v in blocks_by_split.items()}
                audit["has_manifest_blocks"] = len(audit["chip_to_block"]) == len(seen_chips) and len(seen_chips) > 0
                audit["block_disjoint_across_splits"] = len(block_overlap_errors) == 0
                audit["split_csv_errors"].extend(block_overlap_errors)

                actual_pairs = {
                    (s, p.name)
                    for s in ("train", "val", "test")
                    if (root / "images" / s).is_dir()
                    for p in (root / "images" / s).glob("*.png")
                }
                if declared_pairs != actual_pairs:
                    missing_on_disk = sorted(declared_pairs - actual_pairs)
                    extra_on_disk = sorted(actual_pairs - declared_pairs)
                    if missing_on_disk:
                        audit["split_csv_errors"].append(
                            f"manifest_images_missing_on_disk:{len(missing_on_disk)}"
                        )
                    if extra_on_disk:
                        audit["split_csv_errors"].append(
                            f"disk_images_missing_in_manifest:{len(extra_on_disk)}"
                        )

                audit["split_csv_valid"] = len(audit["split_csv_errors"]) == 0
        except Exception as exc:
            audit["split_csv_errors"].append(f"split_csv_read_error:{type(exc).__name__}:{exc}")

    # Inspect on-disk images and masks (converted 0/1 masks_mmseg vs raw 0/255 masks)
    for split in ("train", "val", "test"):
        img_dir = root / "images" / split
        mmseg_dir = root / "masks_mmseg" / split
        raw_dir = root / "masks" / split

        img_paths = sorted(img_dir.glob("*.png")) if img_dir.is_dir() else []
        mmseg_paths = sorted(mmseg_dir.glob("*.png")) if mmseg_dir.is_dir() else []
        raw_paths = sorted(raw_dir.glob("*.png")) if raw_dir.is_dir() else []

        img_names = {p.name for p in img_paths}
        mmseg_names = {p.name for p in mmseg_paths}
        raw_names = {p.name for p in raw_paths}

        audit["on_disk_counts"][split] = {
            "images": len(img_paths),
            "masks_mmseg": len(mmseg_paths),
            "masks_raw": len(raw_paths),
        }

        mask_issues: list[str] = []
        observed_mmseg_values: set[int] = set()
        observed_raw_values: set[int] = set()
        size_mismatches: list[str] = []
        mask_status = "absent"

        if img_paths:
            if mmseg_names == img_names:
                mask_status = "complete_converted_0_1"
            elif mmseg_names and mmseg_names != img_names:
                mask_status = "partial_or_mismatched_converted_masks"
                mask_issues.append(
                    f"partial_masks_mmseg:images={len(img_names)}:masks_mmseg={len(mmseg_names)}"
                )
            elif raw_names:
                mask_status = "raw_unconverted_masks_only"
                mask_issues.append(
                    f"raw_0_255_masks_present_without_masks_mmseg:count={len(raw_paths)}"
                )
            else:
                mask_status = "no_masks_on_disk"

            # Inspect converted 0/1 masks
            for mp in mmseg_paths:
                msize, mvals, merr = _inspect_png_mask_values_and_size(mp)
                if merr and merr != "pillow_not_installed":
                    mask_issues.append(f"mmseg_mask_read_error:{mp.name}:{merr}")
                if mvals is not None:
                    observed_mmseg_values.update(mvals)
                    if not set(mvals).issubset({0, 1}):
                        mask_issues.append(
                            f"invalid_mmseg_mask_values:{mp.name}:{mvals}"
                        )
                img_pair = img_dir / mp.name
                if img_pair.is_file() and msize is not None:
                    isize, ierr = _inspect_png_image_size(img_pair)
                    if ierr and ierr != "pillow_not_installed":
                        mask_issues.append(f"image_read_error:{img_pair.name}:{ierr}")
                    elif isize is not None and isize != msize:
                        size_mismatches.append(f"{mp.name}:img={isize}:mask={msize}")

            # Inspect raw 0/255 masks when present
            for rp in raw_paths:
                _, rvals, rerr = _inspect_png_mask_values_and_size(rp)
                if rerr and rerr != "pillow_not_installed":
                    mask_issues.append(f"raw_mask_read_error:{rp.name}:{rerr}")
                if rvals is not None:
                    observed_raw_values.update(rvals)

        audit["mask_audit"][split] = {
            "status": mask_status,
            "observed_mmseg_values": sorted(observed_mmseg_values) if observed_mmseg_values else None,
            "observed_raw_values": sorted(observed_raw_values) if observed_raw_values else None,
            "size_mismatches": size_mismatches,
            "issues": mask_issues,
        }
        if mask_issues:
            audit["warnings"].extend([f"{split}:{msg}" for msg in mask_issues])
        if size_mismatches:
            audit["warnings"].append(
                f"{split}:image_mask_size_mismatch_count={len(size_mismatches)}"
            )

    return audit


def audit_semi_splits(
    vegas_root: Path,
    split_json: Path | None,
    expected_seeds: Sequence[int],
    expected_l_ratio: float = 0.2,
    l_ratio_tol: float = 1e-8,
) -> dict[str, Any]:
    """Audit semi_splits.json without modifying or generating fallback partitions."""
    target = split_json if split_json is not None else (vegas_root / "semi_splits.json")
    result: dict[str, Any] = {
        "path": str(target),
        "resolved_path": str(target.resolve()) if target.is_file() else None,
        "available": False,
        "sha256": None,
        "l_ratio": None,
        "l_ratio_matches_expected": None,
        "train_pool_count": None,
        "seeds": {},
        "errors": [],
    }
    if not target.is_file():
        result["errors"].append("missing_semi_splits_json")
        return result

    result["available"] = True
    result["sha256"] = sha256_file(target)

    try:
        doc = json.loads(target.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        result["errors"].append(f"parse_error:{type(exc).__name__}:{exc}")
        return result

    if not isinstance(doc, Mapping):
        result["errors"].append("semi_splits_not_a_json_object")
        return result

    raw_ratio = doc.get("l_ratio")
    if is_finite_number(raw_ratio):
        result["l_ratio"] = float(raw_ratio)
        result["l_ratio_matches_expected"] = (
            abs(float(raw_ratio) - expected_l_ratio) <= l_ratio_tol
        )
    else:
        result["errors"].append(f"invalid_l_ratio:{raw_ratio!r}")

    train_dir = vegas_root / "images" / "train"
    train_pool = sorted(p.name for p in train_dir.glob("*.png")) if train_dir.is_dir() else []
    result["train_pool_count"] = len(train_pool)

    seeds_obj = doc.get("seeds")
    if not isinstance(seeds_obj, Mapping):
        result["errors"].append("missing_seeds_object")
        return result

    all_seed_keys = sorted(
        set(str(s) for s in expected_seeds) | set(str(k) for k in seeds_obj.keys()),
        key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
    )

    for skey in all_seed_keys:
        s_entry: dict[str, Any] = {
            "present": skey in seeds_obj,
            "labeled_count": None,
            "unlabeled_count": None,
            "disjoint": None,
            "unlabeled_has_no_mask_key": None,
            "covers_train_pool": None,
            "matches_l_ratio": None,
            "labeled_ids": [],
            "errors": [],
        }
        if skey not in seeds_obj:
            s_entry["errors"].append("missing_seed_partition")
            result["seeds"][skey] = s_entry
            continue

        part = seeds_obj[skey]
        if not isinstance(part, Mapping):
            s_entry["errors"].append("invalid_seed_partition_type")
            result["seeds"][skey] = s_entry
            continue

        labeled = part.get("labeled") or []
        unlabeled = part.get("unlabeled") or []
        s_entry["labeled_count"] = len(labeled)
        s_entry["unlabeled_count"] = len(unlabeled)

        l_names: list[str] = []
        u_names: list[str] = []
        no_mask_key = True

        for rec in labeled:
            if not isinstance(rec, Mapping) or "image" not in rec or "mask" not in rec:
                s_entry["errors"].append("invalid_labeled_record")
                continue
            l_names.append(Path(str(rec["image"])).name)

        for rec in unlabeled:
            if not isinstance(rec, Mapping) or set(rec.keys()) != {"image"}:
                no_mask_key = False
                s_entry["errors"].append(
                    f"unlabeled_record_invalid_keys:{sorted(rec.keys()) if isinstance(rec, Mapping) else type(rec).__name__}"
                )
                if isinstance(rec, Mapping) and "image" in rec:
                    u_names.append(Path(str(rec["image"])).name)
                continue
            u_names.append(Path(str(rec["image"])).name)

        s_entry["labeled_ids"] = sorted(l_names)
        s_entry["unlabeled_has_no_mask_key"] = no_mask_key
        combined = l_names + u_names
        disjoint = len(combined) == len(set(combined)) and len(set(l_names) & set(u_names)) == 0
        s_entry["disjoint"] = disjoint
        if not disjoint:
            s_entry["errors"].append("overlapping_or_duplicate_l_u_records")

        if train_pool:
            covers = set(combined) == set(train_pool)
            s_entry["covers_train_pool"] = covers
            if not covers:
                s_entry["errors"].append("l_u_does_not_cover_vegas_train_pool")
            if result["l_ratio"] is not None:
                expected_n = max(1, round(len(train_pool) * result["l_ratio"]))
                matches_ratio = len(labeled) == expected_n
                s_entry["matches_l_ratio"] = matches_ratio
                if not matches_ratio:
                    s_entry["errors"].append(
                        f"labeled_count_{len(labeled)}_ne_expected_{expected_n}"
                    )

        result["seeds"][skey] = s_entry

    return result


def audit_datasets(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Audit Vegas and NC datasets and deterministic representative visualization IDs."""
    paths_cfg = cfg["paths"]
    seeds_cfg = cfg["seeds"]
    qual_cfg = cfg["qualitative"]

    vegas_root = Path(paths_cfg["vegas_root"])
    nc_root = Path(paths_cfg["nc_root"])
    split_json = Path(paths_cfg["split_json"]) if paths_cfg.get("split_json") else None

    vegas_audit = audit_single_dataset(vegas_root, "spacenet_vegas", nc=False)
    nc_audit = audit_single_dataset(nc_root, "nc", nc=True)
    semi_audit = audit_semi_splits(
        vegas_root=vegas_root,
        split_json=split_json,
        expected_seeds=seeds_cfg["expected_seeds"],
        expected_l_ratio=float(seeds_cfg.get("expected_l_ratio", 0.2)),
        l_ratio_tol=float(seeds_cfg.get("l_ratio_tolerance", 1e-8)),
    )

    charlotte_chips = [
        chip
        for chip, sp in nc_audit.get("chip_to_split", {}).items()
        if sp == "test"
    ]
    if not charlotte_chips and nc_audit["available"]:
        test_dir = nc_root / "images" / "test"
        if test_dir.is_dir():
            charlotte_chips = [p.name for p in sorted(test_dir.glob("*.png"))]

    rep_selection = deterministic_representative_selection(
        chip_names=charlotte_chips,
        num_samples=int(qual_cfg.get("num_representative_samples", 5)),
        fixed_ids=qual_cfg.get("fixed_sample_ids") or None,
    )

    return {
        "schema_version": cfg["schema_version"],
        "generated_at_utc": _utc_now_iso(),
        "spacenet_vegas": vegas_audit,
        "semi_splits": semi_audit,
        "nc": nc_audit,
        "representative_nc_charlotte_samples": rep_selection,
        "disclosures": build_mandatory_disclosures(),
    }


def _extract_metrics_dict(
    raw: Any,
    pointer_label: str,
    zero_denom_policy: str = "return_zero",
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Validate and normalize a raw metrics dictionary without mutating or inventing values."""
    if raw is None:
        return None, {"present": False, "pointer": pointer_label, "consistent": None, "reasons": []}
    if not isinstance(raw, Mapping):
        return None, {
            "present": True,
            "pointer": pointer_label,
            "consistent": False,
            "reasons": [f"expected_dict_got_{type(raw).__name__}"],
        }

    normalized: dict[str, Any] = {}
    issues: list[str] = []
    for m in METRIC_KEYS:
        if m in raw:
            val, val_issues = validate_metric_value(m, raw.get(m), allow_none=True)
            normalized[m] = val
            issues.extend(val_issues)
        else:
            normalized[m] = None

    for ck in COUNT_KEYS:
        if ck in raw and raw.get(ck) is not None:
            v = raw.get(ck)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                issues.append(f"invalid_count:{ck}={v!r}")
                normalized[ck] = None
            else:
                normalized[ck] = int(v)
        else:
            normalized[ck] = None

    consistency = check_metric_consistency(raw, zero_denom_policy=zero_denom_policy)
    if issues:
        consistency["consistent"] = False
        consistency["reasons"] = list(dict.fromkeys(list(consistency.get("reasons", [])) + issues))
    consistency["pointer"] = pointer_label
    consistency["present"] = True
    return normalized, consistency


def _normalize_per_chip_records(
    raw_per_chip: Any,
    nc_audit: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Normalize per-chip records, tracking whether block IDs come from split.csv."""
    if not isinstance(raw_per_chip, list):
        return [], []

    chip_to_block = (nc_audit or {}).get("chip_to_block") or {}
    normalized: list[dict[str, Any]] = []
    warnings: list[str] = []

    for rec in raw_per_chip:
        if not isinstance(rec, Mapping):
            warnings.append("skipped_non_dict_per_chip_row")
            continue
        name = str(rec.get("name") or rec.get("chip") or "").strip()
        chip_file = name if name.endswith(".png") else (f"{name}.png" if name else "")
        raw_block = rec.get("block")

        if chip_file in chip_to_block:
            block_id = str(chip_to_block[chip_file])
            block_source = "manifest_split_csv"
        elif raw_block is not None and str(raw_block).strip() and str(raw_block).strip() != Path(name).stem:
            block_id = str(raw_block).strip()
            block_source = "eval_summary_block"
        elif raw_block is not None and str(raw_block).strip():
            # exp_F_nc_uda.py falls back to chip name if split.csv lacked block column.
            block_id = str(raw_block).strip()
            block_source = "chip_fallback"
        else:
            block_id = None
            block_source = "missing"

        row: dict[str, Any] = {
            "index": rec.get("index"),
            "name": Path(name).stem if name else None,
            "chip": chip_file or None,
            "block_id": block_id,
            "block_source": block_source,
            "tp": rec.get("tp"),
            "fp": rec.get("fp"),
            "fn": rec.get("fn"),
            "tn": rec.get("tn"),
            "gt_building_pixels": rec.get("gt_building_pixels"),
            "pred_building_pixels": rec.get("pred_building_pixels"),
            "building_iou": rec.get("building_iou"),
            "building_dice": rec.get("building_dice"),
        }
        normalized.append(row)

    return normalized, warnings


def _extract_common_config_fields(
    run: dict[str, Any],
    summary_doc: Mapping[str, Any] | None,
    run_config_doc: Mapping[str, Any] | None,
    eval_only_doc: Mapping[str, Any] | None,
) -> None:
    """Populate config, provenance hashes, compute budget, and inference metadata."""
    cfg_doc: Mapping[str, Any] = {}
    if isinstance(run_config_doc, Mapping):
        cfg_doc = run_config_doc
    elif isinstance(summary_doc, Mapping) and isinstance(summary_doc.get("config"), Mapping):
        cfg_doc = summary_doc["config"]
    elif isinstance(eval_only_doc, Mapping) and isinstance(eval_only_doc.get("source_checkpoint_config"), Mapping):
        cfg_doc = eval_only_doc["source_checkpoint_config"]

    seed_val = None
    for candidate in (
        summary_doc.get("seed") if isinstance(summary_doc, Mapping) else None,
        eval_only_doc.get("seed") if isinstance(eval_only_doc, Mapping) else None,
        cfg_doc.get("seed"),
    ):
        if isinstance(candidate, int) and not isinstance(candidate, bool):
            seed_val = candidate
            break
    run["seed"] = seed_val

    run["architecture"] = cfg_doc.get("architecture")
    run["method"] = cfg_doc.get("method")
    run["base_channels"] = cfg_doc.get("base_channels")
    run["img_size"] = cfg_doc.get("img_size")
    run["batch_size"] = cfg_doc.get("batch_size")
    run["max_iters"] = cfg_doc.get("max_iters")
    run["val_interval"] = cfg_doc.get("val_interval")
    run["optimizer_config"] = deepcopy(cfg_doc.get("optimizer_config"))
    run["scheduler_config"] = deepcopy(cfg_doc.get("scheduler_config"))
    # v2 training revision metadata (absent for v1 runs)
    run["training_spec"] = cfg_doc.get("training_spec")
    if isinstance(cfg_doc.get("v2_training"), Mapping):
        run["v2_training"] = deepcopy(cfg_doc["v2_training"])
    run["split_sha256"] = cfg_doc.get("split_sha256")
    run["train_manifest_sha256"] = cfg_doc.get("train_manifest_sha256")
    run["raleigh_manifest_sha256"] = cfg_doc.get("raleigh_manifest_sha256")
    run["vegas_split_csv_sha256"] = cfg_doc.get("vegas_split_csv_sha256")
    run["nc_split_csv_sha256"] = cfg_doc.get("nc_split_csv_sha256")

    run["init_checkpoint_path"] = (
        (summary_doc.get("init_checkpoint") if isinstance(summary_doc, Mapping) else None)
        or cfg_doc.get("init_checkpoint")
    )
    run["init_checkpoint_sha256"] = (
        (summary_doc.get("init_checkpoint_sha256") if isinstance(summary_doc, Mapping) else None)
        or cfg_doc.get("init_checkpoint_sha256")
    )
    run["encoder_checkpoint_path"] = cfg_doc.get("encoder_checkpoint")
    run["encoder_checkpoint_sha256"] = cfg_doc.get("encoder_checkpoint_sha256")

    if isinstance(cfg_doc.get("encoder_pretrain_config"), Mapping):
        run["simclr_pretrain_config"] = deepcopy(cfg_doc["encoder_pretrain_config"])

    if any(k in cfg_doc for k in ("ema_decay", "conf_thresh", "unsup_weight", "rampup_iters")):
        run["mean_teacher_config"] = {
            "ema_decay": cfg_doc.get("ema_decay"),
            "conf_thresh": cfg_doc.get("conf_thresh"),
            "unsup_weight": cfg_doc.get("unsup_weight"),
            "rampup_iters": cfg_doc.get("rampup_iters"),
            "rampup_type": cfg_doc.get("rampup_type", "linear"),
        }
        for v2_key in ("conf_thresh_building", "unsup_start_iter"):
            if v2_key in cfg_doc:
                run["mean_teacher_config"][v2_key] = cfg_doc.get(v2_key)

    if isinstance(cfg_doc.get("runtime_common_hashes"), Mapping):
        run["runtime_common_hashes"] = deepcopy(cfg_doc["runtime_common_hashes"])
    elif isinstance(eval_only_doc, Mapping) and isinstance(eval_only_doc.get("runtime_common_hashes"), Mapping):
        run["runtime_common_hashes"] = deepcopy(eval_only_doc["runtime_common_hashes"])

    if isinstance(cfg_doc.get("environment_versions"), Mapping):
        run["environment_versions"] = deepcopy(cfg_doc["environment_versions"])
    elif isinstance(eval_only_doc, Mapping) and isinstance(eval_only_doc.get("environment_versions"), Mapping):
        run["environment_versions"] = deepcopy(eval_only_doc["environment_versions"])

    # Inference settings: use explicit evaluation_config from eval_only if present,
    # otherwise infer from observed common/datasets_and_eval.py contract.
    if isinstance(eval_only_doc, Mapping) and isinstance(eval_only_doc.get("evaluation_config"), Mapping):
        run["inference_settings"] = deepcopy(eval_only_doc["evaluation_config"])
    else:
        tile_sz = cfg_doc.get("img_size")
        stride_val = cfg_doc.get("eval_stride") or (tile_sz // 2 if isinstance(tile_sz, int) else None)
        run["inference_settings"] = {
            "tile_size": tile_sz,
            "stride": stride_val,
            "probability_threshold": 0.5,
            "batch_size": 1,
            "full_image_sliding_window": cfg_doc.get("evaluation") == "full_image_sliding_window"
            or cfg_doc.get("evaluation") is None,
            "source": "inferred_from_run_config_and_common_eval",
        }

    # Compute budget separation
    seg_iters = cfg_doc.get("max_iters")
    if run.get("experiment") in {"F", "B-continued"}:
        run["compute_budget"]["additional_adaptation_iters"] = cfg_doc.get("additional_budget") or seg_iters
    else:
        run["compute_budget"]["segmentation_iters"] = seg_iters

    if isinstance(summary_doc, Mapping) and is_finite_number(summary_doc.get("total_training_wall_clock_sec")):
        run["compute_budget"]["total_training_wall_clock_sec"] = float(
            summary_doc["total_training_wall_clock_sec"]
        )


def _normalize_history_rows(
    raw_rows: Sequence[Mapping[str, Any]],
    zero_denom_policy: str = "return_zero",
) -> list[dict[str, Any]]:
    """Normalize segmentation training/validation history rows across A-F schemas."""
    normalized: list[dict[str, Any]] = []
    for raw in raw_rows:
        # F logs 'lambda_u'; B/B-continued/D log 'w_u'. Keep normalized 'lambda_u'.
        lambda_u = raw.get("lambda_u") if "lambda_u" in raw else raw.get("w_u")
        vegas_val, _ = _extract_metrics_dict(
            raw.get("vegas_val"), "history.vegas_val", zero_denom_policy=zero_denom_policy
        )
        vegas_val_student, _ = _extract_metrics_dict(
            raw.get("vegas_val_student"),
            "history.vegas_val_student",
            zero_denom_policy=zero_denom_policy,
        )
        entry: dict[str, Any] = {
            "iter": raw.get("iter"),
            "source_line": raw.get("_source_line"),
            "loss": raw.get("loss"),
            "loss_sup": raw.get("loss_sup"),
            "loss_unsup": raw.get("loss_unsup"),
            "main_loss": raw.get("main_loss"),
            "aux_loss": raw.get("aux_loss"),
            "lambda_u": lambda_u,
            "lr": raw.get("lr"),
            "grad_norm": raw.get("grad_norm"),
            "valid_pseudo_ratio": raw.get("valid_pseudo_ratio"),
            "building_pseudo_ratio": raw.get("building_pseudo_ratio"),
            "pseudo_label_alert": raw.get("pseudo_label_alert"),
            "step_wall_sec": raw.get("step_wall_sec"),
            "val_wall_sec": raw.get("val_wall_sec"),
            "elapsed_wall_sec": raw.get("elapsed_wall_sec"),
            "vegas_val": vegas_val,
            "vegas_val_student": vegas_val_student,
        }
        normalized.append(entry)
    normalized.sort(key=lambda r: (r["iter"] if isinstance(r.get("iter"), int) else -1))
    return normalized


def _normalize_pretrain_history_rows(raw_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalize C's SimCLR pretrain_history.jsonl separately from segmentation history."""
    out: list[dict[str, Any]] = []
    for raw in raw_rows:
        out.append(
            {
                "iter": raw.get("iter"),
                "source_line": raw.get("_source_line"),
                "loss": raw.get("loss"),
                "lr": raw.get("lr"),
                "grad_norm": raw.get("grad_norm"),
            }
        )
    out.sort(key=lambda r: (r["iter"] if isinstance(r.get("iter"), int) else -1))
    return out


def _discover_run_directories(
    result_roots: Sequence[str | Path],
    follow_symlinks: bool = False,
) -> tuple[list[tuple[Path, Path]], list[dict[str, Any]]]:
    """Discover candidate experiment run directories under configured roots."""
    run_markers = {
        "metrics_summary.json",
        "run_config.json",
        "history.jsonl",
    }
    candidates: list[tuple[Path, Path]] = []
    seen_resolved: set[Path] = set()
    discovery_notes: list[dict[str, Any]] = []

    for root_raw in result_roots:
        root = Path(root_raw)
        if not root.exists():
            discovery_notes.append(
                {
                    "root": str(root_raw),
                    "status": "missing_root",
                    "message": f"Configured result root does not exist: {root}",
                }
            )
            continue
        if not root.is_dir():
            discovery_notes.append(
                {
                    "root": str(root_raw),
                    "status": "not_a_directory",
                    "message": f"Configured result root is not a directory: {root}",
                }
            )
            continue

        for dirpath_str, dirnames, filenames in os.walk(root, followlinks=follow_symlinks):
            dirpath = Path(dirpath_str)
            # Skip visualization-only subdirectories
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in {"nc_visualizations", "nc_charlotte_visualizations", "nc_charlotte_cases", "vegas_test_visualizations", "__pycache__"}
            )
            fset = set(filenames)
            is_c_root = (dirpath / "pretrain" / "pretrain_config.json").is_file() or (
                dirpath / "finetune" / "metrics_summary.json"
            ).is_file() or (dirpath / "finetune" / "run_config.json").is_file()
            is_standard_run = bool(fset & run_markers)
            is_eval_only_dir = (dirpath / "final_evaluation" / "final_eval_summary.json").is_file()

            # If this is C's finetune/ subdir and parent already matched as C root, skip double-counting
            if dirpath.name == "finetune" and (
                (dirpath.parent / "pretrain" / "pretrain_config.json").is_file()
                or (dirpath.parent / "pretrain" / "pretrain_history.jsonl").is_file()
            ):
                continue

            if is_c_root or is_standard_run or is_eval_only_dir:
                resolved = dirpath.resolve()
                if resolved in seen_resolved:
                    discovery_notes.append(
                        {
                            "root": str(root_raw),
                            "path": str(dirpath),
                            "resolved_path": str(resolved),
                            "status": "deduplicated_overlapping_root_or_symlink",
                        }
                    )
                    continue
                seen_resolved.add(resolved)
                candidates.append((root, dirpath))

    candidates.sort(key=lambda pair: str(pair[1].resolve()))
    return candidates, discovery_notes


def _discover_three_way_files(
    result_roots: Sequence[str | Path],
    follow_symlinks: bool = False,
) -> list[tuple[Path, Path]]:
    """Find F's three_way_comparison_summary.json files under configured roots."""
    found: list[tuple[Path, Path]] = []
    seen: set[Path] = set()
    for root_raw in result_roots:
        root = Path(root_raw)
        if not root.is_dir():
            continue
        for dirpath_str, _, filenames in os.walk(root, followlinks=follow_symlinks):
            if "three_way_comparison_summary.json" in filenames:
                p = Path(dirpath_str) / "three_way_comparison_summary.json"
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    found.append((root, p))
    found.sort(key=lambda pair: str(pair[1].resolve()))
    return found


def _collect_visual_assets(base_dir: Path) -> dict[str, list[str]]:
    assets: dict[str, list[str]] = {}
    for subdir in (
        "nc_visualizations",
        "final_evaluation/nc_charlotte_visualizations",
        "final_evaluation/nc_charlotte_cases",
        "final_evaluation/vegas_test_visualizations",
    ):
        p = base_dir / subdir
        if p.is_dir():
            pngs = sorted(str(f.resolve()) for f in p.glob("*.png"))
            if pngs:
                assets[subdir] = pngs
    return assets


def _adapt_run_directory(
    root: Path,
    run_dir: Path,
    cfg: Mapping[str, Any],
    nc_audit: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Adapt a single experiment run directory into the normalized schema."""
    zero_denom_policy = cfg["frozen_inference"].get("zero_denominator_policy", "return_zero")
    source_files: list[dict[str, Any]] = []
    parse_failures: list[dict[str, Any]] = []

    is_c_layout = (run_dir / "finetune").is_dir() or (run_dir / "pretrain").is_dir()
    seg_dir = (run_dir / "finetune") if (is_c_layout and (run_dir / "finetune").is_dir()) else run_dir

    summary_doc, summary_prov = _read_json_with_provenance(
        seg_dir / "metrics_summary.json", "metrics_summary", root=root
    )
    run_config_doc, run_cfg_prov = _read_json_with_provenance(
        seg_dir / "run_config.json", "run_config", root=root
    )
    model_config_doc, model_cfg_prov = _read_json_with_provenance(
        seg_dir / "model_config.json", "model_config", root=root
    )
    eval_only_doc, eval_only_prov = _read_json_with_provenance(
        seg_dir / "final_evaluation" / "final_eval_summary.json",
        "final_eval_summary",
        root=root,
    )
    hist_rows, hist_failures, hist_prov = _read_jsonl_with_provenance(
        seg_dir / "history.jsonl", "history", root=root
    )

    for prov in (summary_prov, run_cfg_prov, model_cfg_prov, eval_only_prov, hist_prov):
        if prov["parse_status"] != "missing":
            source_files.append(prov)
        if prov["parse_status"] in {"parse_error", "read_error"}:
            parse_failures.append(
                {
                    "file": prov["path"],
                    "role": prov["role"],
                    "line": None,
                    "error": prov["error"],
                }
            )
    parse_failures.extend(hist_failures)

    # C pretraining files (kept strictly separate from segmentation metrics/losses)
    pretrain_dir = run_dir / "pretrain"
    pretrain_cfg_doc, pretrain_cfg_prov = _read_json_with_provenance(
        pretrain_dir / "pretrain_config.json", "pretrain_config", root=root
    )
    pretrain_hist_rows, pretrain_hist_failures, pretrain_hist_prov = _read_jsonl_with_provenance(
        pretrain_dir / "pretrain_history.jsonl", "pretrain_history", root=root
    )
    simclr_enc_prov = _record_binary_file_provenance(
        pretrain_dir / "simclr_encoder.pth", "simclr_encoder", root=root
    )
    for prov in (pretrain_cfg_prov, pretrain_hist_prov, simclr_enc_prov):
        if prov["parse_status"] != "missing":
            source_files.append(prov)
        if prov["parse_status"] in {"parse_error", "read_error"}:
            parse_failures.append(
                {
                    "file": prov["path"],
                    "role": prov["role"],
                    "line": None,
                    "error": prov["error"],
                }
            )
    parse_failures.extend(pretrain_hist_failures)

    # Record checkpoint hashes without loading torch tensors
    best_ckpt_prov = _record_binary_file_provenance(
        seg_dir / "best_model.pth", "best_checkpoint", root=root
    )
    latest_ckpt_prov = _record_binary_file_provenance(
        seg_dir / "latest_model.pth", "latest_checkpoint", root=root
    )
    for prov in (best_ckpt_prov, latest_ckpt_prov):
        if prov["parse_status"] != "missing":
            source_files.append(prov)

    run_id = sha256_text(str(run_dir.resolve()))[:16]
    run = make_empty_run_record(run_id=run_id)
    run["run_dir"] = str(run_dir.resolve())
    run["seg_dir"] = str(seg_dir.resolve())
    run["source_files"] = source_files

    if best_ckpt_prov["sha256"]:
        run["checkpoint_path"] = best_ckpt_prov["path"]
        run["checkpoint_sha256"] = best_ckpt_prov["sha256"]
    elif isinstance(eval_only_doc, Mapping) and eval_only_doc.get("evaluated_checkpoint_sha256"):
        run["checkpoint_path"] = eval_only_doc.get("evaluated_checkpoint_path")
        run["checkpoint_sha256"] = eval_only_doc.get("evaluated_checkpoint_sha256")

    exp_name, exp_source = infer_experiment_from_metadata(
        summary_doc=summary_doc if isinstance(summary_doc, Mapping) else None,
        run_config_doc=run_config_doc if isinstance(run_config_doc, Mapping) else None,
        path_hint=run_dir,
        cfg=cfg,
    )
    if exp_name is None and isinstance(pretrain_cfg_doc, Mapping):
        exp_name = "C"
        exp_source = "pretrain_config.json"

    run["experiment"] = exp_name
    run["experiment_provenance"] = exp_source
    if exp_name in SOURCE_SCHEMA_REGISTRY:
        run["schema_reference"] = (
            f"{SOURCE_SCHEMA_REGISTRY[exp_name]['archive']}!/"
            f"{SOURCE_SCHEMA_REGISTRY[exp_name]['member']}"
        )

    mode, mode_source = infer_run_mode(
        summary_doc=summary_doc if isinstance(summary_doc, Mapping) else None,
        run_config_doc=run_config_doc if isinstance(run_config_doc, Mapping) else None,
        path_hint=run_dir,
    )
    run["mode"] = mode
    run["mode_provenance"] = mode_source

    if is_c_layout:
        has_pre = pretrain_cfg_prov["parse_status"] == "ok" or simclr_enc_prov["parse_status"] != "missing"
        has_ft = summary_prov["parse_status"] == "ok" or run_cfg_prov["parse_status"] == "ok"
        if has_pre and has_ft:
            run["stage"] = "both"
        elif has_pre:
            run["stage"] = "pretrain_only"
        elif has_ft:
            run["stage"] = "finetune_only"
    else:
        run["stage"] = "segmentation"

    _extract_common_config_fields(
        run,
        summary_doc if isinstance(summary_doc, Mapping) else None,
        run_config_doc if isinstance(run_config_doc, Mapping) else None,
        eval_only_doc if isinstance(eval_only_doc, Mapping) else None,
    )

    if run["seed"] is None and isinstance(pretrain_cfg_doc, Mapping):
        pseed = pretrain_cfg_doc.get("seed")
        if isinstance(pseed, int) and not isinstance(pseed, bool):
            run["seed"] = pseed

    if isinstance(pretrain_cfg_doc, Mapping):
        run["simclr_pretrain_config"] = deepcopy(pretrain_cfg_doc)
        run["compute_budget"]["source_pretrain_iters"] = pretrain_cfg_doc.get("simclr_iters")
    elif isinstance(run.get("simclr_pretrain_config"), Mapping):
        run["compute_budget"]["source_pretrain_iters"] = run["simclr_pretrain_config"].get("simclr_iters")

    if simclr_enc_prov["sha256"] and not run.get("encoder_checkpoint_sha256"):
        run["encoder_checkpoint_path"] = simclr_enc_prov["path"]
        run["encoder_checkpoint_sha256"] = simclr_enc_prov["sha256"]

    run["selected_branch"] = normalize_selected_branch(
        exp_name,
        summary_doc=summary_doc if isinstance(summary_doc, Mapping) else None,
        run_config_doc=run_config_doc if isinstance(run_config_doc, Mapping) else None,
    )
    run["model_selection_source"] = normalize_model_selection_source(
        exp_name,
        summary_doc=summary_doc if isinstance(summary_doc, Mapping) else None,
        run_config_doc=run_config_doc if isinstance(run_config_doc, Mapping) else None,
        eval_only_doc=eval_only_doc if isinstance(eval_only_doc, Mapping) else None,
    )
    run["protocol"] = normalize_protocol_label(
        exp_name,
        model_selection_source=run["model_selection_source"],
        summary_doc=summary_doc if isinstance(summary_doc, Mapping) else None,
        run_config_doc=run_config_doc if isinstance(run_config_doc, Mapping) else None,
        eval_only_doc=eval_only_doc if isinstance(eval_only_doc, Mapping) else None,
    )

    # History & completeness
    norm_hist = _normalize_history_rows(hist_rows, zero_denom_policy=zero_denom_policy)
    run["history"] = norm_hist
    run["pretrain_history"] = _normalize_pretrain_history_rows(pretrain_hist_rows)

    last_hist_iter = max(
        (r["iter"] for r in norm_hist if isinstance(r.get("iter"), int)),
        default=None,
    )
    run["actual_last_iter"] = last_hist_iter
    elapsed_vals = [
        float(r["elapsed_wall_sec"])
        for r in norm_hist
        if is_finite_number(r.get("elapsed_wall_sec"))
    ]
    if elapsed_vals:
        run["compute_budget"]["history_elapsed_wall_sec"] = max(elapsed_vals)

    has_summary = isinstance(summary_doc, Mapping) and summary_prov["parse_status"] == "ok"
    if has_summary and isinstance(run.get("max_iters"), int):
        if last_hist_iter is not None:
            run["is_complete"] = last_hist_iter >= run["max_iters"]
        else:
            run["is_complete"] = True
    else:
        run["is_complete"] = False

    # Extract metrics strictly per observed schema, never flattening best_vegas_building_iou into test!
    if isinstance(summary_doc, Mapping):
        if "best_vegas_building_iou" in summary_doc:
            bval, b_issues = validate_metric_value(
                "best_vegas_building_iou", summary_doc.get("best_vegas_building_iou"), allow_none=True
            )
            run["best_vegas_building_iou"] = bval
            if b_issues:
                run["warnings"].extend(b_issues)

        if "vegas_val_metrics" in summary_doc:
            vv_m, vv_check = _extract_metrics_dict(
                summary_doc.get("vegas_val_metrics"),
                "metrics_summary.json#/vegas_val_metrics",
                zero_denom_policy=zero_denom_policy,
            )
            if vv_m is not None:
                run["metrics"]["vegas_val"] = vv_m
                run["consistency_checks"]["vegas_val"] = vv_check

        # Protocol 1 vs Protocol 2 NC Charlotte pointers
        for ptr_name in ("nc_charlotte_protocol1_metrics", "nc_charlotte_protocol2_metrics"):
            if ptr_name in summary_doc and summary_doc.get(ptr_name) is not None:
                nc_m, nc_check = _extract_metrics_dict(
                    summary_doc.get(ptr_name),
                    f"metrics_summary.json#/{ptr_name}",
                    zero_denom_policy=zero_denom_policy,
                )
                if nc_m is not None:
                    run["metrics"]["nc_charlotte"] = nc_m
                    run["consistency_checks"]["nc_charlotte"] = nc_check

        if "nc_status" in summary_doc:
            run["nc_status"] = summary_doc.get("nc_status")

        # F also embeds final_eval_only_summary inside metrics_summary.json after --eval_only
        if eval_only_doc is None and isinstance(summary_doc.get("final_eval_only_summary"), Mapping):
            eval_only_doc = summary_doc["final_eval_only_summary"]

    # F --eval_only nested nc_charlotte_evaluation.metrics & per_chip & vegas_test_evaluation
    if isinstance(eval_only_doc, Mapping):
        if "vegas_val_metrics" in eval_only_doc and "vegas_val" not in run["metrics"]:
            vv_m, vv_check = _extract_metrics_dict(
                eval_only_doc.get("vegas_val_metrics"),
                "final_eval_summary.json#/vegas_val_metrics",
                zero_denom_policy=zero_denom_policy,
            )
            if vv_m is not None:
                run["metrics"]["vegas_val"] = vv_m
                run["consistency_checks"]["vegas_val"] = vv_check

        nc_eval = eval_only_doc.get("nc_charlotte_evaluation")
        if isinstance(nc_eval, Mapping):
            if nc_eval.get("charlotte_manifest_sha256"):
                run["eval_manifests"]["nc_charlotte"] = nc_eval["charlotte_manifest_sha256"]
            nc_m, nc_check = _extract_metrics_dict(
                nc_eval.get("metrics"),
                "final_eval_summary.json#/nc_charlotte_evaluation/metrics",
                zero_denom_policy=zero_denom_policy,
            )
            if nc_m is not None:
                # Detect conflict if metrics_summary and final_eval_summary disagree
                existing_nc = run["metrics"].get("nc_charlotte")
                if existing_nc is not None and sha256_json_canonical(existing_nc) != sha256_json_canonical(nc_m):
                    run["warnings"].append(
                        "nc_charlotte_metrics_differ_between_metrics_summary_and_final_eval_summary"
                    )
                run["metrics"]["nc_charlotte"] = nc_m
                run["consistency_checks"]["nc_charlotte"] = nc_check

            if nc_eval.get("per_chip") is not None:
                per_chip_rows, pc_warns = _normalize_per_chip_records(nc_eval.get("per_chip"), nc_audit=nc_audit)
                if per_chip_rows:
                    run["per_chip"]["nc_charlotte"] = per_chip_rows
                run["warnings"].extend(pc_warns)

            if nc_eval.get("spatial_block_bootstrap_ci") is not None:
                run["reported_nc_bootstrap_ci"] = deepcopy(nc_eval["spatial_block_bootstrap_ci"])
            if nc_eval.get("typical_cases") is not None:
                run["reported_typical_cases"] = deepcopy(nc_eval["typical_cases"])
            if nc_eval.get("failure_cases") is not None:
                run["reported_failure_cases"] = deepcopy(nc_eval["failure_cases"])

        vt_eval = eval_only_doc.get("vegas_test_evaluation")
        if isinstance(vt_eval, Mapping):
            vt_m, vt_check = _extract_metrics_dict(
                vt_eval.get("metrics"),
                "final_eval_summary.json#/vegas_test_evaluation/metrics",
                zero_denom_policy=zero_denom_policy,
            )
            if vt_m is not None:
                run["metrics"]["vegas_test"] = vt_m
                run["consistency_checks"]["vegas_test"] = vt_check

    run["dataset_splits_evaluated"] = sorted(run["metrics"].keys())
    run["visualizations"] = _collect_visual_assets(seg_dir)

    if model_cfg_prov["parse_status"] == "ok" and isinstance(model_config_doc, Mapping):
        run["model_config_sha256"] = model_cfg_prov["sha256"]

    # Assess publication eligibility
    pub_ok, excl_reasons = assess_run_publication_status(run, cfg=cfg)
    run["publication_included"] = pub_ok
    run["exclusion_reasons"] = excl_reasons
    return run, source_files, parse_failures


def _parse_three_way_comparison_file(
    root: Path,
    file_path: Path,
    cfg: Mapping[str, Any],
    nc_audit: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse F's three_way_comparison_summary.json into auxiliary run evaluation records."""
    zero_denom_policy = cfg["frozen_inference"].get("zero_denominator_policy", "return_zero")
    doc, prov = _read_json_with_provenance(file_path, "three_way_comparison_summary", root=root)
    source_files = [prov]
    parse_failures: list[dict[str, Any]] = []
    if prov["parse_status"] in {"parse_error", "read_error"}:
        parse_failures.append(
            {
                "file": prov["path"],
                "role": prov["role"],
                "line": None,
                "error": prov["error"],
            }
        )
        return [], source_files, parse_failures

    if not isinstance(doc, Mapping) or not isinstance(doc.get("per_seed"), Mapping):
        return [], source_files, parse_failures

    eval_cfg = doc.get("evaluation_config") if isinstance(doc.get("evaluation_config"), Mapping) else {}
    records: list[dict[str, Any]] = []

    for seed_str, seed_block in doc["per_seed"].items():
        if not isinstance(seed_block, Mapping):
            continue
        groups = seed_block.get("groups")
        if not isinstance(groups, Mapping):
            continue
        seed_val = seed_block.get("seed")
        if not isinstance(seed_val, int) and str(seed_str).isdigit():
            seed_val = int(seed_str)

        for raw_gname, g_rec in groups.items():
            if not isinstance(g_rec, Mapping) or g_rec.get("status") != "evaluated":
                continue
            canon_exp = canonicalize_experiment_name(raw_gname, cfg=cfg)
            if canon_exp is None:
                continue

            rec: dict[str, Any] = {
                "experiment": canon_exp,
                "seed": seed_val,
                "checkpoint_path": g_rec.get("checkpoint_path"),
                "checkpoint_sha256": g_rec.get("checkpoint_sha256"),
                "init_checkpoint_sha256": g_rec.get("init_checkpoint_sha256"),
                "split_sha256": g_rec.get("split_sha256") or eval_cfg.get("split_sha256"),
                "selected_branch": str(g_rec.get("selected_model") or "teacher").lower(),
                "protocol": g_rec.get("protocol"),
                "inference_settings": deepcopy(eval_cfg),
                "metrics": {},
                "consistency_checks": {},
                "eval_manifests": {},
                "per_chip": {},
                "source_file": prov["path"],
                "source_sha256": prov["sha256"],
                "json_pointer": f"per_seed.{seed_str}.groups.{raw_gname}",
            }

            if g_rec.get("vegas_val_metrics") is not None:
                vv_m, vv_chk = _extract_metrics_dict(
                    g_rec.get("vegas_val_metrics"),
                    f"three_way_comparison_summary.json#/per_seed/{seed_str}/groups/{raw_gname}/vegas_val_metrics",
                    zero_denom_policy=zero_denom_policy,
                )
                if vv_m is not None:
                    rec["metrics"]["vegas_val"] = vv_m
                    rec["consistency_checks"]["vegas_val"] = vv_chk

            nc_eval = g_rec.get("nc_charlotte_evaluation")
            if isinstance(nc_eval, Mapping):
                if nc_eval.get("charlotte_manifest_sha256"):
                    rec["eval_manifests"]["nc_charlotte"] = nc_eval["charlotte_manifest_sha256"]
                nc_m, nc_chk = _extract_metrics_dict(
                    nc_eval.get("metrics"),
                    f"three_way_comparison_summary.json#/per_seed/{seed_str}/groups/{raw_gname}/nc_charlotte_evaluation/metrics",
                    zero_denom_policy=zero_denom_policy,
                )
                if nc_m is not None:
                    rec["metrics"]["nc_charlotte"] = nc_m
                    rec["consistency_checks"]["nc_charlotte"] = nc_chk
                if nc_eval.get("per_chip") is not None:
                    pc_rows, _ = _normalize_per_chip_records(nc_eval.get("per_chip"), nc_audit=nc_audit)
                    if pc_rows:
                        rec["per_chip"]["nc_charlotte"] = pc_rows

            vt_eval = g_rec.get("vegas_test_evaluation")
            if isinstance(vt_eval, Mapping):
                vt_m, vt_chk = _extract_metrics_dict(
                    vt_eval.get("metrics"),
                    f"three_way_comparison_summary.json#/per_seed/{seed_str}/groups/{raw_gname}/vegas_test_evaluation/metrics",
                    zero_denom_policy=zero_denom_policy,
                )
                if vt_m is not None:
                    rec["metrics"]["vegas_test"] = vt_m
                    rec["consistency_checks"]["vegas_test"] = vt_chk

            records.append(rec)

    return records, source_files, parse_failures


def _merge_three_way_eval_records(
    runs: list[dict[str, Any]],
    three_way_records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Attach three-way evaluation copies to matching runs or reject conflicts."""
    audit_events: list[dict[str, Any]] = []

    for tw in three_way_records:
        tw_ckpt = tw.get("checkpoint_sha256")
        matched = None
        for r in runs:
            if r.get("experiment") == tw.get("experiment") and r.get("seed") == tw.get("seed"):
                if tw_ckpt and r.get("checkpoint_sha256") and r.get("checkpoint_sha256") == tw_ckpt:
                    matched = r
                    break
                if tw_ckpt is None or r.get("checkpoint_sha256") is None:
                    if r.get("mode") == "formal":
                        matched = r
                        break

        if matched is None:
            audit_events.append(
                {
                    "status": "unmatched_three_way_eval_copy",
                    "experiment": tw.get("experiment"),
                    "seed": tw.get("seed"),
                    "checkpoint_sha256": tw_ckpt,
                    "source_file": tw.get("source_file"),
                    "reason": "No standalone formal run directory matched this three-way evaluation record; retained in audit only.",
                }
            )
            continue

        # Attach three-way evaluation provenance and check for conflicts
        matched.setdefault("source_files", []).append(
            {
                "path": tw["source_file"],
                "relative_path": Path(tw["source_file"]).name,
                "role": "three_way_comparison_summary",
                "sha256": tw["source_sha256"],
                "json_pointer": tw["json_pointer"],
                "parse_status": "ok",
            }
        )

        conflict = False
        for cohort, tw_metrics in (tw.get("metrics") or {}).items():
            existing = matched["metrics"].get(cohort)
            if existing is None:
                matched["metrics"][cohort] = deepcopy(tw_metrics)
                matched["consistency_checks"][cohort] = deepcopy(tw["consistency_checks"][cohort])
            else:
                if sha256_json_canonical(existing) != sha256_json_canonical(tw_metrics):
                    conflict = True
                    audit_events.append(
                        {
                            "status": "conflicting_duplicate_rejected",
                            "experiment": matched.get("experiment"),
                            "seed": matched.get("seed"),
                            "cohort": cohort,
                            "run_id": matched["run_id"],
                            "source_file": tw["source_file"],
                            "reason": (
                                f"Three-way evaluation metrics for {cohort} conflict with standalone "
                                "metrics_summary/final_eval_summary; standalone verified record retained, "
                                "run flagged with warning."
                            ),
                        }
                    )
                    matched["warnings"].append(
                        f"conflicting_three_way_metrics:{cohort}"
                    )

        if not conflict:
            for cohort, pc_rows in (tw.get("per_chip") or {}).items():
                if cohort not in matched["per_chip"] and pc_rows:
                    matched["per_chip"][cohort] = deepcopy(pc_rows)
            for cohort, man_hash in (tw.get("eval_manifests") or {}).items():
                if cohort not in matched["eval_manifests"]:
                    matched["eval_manifests"][cohort] = man_hash
            if tw.get("inference_settings"):
                matched["inference_settings"] = deepcopy(tw["inference_settings"])
            matched["dataset_splits_evaluated"] = sorted(matched["metrics"].keys())
            audit_events.append(
                {
                    "status": "deduplicated_merged_three_way_eval",
                    "experiment": matched.get("experiment"),
                    "seed": matched.get("seed"),
                    "run_id": matched["run_id"],
                    "checkpoint_sha256": tw_ckpt,
                    "source_file": tw["source_file"],
                }
            )

    return audit_events


def _deduplicate_runs(
    runs: list[dict[str, Any]],
    cfg: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deduplicate identical copies and reject conflicting duplicates by identity/provenance."""
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for r in runs:
        key = (
            r.get("experiment"),
            r.get("seed"),
            r.get("mode"),
            r.get("stage"),
            r.get("protocol"),
            r.get("checkpoint_sha256"),
        )
        grouped.setdefault(key, []).append(r)

    deduped: list[dict[str, Any]] = []
    dup_events: list[dict[str, Any]] = []

    for key, group in sorted(grouped.items(), key=lambda kv: str(kv[0])):
        if len(group) == 1:
            deduped.append(group[0])
            continue

        # Check if all copies agree on metrics and configs
        signatures = [
            sha256_json_canonical(
                {
                    "metrics": g.get("metrics"),
                    "best_vegas_building_iou": g.get("best_vegas_building_iou"),
                    "split_sha256": g.get("split_sha256"),
                    "optimizer_config": g.get("optimizer_config"),
                    "scheduler_config": g.get("scheduler_config"),
                }
            )
            for g in group
        ]
        if len(set(signatures)) == 1:
            keeper = group[0]
            dropped_dirs = [g.get("run_dir") for g in group[1:]]
            keeper["warnings"].append(f"deduplicated_identical_copies:{len(group) - 1}")
            deduped.append(keeper)
            dup_events.append(
                {
                    "status": "deduplicated_identical",
                    "key": list(key),
                    "kept_run_id": keeper["run_id"],
                    "kept_run_dir": keeper.get("run_dir"),
                    "dropped_run_dirs": dropped_dirs,
                }
            )
        else:
            # Conflicting duplicates: mark all as excluded rather than silently averaging
            for g in group:
                g["publication_included"] = False
                g["exclusion_reasons"] = list(
                    dict.fromkeys(
                        list(g.get("exclusion_reasons", [])) + ["conflicting_duplicate_run_detected"]
                    )
                )
                deduped.append(g)
            dup_events.append(
                {
                    "status": "conflicting_duplicates_rejected",
                    "key": list(key),
                    "run_ids": [g["run_id"] for g in group],
                    "run_dirs": [g.get("run_dir") for g in group],
                    "reason": "Multiple copies with same identity disagree on metrics or config; all excluded from publication.",
                }
            )

    # Also detect multiple distinct formal runs for the same (experiment, seed) with different checkpoints
    formal_by_exp_seed: dict[tuple[Any, Any], list[dict[str, Any]]] = {}
    for r in deduped:
        if r.get("mode") == "formal" and r.get("publication_included"):
            formal_by_exp_seed.setdefault((r.get("experiment"), r.get("seed")), []).append(r)

    for (exp, seed), group in formal_by_exp_seed.items():
        if len(group) > 1:
            for g in group:
                g["publication_included"] = False
                g["exclusion_reasons"] = list(
                    dict.fromkeys(
                        list(g.get("exclusion_reasons", []))
                        + ["multiple_conflicting_formal_runs_for_same_experiment_seed"]
                    )
                )
            dup_events.append(
                {
                    "status": "multiple_formal_runs_rejected",
                    "experiment": exp,
                    "seed": seed,
                    "run_ids": [g["run_id"] for g in group],
                    "reason": "Multiple distinct formal runs found for same (experiment, seed); excluded pending explicit resolution.",
                }
            )

    return deduped, dup_events


def _apply_explicit_overrides(
    runs: list[dict[str, Any]],
    cfg: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Apply explicit traceable overrides from config without fabricating missing facts."""
    overrides = cfg["collection_and_audit"].get("explicit_overrides") or []
    applied: list[dict[str, Any]] = []
    for ov in overrides:
        if not isinstance(ov, Mapping):
            continue
        target_id = ov.get("run_id")
        target_dir = ov.get("run_dir")
        action = ov.get("action")
        reason = ov.get("reason", "no_reason_provided")
        for r in runs:
            match = (target_id and r.get("run_id") == target_id) or (
                target_dir and r.get("run_dir") == str(Path(target_dir).resolve())
            )
            if not match:
                continue
            if action == "exclude":
                r["publication_included"] = False
                r["exclusion_reasons"] = list(
                    dict.fromkeys(
                        list(r.get("exclusion_reasons", []))
                        + [f"explicit_override_exclude:{reason}"]
                    )
                )
            elif action == "map_experiment" and ov.get("experiment"):
                canon = canonicalize_experiment_name(ov["experiment"], cfg=cfg)
                if canon:
                    r["experiment"] = canon
                    r["experiment_provenance"] = f"explicit_override:{reason}"
                    pub_ok, excl = assess_run_publication_status(r, cfg=cfg)
                    r["publication_included"] = pub_ok
                    r["exclusion_reasons"] = excl
            r["warnings"].append(f"explicit_override_applied:{action}:{reason}")
            applied.append(
                {
                    "run_id": r["run_id"],
                    "action": action,
                    "reason": reason,
                }
            )
    return applied


def build_run_audit_rows(runs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Flatten normalized run records into tabular audit rows for run_audit.csv."""
    rows: list[dict[str, Any]] = []
    for r in runs:
        opt = r.get("optimizer_config") or {}
        sched = r.get("scheduler_config") or {}
        v2 = r.get("v2_training") or {}
        v2_loss = v2.get("loss") or {}
        mt = r.get("mean_teacher_config") or {}
        cb = r.get("compute_budget") or {}
        inf = r.get("inference_settings") or {}
        vv = (r.get("metrics") or {}).get("vegas_val") or {}
        vt = (r.get("metrics") or {}).get("vegas_test") or {}
        nc = (r.get("metrics") or {}).get("nc_charlotte") or {}

        rows.append(
            {
                "run_id": r.get("run_id"),
                "experiment": r.get("experiment") or "unknown",
                "seed": r.get("seed"),
                "mode": r.get("mode"),
                "stage": r.get("stage"),
                "protocol": r.get("protocol"),
                "selected_branch": r.get("selected_branch"),
                "model_selection_source": r.get("model_selection_source"),
                "is_complete": r.get("is_complete"),
                "actual_last_iter": r.get("actual_last_iter"),
                "max_iters": r.get("max_iters"),
                "publication_included": r.get("publication_included"),
                "exclusion_reasons": ";".join(r.get("exclusion_reasons") or []),
                "warnings": ";".join(r.get("warnings") or []),
                "architecture": r.get("architecture") or "unknown",
                "method": r.get("method") or "unknown",
                "base_channels": r.get("base_channels"),
                "img_size": r.get("img_size"),
                "batch_size": r.get("batch_size"),
                "optimizer_name": opt.get("name") or "unknown",
                "lr": opt.get("lr"),
                "scheduler_name": sched.get("name") or "unknown",
                "training_spec": run_training_spec(r),
                "momentum": opt.get("momentum"),
                "weight_decay": opt.get("weight_decay"),
                "warmup_iters": sched.get("warmup_iters"),
                "norm_type": v2.get("norm_type") or ("BN" if run_training_spec(r) == "v1" else ""),
                "loss_type": v2_loss.get("type") or ("ce" if run_training_spec(r) == "v1" else ""),
                "dice_weight": v2_loss.get("dice_weight"),
                "grad_clip_norm": v2.get("grad_clip_norm"),
                "conf_thresh": mt.get("conf_thresh"),
                "conf_thresh_building": mt.get("conf_thresh_building"),
                "unsup_start_iter": mt.get("unsup_start_iter"),
                "source_pretrain_iters": cb.get("source_pretrain_iters"),
                "segmentation_iters": cb.get("segmentation_iters"),
                "additional_adaptation_iters": cb.get("additional_adaptation_iters"),
                "total_training_wall_clock_sec": cb.get("total_training_wall_clock_sec"),
                "checkpoint_sha256": r.get("checkpoint_sha256") or "",
                "init_checkpoint_sha256": r.get("init_checkpoint_sha256") or "",
                "encoder_checkpoint_sha256": r.get("encoder_checkpoint_sha256") or "",
                "split_sha256": r.get("split_sha256") or "",
                "train_manifest_sha256": r.get("train_manifest_sha256") or "",
                "raleigh_manifest_sha256": r.get("raleigh_manifest_sha256") or "",
                "nc_charlotte_manifest_sha256": (r.get("eval_manifests") or {}).get("nc_charlotte", ""),
                "eval_tile_size": inf.get("tile_size"),
                "eval_stride": inf.get("stride"),
                "eval_threshold": inf.get("probability_threshold"),
                "best_vegas_building_iou": r.get("best_vegas_building_iou"),
                "vegas_val_building_iou": vv.get("building_iou"),
                "vegas_test_building_iou": vt.get("building_iou"),
                "nc_charlotte_building_iou": nc.get("building_iou"),
                "run_dir": r.get("run_dir") or "",
            }
        )
    return rows


def write_run_audit_csv(rows: Sequence[Mapping[str, Any]], csv_path: Path) -> None:
    fieldnames = [
        "run_id",
        "experiment",
        "seed",
        "mode",
        "stage",
        "protocol",
        "selected_branch",
        "model_selection_source",
        "is_complete",
        "actual_last_iter",
        "max_iters",
        "publication_included",
        "exclusion_reasons",
        "warnings",
        "architecture",
        "method",
        "base_channels",
        "img_size",
        "batch_size",
        "optimizer_name",
        "lr",
        "scheduler_name",
        "training_spec",
        "momentum",
        "weight_decay",
        "warmup_iters",
        "norm_type",
        "loss_type",
        "dice_weight",
        "grad_clip_norm",
        "conf_thresh",
        "conf_thresh_building",
        "unsup_start_iter",
        "source_pretrain_iters",
        "segmentation_iters",
        "additional_adaptation_iters",
        "total_training_wall_clock_sec",
        "checkpoint_sha256",
        "init_checkpoint_sha256",
        "encoder_checkpoint_sha256",
        "split_sha256",
        "train_manifest_sha256",
        "raleigh_manifest_sha256",
        "nc_charlotte_manifest_sha256",
        "eval_tile_size",
        "eval_stride",
        "eval_threshold",
        "best_vegas_building_iou",
        "vegas_val_building_iou",
        "vegas_test_building_iou",
        "nc_charlotte_building_iou",
        "run_dir",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def collect_results(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Run dataset audits, result discovery, schema adaptation, and deduplication."""
    paths_cfg = cfg["paths"]
    result_roots = paths_cfg.get("result_roots") or []
    follow_symlinks = bool(paths_cfg.get("follow_symlinks", False))

    data_audit = audit_datasets(cfg)
    nc_audit = data_audit.get("nc")

    candidates, discovery_notes = _discover_run_directories(
        result_roots=result_roots,
        follow_symlinks=follow_symlinks,
    )

    runs: list[dict[str, Any]] = []
    inventory_files: list[dict[str, Any]] = []
    parse_failures: list[dict[str, Any]] = []

    for root, run_dir in candidates:
        run_rec, src_files, p_fails = _adapt_run_directory(
            root=root,
            run_dir=run_dir,
            cfg=cfg,
            nc_audit=nc_audit,
        )
        runs.append(run_rec)
        inventory_files.extend(src_files)
        parse_failures.extend(p_fails)

    three_way_files = _discover_three_way_files(
        result_roots=result_roots,
        follow_symlinks=follow_symlinks,
    )
    three_way_records: list[dict[str, Any]] = []
    for root, tw_path in three_way_files:
        tw_recs, tw_src, tw_fails = _parse_three_way_comparison_file(
            root=root,
            file_path=tw_path,
            cfg=cfg,
            nc_audit=nc_audit,
        )
        three_way_records.extend(tw_recs)
        inventory_files.extend(tw_src)
        parse_failures.extend(tw_fails)

    # Resolve which training-code revision (v1 / v2) is published, then re-assess every run so
    # v1 and v2 results are never pooled, paired, or reported as duplicates of each other.
    publication_training_spec = resolve_publication_training_spec(runs, cfg)
    cfg = with_resolved_training_spec(cfg, publication_training_spec)
    for run_rec in runs:
        pub_ok, excl_reasons = assess_run_publication_status(run_rec, cfg=cfg)
        run_rec["publication_included"] = pub_ok
        run_rec["exclusion_reasons"] = excl_reasons
    observed_training_specs = sorted({run_training_spec(r) for r in runs})

    three_way_merge_events = _merge_three_way_eval_records(runs, three_way_records)
    runs, duplicate_events = _deduplicate_runs(runs, cfg=cfg)
    override_events = _apply_explicit_overrides(runs, cfg=cfg)

    runs.sort(
        key=lambda r: (
            CANONICAL_EXPERIMENTS.index(r["experiment"])
            if r.get("experiment") in CANONICAL_EXPERIMENTS
            else 999,
            r["seed"] if isinstance(r.get("seed"), int) else 999999,
            str(r.get("mode") or ""),
            str(r.get("run_dir") or ""),
        )
    )

    # Deduplicate inventory file entries by resolved path + role
    unique_inv: dict[tuple[str, str], dict[str, Any]] = {}
    for item in inventory_files:
        k = (str(item.get("path")), str(item.get("role")))
        if k not in unique_inv:
            unique_inv[k] = item

    included_runs = [r for r in runs if r.get("publication_included")]
    excluded_runs = [r for r in runs if not r.get("publication_included")]

    # Availability matrix across expected experiments & seeds
    expected_seeds = cfg["seeds"]["expected_seeds"]
    availability_matrix: dict[str, dict[str, Any]] = {}
    for exp in CANONICAL_EXPERIMENTS:
        exp_entry: dict[str, Any] = {}
        for seed in expected_seeds:
            matching_formal = [
                r
                for r in included_runs
                if r.get("experiment") == exp and r.get("seed") == seed
            ]
            matching_any = [
                r
                for r in runs
                if r.get("experiment") == exp and r.get("seed") == seed
            ]
            if matching_formal:
                exp_entry[str(seed)] = {
                    "status": "verified_formal",
                    "run_id": matching_formal[0]["run_id"],
                    "datasets": matching_formal[0].get("dataset_splits_evaluated", []),
                }
            elif matching_any:
                exp_entry[str(seed)] = {
                    "status": "excluded_or_diagnostic_only",
                    "run_id": matching_any[0]["run_id"],
                    "exclusion_reasons": matching_any[0].get("exclusion_reasons", []),
                }
            else:
                exp_entry[str(seed)] = {
                    "status": "missing",
                    "run_id": None,
                }
        availability_matrix[exp] = exp_entry

    source_inventory: dict[str, Any] = {
        "schema_version": cfg["schema_version"],
        "generated_at_utc": _utc_now_iso(),
        "configured_result_roots": [str(r) for r in result_roots],
        "follow_symlinks": follow_symlinks,
        "publication_training_spec": publication_training_spec,
        "observed_training_specs": observed_training_specs,
        "schema_registry_reference": SOURCE_SCHEMA_REGISTRY,
        "discovery_notes": discovery_notes,
        "total_runs_discovered": len(runs),
        "publication_included_count": len(included_runs),
        "publication_excluded_count": len(excluded_runs),
        "availability_matrix": availability_matrix,
        "duplicate_resolution_events": duplicate_events,
        "three_way_merge_events": three_way_merge_events,
        "explicit_override_events": override_events,
        "parse_failures": parse_failures,
        "files": sorted(unique_inv.values(), key=lambda x: (str(x.get("path")), str(x.get("role")))),
        "runs_summary": [
            {
                "run_id": r["run_id"],
                "experiment": r.get("experiment"),
                "seed": r.get("seed"),
                "mode": r.get("mode"),
                "stage": r.get("stage"),
                "protocol": r.get("protocol"),
                "selected_branch": r.get("selected_branch"),
                "model_selection_source": r.get("model_selection_source"),
                "is_complete": r.get("is_complete"),
                "publication_included": r.get("publication_included"),
                "exclusion_reasons": r.get("exclusion_reasons"),
                "checkpoint_sha256": r.get("checkpoint_sha256"),
                "split_sha256": r.get("split_sha256"),
                "dataset_splits_evaluated": r.get("dataset_splits_evaluated"),
                "run_dir": r.get("run_dir"),
            }
            for r in runs
        ],
    }

    return {
        "source_inventory": source_inventory,
        "data_audit": data_audit,
        "normalized_runs": {
            "schema_version": cfg["schema_version"],
            "generated_at_utc": _utc_now_iso(),
            "publication_training_spec": publication_training_spec,
            "runs": runs,
        },
        "run_audit_rows": build_run_audit_rows(runs),
    }


def collect_and_write(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Execute collection and write inventory, audit, and normalized JSON/CSV outputs."""
    out_dir = ensure_output_dir(
        cfg["paths"]["output_dir"],
        overwrite=bool(cfg["paths"].get("overwrite_analysis", False)),
    )
    bundle = collect_results(cfg)

    (out_dir / "source_inventory.json").write_text(
        json.dumps(bundle["source_inventory"], indent=2), encoding="utf-8"
    )
    (out_dir / "data_audit.json").write_text(
        json.dumps(bundle["data_audit"], indent=2), encoding="utf-8"
    )
    (out_dir / "normalized_runs.json").write_text(
        json.dumps(bundle["normalized_runs"], indent=2), encoding="utf-8"
    )
    write_run_audit_csv(bundle["run_audit_rows"], out_dir / "run_audit.csv")
    return bundle


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Collect and audit A/B/B-continued/C/D/E/F segmentation outputs (CPU-only, no training imports)."
    )
    p.add_argument("--config", default=None, help="Path to analysis_config JSON")
    p.add_argument(
        "--result_roots",
        nargs="*",
        default=None,
        help="Explicit result root directories to scan (overrides config paths.result_roots)",
    )
    p.add_argument("--vegas_root", default=None, help="Override SpaceNet Vegas dataset root")
    p.add_argument("--nc_root", default=None, help="Override North Carolina dataset root")
    p.add_argument("--split_json", default=None, help="Override semi_splits.json path")
    p.add_argument("--output_dir", default=None, help="Output directory for analysis artifacts")
    p.add_argument(
        "--overwrite_analysis",
        action="store_true",
        help="Allow writing into an existing non-empty analysis output directory",
    )
    p.add_argument(
        "--follow_symlinks",
        action="store_true",
        help="Follow directory symlinks when scanning result roots (deduplicated by resolved path)",
    )
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    overrides: dict[str, Any] = {"paths": {}}
    if args.result_roots is not None:
        overrides["paths"]["result_roots"] = list(args.result_roots)
    if args.vegas_root is not None:
        overrides["paths"]["vegas_root"] = args.vegas_root
    if args.nc_root is not None:
        overrides["paths"]["nc_root"] = args.nc_root
    if args.split_json is not None:
        overrides["paths"]["split_json"] = args.split_json
    if args.output_dir is not None:
        overrides["paths"]["output_dir"] = args.output_dir
    if args.overwrite_analysis:
        overrides["paths"]["overwrite_analysis"] = True
    if args.follow_symlinks:
        overrides["paths"]["follow_symlinks"] = True

    cfg = load_config(args.config, overrides=overrides if overrides["paths"] else None)
    bundle = collect_and_write(cfg)
    inv = bundle["source_inventory"]
    print(
        f"Collected {inv['total_runs_discovered']} run(s): "
        f"{inv['publication_included_count']} included, "
        f"{inv['publication_excluded_count']} excluded. "
        f"Output written to: {cfg['paths']['output_dir']}",
        flush=True,
    )
    return bundle


if __name__ == "__main__":
    main()
