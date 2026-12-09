"""Optional standalone frozen-model inference CLI with strict runtime isolation.

This module is NEVER imported or invoked by collection, statistics, or plotting
scripts. Top-level imports use only the Python standard library and
`analysis_core` so `--help` and static inspection succeed without PyTorch,
torch_xla, MMSegmentation, Pillow, NumPy, or Matplotlib.

Key safeguards:
1. Per-experiment runtime isolation: supports an explicit compatible runtime
   directory per experiment (A_reference vs BC_DE_F_runtime), verifies exact
   SHA-256 hashes of `common/*.py`, and executes inference in an isolated
   subprocess (or isolated sys.modules/sys.path namespace) to prevent `common`
   module collisions.
2. Strict checkpoint loading: uses `torch.load(..., map_location="cpu",
   weights_only=True)` when supported and refuses unsafe pickle fallback; loads
   `state_dict` with `strict=True` only; verifies Teacher branch consistency
   for Mean Teacher models; never falls back to arbitrary checkpoints.
3. Strict manifest, path, split, and mask validation: rejects missing split
   rows, symlink/path escapes, city/split mismatches, partial masks, raw
   unconverted 0/255 masks in `masks_mmseg`, invalid pixel labels, and
   image/mask dimension mismatches. All-missing masks permit deterministic
   qualitative visualizations with `metrics=null`.
4. Full-image tiled inference: deterministic sliding-window probability
   averaging with documented tile_size, stride, padding, RGB ImageNet
   normalization, and 0.5 probability threshold, saving normalized per-chip
   TP/FP/FN/TN counts and provenance for the statistics pipeline.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from typing import Any, Callable, Mapping, Sequence

from analysis_core import (
    CANONICAL_EXPERIMENTS,
    EXPECTED_COMMON_HASHES,
    METRIC_KEYS,
    build_mandatory_disclosures,
    canonicalize_experiment_name,
    check_metric_consistency,
    compute_pooled_metrics_from_counts,
    deterministic_representative_selection,
    ensure_output_dir,
    is_finite_number,
    load_config,
    sha256_file,
    sha256_json_canonical,
    sha256_text,
)


EVAL_OUTPUT_ARTIFACTS: tuple[str, ...] = (
    "evaluation_results.json",
    "per_chip_counts.csv",
    "visualizations",
    "collectible",
)

PER_CHIP_CSV_FIELDS: tuple[str, ...] = (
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

IMAGENET_MEAN_RGB: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD_RGB: tuple[float, float, float] = (0.229, 0.224, 0.225)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _require_torch():
    try:
        import torch  # type: ignore

        return torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for frozen-model checkpoint evaluation. "
            "Install the compatible CPU/CUDA/TPU runtime dependencies before running `evaluate`."
        ) from exc


def _require_numpy():
    try:
        import numpy as np  # type: ignore

        return np
    except ImportError as exc:
        raise RuntimeError(
            "NumPy is required for frozen-model checkpoint evaluation."
        ) from exc


def _require_pil():
    try:
        from PIL import Image  # type: ignore

        return Image
    except ImportError as exc:
        raise RuntimeError(
            "Pillow (PIL) is required for mask/image validation and visualization."
        ) from exc


def _require_matplotlib_pyplot():
    try:
        import matplotlib  # type: ignore

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore

        return plt
    except ImportError as exc:
        raise RuntimeError(
            "Matplotlib is required to render qualitative 5-panel visualizations."
        ) from exc


def _resolve_inside_no_symlink_escape(
    root: Path,
    rel_path: str,
    required_prefix: str,
) -> Path:
    root_resolved = root.resolve()
    prefix_resolved = (root_resolved / required_prefix).resolve()
    candidate = root / rel_path
    if candidate.is_symlink():
        target = candidate.resolve()
        if not target.is_relative_to(prefix_resolved):
            raise ValueError(
                f"Symlink escapes required directory {required_prefix}: {rel_path} -> {target}"
            )
    resolved = candidate.resolve()
    if not resolved.is_relative_to(prefix_resolved):
        raise ValueError(
            f"Path escapes required directory {required_prefix}: {rel_path}"
        )
    if not resolved.is_file():
        raise FileNotFoundError(f"Required file does not exist: {resolved}")
    return resolved


def _lf_normalized_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify_runtime_directory(
    experiment: str,
    runtime_dir: str | Path | None,
    cfg: Mapping[str, Any] | None = None,
    allow_lf_normalized_hash: bool = False,
    runtime_profile: str | None = None,
) -> dict[str, Any]:
    """Verify an explicit compatible runtime directory and its `common/*.py` hashes.

    Profile selection: explicit ``runtime_profile`` > ``v2_runtime`` when the runtime_dir is a
    v2 package (contains common/v2_training.py) > the experiment's configured runtime_profile.
    """
    conf = cfg or load_config()
    canon_exp = canonicalize_experiment_name(experiment, cfg=conf)
    if canon_exp is None:
        raise ValueError(f"Unsupported experiment identifier: {experiment!r}")

    exp_spec = conf["experiment_mappings"][canon_exp]
    if runtime_profile:
        profile_name = runtime_profile
    elif runtime_dir and (Path(runtime_dir) / "common" / "v2_training.py").is_file():
        profile_name = "v2_runtime"
    else:
        profile_name = exp_spec["runtime_profile"]
    profiles = conf["runtime_isolation"]["expected_common_sha256_profiles"]
    if profile_name not in profiles:
        raise ValueError(f"Unknown runtime profile {profile_name!r} for experiment {canon_exp}")
    expected_files: Mapping[str, str] = profiles[profile_name]["files"]

    if runtime_dir is None or str(runtime_dir).strip() == "":
        raise ValueError(
            f"Explicit compatible runtime_dir is required for experiment {canon_exp!r} "
            f"(profile {profile_name!r}). Provide --runtime_dir or configure "
            f"runtime_isolation.runtime_dirs.{canon_exp}."
        )

    rt_path = Path(runtime_dir)
    if not rt_path.is_dir():
        raise FileNotFoundError(f"Configured runtime_dir is not a directory: {rt_path}")
    rt_resolved = rt_path.resolve()

    verified_files: dict[str, dict[str, Any]] = {}
    for rel_key, expected_sha in expected_files.items():
        candidate = rt_resolved / rel_key
        if candidate.is_symlink():
            target = candidate.resolve()
            if not target.is_relative_to(rt_resolved):
                raise ValueError(
                    f"Runtime file symlink escapes runtime_dir: {rel_key} -> {target}"
                )
        resolved = candidate.resolve()
        if not resolved.is_relative_to(rt_resolved):
            raise ValueError(f"Runtime file path escapes runtime_dir: {rel_key}")
        if not resolved.is_file():
            raise FileNotFoundError(
                f"Runtime directory {rt_resolved} is missing required file {rel_key}"
            )
        actual_sha = sha256_file(resolved)
        lf_sha = _lf_normalized_sha256(resolved)
        exact_match = actual_sha == expected_sha
        lf_match = lf_sha == expected_sha
        if not exact_match and not (allow_lf_normalized_hash and lf_match):
            raise RuntimeError(
                f"Runtime hash mismatch for {canon_exp} ({profile_name}) at {rel_key}: "
                f"expected SHA256={expected_sha}, got exact={actual_sha}, lf_normalized={lf_sha}. "
                "Refusing to mix incompatible common module versions (A_reference vs BC_DE_F_runtime)."
            )
        verified_files[rel_key] = {
            "path": str(resolved),
            "sha256": actual_sha,
            "lf_sha256": lf_sha,
            "expected_sha256": expected_sha,
            "exact_match": exact_match,
            "lf_normalized_match": lf_match,
        }

    return {
        "experiment": canon_exp,
        "runtime_profile": profile_name,
        "runtime_dir": str(rt_resolved),
        "verified": True,
        "files": verified_files,
    }


def _collect_environment_versions() -> dict[str, str]:
    versions: dict[str, str] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for pkg in (
        "torch",
        "numpy",
        "Pillow",
        "matplotlib",
        "mmsegmentation",
        "mmengine",
        "mmcv",
        "mmcv-lite",
        "torch-xla",
    ):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not installed"
    return versions


def _assert_all_tensors_finite(torch_mod, state_dict: Mapping[str, Any], label: str) -> None:
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise ValueError(f"{label} must be a non-empty state_dict mapping")
    for key, val in state_dict.items():
        if not torch_mod.is_tensor(val):
            raise ValueError(f"{label}[{key!r}] is not a torch.Tensor")
        if torch_mod.is_floating_point(val) or torch_mod.is_complex(val):
            if not torch_mod.isfinite(val).all().item():
                raise ValueError(f"{label}[{key!r}] contains non-finite values (NaN or Inf)")


def _assert_state_dicts_equal(
    torch_mod,
    sd1: Mapping[str, Any],
    sd2: Mapping[str, Any],
    label1: str,
    label2: str,
) -> None:
    if set(sd1.keys()) != set(sd2.keys()):
        raise ValueError(f"Key mismatch between {label1} and {label2}")
    for k in sd1:
        t1, t2 = sd1[k], sd2[k]
        if t1.shape != t2.shape or t1.dtype != t2.dtype:
            raise ValueError(f"Shape/dtype mismatch at {k!r} between {label1} and {label2}")
        if not torch_mod.equal(t1.cpu(), t2.cpu()):
            raise ValueError(f"Tensor value mismatch at {k!r} between {label1} and {label2}")


def load_trusted_checkpoint(
    ckpt_path: str | Path,
    experiment: str,
    expected_seed: int | None = None,
    expected_base_channels: int | None = None,
    allow_diagnostic: bool = False,
) -> dict[str, Any]:
    """Load a locally trusted checkpoint strictly with `weights_only=True` on CPU."""
    torch = _require_torch()
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Explicit checkpoint file not found (no fallback permitted): {path}")
    resolved = path.resolve()
    ckpt_sha256 = sha256_file(resolved)

    sig = inspect.signature(torch.load)
    if "weights_only" not in sig.parameters:
        raise RuntimeError(
            "Installed torch.load does not support weights_only=True; "
            "refusing unsafe pickle checkpoint deserialization."
        )

    # Never automatically retry with weights_only=False on failure.
    ckpt = torch.load(resolved, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, Mapping) or "state_dict" not in ckpt:
        raise ValueError(
            f"Checkpoint at {resolved} must be a dict containing canonical 'state_dict'"
        )
    if "encoder_state_dict" in ckpt and "teacher_state_dict" not in ckpt and "optimizer" not in ckpt:
        raise ValueError(
            f"Checkpoint at {resolved} appears to be a SimCLR encoder-only export, not a segmentation model."
        )

    state_dict = ckpt["state_dict"]
    _assert_all_tensors_finite(torch, state_dict, f"{resolved.name}.state_dict")

    cfg = ckpt.get("config") if isinstance(ckpt.get("config"), Mapping) else {}
    selected_model = ckpt.get("selected_model")

    if experiment in {"B", "B-continued", "D", "F"}:
        if selected_model is not None and str(selected_model).lower() != "teacher":
            raise ValueError(
                f"Experiment {experiment} requires selected_model='teacher', got {selected_model!r}"
            )
        if "teacher_state_dict" in ckpt:
            _assert_all_tensors_finite(torch, ckpt["teacher_state_dict"], f"{resolved.name}.teacher_state_dict")
            _assert_state_dicts_equal(
                torch,
                state_dict,
                ckpt["teacher_state_dict"],
                f"{resolved.name}.state_dict",
                f"{resolved.name}.teacher_state_dict",
            )
        selected_branch = "teacher"
    else:
        selected_branch = str(selected_model).lower() if selected_model else "single"

    if expected_seed is not None and cfg.get("seed") is not None and cfg.get("seed") != expected_seed:
        raise ValueError(
            f"Checkpoint seed ({cfg.get('seed')!r}) does not match expected seed ({expected_seed!r})"
        )
    if (
        expected_base_channels is not None
        and cfg.get("base_channels") is not None
        and cfg.get("base_channels") != expected_base_channels
    ):
        raise ValueError(
            f"Checkpoint base_channels ({cfg.get('base_channels')!r}) does not match "
            f"expected base_channels ({expected_base_channels!r})"
        )

    if (cfg.get("smoke_test") or cfg.get("overfit_test")) and not allow_diagnostic:
        raise ValueError(
            f"Checkpoint {resolved} came from a diagnostic (smoke/overfit) run; "
            "pass --allow_diagnostic explicitly if diagnostic evaluation is intended."
        )

    return {
        "path": str(resolved),
        "sha256": ckpt_sha256,
        "checkpoint": ckpt,
        "config": dict(cfg),
        "selected_model": selected_branch,
        "best_iou": ckpt.get("best_iou"),
        "iter": ckpt.get("iter"),
    }


def validate_and_load_eval_manifest(
    dataset_root: str | Path,
    dataset_kind: str,
    split: str,
) -> dict[str, Any]:
    """Strictly validate split.csv, path/symlink safety, and mask completeness/encoding."""
    if dataset_kind not in {"nc", "vegas"}:
        raise ValueError(f"Unsupported dataset_kind: {dataset_kind!r}")
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported split for evaluation: {split!r}")

    root = Path(dataset_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root directory does not exist: {root}")

    split_csv = root / "split.csv"
    if not split_csv.is_file():
        raise FileNotFoundError(
            f"Required geographic manifest split.csv not found in {root}"
        )
    split_csv_sha256 = sha256_file(split_csv)

    with split_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if not rows:
        raise ValueError(f"Empty geographic manifest: {split_csv}")

    city_map = {"train": "raleigh", "val": "durham", "test": "charlotte"}
    seen_chips: set[str] = set()
    declared_pairs: set[tuple[str, str]] = set()
    block_to_split: dict[str, str] = {}
    target_rows: list[dict[str, str]] = []

    for row in rows:
        sp = (row.get("split") or "").strip()
        chip = (row.get("chip") or "").strip()
        city = (row.get("city") or "").strip().lower()
        block = (row.get("block") or "").strip()

        if sp not in city_map:
            raise ValueError(f"Invalid split {sp!r} in {split_csv}: {row}")
        if not chip or Path(chip).name != chip:
            raise ValueError(f"Invalid chip filename {chip!r} in {split_csv}: {row}")
        if chip in seen_chips:
            raise ValueError(f"Duplicate chip {chip!r} in {split_csv}")
        seen_chips.add(chip)

        _resolve_inside_no_symlink_escape(root, f"images/{sp}/{chip}", f"images/{sp}")
        declared_pairs.add((sp, chip))

        if dataset_kind == "nc" and city != city_map[sp]:
            raise ValueError(
                f"NC city/split mismatch in {split_csv}: split={sp!r}, city={city!r}, chip={chip!r}"
            )
        if block:
            if block in block_to_split and block_to_split[block] != sp:
                raise ValueError(
                    f"Geographic block {block!r} occurs in multiple splits: "
                    f"{block_to_split[block]!r} and {sp!r}"
                )
            block_to_split[block] = sp

        if sp == split:
            target_rows.append(
                {
                    "chip": chip,
                    "split": sp,
                    "city": city,
                    "block": block,
                }
            )

    actual_pairs = {
        (s, p.name)
        for s in city_map
        if (root / "images" / s).is_dir()
        for p in (root / "images" / s).glob("*.png")
    }
    if declared_pairs != actual_pairs:
        missing_disk = sorted(declared_pairs - actual_pairs)
        extra_disk = sorted(actual_pairs - declared_pairs)
        raise ValueError(
            f"split.csv and on-disk images disagree in {root}: "
            f"missing_on_disk={missing_disk[:5]}, extra_on_disk={extra_disk[:5]}"
        )

    if not target_rows:
        raise ValueError(f"No manifest rows found for split={split!r} in {split_csv}")

    target_rows.sort(key=lambda r: r["chip"])

    Image = _require_pil()
    np = _require_numpy()

    mmseg_dir = root / "masks_mmseg" / split
    raw_dir = root / "masks" / split
    mmseg_flags = [(mmseg_dir / r["chip"]).is_file() for r in target_rows]

    if any(mmseg_flags) and not all(mmseg_flags):
        missing_masks = [
            r["chip"] for r, flag in zip(target_rows, mmseg_flags) if not flag
        ]
        raise ValueError(
            f"Partial converted masks detected in {mmseg_dir} "
            f"(missing {len(missing_masks)} of {len(target_rows)}: {missing_masks[:5]}). "
            "Silently scoring a subset or treating partial masks as unlabeled is prohibited."
        )

    samples: list[dict[str, Any]] = []
    manifest_entries: list[str] = []
    reference_masks_available = all(mmseg_flags)

    if not reference_masks_available:
        if raw_dir.exists():
            raw_present = any((raw_dir / r["chip"]).is_file() for r in target_rows)
            raw_any = any(raw_dir.iterdir()) if raw_dir.is_dir() else False
            if raw_present or raw_any:
                raise ValueError(
                    f"Raw masks exist in {raw_dir} while {mmseg_dir} is missing. "
                    "Raw 0/255 masks are a conversion error, not missing labels; "
                    "convert masks to 0/1 masks_mmseg first."
                )

    for idx, r in enumerate(target_rows):
        chip = r["chip"]
        img_path = _resolve_inside_no_symlink_escape(
            root, f"images/{split}/{chip}", f"images/{split}"
        )
        manifest_entries.append(f"images/{split}/{chip}:{img_path.stat().st_size}")

        with Image.open(img_path) as im:
            img_size = (int(im.width), int(im.height))

        mask_path: Path | None = None
        if reference_masks_available:
            mask_path = _resolve_inside_no_symlink_escape(
                root, f"masks_mmseg/{split}/{chip}", f"masks_mmseg/{split}"
            )
            with Image.open(mask_path) as m_im:
                if (int(m_im.width), int(m_im.height)) != img_size:
                    raise ValueError(
                        f"Image/mask size mismatch for {chip}: "
                        f"image={img_size}, mask={(int(m_im.width), int(m_im.height))}"
                    )
                arr = np.asarray(m_im)
                unique_vals = set(int(v) for v in np.unique(arr))
                if arr.ndim != 2 or not unique_vals.issubset({0, 1}):
                    raise ValueError(
                        f"Invalid mask pixel values in {mask_path}: observed {sorted(unique_vals)}, "
                        "expected preconverted 0/1 binary masks (raw 0/255 or other labels rejected)."
                    )

        samples.append(
            {
                "index": idx,
                "chip": chip,
                "name": Path(chip).stem,
                "block_id": r["block"] if r["block"] else None,
                "block_source": "manifest_split_csv" if r["block"] else "missing",
                "city": r["city"] or None,
                "image_path": str(img_path),
                "mask_path": str(mask_path) if mask_path is not None else None,
                "width": img_size[0],
                "height": img_size[1],
            }
        )

    manifest_sha256 = sha256_text("\n".join(manifest_entries))
    cohort_name = (
        {
            "train": "nc_raleigh",
            "val": "nc_durham",
            "test": "nc_charlotte",
        }[split]
        if dataset_kind == "nc"
        else f"vegas_{split}"
    )

    return {
        "dataset_kind": dataset_kind,
        "dataset_root": str(root.resolve()),
        "split": split,
        "cohort_name": cohort_name,
        "split_csv_path": str(split_csv.resolve()),
        "split_csv_sha256": split_csv_sha256,
        "fieldnames": fieldnames,
        "manifest_sha256": manifest_sha256,
        "image_count": len(samples),
        "reference_masks_available": reference_masks_available,
        "has_manifest_blocks": all(s["block_id"] is not None for s in samples),
        "samples": samples,
    }


def _preprocess_rgb_image(image_path: str | Path) -> Any:
    """Apply exact RGB normalization matching common/datasets_and_eval.py."""
    Image = _require_pil()
    np = _require_numpy()
    torch = _require_torch()

    with Image.open(image_path) as im:
        rgb = np.array(im.convert("RGB"), copy=True)

    mean = torch.tensor(IMAGENET_MEAN_RGB, dtype=torch.float32)[:, None, None]
    std = torch.tensor(IMAGENET_STD_RGB, dtype=torch.float32)[:, None, None]
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    return (tensor - mean) / std


def _load_mask_array(mask_path: str | Path) -> Any:
    Image = _require_pil()
    np = _require_numpy()
    with Image.open(mask_path) as m_im:
        return np.array(m_im, dtype=np.int64, copy=True)


def predict_full_image_tiled(
    model: Any,
    image_tensor: Any,
    device: Any,
    tile_size: int = 512,
    stride: int | None = None,
    mark_step_fn: Callable[[], None] | None = None,
) -> Any:
    """Fixed-size full-image sliding-window inference with overlap probability averaging."""
    torch = _require_torch()
    F = torch.nn.functional

    resolved_stride = stride if stride is not None else (tile_size // 2)
    if tile_size < 16 or not (0 < resolved_stride <= tile_size):
        raise ValueError(f"Invalid tile_size={tile_size} / stride={resolved_stride}")

    _, h, w = image_tensor.shape
    ph, pw = max(h, tile_size), max(w, tile_size)
    padded = F.pad(image_tensor, (0, pw - w, 0, ph - h))

    def positions(length: int) -> list[int]:
        return sorted(set(list(range(0, length - tile_size + 1, resolved_stride)) + [length - tile_size]))

    probs = torch.zeros(ph, pw, dtype=torch.float32)
    counts = torch.zeros(ph, pw, dtype=torch.float32)

    with torch.no_grad():
        for y in positions(ph):
            for x in positions(pw):
                tile = padded[:, y : y + tile_size, x : x + tile_size].unsqueeze(0).to(device)
                logits = model(tile)
                if tuple(logits.shape) != (1, 2, tile_size, tile_size):
                    raise ValueError(
                        f"Expected two-class tile logits (1, 2, {tile_size}, {tile_size}), "
                        f"got {tuple(logits.shape)}"
                    )
                prob = logits.softmax(dim=1)[0, 1]
                if mark_step_fn is not None:
                    mark_step_fn()
                probs[y : y + tile_size, x : x + tile_size] += prob.detach().float().cpu()
                counts[y : y + tile_size, x : x + tile_size] += 1.0

    return (probs / counts)[:h, :w].numpy()


def _save_five_panel_visual(
    image_tensor: Any,
    mask_arr: Any | None,
    prob_arr: Any,
    threshold: float,
    out_path: Path,
) -> dict[str, Any]:
    """Save 5-panel visualization matching common/datasets_and_eval.py layout."""
    np = _require_numpy()
    torch = _require_torch()
    plt = _require_matplotlib_pyplot()

    mean = torch.tensor(IMAGENET_MEAN_RGB, dtype=torch.float32)[:, None, None]
    std = torch.tensor(IMAGENET_STD_RGB, dtype=torch.float32)[:, None, None]
    rgb = (image_tensor.cpu() * std + mean).clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    pred = prob_arr >= threshold

    overlay = rgb.copy()
    overlay[pred] = 0.6 * overlay[pred] + 0.4 * np.array([1.0, 0.0, 0.0])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    axes[0].imshow(rgb)
    if mask_arr is None:
        axes[1].text(0.5, 0.5, "No reference", ha="center", va="center")
        axes[1].set_xlim(0, 1)
        axes[1].set_ylim(0, 1)
    else:
        axes[1].imshow(np.ma.masked_equal(mask_arr, 255), vmin=0, vmax=1, cmap="gray")
    axes[2].imshow(pred, vmin=0, vmax=1, cmap="gray")
    axes[3].imshow(overlay)
    axes[4].imshow(prob_arr, vmin=0.0, vmax=1.0, cmap="viridis")

    for ax, title in zip(
        axes,
        ["Image", "Reference", "Prediction", "Overlay", "Building probability"],
    ):
        ax.set_title(title)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    return {
        "path": str(out_path.resolve()),
        "sha256": sha256_file(out_path),
    }


def _evaluate_loaded_model(
    model: Any,
    device: Any,
    manifest: Mapping[str, Any],
    out_dir: Path,
    experiment: str,
    seed: int | None,
    protocol: str,
    run_id: str,
    tile_size: int,
    stride: int,
    threshold: float,
    num_vis_samples: int,
    fixed_sample_ids: Sequence[str] | None,
    predict_fn: Callable[..., Any] | None = None,
    mark_step_fn: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Run frozen tiled inference across all manifest chips and compute auditable outputs."""
    np = _require_numpy()
    model.eval()

    samples = manifest["samples"]
    ref_avail = bool(manifest["reference_masks_available"])
    cohort_name = manifest["cohort_name"]

    rep_sel = deterministic_representative_selection(
        chip_names=[s["chip"] for s in samples],
        num_samples=num_vis_samples,
        fixed_ids=fixed_sample_ids,
    )
    rep_id_set = set(rep_sel["selected_ids"])
    rep_order = {name: i for i, name in enumerate(rep_sel["selected_ids"])}

    vis_dir = out_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)
    rep_visuals: list[dict[str, Any]] = []

    per_chip_records: list[dict[str, Any]] = []
    tot_tp, tot_fp, tot_fn, tot_tn = 0, 0, 0, 0

    predictor = predict_fn or predict_full_image_tiled

    for s in samples:
        image_tensor = _preprocess_rgb_image(s["image_path"])
        if predict_fn is not None:
            prob = predictor(model, image_tensor, device, tile_size=tile_size, stride=stride)
        else:
            prob = predictor(
                model,
                image_tensor,
                device,
                tile_size=tile_size,
                stride=stride,
                mark_step_fn=mark_step_fn,
            )

        prob_arr = np.asarray(prob, dtype=np.float32)
        if prob_arr.shape != (s["height"], s["width"]):
            raise ValueError(
                f"Predicted probability map shape {prob_arr.shape} does not match "
                f"image dimensions {(s['height'], s['width'])} for {s['chip']}"
            )
        if not np.isfinite(prob_arr).all():
            raise FloatingPointError(
                f"Non-finite probability values predicted for chip {s['chip']}"
            )

        mask_arr: Any | None = None
        if ref_avail and s["mask_path"] is not None:
            mask_arr = _load_mask_array(s["mask_path"])
            valid = mask_arr != 255
            gt = mask_arr[valid]
            pred = prob_arr[valid] >= threshold
            tp = int(np.sum((gt == 1) & pred))
            fp = int(np.sum((gt == 0) & pred))
            fn = int(np.sum((gt == 1) & ~pred))
            tn = int(np.sum((gt == 0) & ~pred))
            tot_tp += tp
            tot_fp += fp
            tot_fn += fn
            tot_tn += tn

            chip_metrics = compute_pooled_metrics_from_counts(
                tp, fp, fn, tn, zero_denom_policy="return_zero"
            )
            per_chip_records.append(
                {
                    "run_id": run_id,
                    "experiment": experiment,
                    "seed": seed,
                    "protocol": protocol,
                    "dataset_cohort": cohort_name,
                    "chip_index": s["index"],
                    "name": s["name"],
                    "chip": s["chip"],
                    "block_id": s["block_id"] or "",
                    "block_source": s["block_source"],
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "tn": tn,
                    "gt_building_pixels": tp + fn,
                    "pred_building_pixels": tp + fp,
                    "reported_building_iou": chip_metrics["building_iou"],
                    "recomputed_building_iou_zero_denom": chip_metrics["building_iou"],
                    "reported_building_dice": chip_metrics["building_dice"],
                    "recomputed_building_dice_zero_denom": chip_metrics["building_dice"],
                    "recomputed_building_precision": chip_metrics["building_precision"],
                    "recomputed_building_recall": chip_metrics["building_recall"],
                    "source_per_chip_zero_denom_policy": "return_zero",
                }
            )

        if s["name"] in rep_id_set:
            vis_idx = rep_order[s["name"]]
            vis_path = vis_dir / f"{vis_idx:03d}_{s['name']}.png"
            vis_info = _save_five_panel_visual(
                image_tensor=image_tensor,
                mask_arr=mask_arr,
                prob_arr=prob_arr,
                threshold=threshold,
                out_path=vis_path,
            )
            rep_visuals.append(
                {
                    "sample_order": vis_idx,
                    "chip": s["chip"],
                    "name": s["name"],
                    "reference_mask_included": mask_arr is not None,
                    **vis_info,
                }
            )

    rep_visuals.sort(key=lambda v: v["sample_order"])

    pooled_metrics: dict[str, Any] | None = None
    consistency: dict[str, Any] | None = None
    if ref_avail:
        if (tot_tp + tot_fp + tot_fn + tot_tn) == 0:
            raise ValueError("Evaluation completed with zero valid pixels across all chips")
        pooled_metrics = compute_pooled_metrics_from_counts(
            tot_tp, tot_fp, tot_fn, tot_tn, zero_denom_policy="return_zero"
        )
        pooled_metrics["samples"] = len(samples)
        consistency = check_metric_consistency(
            pooled_metrics, zero_denom_policy="return_zero"
        )
        if not consistency.get("consistent"):
            raise RuntimeError(
                f"Internal pooled metric consistency check failed: {consistency}"
            )

    return {
        "metrics": pooled_metrics,
        "metric_consistency": consistency,
        "per_chip_records": per_chip_records,
        "representative_selection": rep_sel,
        "representative_visualizations": rep_visuals,
    }


def _execute_in_isolated_namespace(
    runtime_info: Mapping[str, Any] | None,
    ckpt_path: Path,
    experiment: str,
    seed: int | None,
    base_channels: int,
    device_name: str,
    manifest: Mapping[str, Any],
    out_dir: Path,
    protocol: str,
    run_id: str,
    tile_size: int,
    stride: int,
    threshold: float,
    num_vis_samples: int,
    fixed_sample_ids: Sequence[str] | None,
    allow_diagnostic: bool,
    model_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Load checkpoint and execute evaluation in an isolated common-module namespace."""
    torch = _require_torch()
    ckpt_info = load_trusted_checkpoint(
        ckpt_path=ckpt_path,
        experiment=experiment,
        expected_seed=seed,
        expected_base_channels=base_channels,
        allow_diagnostic=allow_diagnostic,
    )
    resolved_base_ch = int(
        ckpt_info["config"].get("base_channels") or base_channels
    )
    resolved_seed = seed if seed is not None else ckpt_info["config"].get("seed")

    if model_factory is not None:
        device = torch.device("cpu") if device_name == "cpu" else torch.device(device_name)
        model = model_factory(base_channels=resolved_base_ch)
        model.load_state_dict(ckpt_info["checkpoint"]["state_dict"], strict=True)
        model = model.to(device)
        eval_payload = _evaluate_loaded_model(
            model=model,
            device=device,
            manifest=manifest,
            out_dir=out_dir,
            experiment=experiment,
            seed=resolved_seed,
            protocol=protocol,
            run_id=run_id,
            tile_size=tile_size,
            stride=stride,
            threshold=threshold,
            num_vis_samples=num_vis_samples,
            fixed_sample_ids=fixed_sample_ids,
            predict_fn=None,
            mark_step_fn=None,
        )
        return {
            "checkpoint_info": {
                k: v for k, v in ckpt_info.items() if k != "checkpoint"
            },
            "resolved_seed": resolved_seed,
            "resolved_base_channels": resolved_base_ch,
            "environment_versions": _collect_environment_versions(),
            **eval_payload,
        }

    if runtime_info is None:
        raise ValueError("runtime_info is required when model_factory is not provided")

    rt_dir = runtime_info["runtime_dir"]
    saved_sys_path = list(sys.path)
    saved_common_mods = {
        name: mod
        for name, mod in sys.modules.items()
        if name == "common" or name.startswith("common.")
    }

    try:
        for name in list(saved_common_mods.keys()):
            sys.modules.pop(name, None)
        sys.path = [rt_dir] + [p for p in saved_sys_path if p != rt_dir]

        unet_mod = importlib.import_module("common.unet_model")
        eval_mod = importlib.import_module("common.datasets_and_eval")
        xla_mod = importlib.import_module("common.xla_compat")

        loaded_unet_path = str(Path(unet_mod.__file__).resolve())
        expected_unet_path = runtime_info["files"]["common/unet_model.py"]["path"]
        if loaded_unet_path != expected_unet_path:
            raise RuntimeError(
                f"Isolated runtime import collision: loaded {loaded_unet_path}, "
                f"expected {expected_unet_path}"
            )

        device = xla_mod.get_device(device_name)
        ckpt_cfg = ckpt_info.get("config") or {}
        if "common/v2_training.py" in (runtime_info.get("files") or {}):
            v2_mod = importlib.import_module("common.v2_training")
            loaded_v2_path = str(Path(v2_mod.__file__).resolve())
            expected_v2_path = runtime_info["files"]["common/v2_training.py"]["path"]
            if loaded_v2_path != expected_v2_path:
                raise RuntimeError(
                    f"Isolated runtime import collision: loaded {loaded_v2_path}, expected {expected_v2_path}"
                )
            # Normalization (BN / GroupNorm) follows the checkpoint's own run config.
            model = v2_mod.build_eval_unet_from_config(ckpt_cfg, resolved_base_ch)
        else:
            if str(ckpt_cfg.get("norm_type", "BN")) != "BN":
                raise RuntimeError(
                    f"Checkpoint uses norm_type={ckpt_cfg.get('norm_type')!r}; evaluate it with the v2 "
                    "runtime directory (experiments_A_to_F_complete_v2), which provides common/v2_training.py."
                )
            model = unet_mod.UNetWithFCNHead(base_channels=resolved_base_ch)
        model.load_state_dict(ckpt_info["checkpoint"]["state_dict"], strict=True)
        model = model.to(device)

        def _rt_predict(m, img, dev, tile_size=512, stride=None):
            return eval_mod.predict_full_image(
                m, img, dev, tile_size=tile_size, stride=stride
            )

        eval_payload = _evaluate_loaded_model(
            model=model,
            device=device,
            manifest=manifest,
            out_dir=out_dir,
            experiment=experiment,
            seed=resolved_seed,
            protocol=protocol,
            run_id=run_id,
            tile_size=tile_size,
            stride=stride,
            threshold=threshold,
            num_vis_samples=num_vis_samples,
            fixed_sample_ids=fixed_sample_ids,
            predict_fn=_rt_predict,
            mark_step_fn=getattr(xla_mod, "mark_step", None),
        )
        return {
            "checkpoint_info": {
                k: v for k, v in ckpt_info.items() if k != "checkpoint"
            },
            "resolved_seed": resolved_seed,
            "resolved_base_channels": resolved_base_ch,
            "environment_versions": _collect_environment_versions(),
            **eval_payload,
        }
    finally:
        for name in list(sys.modules.keys()):
            if name == "common" or name.startswith("common."):
                sys.modules.pop(name, None)
        sys.modules.update(saved_common_mods)
        sys.path = saved_sys_path


def _execute_in_isolated_subprocess(
    runtime_info: Mapping[str, Any],
    ckpt_path: Path,
    experiment: str,
    seed: int | None,
    base_channels: int,
    device_name: str,
    manifest: Mapping[str, Any],
    out_dir: Path,
    protocol: str,
    run_id: str,
    tile_size: int,
    stride: int,
    threshold: float,
    num_vis_samples: int,
    fixed_sample_ids: Sequence[str] | None,
    allow_diagnostic: bool,
) -> dict[str, Any]:
    """Spawn a clean subprocess with PYTHONPATH anchored to the verified runtime_dir."""
    pkg_dir = str(Path(__file__).resolve().parent)
    rt_dir = str(runtime_info["runtime_dir"])

    with tempfile.TemporaryDirectory(prefix="eval_iso_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        spec_path = tmp_path / "worker_spec.json"
        res_path = tmp_path / "worker_result.json"

        spec = {
            "runtime_info": runtime_info,
            "ckpt_path": str(ckpt_path.resolve()),
            "experiment": experiment,
            "seed": seed,
            "base_channels": base_channels,
            "device_name": device_name,
            "manifest": manifest,
            "out_dir": str(out_dir.resolve()),
            "protocol": protocol,
            "run_id": run_id,
            "tile_size": tile_size,
            "stride": stride,
            "threshold": threshold,
            "num_vis_samples": num_vis_samples,
            "fixed_sample_ids": list(fixed_sample_ids) if fixed_sample_ids else None,
            "allow_diagnostic": allow_diagnostic,
            "result_path": str(res_path),
        }
        spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([rt_dir, pkg_dir])

        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_worker_spec",
            str(spec_path),
        ]
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Isolated evaluation subprocess failed (exit={proc.returncode}).\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        if not res_path.is_file():
            raise RuntimeError(
                f"Isolated evaluation subprocess did not produce result file {res_path}.\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return json.loads(res_path.read_text(encoding="utf-8"))


def _prepare_eval_output_dir(output_dir: str | Path, overwrite: bool) -> Path:
    out = Path(output_dir)
    if out.exists():
        if not out.is_dir():
            raise NotADirectoryError(f"Output path exists and is not a directory: {out}")
        existing = [name for name in EVAL_OUTPUT_ARTIFACTS if (out / name).exists()]
        if existing and not overwrite:
            raise FileExistsError(
                f"Existing evaluation artifact(s) in {out}: {existing}. "
                "Specify a new --output_dir or pass --overwrite_analysis explicitly."
            )
    return ensure_output_dir(out, overwrite=overwrite) if (out.exists() and list(out.iterdir()) and not overwrite) else _ensure_dir_ready(out)


def _ensure_dir_ready(out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    return out


def _write_per_chip_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(PER_CHIP_CSV_FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in PER_CHIP_CSV_FIELDS})


def evaluate_checkpoint(
    experiment: str,
    checkpoint_path: str | Path,
    dataset_root: str | Path,
    output_dir: str | Path,
    cfg: Mapping[str, Any] | None = None,
    runtime_dir: str | Path | None = None,
    dataset_kind: str = "nc",
    split: str = "test",
    seed: int | None = None,
    base_channels: int | None = None,
    device: str = "cpu",
    tile_size: int | None = None,
    stride: int | None = None,
    threshold: float | None = None,
    num_vis_samples: int | None = None,
    isolation: str = "subprocess",
    overwrite_analysis: bool = False,
    allow_diagnostic: bool = False,
    allow_lf_normalized_hash: bool = False,
    model_factory: Callable[..., Any] | None = None,
    runtime_profile: str | None = None,
) -> dict[str, Any]:
    """Run frozen-model evaluation with runtime isolation, strict checks, and per-chip export."""
    conf = cfg or load_config()
    canon_exp = canonicalize_experiment_name(experiment, cfg=conf)
    if canon_exp is None:
        raise ValueError(f"Unsupported experiment identifier: {experiment!r}")

    exp_spec = conf["experiment_mappings"][canon_exp]
    frozen_cfg = conf["frozen_inference"]
    qual_cfg = conf["qualitative"]

    resolved_tile_size = int(
        tile_size if tile_size is not None else frozen_cfg.get("tile_size", 512)
    )
    resolved_stride = int(
        stride
        if stride is not None
        else (frozen_cfg.get("stride") or (resolved_tile_size // 2))
    )
    resolved_threshold = float(
        threshold if threshold is not None else frozen_cfg.get("probability_threshold", 0.5)
    )
    resolved_base_ch = int(
        base_channels
        if base_channels is not None
        else conf["expected_protocol"]["formal_budget"].get("base_channels", 64)
    )
    resolved_num_vis = int(
        num_vis_samples
        if num_vis_samples is not None
        else qual_cfg.get("num_representative_samples", 5)
    )
    fixed_ids = qual_cfg.get("fixed_sample_ids") or None

    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found (no arbitrary fallback allowed): {ckpt_path}"
        )

    runtime_info: dict[str, Any] | None = None
    if model_factory is None:
        rt_dir = runtime_dir or conf["runtime_isolation"]["runtime_dirs"].get(canon_exp)
        runtime_info = verify_runtime_directory(
            experiment=canon_exp,
            runtime_dir=rt_dir,
            cfg=conf,
            allow_lf_normalized_hash=allow_lf_normalized_hash,
            runtime_profile=runtime_profile,
        )

    manifest = validate_and_load_eval_manifest(
        dataset_root=dataset_root,
        dataset_kind=dataset_kind,
        split=split,
    )

    out_dir = _prepare_eval_output_dir(output_dir=output_dir, overwrite=overwrite_analysis)
    protocol = exp_spec["expected_protocol"]
    run_id = sha256_text(
        f"{canon_exp}:{ckpt_path.resolve()}:{manifest['manifest_sha256']}"
    )[:16]

    if model_factory is not None or isolation == "namespace":
        exec_res = _execute_in_isolated_namespace(
            runtime_info=runtime_info,
            ckpt_path=ckpt_path,
            experiment=canon_exp,
            seed=seed,
            base_channels=resolved_base_ch,
            device_name=device,
            manifest=manifest,
            out_dir=out_dir,
            protocol=protocol,
            run_id=run_id,
            tile_size=resolved_tile_size,
            stride=resolved_stride,
            threshold=resolved_threshold,
            num_vis_samples=resolved_num_vis,
            fixed_sample_ids=fixed_ids,
            allow_diagnostic=allow_diagnostic,
            model_factory=model_factory,
        )
    elif isolation == "subprocess":
        assert runtime_info is not None
        exec_res = _execute_in_isolated_subprocess(
            runtime_info=runtime_info,
            ckpt_path=ckpt_path,
            experiment=canon_exp,
            seed=seed,
            base_channels=resolved_base_ch,
            device_name=device,
            manifest=manifest,
            out_dir=out_dir,
            protocol=protocol,
            run_id=run_id,
            tile_size=resolved_tile_size,
            stride=resolved_stride,
            threshold=resolved_threshold,
            num_vis_samples=resolved_num_vis,
            fixed_sample_ids=fixed_ids,
            allow_diagnostic=allow_diagnostic,
        )
    else:
        raise ValueError(f"Unsupported isolation mode: {isolation!r}")

    per_chip_records = exec_res["per_chip_records"]
    per_chip_csv_path: Path | None = None
    if per_chip_records:
        per_chip_csv_path = out_dir / "per_chip_counts.csv"
        _write_per_chip_csv(per_chip_csv_path, per_chip_records)

    ckpt_meta = exec_res["checkpoint_info"]
    eval_result: dict[str, Any] = {
        "schema_version": conf["schema_version"],
        "generated_at_utc": _utc_now_iso(),
        "evaluation_mode": "explicit_frozen_inference_cli",
        "run_id": run_id,
        "experiment": canon_exp,
        "seed": exec_res["resolved_seed"],
        "protocol": protocol,
        "selected_model": ckpt_meta["selected_model"],
        "checkpoint": {
            "path": ckpt_meta["path"],
            "sha256": ckpt_meta["sha256"],
            "iter": ckpt_meta.get("iter"),
            "best_iou": ckpt_meta.get("best_iou"),
            "weights_only_load": True,
            "strict_state_dict_load": True,
        },
        "runtime_isolation": {
            "mode": "custom_test_factory" if model_factory is not None else isolation,
            "verified_runtime": runtime_info,
        },
        "dataset": {
            "dataset_kind": manifest["dataset_kind"],
            "dataset_root": manifest["dataset_root"],
            "split": manifest["split"],
            "cohort_name": manifest["cohort_name"],
            "split_csv_path": manifest["split_csv_path"],
            "split_csv_sha256": manifest["split_csv_sha256"],
            "manifest_sha256": manifest["manifest_sha256"],
            "image_count": manifest["image_count"],
            "reference_masks_available": manifest["reference_masks_available"],
            "has_manifest_blocks": manifest["has_manifest_blocks"],
        },
        "inference_settings": {
            "tile_size": resolved_tile_size,
            "stride": resolved_stride,
            "probability_threshold": resolved_threshold,
            "batch_size": 1,
            "full_image_sliding_window": True,
            "normalization": {
                "mean_rgb": list(IMAGENET_MEAN_RGB),
                "std_rgb": list(IMAGENET_STD_RGB),
            },
            "ignore_index": 255,
            "zero_denominator_policy": "return_zero",
            "base_channels": exec_res["resolved_base_channels"],
        },
        "metrics": exec_res["metrics"],
        "metric_consistency": exec_res["metric_consistency"],
        "per_chip_csv": str(per_chip_csv_path.resolve()) if per_chip_csv_path else None,
        "per_chip": per_chip_records if per_chip_records else None,
        "representative_selection": exec_res["representative_selection"],
        "representative_visualizations": exec_res["representative_visualizations"],
        "status": (
            "Quantitative full-image tiled evaluation and 5-panel visualizations completed"
            if manifest["reference_masks_available"]
            else "No reference masks on disk; qualitative 5-panel visualizations only (metrics=null)"
        ),
        "environment_versions": exec_res["environment_versions"],
        "disclosures": build_mandatory_disclosures(),
    }

    out_json = out_dir / "evaluation_results.json"
    out_json.write_text(json.dumps(eval_result, indent=2), encoding="utf-8")
    return eval_result


def _run_worker_spec(spec_path: str | Path) -> None:
    """Internal worker entry executed inside an isolated subprocess."""
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    result = _execute_in_isolated_namespace(
        runtime_info=spec["runtime_info"],
        ckpt_path=Path(spec["ckpt_path"]),
        experiment=spec["experiment"],
        seed=spec["seed"],
        base_channels=int(spec["base_channels"]),
        device_name=spec["device_name"],
        manifest=spec["manifest"],
        out_dir=Path(spec["out_dir"]),
        protocol=spec["protocol"],
        run_id=spec["run_id"],
        tile_size=int(spec["tile_size"]),
        stride=int(spec["stride"]),
        threshold=float(spec["threshold"]),
        num_vis_samples=int(spec["num_vis_samples"]),
        fixed_sample_ids=spec.get("fixed_sample_ids"),
        allow_diagnostic=bool(spec.get("allow_diagnostic", False)),
        model_factory=None,
    )
    Path(spec["result_path"]).write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Optional standalone frozen-model checkpoint evaluator with strict "
            "runtime isolation, weights_only=True loading, and tiled full-image inference."
        )
    )
    p.add_argument("--_worker_spec", default=None, help=argparse.SUPPRESS)
    p.add_argument("--config", default=None, help="Path to analysis_config JSON")
    p.add_argument(
        "--experiment",
        default=None,
        help="Experiment identifier (A, B, B-continued, C, D, E, F)",
    )
    p.add_argument(
        "--checkpoint",
        default=None,
        help="Path to trusted segmentation checkpoint (.pth) to evaluate",
    )
    p.add_argument(
        "--runtime_dir",
        default=None,
        help="Explicit compatible runtime directory containing verified common/*.py",
    )
    p.add_argument(
        "--runtime_profile",
        default=None,
        help=(
            "Hash profile to verify the runtime_dir against (A_reference, BC_DE_F_runtime, v2_runtime). "
            "Default: v2_runtime when runtime_dir contains common/v2_training.py, else the experiment's profile."
        ),
    )
    p.add_argument(
        "--dataset_root",
        default=None,
        help="Dataset root directory (defaults to config nc_root or vegas_root)",
    )
    p.add_argument(
        "--dataset_kind",
        choices=["nc", "vegas"],
        default="nc",
        help="Dataset manifest layout (default: nc)",
    )
    p.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="test",
        help="Dataset split to evaluate (default: test)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional expected seed to verify against checkpoint metadata",
    )
    p.add_argument(
        "--base_channels",
        type=int,
        default=None,
        help="Expected UNet base_channels (default from config: 64)",
    )
    p.add_argument(
        "--device",
        choices=["cpu", "cuda", "tpu"],
        default="cpu",
        help="Inference device backend (default: cpu)",
    )
    p.add_argument(
        "--tile_size",
        type=int,
        default=None,
        help="Sliding-window tile size (default from frozen_inference config: 512)",
    )
    p.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Sliding-window stride (default from frozen_inference config: 256)",
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Building probability threshold (default: 0.5)",
    )
    p.add_argument(
        "--num_vis_samples",
        type=int,
        default=None,
        help="Number of deterministic representative 5-panel visualizations to save",
    )
    p.add_argument(
        "--isolation",
        choices=["subprocess", "namespace"],
        default="subprocess",
        help="Runtime isolation mechanism (default: subprocess)",
    )
    p.add_argument(
        "--output_dir",
        default=None,
        help="New directory for evaluation outputs (never overwrites training dirs)",
    )
    p.add_argument(
        "--overwrite_analysis",
        action="store_true",
        help="Allow replacing existing evaluation outputs in --output_dir",
    )
    p.add_argument(
        "--allow_diagnostic",
        action="store_true",
        help="Explicitly allow evaluating a smoke/overfit diagnostic checkpoint",
    )
    p.add_argument(
        "--allow_lf_normalized_hash",
        action="store_true",
        help="Allow LF-normalized SHA256 match for common/*.py across CRLF/LF checkouts",
    )
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any] | None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args._worker_spec is not None:
        _run_worker_spec(args._worker_spec)
        return None

    if not args.experiment or not args.checkpoint:
        parser.error("--experiment and --checkpoint are required unless running internal worker mode")

    cfg = load_config(args.config)
    ds_root = args.dataset_root
    if ds_root is None:
        ds_root = (
            cfg["paths"]["nc_root"]
            if args.dataset_kind == "nc"
            else cfg["paths"]["vegas_root"]
        )
    out_dir = args.output_dir or str(Path(cfg["paths"]["output_dir"]) / "evaluation_output")

    res = evaluate_checkpoint(
        experiment=args.experiment,
        checkpoint_path=args.checkpoint,
        dataset_root=ds_root,
        output_dir=out_dir,
        cfg=cfg,
        runtime_dir=args.runtime_dir,
        dataset_kind=args.dataset_kind,
        split=args.split,
        seed=args.seed,
        base_channels=args.base_channels,
        device=args.device,
        tile_size=args.tile_size,
        stride=args.stride,
        threshold=args.threshold,
        num_vis_samples=args.num_vis_samples,
        isolation=args.isolation,
        overwrite_analysis=args.overwrite_analysis,
        allow_diagnostic=args.allow_diagnostic,
        allow_lf_normalized_hash=args.allow_lf_normalized_hash,
        runtime_profile=args.runtime_profile,
    )
    iou_val = (res.get("metrics") or {}).get("building_iou")
    iou_str = f"{iou_val:.4f}" if isinstance(iou_val, float) else "null (visualizations only)"
    print(
        f"Evaluated Exp {res['experiment']} ({res['dataset']['cohort_name']}): "
        f"building_iou={iou_str}. Output: {out_dir}",
        flush=True,
    )
    return res


if __name__ == "__main__":
    main()
