"""Standalone optional CLI for frozen-checkpoint tiled inference and per-chip evaluation.

This module is strictly separate from collection, statistical aggregation, and plotting.
Ordinary collection/statistics/plotting scripts must never import or invoke this module.

Key safeguards:
- Lazy imports for PyTorch, NumPy, Pillow, Matplotlib, and experiment-specific `common/`
  so `--help` and static inspection work in CPU-only environments without ML dependencies.
- Isolated subprocess execution per checkpoint using an explicit, hash-verified runtime
  directory (`runtime_mappings` or `--runtime-dir`) so distinct `common/` versions across
  experiments (e.g., standalone A vs BC/DE/F) never collide in `sys.modules`.
- Strict `torch.load(..., weights_only=True)` and `model.load_state_dict(..., strict=True)`;
  never falls back to unsafe pickle loading or `strict=False`.
- Full-image sliding-window inference with consistent preprocessing and thresholding,
  strict rejection of partial masks, raw unconverted 0/255 masks, size mismatches,
  missing split rows, and symlink/path escapes.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any

try:
    from . import analysis_core as core
except ImportError:
    import analysis_core as core


COHORT_SPECS: dict[str, dict[str, Any]] = {
    "vegas_val": {
        "root_key": "vegas_root",
        "dataset": "spacenet_vegas",
        "split": "val",
        "city": "las_vegas",
        "nc": False,
        "vis_subdir": "vegas_val_visualizations",
    },
    "vegas_test": {
        "root_key": "vegas_root",
        "dataset": "spacenet_vegas",
        "split": "test",
        "city": "las_vegas",
        "nc": False,
        "vis_subdir": "vegas_test_visualizations",
    },
    "nc_durham": {
        "root_key": "nc_root",
        "dataset": "nc",
        "split": "val",
        "city": "durham",
        "nc": True,
        "vis_subdir": "nc_durham_visualizations",
    },
    "nc_charlotte": {
        "root_key": "nc_root",
        "dataset": "nc",
        "split": "test",
        "city": "charlotte",
        "nc": True,
        "vis_subdir": "nc_charlotte_visualizations",
    },
}

PER_CHIP_EVAL_FIELDNAMES: list[str] = [
    "experiment",
    "seed",
    "mode",
    "protocol",
    "cohort",
    "index",
    "name",
    "block",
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
]


def _resolve_inside_no_symlink_escape(root: Path, rel_path: str, required_prefix: str) -> Path:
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
        raise ValueError(f"Path must be inside {required_prefix}: {rel_path}")
    if not resolved.is_file():
        raise FileNotFoundError(f"Required file does not exist: {resolved}")
    return resolved


def _infer_experiment_from_checkpoint_siblings(
    ckpt_path: Path,
    explicit_experiment: str | None = None,
) -> tuple[str, str]:
    if explicit_experiment:
        norm = core.normalize_experiment_name(explicit_experiment)
        if norm is None:
            raise ValueError(f"Unrecognized --experiment value: {explicit_experiment!r}")
        return norm, "cli_flag"

    parent = ckpt_path.parent
    sum_path = parent / "metrics_summary.json"
    if sum_path.is_file():
        sdoc, err = core.safe_read_json(sum_path)
        if not err and isinstance(sdoc, dict):
            norm = core.normalize_experiment_name(sdoc.get("experiment"))
            if norm is not None:
                return norm, "sibling_metrics_summary.json"
            if isinstance(sdoc.get("config"), dict):
                inf_exp, inf_src = core.infer_experiment_from_config(sdoc["config"], ckpt_path)
                if inf_exp is not None:
                    return inf_exp, f"sibling_metrics_summary.config:{inf_src}"

    rcfg_path = parent / "run_config.json"
    if rcfg_path.is_file():
        rdoc, err = core.safe_read_json(rcfg_path)
        if not err and isinstance(rdoc, dict):
            inf_exp, inf_src = core.infer_experiment_from_config(rdoc, ckpt_path)
            if inf_exp is not None:
                return inf_exp, f"sibling_run_config.json:{inf_src}"

    raise ValueError(
        f"Cannot determine experiment for checkpoint {ckpt_path} without loading it before runtime isolation. "
        "Pass --experiment {A,B,B-continued,C,D,E,F} explicitly or keep sibling run_config.json/metrics_summary.json."
    )


def verify_runtime_directory(
    runtime_dir: Path,
    experiment: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Verify explicit per-experiment runtime directory and its SHA-256 provenance."""
    rt_resolved = Path(runtime_dir).resolve()
    if not rt_resolved.is_dir():
        raise FileNotFoundError(f"Configured runtime_dir does not exist: {rt_resolved}")

    rt_mappings = (config.get("runtime_mappings") or {}).get("experiments") or {}
    exp_map = rt_mappings.get(experiment) or {}
    default_scripts = {
        "A": "exp_A_supervised_fewshot.py",
        "B": "exp_B_vegas_semisup.py",
        "B-continued": "exp_B_continued_control.py",
        "C": "exp_C_simclr_pretrain_and_fewshot.py",
        "D": "exp_D_simclr_semisup.py",
        "E": "exp_E_full_supervised.py",
        "F": "exp_F_nc_uda.py",
    }
    script_name = str(exp_map.get("script") or default_scripts.get(experiment) or "")
    if not script_name:
        raise ValueError(f"No training script mapping known for experiment {experiment!r}")

    script_path = rt_resolved / script_name
    if not script_path.is_file():
        raise FileNotFoundError(
            f"Expected experiment script {script_name} not found in runtime_dir {rt_resolved}"
        )

    actual_script_sha = core.sha256_file(script_path)
    actual_script_lf_sha = core.lf_sha256_file(script_path)
    expected_script_sha = exp_map.get("expected_script_sha256") or core.EXPECTED_TRAINING_SCRIPTS_SHA256.get(script_name)
    if expected_script_sha is not None and actual_script_sha != expected_script_sha:
        raise ValueError(
            f"Runtime script SHA-256 mismatch for {script_path}: "
            f"actual={actual_script_sha}, expected={expected_script_sha}. "
            "Refusing to evaluate with an unverified or modified training runtime."
        )

    common_dir = rt_resolved / "common"
    if not common_dir.is_dir():
        raise FileNotFoundError(f"Missing common/ package in runtime_dir {rt_resolved}")

    required_common = (
        "common/__init__.py",
        "common/unet_model.py",
        "common/datasets_and_eval.py",
        "common/xla_compat.py",
    )
    actual_common_hashes: dict[str, dict[str, Any]] = {}
    expected_common_map = exp_map.get("expected_common_sha256")

    for rel in required_common:
        fpath = rt_resolved / rel
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing required runtime module {rel} in {rt_resolved}")
        raw_sha = core.sha256_file(fpath)
        lf_sha = core.lf_sha256_file(fpath)
        exp_sha = expected_common_map.get(rel) if isinstance(expected_common_map, dict) else None
        if exp_sha is not None and raw_sha != exp_sha:
            raise ValueError(
                f"Runtime common module SHA-256 mismatch for {fpath}: "
                f"actual={raw_sha}, expected={exp_sha}. "
                "Do not silently merge different common modules across experiments."
            )
        actual_common_hashes[rel] = {
            "path": str(fpath),
            "sha256": raw_sha,
            "lf_sha256": lf_sha,
            "expected_sha256": exp_sha,
            "verified_against_expected": (raw_sha == exp_sha) if exp_sha is not None else None,
            "matches_bc_reference_sha256": raw_sha == core.EXPECTED_BC_COMMON_SHA256.get(rel),
        }

    return {
        "runtime_dir": str(rt_resolved),
        "experiment": experiment,
        "script": script_name,
        "script_sha256": actual_script_sha,
        "script_lf_sha256": actual_script_lf_sha,
        "expected_script_sha256": expected_script_sha,
        "script_verified": (actual_script_sha == expected_script_sha) if expected_script_sha else None,
        "common_hashes": actual_common_hashes,
    }


def _guard_eval_output_dir(
    out_dir: Path,
    config: dict[str, Any],
    runtime_dir: Path,
    vegas_root: Path | None,
    nc_root: Path | None,
    overwrite: bool,
) -> Path:
    out = out_dir.resolve()
    protected: list[Path] = [runtime_dir.resolve()]
    if vegas_root is not None:
        protected.append(vegas_root.resolve())
    if nc_root is not None:
        protected.append(nc_root.resolve())
    for r in (config.get("paths") or {}).get("result_roots") or []:
        rp = core.resolve_optional_path(r)
        if rp is not None and out == rp:
            raise ValueError(f"Refusing to write directly into result_root: {out}")

    for prot in protected:
        if out == prot or out.is_relative_to(prot):
            raise ValueError(
                f"Refusing to write evaluation outputs inside dataset or runtime directory: {out} (protected={prot})"
            )

    if out.exists() and not out.is_dir():
        raise ValueError(f"Output path exists and is not a directory: {out}")

    marker = out / "frozen_eval_summary.json"
    if marker.exists() and not overwrite:
        raise FileExistsError(
            f"Existing frozen evaluation output found at {marker}. Use a new --output-dir or pass --overwrite."
        )
    out.mkdir(parents=True, exist_ok=True)
    return out


def _validate_and_collect_cohort_files(
    root: Path,
    split: str,
    expected_city: str,
    nc: bool,
) -> dict[str, Any]:
    """Strictly validate geographic manifest, symlinks, image/mask completeness, and 0/1 values."""
    split_csv = root / "split.csv"
    if not split_csv.is_file():
        raise FileNotFoundError(f"Missing split.csv in {root}")
    split_csv_sha256 = core.sha256_file(split_csv)

    with split_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise ValueError(f"Empty geographic manifest: {split_csv}")

    city_map = {"train": "raleigh", "val": "durham", "test": "charlotte"}
    seen: set[str] = set()
    declared_all: set[tuple[str, str]] = set()
    blocks_by_split: dict[str, set[str]] = {}
    cohort_rows: list[dict[str, str]] = []
    block_lookup: dict[str, str] = {}

    for row in rows:
        sp = (row.get("split") or "").strip()
        chip = (row.get("chip") or "").strip()
        city = (row.get("city") or "").strip()
        block = (row.get("block") or "").strip()
        if sp not in city_map or not chip or Path(chip).name != chip or chip in seen:
            raise ValueError(f"Invalid split/chip or duplicate chip in {split_csv}: {row}")
        seen.add(chip)
        _resolve_inside_no_symlink_escape(root, f"images/{sp}/{chip}", f"images/{sp}")
        declared_all.add((sp, chip))
        if nc and city.lower() != city_map[sp]:
            raise ValueError(f"NC city/split mismatch in {split_csv}: {row}")
        if block:
            if block in blocks_by_split.get(sp, set()):
                pass
            for other_sp, other_blocks in blocks_by_split.items():
                if other_sp != sp and block in other_blocks:
                    raise ValueError(f"Geographic block {block!r} occurs in multiple splits ({other_sp}, {sp})")
            blocks_by_split.setdefault(sp, set()).add(block)
        if sp == split:
            if nc and city.lower() != expected_city.lower():
                raise ValueError(f"Expected city {expected_city!r} for split {split!r}, got {city!r}")
            cohort_rows.append(row)
            if block:
                block_lookup[Path(chip).stem] = block

    actual_all = {
        (s, p.name)
        for s in city_map
        for p in ((root / "images" / s).glob("*.png") if (root / "images" / s).is_dir() else [])
    }
    if declared_all != actual_all:
        raise ValueError(
            f"split.csv and on-disk images disagree in {root}: "
            f"missing_on_disk={len(declared_all - actual_all)}, extra_on_disk={len(actual_all - declared_all)}"
        )

    if not cohort_rows:
        raise ValueError(f"No rows for split={split!r} in {split_csv}")

    image_paths = sorted(
        [_resolve_inside_no_symlink_escape(root, f"images/{split}/{r['chip'].strip()}", f"images/{split}") for r in cohort_rows],
        key=lambda p: p.name,
    )
    manifest_entries = [f"images/{split}/{p.name}:{p.stat().st_size}" for p in image_paths]
    manifest_sha256 = core.sha256_text("\n".join(manifest_entries))

    mm_dir = root / "masks_mmseg" / split
    raw_dir = root / "masks" / split
    mm_flags = [(mm_dir / p.name).is_file() for p in image_paths]
    if any(mm_flags) and not all(mm_flags):
        raise ValueError(
            f"Partial masks detected in {mm_dir}; scoring a subset or pretending labels are absent is prohibited."
        )

    mask_paths: list[Path] | None = None
    if all(mm_flags):
        mask_paths = [
            _resolve_inside_no_symlink_escape(root, f"masks_mmseg/{split}/{p.name}", f"masks_mmseg/{split}")
            for p in image_paths
        ]
    else:
        if raw_dir.exists() and any(raw_dir.iterdir()):
            raise ValueError(
                f"Raw unconverted masks exist in {raw_dir} while {mm_dir} is missing; "
                "convert 0/255 masks to 0/1 masks_mmseg first (this is a conversion error, not missing labels)."
            )

    return {
        "split_csv_sha256": split_csv_sha256,
        "manifest_sha256": manifest_sha256,
        "image_paths": image_paths,
        "mask_paths": mask_paths,
        "block_lookup": block_lookup,
        "reference_masks_available": mask_paths is not None,
    }


def _run_worker(spec_path: Path) -> int:
    """Isolated worker process: loads single experiment runtime, verifies checkpoint, runs tiled inference."""
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    runtime_dir = Path(spec["runtime_dir"]).resolve()
    checkpoint_path = Path(spec["checkpoint_path"]).resolve()
    output_dir = Path(spec["output_dir"]).resolve()
    eval_cfg = spec["evaluation_config"]
    experiment = spec["experiment"]

    # Enforce strict single-runtime isolation on sys.path before importing common or ML deps.
    if "common" in sys.modules:
        loaded_common = Path(getattr(sys.modules["common"], "__file__", "")).resolve()
        expected_init = (runtime_dir / "common" / "__init__.py").resolve()
        if loaded_common != expected_init:
            raise RuntimeError(
                f"Conflicting 'common' module already loaded ({loaded_common} != {expected_init}); "
                "refusing in-process evaluation."
            )

    if str(runtime_dir) not in sys.path:
        sys.path.insert(0, str(runtime_dir))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F

    import common.datasets_and_eval as cde
    from common.unet_model import UNetWithFCNHead
    from common.xla_compat import get_device, mark_step

    mean_np = np.asarray(eval_cfg["mean"], dtype=np.float32).reshape(1, 1, 3)
    std_np = np.asarray(eval_cfg["std"], dtype=np.float32).reshape(1, 1, 3)
    tile_size = int(eval_cfg["tile_size"])
    stride = int(eval_cfg["stride"])
    threshold = float(eval_cfg["probability_threshold"])
    base_channels = int(spec["base_channels"])
    num_vis_samples = int(eval_cfg["num_vis_samples"])
    fixed_sample_ids = [Path(str(x)).stem for x in (eval_cfg.get("fixed_qualitative_sample_ids") or [])]

    if tile_size < 16 or not (0 < stride <= tile_size):
        raise ValueError(f"Invalid tile_size={tile_size} or stride={stride}")
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"Invalid probability_threshold={threshold}")

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    ckpt_sha256 = core.sha256_file(checkpoint_path)

    # Strictly enforce weights_only=True; never silently retry unsafe pickle loading.
    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise RuntimeError(
            "Installed PyTorch does not support safe torch.load(..., weights_only=True); "
            "unsafe pickle fallback is prohibited."
        ) from exc

    if not isinstance(ckpt, dict):
        raise ValueError(f"Checkpoint must be a dictionary, got {type(ckpt).__name__}")
    if "encoder_state_dict" in ckpt and "state_dict" not in ckpt:
        raise ValueError(
            "Rejected SimCLR encoder pretraining checkpoint (encoder_state_dict only); "
            "provide a full segmentation checkpoint with 'state_dict'."
        )
    if "state_dict" not in ckpt or not isinstance(ckpt["state_dict"], dict):
        raise ValueError(f"Checkpoint missing canonical 'state_dict': {checkpoint_path}")

    state_dict = ckpt["state_dict"]
    for k, v in state_dict.items():
        if not torch.is_tensor(v):
            raise ValueError(f"Checkpoint state_dict[{k!r}] is not a Tensor")
        if (torch.is_floating_point(v) or torch.is_complex(v)) and not torch.isfinite(v).all().item():
            raise ValueError(f"Checkpoint state_dict[{k!r}] contains NaN or Inf")

    selected_branch = ckpt.get("selected_model")
    if selected_branch is None:
        selected_branch = "teacher" if "teacher_state_dict" in ckpt else "single_model"

    if selected_branch == "teacher" and "teacher_state_dict" in ckpt:
        t_sd = ckpt["teacher_state_dict"]
        if set(state_dict.keys()) != set(t_sd.keys()):
            raise ValueError("Checkpoint state_dict keys do not match teacher_state_dict")
        for k in state_dict:
            if not torch.equal(state_dict[k].cpu(), t_sd[k].cpu()):
                raise ValueError(f"Checkpoint state_dict diverges from teacher_state_dict at key {k!r}")

    ckpt_cfg = ckpt.get("config") if isinstance(ckpt.get("config"), dict) else {}
    ckpt_bc = ckpt_cfg.get("base_channels")
    if ckpt_bc is not None and int(ckpt_bc) != base_channels:
        raise ValueError(
            f"Checkpoint base_channels={ckpt_bc} does not match requested --base-channels={base_channels}"
        )

    ckpt_seed = ckpt_cfg.get("seed")
    req_seed = spec.get("seed")
    if req_seed is not None and ckpt_seed is not None and int(req_seed) != int(ckpt_seed):
        raise ValueError(f"Requested --seed={req_seed} does not match checkpoint config.seed={ckpt_seed}")
    resolved_seed = int(req_seed) if req_seed is not None else (int(ckpt_seed) if ckpt_seed is not None else None)

    mode = core.infer_mode(None, ckpt_cfg, checkpoint_path.parent)
    if spec.get("mode_override"):
        mode = str(spec["mode_override"])

    ckpt_arch = ckpt_cfg.get("architecture") or "mmseg_1.2.2_unet_fcn_bn_aux0.4"
    protocol_default = core.PROTOCOL_2 if experiment == "F" else core.PROTOCOL_1
    model_sel_src = (
        "SpaceNet Vegas val (Teacher building_iou)"
        if selected_branch == "teacher"
        else "SpaceNet Vegas val (building_iou)"
    )

    device = get_device(spec["device"])
    model = UNetWithFCNHead(base_channels=base_channels)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)
    model.eval()

    def _predict_probs(image_tensor: torch.Tensor) -> np.ndarray:
        if hasattr(cde, "predict_full_image"):
            return cde.predict_full_image(
                model, image_tensor, device, tile_size=tile_size, stride=stride
            )
        _, h, w = image_tensor.shape
        ph, pw = max(h, tile_size), max(w, tile_size)
        padded = F.pad(image_tensor, (0, pw - w, 0, ph - h))

        def _positions(length: int) -> list[int]:
            return sorted(set(list(range(0, length - tile_size + 1, stride)) + [length - tile_size]))

        probs = torch.zeros(ph, pw, dtype=torch.float32)
        counts = torch.zeros(ph, pw, dtype=torch.float32)
        with torch.no_grad():
            for y in _positions(ph):
                for x in _positions(pw):
                    tile = padded[:, y : y + tile_size, x : x + tile_size].unsqueeze(0).to(device)
                    logits = model(tile)
                    if logits.shape != (1, 2, tile_size, tile_size):
                        raise ValueError(f"Expected two-class tile logits, got {tuple(logits.shape)}")
                    prob_tile = logits.softmax(1)[0, 1]
                    mark_step()
                    probs[y : y + tile_size, x : x + tile_size] += prob_tile.detach().float().cpu()
                    counts[y : y + tile_size, x : x + tile_size] += 1.0
        return (probs / counts)[:h, :w].numpy()

    def _save_five_panel_png(
        rgb_uint8: np.ndarray,
        mask_arr: np.ndarray | None,
        prob_arr: np.ndarray,
        out_png: Path,
        chip_stem: str,
    ) -> None:
        pred_bin = prob_arr >= threshold
        overlay = rgb_uint8.astype(np.float32) / 255.0
        overlay[pred_bin] = 0.65 * overlay[pred_bin] + 0.35 * np.array([1.0, 0.1, 0.1], dtype=np.float32)

        fig, axes = plt.subplots(1, 5, figsize=(20.0, 4.2))
        axes[0].imshow(rgb_uint8)
        axes[0].set_title("Image")

        if mask_arr is None:
            axes[1].set_facecolor("#F4F4F4")
            axes[1].text(0.5, 0.5, "No reference\n(qualitative only)", ha="center", va="center", fontsize=10)
            axes[1].set_xticks([])
            axes[1].set_yticks([])
        else:
            axes[1].imshow(np.ma.masked_equal(mask_arr, 255), vmin=0, vmax=1, cmap="gray")
        axes[1].set_title("Reference")

        axes[2].imshow(pred_bin.astype(np.uint8), vmin=0, vmax=1, cmap="gray")
        axes[2].set_title(f"Prediction (>={threshold:.2f})")

        axes[3].imshow(np.clip(overlay, 0.0, 1.0))
        if pred_bin.any() and not pred_bin.all():
            axes[3].contour(pred_bin.astype(float), levels=[0.5], colors=["#FF1A1A"], linewidths=1.1)
        axes[3].set_title("Contour Overlay")

        im_prob = axes[4].imshow(prob_arr, vmin=0.0, vmax=1.0, cmap="viridis")
        axes[4].set_title("Building Prob [0-1]")
        fig.colorbar(im_prob, ax=axes[4], fraction=0.046, pad=0.04)

        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(f"{experiment} | seed={resolved_seed} | {chip_stem}", fontsize=11)
        fig.tight_layout()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close(fig)

    cohorts_output: dict[str, Any] = {}
    all_per_chip_csv_rows: list[dict[str, Any]] = []
    warnings_list: list[str] = []

    if checkpoint_path.name == "latest_model.pth":
        warnings_list.append("evaluated_checkpoint_is_latest_model_pth_not_best_model_pth")
    if ckpt_cfg.get("smoke_test") or ckpt_cfg.get("overfit_test"):
        warnings_list.append("evaluated_checkpoint_from_diagnostic_run")

    for cohort_name, cohort_spec in spec["cohorts"].items():
        c_root = Path(cohort_spec["root"]).resolve()
        split = cohort_spec["split"]
        city = cohort_spec["city"]
        nc_flag = bool(cohort_spec["nc"])

        # Validate runtime geographic manifest helper and strict local validation
        cde.verify_geographic_manifest(c_root, nc=nc_flag)
        c_manifest = _validate_and_collect_cohort_files(c_root, split=split, expected_city=city, nc=nc_flag)
        image_paths: list[Path] = c_manifest["image_paths"]
        mask_paths: list[Path] | None = c_manifest["mask_paths"]
        block_lookup: dict[str, str] = c_manifest["block_lookup"]

        # Deterministic visualization ID selection BEFORE scoring any images
        all_stems = [p.stem for p in image_paths]
        if fixed_sample_ids:
            missing_ids = [sid for sid in fixed_sample_ids if sid not in all_stems]
            if missing_ids:
                raise ValueError(
                    f"Configured fixed_qualitative_sample_ids missing from {cohort_name}: {missing_ids}"
                )
            vis_stems = set(fixed_sample_ids[:num_vis_samples])
            vis_order_map = {sid: i for i, sid in enumerate(fixed_sample_ids[:num_vis_samples])}
        else:
            chosen = all_stems[: min(num_vis_samples, len(all_stems))]
            vis_stems = set(chosen)
            vis_order_map = {sid: i for i, sid in enumerate(chosen)}

        vis_dir = output_dir / cohort_spec["vis_subdir"]
        coh_protocol = core.PROTOCOL_2_DURHAM if cohort_name == "nc_durham" else protocol_default

        tp_total = fp_total = fn_total = tn_total = 0
        per_chip_records: list[dict[str, Any]] = []

        for idx, img_path in enumerate(image_paths):
            with Image.open(img_path) as im:
                rgb_im = im.convert("RGB")
                rgb_uint8 = np.asarray(rgb_im, dtype=np.uint8)
                im_size = rgb_im.size

            mask_arr: np.ndarray | None = None
            if mask_paths is not None:
                mpath = mask_paths[idx]
                with Image.open(mpath) as mf:
                    if mf.size != im_size:
                        raise ValueError(f"Image/mask size mismatch: {img_path} ({im_size}) vs {mpath} ({mf.size})")
                    mask_arr = np.asarray(mf)
                    if mask_arr.ndim != 2 or not set(np.unique(mask_arr)).issubset({0, 1}):
                        raise ValueError(
                            f"Invalid on-disk masks_mmseg values in {mpath}: expected subset of {{0, 1}}, "
                            f"got {np.unique(mask_arr).tolist()}"
                        )

            norm_hwc = (rgb_uint8.astype(np.float32) / 255.0 - mean_np) / std_np
            img_tensor = torch.from_numpy(np.ascontiguousarray(norm_hwc)).permute(2, 0, 1).float()
            prob_arr = _predict_probs(img_tensor)

            if img_path.stem in vis_stems:
                vis_idx = vis_order_map[img_path.stem]
                _save_five_panel_png(
                    rgb_uint8=rgb_uint8,
                    mask_arr=mask_arr,
                    prob_arr=prob_arr,
                    out_png=vis_dir / f"{vis_idx:03d}_{img_path.stem}.png",
                    chip_stem=img_path.stem,
                )

            if mask_arr is not None:
                pred_bin = prob_arr >= threshold
                valid = mask_arr != 255
                gt = mask_arr[valid]
                pr = pred_bin[valid]
                c_tp = int(np.sum((gt == 1) & pr))
                c_fp = int(np.sum((gt == 0) & pr))
                c_fn = int(np.sum((gt == 1) & ~pr))
                c_tn = int(np.sum((gt == 0) & ~pr))
                if (c_tp + c_fp + c_fn + c_tn) == 0:
                    raise ValueError(f"Zero valid pixels in mask for {img_path.name}")

                tp_total += c_tp
                fp_total += c_fp
                fn_total += c_fn
                tn_total += c_tn

                denom_iou = c_tp + c_fp + c_fn
                denom_dice = 2 * c_tp + c_fp + c_fn
                chip_iou = (c_tp / denom_iou) if denom_iou > 0 else 1.0
                chip_dice = (2 * c_tp / denom_dice) if denom_dice > 0 else 1.0
                block_id = block_lookup.get(img_path.stem, "")

                chip_rec = {
                    "index": idx,
                    "name": img_path.stem,
                    "block": block_id,
                    "tp": c_tp,
                    "fp": c_fp,
                    "fn": c_fn,
                    "tn": c_tn,
                    "gt_building_pixels": c_tp + c_fn,
                    "pred_building_pixels": c_tp + c_fp,
                    "building_iou": float(chip_iou),
                    "building_dice": float(chip_dice),
                }
                per_chip_records.append(chip_rec)
                all_per_chip_csv_rows.append(
                    {
                        "experiment": experiment,
                        "seed": resolved_seed,
                        "mode": mode,
                        "protocol": coh_protocol,
                        "cohort": cohort_name,
                        "index": idx,
                        "name": img_path.stem,
                        "block": block_id,
                        "tp": c_tp,
                        "fp": c_fp,
                        "fn": c_fn,
                        "tn": c_tn,
                        "gt_building_pixels": c_tp + c_fn,
                        "pred_building_pixels": c_tp + c_fp,
                        "building_iou": float(chip_iou),
                        "building_dice": float(chip_dice),
                        "zero_denominator_policy": "1.0_when_tp_fp_fn_zero_per_exp_F_nc_uda",
                        "checkpoint_sha256": ckpt_sha256,
                        "manifest_sha256": c_manifest["manifest_sha256"],
                    }
                )

        if mask_paths is not None:
            pooled = core.compute_pooled_metrics_from_counts(
                tp_total, fp_total, fn_total, tn_total, zero_denom_value=0.0
            )
            metrics_obj: dict[str, Any] | None = {
                "building_iou": pooled["building_iou"],
                "building_dice": pooled["building_dice"],
                "building_f1": pooled["building_f1"],
                "building_precision": pooled["building_precision"],
                "building_recall": pooled["building_recall"],
                "miou": pooled["miou"],
                "tp": tp_total,
                "fp": fp_total,
                "fn": fn_total,
                "tn": tn_total,
                "samples": len(image_paths),
            }
            status_str = "Quantitative full-image tiled evaluation and qualitative visualizations completed"
        else:
            metrics_obj = None
            status_str = "No reference masks on disk; qualitative visualizations only (metrics=null)"

        cohorts_output[cohort_name] = {
            "dataset": cohort_spec["dataset"],
            "split": split,
            "city": city,
            "protocol": coh_protocol,
            "image_count": len(image_paths),
            "split_csv_sha256": c_manifest["split_csv_sha256"],
            "manifest_sha256": c_manifest["manifest_sha256"],
            "reference_masks_available": mask_paths is not None,
            "metrics": metrics_obj,
            "per_chip": per_chip_records if mask_paths is not None else None,
            "visualizations_dir": str(vis_dir),
            "qualitative_sample_ids": sorted(vis_stems, key=lambda s: vis_order_map[s]),
            "status": status_str,
        }

    summary: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at_utc": core.utc_now_iso(),
        "evaluation_mode": "standalone_frozen_checkpoint_eval",
        "experiment": experiment,
        "seed": resolved_seed,
        "mode": mode,
        "protocol": protocol_default,
        "architecture": ckpt_arch,
        "base_channels": base_channels,
        "selected_branch": selected_branch,
        "model_selection_source": model_sel_src,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": ckpt_sha256,
        "init_checkpoint_sha256": ckpt_cfg.get("init_checkpoint_sha256"),
        "encoder_checkpoint_sha256": ckpt_cfg.get("encoder_checkpoint_sha256"),
        "split_sha256": ckpt_cfg.get("split_sha256"),
        "runtime_provenance": spec["runtime_provenance"],
        "evaluation_config": {
            "tile_size": tile_size,
            "stride": stride,
            "padding_value_image": int(eval_cfg["padding_value_image"]),
            "padding_value_mask": int(eval_cfg["padding_value_mask"]),
            "probability_threshold": threshold,
            "batch_size": 1,
            "mean": list(eval_cfg["mean"]),
            "std": list(eval_cfg["std"]),
            "full_image_sliding_window": True,
            "strict_load": True,
            "weights_only": True,
            "qualitative_selection_rule": eval_cfg.get("qualitative_selection_rule"),
        },
        "zero_denominator_policy": {
            "pooled_evaluation": "0.0_when_denominator_zero_per_common_datasets_and_eval",
            "per_chip_breakdown": "1.0_when_tp_fp_fn_zero_per_exp_F_nc_uda",
        },
        "warnings": warnings_list,
        "cohorts": cohorts_output,
        "disclosures": deepcopy(core.MANDATORY_DISCLOSURES),
    }

    out_summary = output_dir / "frozen_eval_summary.json"
    core.write_json(out_summary, summary)
    if all_per_chip_csv_rows:
        core.write_csv(output_dir / "per_chip_eval.csv", PER_CHIP_EVAL_FIELDNAMES, all_per_chip_csv_rows)

    print(
        f"[evaluate_checkpoints] experiment={experiment} | seed={resolved_seed} | "
        f"cohorts={list(cohorts_output.keys())} | summary={out_summary}",
        flush=True,
    )
    return 0


def run_evaluation(
    config: dict[str, Any],
    checkpoint_path: str | Path,
    output_dir: str | Path,
    experiment: str | None = None,
    seed: int | None = None,
    runtime_dir: str | Path | None = None,
    vegas_root: str | Path | None = None,
    nc_root: str | Path | None = None,
    cohorts: list[str] | None = None,
    device: str | None = None,
    base_channels: int | None = None,
    tile_size: int | None = None,
    stride: int | None = None,
    threshold: float | None = None,
    num_vis_samples: int | None = None,
    sample_ids: list[str] | None = None,
    overwrite: bool | None = None,
    isolated_subprocess: bool = True,
) -> dict[str, Any]:
    """Validate runtime provenance, enforce isolation, and evaluate a frozen checkpoint."""
    cfg = deepcopy(config)
    ckpt_resolved = Path(checkpoint_path).resolve()
    if not ckpt_resolved.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_resolved}")

    exp_name, exp_src = _infer_experiment_from_checkpoint_siblings(ckpt_resolved, experiment)

    rt_mappings = (cfg.get("runtime_mappings") or {}).get("experiments") or {}
    mapped_rt = (rt_mappings.get(exp_name) or {}).get("runtime_dir")
    rt_path = core.resolve_optional_path(runtime_dir if runtime_dir is not None else mapped_rt)
    if rt_path is None:
        raise ValueError(
            f"No runtime directory configured for experiment {exp_name!r}. "
            "Provide --runtime-dir or set runtime_mappings.experiments.<exp>.runtime_dir in analysis_config.json."
        )
    rt_prov = verify_runtime_directory(rt_path, exp_name, cfg)
    rt_prov["experiment_resolved_from"] = exp_src

    v_root = core.resolve_optional_path(vegas_root if vegas_root is not None else (cfg.get("paths") or {}).get("vegas_root"))
    n_root = core.resolve_optional_path(nc_root if nc_root is not None else (cfg.get("paths") or {}).get("nc_root"))

    # Determine target cohorts without touching unconfigured roots
    if cohorts:
        req_cohorts = list(dict.fromkeys(cohorts))
    else:
        req_cohorts = []
        if v_root is not None:
            if (v_root / "images" / "val").is_dir():
                req_cohorts.append("vegas_val")
            if (v_root / "images" / "test").is_dir():
                req_cohorts.append("vegas_test")
        if n_root is not None:
            req_cohorts.append("nc_charlotte")
        if not req_cohorts:
            raise ValueError("No datasets configured or cohorts specified; pass --vegas-root / --nc-root or --cohorts.")

    cohorts_spec: dict[str, dict[str, Any]] = {}
    for coh in req_cohorts:
        if coh not in COHORT_SPECS:
            raise ValueError(f"Unsupported cohort {coh!r}; valid choices: {sorted(COHORT_SPECS.keys())}")
        cs = deepcopy(COHORT_SPECS[coh])
        target_root = v_root if cs["root_key"] == "vegas_root" else n_root
        if target_root is None or not target_root.is_dir():
            raise FileNotFoundError(
                f"Cohort {coh!r} requires {cs['root_key']}, which is missing or unconfigured ({target_root})."
            )
        cs["root"] = str(target_root)
        cohorts_spec[coh] = cs

    ow = bool(cfg.get("overwrite_output", False) if overwrite is None else overwrite)
    out_resolved = _guard_eval_output_dir(
        Path(output_dir),
        cfg,
        runtime_dir=rt_path,
        vegas_root=v_root,
        nc_root=n_root,
        overwrite=ow,
    )

    fi = deepcopy(cfg.get("frozen_inference") or {})
    if tile_size is not None:
        fi["tile_size"] = int(tile_size)
    if stride is not None:
        fi["stride"] = int(stride)
    if threshold is not None:
        fi["probability_threshold"] = float(threshold)
    if num_vis_samples is not None:
        fi["num_vis_samples"] = int(num_vis_samples)
    if sample_ids is not None:
        fi["fixed_qualitative_sample_ids"] = list(sample_ids)

    bc_val = int(base_channels if base_channels is not None else fi.get("base_channels", 64))
    dev_val = str(device if device is not None else fi.get("device", "cpu"))

    worker_spec = {
        "runtime_dir": str(rt_path),
        "runtime_provenance": rt_prov,
        "checkpoint_path": str(ckpt_resolved),
        "output_dir": str(out_resolved),
        "experiment": exp_name,
        "seed": seed,
        "device": dev_val,
        "base_channels": bc_val,
        "cohorts": cohorts_spec,
        "evaluation_config": fi,
    }

    with tempfile.TemporaryDirectory(prefix="eval_ckpt_") as tmpdir:
        spec_path = Path(tmpdir) / "worker_spec.json"
        core.write_json(spec_path, worker_spec)
        if isolated_subprocess:
            env = os.environ.copy()
            # Clear PYTHONPATH so only runtime_dir and this analysis package directory are resolved.
            env.pop("PYTHONPATH", None)
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--_worker",
                "--worker-spec",
                str(spec_path),
            ]
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if proc.stdout:
                print(proc.stdout, end="", flush=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Isolated evaluation subprocess failed (exit={proc.returncode}).\n"
                    f"Command: {' '.join(cmd)}\nStderr:\n{proc.stderr}"
                )
        else:
            rc = _run_worker(spec_path)
            if rc != 0:
                raise RuntimeError(f"In-process evaluation worker failed with exit code {rc}")

    summary_path = out_resolved / "frozen_eval_summary.json"
    summary_doc, err = core.safe_read_json(summary_path)
    if err or not isinstance(summary_doc, dict):
        raise RuntimeError(f"Evaluation completed without readable {summary_path}: {err}")
    return summary_doc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Standalone frozen-checkpoint tiled inference CLI. Runs each checkpoint in an isolated "
            "process with an explicit, hash-verified experiment runtime directory."
        )
    )
    p.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--worker-spec", default=None, help=argparse.SUPPRESS)

    p.add_argument("--config", default=None, help="Path to analysis_config.json")
    p.add_argument("--checkpoint", default=None, help="Path to locally trusted .pth checkpoint")
    p.add_argument(
        "--experiment",
        default=None,
        choices=list(core.EXPERIMENTS_ORDER),
        help="Experiment identifier (inferred from sibling run_config/metrics_summary if omitted)",
    )
    p.add_argument("--seed", type=int, default=None, help="Expected random seed (verified against checkpoint)")
    p.add_argument(
        "--runtime-dir",
        default=None,
        help="Explicit compatible runtime directory for this experiment (contains exp_*.py and common/)",
    )
    p.add_argument("--vegas-root", default=None, help="SpaceNet Vegas dataset root")
    p.add_argument("--nc-root", default=None, help="North Carolina dataset root")
    p.add_argument(
        "--cohorts",
        nargs="+",
        default=None,
        choices=sorted(COHORT_SPECS.keys()),
        help="Evaluation cohorts (default: vegas_val, vegas_test if present, and nc_charlotte if configured)",
    )
    p.add_argument("--output-dir", default=None, help="Directory for frozen_eval_summary.json and visualizations")
    p.add_argument("--overwrite", action="store_true", help="Allow replacing existing frozen_eval_summary.json")
    p.add_argument("--device", choices=["cpu", "cuda", "tpu"], default=None, help="Inference device (default: cpu)")
    p.add_argument("--base-channels", type=int, default=None, help="UNet base channels (default: 64)")
    p.add_argument("--tile-size", type=int, default=None, help="Sliding-window tile size (default: 512)")
    p.add_argument("--stride", type=int, default=None, help="Sliding-window stride (default: 256)")
    p.add_argument("--threshold", type=float, default=None, help="Building probability threshold (default: 0.5)")
    p.add_argument("--num-vis-samples", type=int, default=None, help="Number of qualitative samples (default: 5)")
    p.add_argument(
        "--sample-ids",
        nargs="+",
        default=None,
        help="Explicit deterministic chip IDs/stems for qualitative 5-panel visualizations",
    )
    p.add_argument(
        "--no-isolated-subprocess",
        action="store_true",
        help="Run in current Python process instead of spawning a clean isolated subprocess",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args._worker:
        if not args.worker_spec:
            raise ValueError("--_worker requires --worker-spec")
        return _run_worker(Path(args.worker_spec))

    if not args.checkpoint:
        raise SystemExit("Error: --checkpoint is required unless running --help.")

    cfg = core.load_analysis_config(args.config)
    out_dir = args.output_dir or str(Path(cfg.get("output_dir") or "./analysis_outputs") / "frozen_evaluation")
    run_evaluation(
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
        overwrite=True if args.overwrite else None,
        isolated_subprocess=not args.no_isolated_subprocess,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
