"""Synthetic CPU unittest suite and headless end-to-end fixture validation.

All fixtures in this test module are explicitly synthetic and isolated inside
temporary directories. They validate schema adapters, audit exclusions, pooled
vs macro metrics, single-seed SD behavior, duplicate handling, validation/test
separation, paired comparability and unmatched seeds, spatial block bootstrap
reproducibility, absent-block omission, empty-result execution, no-label and
partial/raw-mask errors, and headless PDF/SVG/300-dpi PNG plotting without
requiring PyTorch, torch_xla, MMSegmentation, or pytest for CPU analysis tests.

Never present outputs from these synthetic tests as real experimental results.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import zlib

from analysis_core import (
    CANONICAL_EXPERIMENTS,
    EXPECTED_COMMON_HASHES,
    EXPECTED_SCHEDULER_CONFIG,
    EXPECTED_SGD_CONFIG,
    METRIC_KEYS,
    check_metric_consistency,
    compute_pooled_metrics_from_counts,
    evaluate_pair_eligibility,
    load_config,
    paired_spatial_block_bootstrap_ci,
    sha256_file,
    sha256_text,
    spatial_block_bootstrap_ci,
    summarize_series,
)
import build_report_assets
import collect_results
import compute_statistics
import make_figures


HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_PIL = importlib.util.find_spec("PIL") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def _write_minimal_png(path: Path, width: int, height: int, pixels: list[list[int]], rgb: bool = False) -> None:
    """Write a valid uncompressed/deflated PNG using Python stdlib only."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack("!I", len(data))
            + tag
            + data
            + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    color_type = 2 if rgb else 0
    ihdr = struct.pack("!IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    raw_rows = bytearray()
    for y in range(height):
        raw_rows.append(0)  # filter type 0
        for x in range(width):
            val = int(pixels[y][x]) & 0xFF
            if rgb:
                raw_rows.extend((val, 0, 0))
            else:
                raw_rows.append(val)
    idat = zlib.compress(bytes(raw_rows))
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)


def _create_synthetic_dataset(
    root: Path,
    nc: bool = False,
    counts: dict[str, int] | None = None,
    include_masks_mmseg: bool = True,
    include_raw_masks: bool = False,
    include_blocks: bool = True,
    size: tuple[int, int] = (16, 16),
) -> str:
    """Create a synthetic Vegas or NC dataset directory with split.csv and optional semi_splits.json."""
    w, h = size
    split_counts = counts or (
        {"train": 8, "val": 4, "test": 4} if nc else {"train": 10, "val": 4, "test": 2}
    )
    city_map = {"train": "Raleigh", "val": "Durham", "test": "Charlotte"}
    rows: list[dict[str, str]] = []

    mask_pixels = [[1 if (4 <= x < 12 and 4 <= y < 12) else 0 for x in range(w)] for y in range(h)]
    raw_pixels = [[255 if v == 1 else 0 for v in row] for row in mask_pixels]
    img_pixels = [[255 if v == 1 else 10 for v in row] for row in mask_pixels]

    for split in ("train", "val", "test"):
        n_items = split_counts.get(split, 0)
        for idx in range(n_items):
            chip = f"{split}_{idx:02d}.png"
            _write_minimal_png(root / "images" / split / chip, w, h, img_pixels, rgb=True)
            if include_masks_mmseg:
                _write_minimal_png(root / "masks_mmseg" / split / chip, w, h, mask_pixels, rgb=False)
            if include_raw_masks:
                _write_minimal_png(root / "masks" / split / chip, w, h, raw_pixels, rgb=False)
            row = {
                "chip": chip,
                "split": split,
                "city": city_map[split] if nc else "Vegas",
            }
            if include_blocks:
                row["block"] = f"{split}_blk_{idx // 2}"
            rows.append(row)

    fieldnames = ["chip", "split", "city"] + (["block"] if include_blocks else [])
    with (root / "split.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    if not nc:
        n_train = split_counts["train"]
        n_labeled = max(1, round(n_train * 0.2))
        seeds_doc: dict[str, dict[str, list[dict[str, str]]]] = {}
        for seed in (42, 43, 44):
            offset = (seed - 42) % n_train
            order = [(i + offset) % n_train for i in range(n_train)]
            labeled_idxs = order[:n_labeled]
            unlabeled_idxs = order[n_labeled:]
            seeds_doc[str(seed)] = {
                "labeled": [
                    {
                        "image": f"images/train/train_{i:02d}.png",
                        "mask": f"masks_mmseg/train/train_{i:02d}.png",
                    }
                    for i in labeled_idxs
                ],
                "unlabeled": [
                    {"image": f"images/train/train_{i:02d}.png"}
                    for i in unlabeled_idxs
                ],
            }
        semi_path = root / "semi_splits.json"
        semi_path.write_text(
            json.dumps({"l_ratio": 0.2, "seeds": seeds_doc}, indent=2),
            encoding="utf-8",
        )
        return sha256_file(semi_path)
    return sha256_file(root / "split.csv")


def _make_metric_dict(tp: int, fp: int, fn: int, tn: int, samples: int = 4) -> dict[str, object]:
    m = compute_pooled_metrics_from_counts(tp, fp, fn, tn, zero_denom_policy="return_zero")
    m["samples"] = samples
    return m


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )


def _write_synthetic_ckpt_placeholder(path: Path, tag: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f"SYNTHETIC_CHECKPOINT_FIXTURE:{tag}".encode("utf-8"))
    return sha256_file(path)


def _populate_synthetic_formal_runs(
    work_root: Path,
    split_sha: str,
    nc_manifest_sha: str = "nc_charlotte_manifest_v1",
) -> dict[tuple[str, int], dict[str, object]]:
    """Create realistic synthetic formal runs across A, B, B-continued, C, D, E, F."""
    created: dict[tuple[str, int], dict[str, object]] = {}
    train_manifest_sha = sha256_text("synthetic_vegas_all_train_manifest")
    raleigh_manifest_sha = sha256_text("synthetic_nc_raleigh_unlabeled_manifest")

    # Seed 42 and 43 complete for all 7 groups; seed 44 missing for D and F to test unmatched seeds.
    seed_profiles = {
        42: {
            "A": (60, 15, 25, 400),
            "B": (72, 12, 18, 398),
            "B-continued": (75, 11, 16, 398),
            "C": (66, 14, 22, 398),
            "D": (78, 10, 14, 398),
            "E": (82, 9, 12, 397),
            "F": (84, 9, 10, 397),
        },
        43: {
            "A": (58, 16, 26, 400),
            "B": (70, 13, 19, 398),
            "B-continued": (73, 12, 17, 398),
            "C": (64, 15, 23, 398),
            "E": (80, 10, 13, 397),
        },
        44: {
            "A": (62, 14, 24, 400),
            "B": (74, 12, 16, 398),
            "B-continued": (76, 11, 15, 398),
            "C": (68, 14, 20, 398),
            "E": (83, 8, 12, 397),
            # Include F for seed 44 with mismatched init checkpoint later in dedicated test; here keep C/D/F partial.
        },
    }

    b_ckpt_info: dict[int, tuple[Path, str]] = {}
    simclr_enc_info: dict[int, tuple[Path, str]] = {}

    for seed, groups in seed_profiles.items():
        # Create SimCLR encoder export under C first
        if "C" in groups:
            c_dir = work_root / "exp_C" / f"seed_{seed}" / "formal"
            enc_path = c_dir / "pretrain" / "simclr_encoder.pth"
            enc_sha = _write_synthetic_ckpt_placeholder(enc_path, f"C_enc_{seed}")
            simclr_enc_info[seed] = (enc_path, enc_sha)
            _write_json(
                c_dir / "pretrain" / "pretrain_config.json",
                {
                    "stage": "pretrain",
                    "seed": seed,
                    "simclr_iters": 2000,
                    "simclr_lr": 0.001,
                    "temperature": 0.5,
                    "proj_dim": 128,
                    "batch_size": 4,
                    "img_size": 512,
                    "base_channels": 64,
                    "split_sha256": split_sha,
                    "architecture": "mmseg_1.2.2_unet_encoder_simclr",
                    "optimizer_config": dict(EXPECTED_SGD_CONFIG),
                    "scheduler_config": dict(EXPECTED_SCHEDULER_CONFIG),
                },
            )
            _write_jsonl(
                c_dir / "pretrain" / "pretrain_history.jsonl",
                [
                    {"iter": 200, "loss": 2.4 - 0.01 * seed, "lr": 0.0009},
                    {"iter": 2000, "loss": 1.1 - 0.01 * seed, "lr": 0.0001},
                ],
            )

        for exp, (tp, fp, fn, tn) in groups.items():
            if exp == "C":
                base_dir = work_root / "exp_C" / f"seed_{seed}" / "formal"
                seg_dir = base_dir / "finetune"
            else:
                folder = f"exp_{exp.replace('-', '_')}"
                base_dir = work_root / folder / f"seed_{seed}" / "formal"
                seg_dir = base_dir

            ckpt_path = seg_dir / "best_model.pth"
            ckpt_sha = _write_synthetic_ckpt_placeholder(ckpt_path, f"{exp}_{seed}")
            if exp == "B":
                b_ckpt_info[seed] = (ckpt_path, ckpt_sha)

            val_m = _make_metric_dict(tp + 4, max(1, fp - 1), max(1, fn - 1), tn, samples=4)
            nc_m = _make_metric_dict(tp, fp, fn, tn, samples=4)
            val_student_m = _make_metric_dict(max(1, tp - 3), fp + 1, fn + 1, tn, samples=4)

            run_cfg: dict[str, object] = {
                "seed": seed,
                "max_iters": 4000,
                "val_interval": 200,
                "batch_size": 4,
                "img_size": 512,
                "base_channels": 64,
                "lr": 0.001,
                "smoke_test": False,
                "overfit_test": False,
                "evaluation": "full_image_sliding_window",
                "optimizer_config": dict(EXPECTED_SGD_CONFIG),
                "scheduler_config": dict(EXPECTED_SCHEDULER_CONFIG),
            }

            if exp == "A":
                run_cfg.update(
                    {
                        "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
                        "split_sha256": split_sha,
                        "train_labeled": 2,
                    }
                )
            elif exp == "B":
                run_cfg.update(
                    {
                        "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
                        "method": "mean_teacher",
                        "split_sha256": split_sha,
                        "ema_decay": 0.99,
                        "conf_thresh": 0.95,
                        "unsup_weight": 1.0,
                        "rampup_iters": 1000,
                    }
                )
            elif exp == "B-continued":
                b_path, b_sha = b_ckpt_info[seed]
                run_cfg.update(
                    {
                        "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
                        "method": "mean_teacher_continued_control",
                        "split_sha256": split_sha,
                        "init_checkpoint": str(b_path),
                        "init_checkpoint_sha256": b_sha,
                        "additional_budget": 4000,
                        "ema_decay": 0.99,
                        "conf_thresh": 0.95,
                        "unsup_weight": 1.0,
                        "rampup_iters": 1000,
                    }
                )
            elif exp == "C":
                enc_path, enc_sha = simclr_enc_info[seed]
                run_cfg.update(
                    {
                        "stage": "finetune",
                        "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4_simclr_init",
                        "split_sha256": split_sha,
                        "encoder_checkpoint": str(enc_path),
                        "encoder_checkpoint_sha256": enc_sha,
                    }
                )
            elif exp == "D":
                enc_path, enc_sha = simclr_enc_info[seed]
                run_cfg.update(
                    {
                        "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4_simclr_init",
                        "method": "mean_teacher",
                        "split_sha256": split_sha,
                        "encoder_checkpoint": str(enc_path),
                        "encoder_checkpoint_sha256": enc_sha,
                        "ema_decay": 0.99,
                        "conf_thresh": 0.95,
                        "unsup_weight": 1.0,
                        "rampup_iters": 1000,
                    }
                )
            elif exp == "E":
                run_cfg.update(
                    {
                        "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
                        "method": "fully_supervised",
                        "train_manifest_sha256": train_manifest_sha,
                        "train_images_count": 10,
                    }
                )
            elif exp == "F":
                b_path, b_sha = b_ckpt_info[seed]
                run_cfg.update(
                    {
                        "experiment": "F",
                        "mode": "formal",
                        "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
                        "method": "mean_teacher_nc_uda",
                        "protocol": "Protocol 2 (NC Raleigh Unsupervised Domain Adaptation; Vegas val model selection)",
                        "selected_model_branch": "teacher",
                        "split_sha256": split_sha,
                        "raleigh_manifest_sha256": raleigh_manifest_sha,
                        "init_checkpoint": str(b_path),
                        "init_checkpoint_sha256": b_sha,
                        "additional_budget": 4000,
                        "ema_decay": 0.99,
                        "conf_thresh": 0.95,
                        "unsup_weight": 1.0,
                        "rampup_iters": 1000,
                    }
                )

            _write_json(seg_dir / "run_config.json", run_cfg)

            # History rows with actual schema variations (w_u vs lambda_u)
            if exp in {"B", "B-continued", "D"}:
                hist = [
                    {
                        "iter": 200,
                        "loss": 0.65,
                        "loss_sup": 0.50,
                        "loss_unsup": 0.15,
                        "w_u": 0.2,
                        "valid_pseudo_ratio": 0.62,
                        "building_pseudo_ratio": 0.14,
                        "vegas_val": val_student_m,
                        "vegas_val_student": val_student_m,
                    },
                    {
                        "iter": 4000,
                        "loss": 0.28,
                        "loss_sup": 0.20,
                        "loss_unsup": 0.08,
                        "w_u": 1.0,
                        "valid_pseudo_ratio": 0.88,
                        "building_pseudo_ratio": 0.18,
                        "vegas_val": val_m,
                        "vegas_val_student": val_student_m,
                    },
                ]
            elif exp == "F":
                hist = [
                    {
                        "iter": 200,
                        "loss": 0.55,
                        "loss_sup": 0.42,
                        "loss_unsup": 0.13,
                        "lambda_u": 0.2,
                        "lr": 0.00095,
                        "valid_pseudo_ratio": 0.58,
                        "building_pseudo_ratio": 0.12,
                        "elapsed_wall_sec": 45.0,
                        "vegas_val": val_student_m,
                        "vegas_val_student": val_student_m,
                    },
                    {
                        "iter": 4000,
                        "loss": 0.24,
                        "loss_sup": 0.18,
                        "loss_unsup": 0.06,
                        "lambda_u": 1.0,
                        "lr": 0.00001,
                        "valid_pseudo_ratio": 0.85,
                        "building_pseudo_ratio": 0.17,
                        "elapsed_wall_sec": 600.0,
                        "vegas_val": val_m,
                        "vegas_val_student": val_student_m,
                    },
                ]
            elif exp == "E":
                hist = [
                    {"iter": 200, "loss": 0.70, "main_loss": 0.52, "aux_loss": 0.45, "vegas_val": val_student_m},
                    {"iter": 4000, "loss": 0.22, "main_loss": 0.16, "aux_loss": 0.15, "vegas_val": val_m},
                ]
            else:
                hist = [
                    {"iter": 200, "loss": 0.72, "vegas_val": val_student_m},
                    {"iter": 4000, "loss": 0.31, "vegas_val": val_m},
                ]
            _write_jsonl(seg_dir / "history.jsonl", hist)

            summary_doc: dict[str, object] = {
                "experiment": exp,
                "seed": seed,
                "mode": "formal",
                "config": run_cfg,
                "best_vegas_building_iou": val_m["building_iou"],
                "vegas_val_metrics": val_m,
            }
            if exp in {"B", "B-continued", "D"}:
                summary_doc["selected_model"] = "teacher"
            if exp in {"B-continued", "F"}:
                b_path, b_sha = b_ckpt_info[seed]
                summary_doc["init_checkpoint"] = str(b_path)
                summary_doc["init_checkpoint_sha256"] = b_sha

            if exp == "F":
                summary_doc["selected_model"] = "teacher"
                summary_doc["total_training_wall_clock_sec"] = 612.5
                summary_doc["nc_charlotte_protocol2_metrics"] = None
                # Write F's explicit final_eval_summary.json with per_chip counts (2 blocks, 4 chips)
                per_chip_list = []
                # Split nc_m counts deterministically across 4 test chips (2 in block test_blk_0, 2 in test_blk_1)
                c_tp, c_fp, c_fn, c_tn = tp // 4, fp // 4, fn // 4, tn // 4
                rem = (tp % 4, fp % 4, fn % 4, tn % 4)
                for idx in range(4):
                    itp = c_tp + (rem[0] if idx == 0 else 0)
                    ifp = c_fp + (rem[1] if idx == 0 else 0)
                    ifn = c_fn + (rem[2] if idx == 0 else 0)
                    itn = c_tn + (rem[3] if idx == 0 else 0)
                    cm = compute_pooled_metrics_from_counts(itp, ifp, ifn, itn)
                    per_chip_list.append(
                        {
                            "index": idx,
                            "name": f"test_{idx:02d}",
                            "block": f"test_blk_{idx // 2}",
                            "tp": itp,
                            "fp": ifp,
                            "fn": ifn,
                            "tn": itn,
                            "gt_building_pixels": itp + ifn,
                            "pred_building_pixels": itp + ifp,
                            "building_iou": cm["building_iou"],
                            "building_dice": cm["building_dice"],
                        }
                    )
                final_eval_doc = {
                    "evaluation_mode": "explicit_eval_only",
                    "evaluated_checkpoint_path": str(ckpt_path),
                    "evaluated_checkpoint_sha256": ckpt_sha,
                    "seed": seed,
                    "selected_model": "teacher",
                    "model_selection_split": "SpaceNet Vegas val (building_iou of Teacher)",
                    "protocol": "Protocol 2 (NC Raleigh Unsupervised Domain Adaptation)",
                    "evaluation_config": {
                        "tile_size": 512,
                        "stride": 256,
                        "probability_threshold": 0.5,
                        "batch_size": 1,
                        "full_image_sliding_window": True,
                    },
                    "vegas_val_metrics": val_m,
                    "nc_charlotte_evaluation": {
                        "protocol": "Protocol 2 (NC Raleigh Unsupervised Domain Adaptation)",
                        "charlotte_image_count": 4,
                        "charlotte_manifest_sha256": nc_manifest_sha,
                        "metrics": nc_m,
                        "per_chip": per_chip_list,
                    },
                    "vegas_test_evaluation": {
                        "vegas_test_image_count": 2,
                        "metrics": _make_metric_dict(tp + 2, fp, fn, tn, samples=2),
                    },
                }
                _write_json(seg_dir / "final_evaluation" / "final_eval_summary.json", final_eval_doc)
                summary_doc["final_eval_only_summary"] = final_eval_doc
                summary_doc["nc_charlotte_protocol2_metrics"] = nc_m
            else:
                summary_doc["nc_charlotte_protocol1_metrics"] = nc_m

            _write_json(seg_dir / "metrics_summary.json", summary_doc)
            created[(exp, seed)] = {
                "base_dir": base_dir,
                "seg_dir": seg_dir,
                "ckpt_path": ckpt_path,
                "ckpt_sha": ckpt_sha,
                "nc_m": nc_m,
                "val_m": val_m,
            }

    # Add F's three_way_comparison_summary.json for seed 42 (covering B, B-continued, F)
    tw_groups = {}
    for gname, exp_key in (("B", "B"), ("B_continued", "B-continued"), ("F", "F")):
        info = created[(exp_key, 42)]
        tp = int(info["nc_m"]["tp"])
        fp = int(info["nc_m"]["fp"])
        fn = int(info["nc_m"]["fn"])
        tn = int(info["nc_m"]["tn"])
        c_tp, c_fp, c_fn, c_tn = tp // 4, fp // 4, fn // 4, tn // 4
        rem = (tp % 4, fp % 4, fn % 4, tn % 4)
        pc = []
        for idx in range(4):
            itp = c_tp + (rem[0] if idx == 0 else 0)
            ifp = c_fp + (rem[1] if idx == 0 else 0)
            ifn = c_fn + (rem[2] if idx == 0 else 0)
            itn = c_tn + (rem[3] if idx == 0 else 0)
            cm = compute_pooled_metrics_from_counts(itp, ifp, ifn, itn)
            pc.append(
                {
                    "index": idx,
                    "name": f"test_{idx:02d}",
                    "block": f"test_blk_{idx // 2}",
                    "tp": itp,
                    "fp": ifp,
                    "fn": ifn,
                    "tn": itn,
                    "gt_building_pixels": itp + ifn,
                    "pred_building_pixels": itp + ifp,
                    "building_iou": cm["building_iou"],
                    "building_dice": cm["building_dice"],
                }
            )
        tw_groups[gname] = {
            "status": "evaluated",
            "checkpoint_path": str(info["ckpt_path"]),
            "checkpoint_sha256": info["ckpt_sha"],
            "init_checkpoint_sha256": b_ckpt_info[42][1] if exp_key in {"B-continued", "F"} else None,
            "split_sha256": split_sha,
            "selected_model": "teacher",
            "protocol": (
                "Protocol 1 (Direct Cross-Domain)"
                if exp_key in {"B", "B-continued"}
                else "Protocol 2 (NC Raleigh Unsupervised Domain Adaptation)"
            ),
            "vegas_val_metrics": info["val_m"],
            "nc_charlotte_evaluation": {
                "charlotte_manifest_sha256": nc_manifest_sha,
                "metrics": info["nc_m"],
                "per_chip": pc,
            },
        }
    _write_json(
        work_root / "exp_F" / "three_way_comparison" / "three_way_comparison_summary.json",
        {
            "comparison_type": "three_way_B_Bcontinued_F",
            "evaluation_config": {
                "tile_size": 512,
                "stride": 256,
                "probability_threshold": 0.5,
                "batch_size": 1,
                "full_image_sliding_window": True,
                "split_sha256": split_sha,
            },
            "per_seed": {"42": {"seed": 42, "groups": tw_groups}},
        },
    )
    return created


class AnalysisPackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="synth_analysis_")
        self.tmp_root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_cpu_modules_do_not_import_training_dependencies(self) -> None:
        """Verify analysis_core, collect_results, compute_statistics, make_figures, build_report_assets never require torch/xla/mmseg."""
        for forbidden in ("torch_xla", "mmseg", "mmcv", "mmengine"):
            self.assertNotIn(forbidden, sys.modules)

    def test_empty_results_default_pipeline_succeeds_with_audit_and_planned_design(self) -> None:
        """Default no-result execution must succeed with audit report and planned design figure without fabricating results."""
        out_dir = self.tmp_root / "empty_out"
        res = build_report_assets.main(
            [
                "all",
                "--vegas_root",
                str(self.tmp_root / "missing_vegas"),
                "--nc_root",
                str(self.tmp_root / "missing_nc"),
                "--output_dir",
                str(out_dir),
            ]
        )
        inv = res["collection"]["source_inventory"]
        self.assertEqual(inv["total_runs_discovered"], 0)
        self.assertEqual(inv["publication_included_count"], 0)
        self.assertTrue((out_dir / "source_inventory.json").is_file())
        self.assertTrue((out_dir / "data_audit.json").is_file())
        self.assertTrue((out_dir / "run_audit.csv").is_file())
        self.assertTrue((out_dir / "metrics_per_seed.csv").is_file())
        self.assertTrue((out_dir / "summary_statistics.csv").is_file())
        self.assertTrue((out_dir / "comparability_audit.csv").is_file())
        self.assertTrue((out_dir / "paired_deltas.csv").is_file())
        self.assertFalse((out_dir / "per_chip_metrics.csv").exists())
        self.assertTrue((out_dir / "figure_manifest.json").is_file())
        self.assertTrue((out_dir / "captions.md").is_file())
        self.assertTrue((out_dir / "evidence_notes.md").is_file())
        self.assertTrue((out_dir / "limitations.md").is_file())

        manifest = res["figure_manifest"]
        self.assertEqual(manifest["generated_count"], 1)
        fig01 = [f for f in manifest["figures"] if f["figure_id"] == "fig01_experimental_design"][0]
        self.assertEqual(fig01["status"], "generated")
        self.assertIn("planned design", fig01["caption"].lower())
        for fmt in ("pdf", "svg", "png"):
            self.assertTrue((out_dir / "report_figures" / f"fig01_experimental_design.{fmt}").is_file())
            self.assertTrue((out_dir / "poster_figures" / f"fig01_experimental_design.{fmt}").is_file())

        # Performance figures must be skipped when no results exist
        for fig_id in ("fig03_vegas_val_and_test", "fig04_nc_charlotte_results", "fig05_paired_effects"):
            entry = [f for f in manifest["figures"] if f["figure_id"] == fig_id][0]
            self.assertEqual(entry["status"], "skipped")

        # Overwrite protection without --overwrite_analysis
        with self.assertRaises(FileExistsError):
            build_report_assets.main(["all", "--output_dir", str(out_dir)])

    def test_schema_adapters_all_seven_groups_and_c_pretrain_separation(self) -> None:
        """Verify adapters parse A, B, B-continued, C (pretrain+finetune), D, E, F (eval-only & 3-way)."""
        vegas_root = self.tmp_root / "vegas"
        nc_root = self.tmp_root / "nc"
        work_root = self.tmp_root / "work_dirs"
        split_sha = _create_synthetic_dataset(vegas_root, nc=False)
        _create_synthetic_dataset(nc_root, nc=True)
        _populate_synthetic_formal_runs(work_root, split_sha=split_sha)

        cfg = load_config(
            overrides={
                "paths": {
                    "result_roots": [str(work_root)],
                    "vegas_root": str(vegas_root),
                    "nc_root": str(nc_root),
                    "output_dir": str(self.tmp_root / "out_adapters"),
                }
            }
        )
        bundle = collect_results.collect_and_write(cfg)
        runs = bundle["normalized_runs"]["runs"]
        included = [r for r in runs if r["publication_included"]]
        # Seed 42 (7 groups) + Seed 43 (A,B,B-cont,C,E = 5) + Seed 44 (A,B,B-cont,C,E = 5) = 17
        self.assertEqual(len(included), 17)
        exps_present = {r["experiment"] for r in included}
        self.assertEqual(exps_present, set(CANONICAL_EXPERIMENTS))

        c_runs = [r for r in included if r["experiment"] == "C" and r["seed"] == 42]
        self.assertEqual(len(c_runs), 1)
        c_run = c_runs[0]
        self.assertEqual(c_run["stage"], "both")
        self.assertEqual(len(c_run["pretrain_history"]), 2)
        self.assertEqual(c_run["compute_budget"]["source_pretrain_iters"], 2000)
        self.assertEqual(c_run["compute_budget"]["segmentation_iters"], 4000)

        f_run = [r for r in included if r["experiment"] == "F" and r["seed"] == 42][0]
        self.assertEqual(f_run["selected_branch"], "teacher")
        self.assertIn("nc_charlotte", f_run["metrics"])
        self.assertIn("vegas_test", f_run["metrics"])
        self.assertIn("nc_charlotte", f_run["per_chip"])
        self.assertEqual(len(f_run["per_chip"]["nc_charlotte"]), 4)
        # Ensure history normalized w_u/lambda_u consistently
        b_run = [r for r in included if r["experiment"] == "B" and r["seed"] == 42][0]
        self.assertEqual(b_run["history"][0]["lambda_u"], 0.2)
        self.assertEqual(f_run["history"][0]["lambda_u"], 0.2)

    def test_diagnostic_exclusion_incomplete_unknown_mode_and_smoke_archive(self) -> None:
        """Exclude smoke, overfit, incomplete, unknown modes, smoke-named paths, and Charlotte selection leakage."""
        vegas_root = self.tmp_root / "vegas"
        nc_root = self.tmp_root / "nc"
        work_root = self.tmp_root / "work_dirs"
        split_sha = _create_synthetic_dataset(vegas_root, nc=False)
        _create_synthetic_dataset(nc_root, nc=True)

        # 1. Smoke run
        smoke_dir = work_root / "exp_A" / "seed_42" / "smoke"
        _write_json(smoke_dir / "run_config.json", {
            "seed": 42, "max_iters": 20, "batch_size": 2, "img_size": 512, "base_channels": 64,
            "smoke_test": True, "overfit_test": False, "split_sha256": split_sha,
            "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
            "optimizer_config": dict(EXPECTED_SGD_CONFIG), "scheduler_config": dict(EXPECTED_SCHEDULER_CONFIG),
        })
        _write_json(smoke_dir / "metrics_summary.json", {
            "experiment": "A", "seed": 42, "mode": "smoke",
            "vegas_val_metrics": _make_metric_dict(10, 5, 5, 80),
        })

        # 2. Overfit run
        overfit_dir = work_root / "exp_A" / "seed_42" / "overfit"
        _write_json(overfit_dir / "run_config.json", {
            "seed": 42, "max_iters": 200, "batch_size": 2, "img_size": 512, "base_channels": 64,
            "smoke_test": False, "overfit_test": True, "split_sha256": split_sha,
            "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
            "optimizer_config": dict(EXPECTED_SGD_CONFIG), "scheduler_config": dict(EXPECTED_SCHEDULER_CONFIG),
        })
        _write_json(overfit_dir / "metrics_summary.json", {
            "experiment": "A", "seed": 42, "mode": "overfit",
            "vegas_val_metrics": _make_metric_dict(10, 5, 5, 80),
        })

        # 3. Incomplete formal run (actual_last_iter < max_iters)
        inc_dir = work_root / "exp_B" / "seed_42" / "formal"
        _write_json(inc_dir / "run_config.json", {
            "seed": 42, "max_iters": 4000, "batch_size": 4, "img_size": 512, "base_channels": 64,
            "smoke_test": False, "overfit_test": False, "split_sha256": split_sha,
            "method": "mean_teacher", "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
            "optimizer_config": dict(EXPECTED_SGD_CONFIG), "scheduler_config": dict(EXPECTED_SCHEDULER_CONFIG),
        })
        _write_jsonl(inc_dir / "history.jsonl", [{"iter": 200, "loss": 0.5, "vegas_val": _make_metric_dict(10, 5, 5, 80)}])
        _write_json(inc_dir / "metrics_summary.json", {
            "experiment": "B", "seed": 42, "mode": "formal",
            "vegas_val_metrics": _make_metric_dict(10, 5, 5, 80),
        })

        # 4. Path containing 'smoke' even if claiming formal
        smoke_archive_dir = work_root / "archive_smoke_copy" / "exp_E" / "seed_42" / "formal"
        _write_json(smoke_archive_dir / "run_config.json", {
            "seed": 42, "max_iters": 4000, "batch_size": 4, "img_size": 512, "base_channels": 64,
            "smoke_test": False, "overfit_test": False, "train_manifest_sha256": "abc",
            "method": "fully_supervised", "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
            "optimizer_config": dict(EXPECTED_SGD_CONFIG), "scheduler_config": dict(EXPECTED_SCHEDULER_CONFIG),
        })
        _write_jsonl(smoke_archive_dir / "history.jsonl", [{"iter": 4000, "loss": 0.2, "vegas_val": _make_metric_dict(20, 5, 5, 80)}])
        _write_json(smoke_archive_dir / "metrics_summary.json", {
            "experiment": "E", "seed": 42, "mode": "formal",
            "vegas_val_metrics": _make_metric_dict(20, 5, 5, 80),
        })

        # 5. Unknown mode & missing optimizer
        unk_dir = work_root / "exp_A" / "seed_43" / "mystery"
        _write_json(unk_dir / "metrics_summary.json", {
            "experiment": "A", "seed": 43, "vegas_val_metrics": _make_metric_dict(10, 5, 5, 80),
        })

        cfg = load_config(
            overrides={
                "paths": {
                    "result_roots": [str(work_root)],
                    "vegas_root": str(vegas_root),
                    "nc_root": str(nc_root),
                    "output_dir": str(self.tmp_root / "out_excl"),
                }
            }
        )
        bundle = collect_results.collect_and_write(cfg)
        runs = bundle["normalized_runs"]["runs"]
        self.assertEqual(len(runs), 5)
        self.assertEqual(bundle["source_inventory"]["publication_included_count"], 0)
        reasons_joined = " | ".join(";".join(r["exclusion_reasons"]) for r in runs)
        self.assertIn("excluded_mode:smoke", reasons_joined)
        self.assertIn("excluded_mode:overfit", reasons_joined)
        self.assertIn("incomplete_run", reasons_joined)
        self.assertIn("diagnostic_path_or_archive_name", reasons_joined)
        self.assertIn("excluded_mode:unknown", reasons_joined)

    def test_malformed_json_out_of_range_and_non_finite_metrics(self) -> None:
        """Detect parse failures, out-of-range metrics, and non-finite metrics without defaulting to zero."""
        vegas_root = self.tmp_root / "vegas"
        nc_root = self.tmp_root / "nc"
        work_root = self.tmp_root / "work_dirs"
        split_sha = _create_synthetic_dataset(vegas_root, nc=False)
        _create_synthetic_dataset(nc_root, nc=True)

        bad_json_dir = work_root / "exp_A" / "seed_42" / "formal"
        bad_json_dir.mkdir(parents=True, exist_ok=True)
        (bad_json_dir / "metrics_summary.json").write_text("{corrupt json", encoding="utf-8")
        (bad_json_dir / "history.jsonl").write_text('{"iter": 4000}\n{bad_line\n', encoding="utf-8")

        bad_metric_dir = work_root / "exp_A" / "seed_43" / "formal"
        _write_json(bad_metric_dir / "run_config.json", {
            "seed": 43, "max_iters": 4000, "batch_size": 4, "img_size": 512, "base_channels": 64,
            "smoke_test": False, "overfit_test": False, "split_sha256": split_sha,
            "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
            "optimizer_config": dict(EXPECTED_SGD_CONFIG), "scheduler_config": dict(EXPECTED_SCHEDULER_CONFIG),
        })
        _write_jsonl(bad_metric_dir / "history.jsonl", [{"iter": 4000, "loss": 0.3}])
        _write_json(bad_metric_dir / "metrics_summary.json", {
            "experiment": "A", "seed": 43, "mode": "formal",
            "vegas_val_metrics": {
                "building_iou": 1.25,  # out of range [0, 1]
                "building_dice": float("nan") if False else "NaN",
                "tp": 10, "fp": 5, "fn": 5, "tn": 80, "samples": 4,
            },
        })

        cfg = load_config(
            overrides={
                "paths": {
                    "result_roots": [str(work_root)],
                    "vegas_root": str(vegas_root),
                    "nc_root": str(nc_root),
                    "output_dir": str(self.tmp_root / "out_malformed"),
                }
            }
        )
        bundle = collect_results.collect_and_write(cfg)
        inv = bundle["source_inventory"]
        self.assertGreaterEqual(len(inv["parse_failures"]), 2)
        self.assertEqual(inv["publication_included_count"], 0)
        r43 = [r for r in bundle["normalized_runs"]["runs"] if r["seed"] == 43][0]
        self.assertFalse(r43["publication_included"])
        self.assertTrue(any("metric_consistency_failure" in reason for reason in r43["exclusion_reasons"]))

    def test_duplicate_deduplication_and_conflicting_duplicate_rejection(self) -> None:
        """Identical copies across overlapping roots are deduplicated; conflicting copies are rejected, never averaged."""
        vegas_root = self.tmp_root / "vegas"
        nc_root = self.tmp_root / "nc"
        root1 = self.tmp_root / "root_one"
        root2 = self.tmp_root / "root_two"
        split_sha = _create_synthetic_dataset(vegas_root, nc=False)
        _create_synthetic_dataset(nc_root, nc=True)

        # Identical run copy for Exp A seed 42 in root1 and root2 (same checkpoint sha256 & metrics)
        for rbase in (root1, root2):
            d = rbase / "exp_A" / "seed_42" / "formal"
            _write_synthetic_ckpt_placeholder(d / "best_model.pth", "identical_A42")
            _write_json(d / "run_config.json", {
                "seed": 42, "max_iters": 4000, "batch_size": 4, "img_size": 512, "base_channels": 64,
                "smoke_test": False, "overfit_test": False, "split_sha256": split_sha,
                "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
                "optimizer_config": dict(EXPECTED_SGD_CONFIG), "scheduler_config": dict(EXPECTED_SCHEDULER_CONFIG),
            })
            _write_jsonl(d / "history.jsonl", [{"iter": 4000, "loss": 0.2}])
            _write_json(d / "metrics_summary.json", {
                "experiment": "A", "seed": 42, "mode": "formal",
                "vegas_val_metrics": _make_metric_dict(60, 15, 25, 400),
                "nc_charlotte_protocol1_metrics": _make_metric_dict(50, 20, 30, 400),
            })

        # Conflicting duplicate for Exp A seed 43 (same checkpoint bytes, DIFFERENT metrics)
        for tag_idx, (rbase, tp_val) in enumerate(((root1, 50), (root2, 90))):
            d = rbase / "exp_A" / "seed_43" / "formal"
            _write_synthetic_ckpt_placeholder(d / "best_model.pth", "same_ckpt_A43")
            _write_json(d / "run_config.json", {
                "seed": 43, "max_iters": 4000, "batch_size": 4, "img_size": 512, "base_channels": 64,
                "smoke_test": False, "overfit_test": False, "split_sha256": split_sha,
                "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
                "optimizer_config": dict(EXPECTED_SGD_CONFIG), "scheduler_config": dict(EXPECTED_SCHEDULER_CONFIG),
            })
            _write_jsonl(d / "history.jsonl", [{"iter": 4000, "loss": 0.2}])
            _write_json(d / "metrics_summary.json", {
                "experiment": "A", "seed": 43, "mode": "formal",
                "vegas_val_metrics": _make_metric_dict(tp_val, 15, 25, 400),
                "nc_charlotte_protocol1_metrics": _make_metric_dict(tp_val, 20, 30, 400),
            })

        cfg = load_config(
            overrides={
                "paths": {
                    "result_roots": [str(root1), str(root1), str(root2)],
                    "vegas_root": str(vegas_root),
                    "nc_root": str(nc_root),
                    "output_dir": str(self.tmp_root / "out_dups"),
                }
            }
        )
        bundle = collect_results.collect_and_write(cfg)
        inv = bundle["source_inventory"]
        # Seed 42 deduplicated to 1 included run; Seed 43 conflicting duplicates both excluded
        self.assertEqual(inv["publication_included_count"], 1)
        dup_statuses = {ev["status"] for ev in inv["duplicate_resolution_events"]}
        self.assertIn("deduplicated_identical", dup_statuses)
        self.assertIn("conflicting_duplicates_rejected", dup_statuses)

    def test_single_seed_sd_is_missing_not_zero_and_validation_test_separated(self) -> None:
        """With n=1, SD is None (empty string in CSV), never 0.0; best_vegas_building_iou stays separate from test."""
        s1 = summarize_series([0.625], ddof=1)
        self.assertEqual(s1["n"], 1)
        self.assertIsNone(s1["sd"])
        s2 = summarize_series([0.60, 0.70], ddof=1)
        self.assertAlmostEqual(s2["sd"], 0.07071067811865475, places=9)

        vegas_root = self.tmp_root / "vegas"
        nc_root = self.tmp_root / "nc"
        work_root = self.tmp_root / "work_dirs"
        split_sha = _create_synthetic_dataset(vegas_root, nc=False)
        _create_synthetic_dataset(nc_root, nc=True)

        # Single seed A without NC test metrics (only vegas_val)
        d = work_root / "exp_A" / "seed_42" / "formal"
        _write_synthetic_ckpt_placeholder(d / "best_model.pth", "A_single_42")
        _write_json(d / "run_config.json", {
            "seed": 42, "max_iters": 4000, "batch_size": 4, "img_size": 512, "base_channels": 64,
            "smoke_test": False, "overfit_test": False, "split_sha256": split_sha,
            "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
            "optimizer_config": dict(EXPECTED_SGD_CONFIG), "scheduler_config": dict(EXPECTED_SCHEDULER_CONFIG),
        })
        _write_jsonl(d / "history.jsonl", [{"iter": 4000, "loss": 0.25}])
        _write_json(d / "metrics_summary.json", {
            "experiment": "A", "seed": 42, "mode": "formal",
            "best_vegas_building_iou": 0.72,
            "vegas_val_metrics": _make_metric_dict(72, 10, 18, 400),
            "nc_charlotte_protocol1_metrics": None,
            "nc_status": "No reference masks; visualizations only",
        })

        out_dir = self.tmp_root / "out_single_sd"
        cfg = load_config(
            overrides={
                "paths": {
                    "result_roots": [str(work_root)],
                    "vegas_root": str(vegas_root),
                    "nc_root": str(nc_root),
                    "output_dir": str(out_dir),
                }
            }
        )
        collect_results.collect_and_write(cfg)
        stats = compute_statistics.compute_and_write_statistics(cfg)
        rows = stats["summary_stat_rows"]

        a_val = [r for r in rows if r["experiment"] == "A" and r["dataset_cohort"] == "vegas_val" and r["metric"] == "building_iou"][0]
        self.assertEqual(a_val["n"], 1)
        self.assertIsNone(a_val["sd"])
        self.assertEqual(a_val["missing_seeds"], "43;44")

        # Validation IoU must NEVER be flattened into nc_charlotte test cohort
        a_nc = [r for r in rows if r["experiment"] == "A" and r["dataset_cohort"] == "nc_charlotte" and r["metric"] == "building_iou"][0]
        self.assertEqual(a_nc["n"], 0)
        self.assertIsNone(a_nc["mean"])
        self.assertIsNone(a_nc["sd"])

        with (out_dir / "summary_statistics.csv").open("r", encoding="utf-8") as f:
            csv_rows = list(csv.DictReader(f))
        a_val_csv = [r for r in csv_rows if r["experiment"] == "A" and r["dataset_cohort"] == "vegas_val" and r["metric"] == "building_iou"][0]
        self.assertEqual(a_val_csv["sd"], "")

    def test_pooled_vs_macro_metrics_and_zero_denominator_policy(self) -> None:
        """Verify pooled building IoU differs from average per-chip IoU and zero-denom policy is preserved."""
        # Chip 1: large building, good IoU = 80 / (80 + 10 + 10) = 0.80
        # Chip 2: tiny building, poor IoU = 1 / (1 + 9 + 0) = 0.10
        # Macro mean per-chip IoU = (0.80 + 0.10) / 2 = 0.45
        # Pooled IoU = (80 + 1) / (80 + 1 + 10 + 9 + 10 + 0) = 81 / 110 = 0.7363636...
        c1 = compute_pooled_metrics_from_counts(80, 10, 10, 900, zero_denom_policy="return_zero")
        c2 = compute_pooled_metrics_from_counts(1, 9, 0, 990, zero_denom_policy="return_zero")
        pooled = compute_pooled_metrics_from_counts(81, 19, 10, 1890, zero_denom_policy="return_zero")
        macro_mean = 0.5 * (c1["building_iou"] + c2["building_iou"])
        self.assertAlmostEqual(macro_mean, 0.45, places=6)
        self.assertAlmostEqual(pooled["building_iou"], 81.0 / 110.0, places=6)
        self.assertNotAlmostEqual(macro_mean, pooled["building_iou"], places=2)

        # Zero denominator policy documentation check
        empty_zero = compute_pooled_metrics_from_counts(0, 0, 0, 100, zero_denom_policy="return_zero")
        self.assertEqual(empty_zero["building_iou"], 0.0)
        empty_none = compute_pooled_metrics_from_counts(0, 0, 0, 100, zero_denom_policy="return_none")
        self.assertIsNone(empty_none["building_iou"])

        consistency = check_metric_consistency(
            {"building_iou": 0.45, "tp": 81, "fp": 19, "fn": 10, "tn": 1890},
            zero_denom_policy="return_zero",
        )
        self.assertFalse(consistency["consistent"])

    def test_paired_eligibility_unmatched_seeds_and_lineage_checks(self) -> None:
        """Paired deltas require shared seed, manifest, inference, split hash, and lineage (B-ckpt / SimCLR)."""
        vegas_root = self.tmp_root / "vegas"
        nc_root = self.tmp_root / "nc"
        work_root = self.tmp_root / "work_dirs"
        split_sha = _create_synthetic_dataset(vegas_root, nc=False)
        _create_synthetic_dataset(nc_root, nc=True)
        created = _populate_synthetic_formal_runs(work_root, split_sha=split_sha)

        # Add an F run for seed 44 initialized from a WRONG B checkpoint sha256 (should be ineligible!)
        f44_dir = work_root / "exp_F" / "seed_44" / "formal"
        _write_synthetic_ckpt_placeholder(f44_dir / "best_model.pth", "F_44")
        f44_cfg = {
            "experiment": "F",
            "seed": 44,
            "mode": "formal",
            "max_iters": 4000,
            "val_interval": 200,
            "batch_size": 4,
            "img_size": 512,
            "base_channels": 64,
            "lr": 0.001,
            "smoke_test": False,
            "overfit_test": False,
            "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
            "method": "mean_teacher_nc_uda",
            "protocol": "Protocol 2 (NC Raleigh Unsupervised Domain Adaptation)",
            "selected_model_branch": "teacher",
            "split_sha256": split_sha,
            "raleigh_manifest_sha256": "raleigh_44",
            "init_checkpoint_sha256": "WRONG_B_CKPT_SHA256",
            "additional_budget": 4000,
            "ema_decay": 0.99,
            "conf_thresh": 0.95,
            "unsup_weight": 1.0,
            "rampup_iters": 1000,
            "optimizer_config": dict(EXPECTED_SGD_CONFIG),
            "scheduler_config": dict(EXPECTED_SCHEDULER_CONFIG),
        }
        _write_json(f44_dir / "run_config.json", f44_cfg)
        _write_jsonl(f44_dir / "history.jsonl", [{"iter": 4000, "loss": 0.25}])
        _write_json(f44_dir / "metrics_summary.json", {
            "experiment": "F", "seed": 44, "mode": "formal", "config": f44_cfg,
            "selected_model": "teacher",
            "vegas_val_metrics": _make_metric_dict(80, 10, 12, 398),
            "nc_charlotte_protocol2_metrics": _make_metric_dict(78, 10, 14, 398),
        })

        # Add a D run for seed 43 using a DIFFERENT SimCLR encoder sha256 than C seed 43 (should fail D_minus_C!)
        d43_dir = work_root / "exp_D" / "seed_43" / "formal"
        _write_synthetic_ckpt_placeholder(d43_dir / "best_model.pth", "D_43")
        d43_cfg = {
            "seed": 43,
            "max_iters": 4000,
            "val_interval": 200,
            "batch_size": 4,
            "img_size": 512,
            "base_channels": 64,
            "lr": 0.001,
            "smoke_test": False,
            "overfit_test": False,
            "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4_simclr_init",
            "method": "mean_teacher",
            "split_sha256": split_sha,
            "encoder_checkpoint_sha256": "DIFFERENT_SIMCLR_ENCODER_SHA256",
            "ema_decay": 0.99,
            "conf_thresh": 0.95,
            "unsup_weight": 1.0,
            "rampup_iters": 1000,
            "optimizer_config": dict(EXPECTED_SGD_CONFIG),
            "scheduler_config": dict(EXPECTED_SCHEDULER_CONFIG),
        }
        _write_json(d43_dir / "run_config.json", d43_cfg)
        _write_jsonl(d43_dir / "history.jsonl", [{"iter": 4000, "loss": 0.27}])
        _write_json(d43_dir / "metrics_summary.json", {
            "experiment": "D", "seed": 43, "mode": "formal", "config": d43_cfg,
            "selected_model": "teacher",
            "vegas_val_metrics": _make_metric_dict(76, 11, 15, 398),
            "nc_charlotte_protocol1_metrics": _make_metric_dict(74, 11, 17, 398),
        })

        out_dir = self.tmp_root / "out_paired"
        cfg = load_config(
            overrides={
                "paths": {
                    "result_roots": [str(work_root)],
                    "vegas_root": str(vegas_root),
                    "nc_root": str(nc_root),
                    "output_dir": str(out_dir),
                }
            }
        )
        collect_results.collect_and_write(cfg)
        stats = compute_statistics.compute_and_write_statistics(cfg)
        comp_rows = stats["comparability_rows"]
        paired_rows = stats["paired_delta_rows"]

        # F vs B-continued seed 42 eligible; seed 43 unknown (F missing); seed 44 ineligible (source B ckpt mismatch)
        f_bc_42 = [r for r in comp_rows if r["comparison_id"] == "F_minus_B-continued" and r["dataset_cohort"] == "nc_charlotte" and r["seed"] == 42][0]
        f_bc_43 = [r for r in comp_rows if r["comparison_id"] == "F_minus_B-continued" and r["dataset_cohort"] == "nc_charlotte" and r["seed"] == 43][0]
        f_bc_44 = [r for r in comp_rows if r["comparison_id"] == "F_minus_B-continued" and r["dataset_cohort"] == "nc_charlotte" and r["seed"] == 44][0]
        self.assertEqual(f_bc_42["eligibility_status"], "eligible")
        self.assertEqual(f_bc_43["eligibility_status"], "unknown")
        self.assertEqual(f_bc_44["eligibility_status"], "ineligible")
        self.assertIn("source_b_checkpoint_sha256_mismatch", f_bc_44["reasons"])

        # D vs C seed 43 must be ineligible due to SimCLR encoder mismatch, while D vs B seed 43 can still be checked
        d_c_43 = [r for r in comp_rows if r["comparison_id"] == "D_minus_C" and r["dataset_cohort"] == "nc_charlotte" and r["seed"] == 43][0]
        self.assertEqual(d_c_43["eligibility_status"], "ineligible")
        self.assertIn("simclr_encoder_sha256_mismatch", d_c_43["reasons"])

        # Paired summary for F_minus_B-continued must have n_pairs=1 (seed 42 only), excluded=43;44, sd=None
        f_bc_sum = [
            r for r in paired_rows
            if r["comparison_id"] == "F_minus_B-continued"
            and r["dataset_cohort"] == "nc_charlotte"
            and r["row_type"] == "summary"
            and r["metric"] == "building_iou"
        ][0]
        self.assertEqual(f_bc_sum["n_pairs"], 1)
        self.assertEqual(f_bc_sum["paired_seeds"], "42")
        self.assertEqual(f_bc_sum["excluded_or_unmatched_seeds"], "43;44")
        self.assertIsNone(f_bc_sum["sd_delta"])

        # Verify Charlotte leakage run is rejected by evaluate_pair_eligibility
        bad_run = dict(created[("A", 42)], model_selection_source="nc_charlotte_test_leakage")
        bad_run["protocol"] = "invalid_charlotte_selection_leakage"
        elig_leak = evaluate_pair_eligibility(
            bad_run,
            None,
            {"comparison_id": "B_minus_A", "lhs": "B", "rhs": "A"},
            "nc_charlotte",
            cfg=cfg,
        )
        self.assertEqual(elig_leak["status"], "unknown")

    def test_spatial_paired_bootstrap_reproducibility_and_absent_blocks(self) -> None:
        """Spatial block bootstrap uses identical sampled blocks for paired models, is reproducible, and omits when blocks absent/single."""
        lhs_chips = [
            {"name": "c0", "block_id": "blk_0", "block_source": "manifest_split_csv", "tp": 40, "fp": 5, "fn": 10, "tn": 200},
            {"name": "c1", "block_id": "blk_1", "block_source": "manifest_split_csv", "tp": 30, "fp": 8, "fn": 12, "tn": 200},
            {"name": "c2", "block_id": "blk_2", "block_source": "manifest_split_csv", "tp": 50, "fp": 4, "fn": 6, "tn": 200},
        ]
        rhs_chips = [
            {"name": "c0", "block_id": "blk_0", "block_source": "manifest_split_csv", "tp": 35, "fp": 10, "fn": 15, "tn": 195},
            {"name": "c1", "block_id": "blk_1", "block_source": "manifest_split_csv", "tp": 25, "fp": 10, "fn": 15, "tn": 200},
            {"name": "c2", "block_id": "blk_2", "block_source": "manifest_split_csv", "tp": 45, "fp": 7, "fn": 9, "tn": 199},
        ]

        res_a = spatial_block_bootstrap_ci(lhs_chips, metric="building_iou", n_iters=200, seed=42)
        res_b = spatial_block_bootstrap_ci(lhs_chips, metric="building_iou", n_iters=200, seed=42)
        self.assertEqual(res_a["status"], "computed")
        self.assertEqual(res_a["ci_low"], res_b["ci_low"])
        self.assertEqual(res_a["ci_high"], res_b["ci_high"])
        self.assertLessEqual(res_a["ci_low"], res_a["point_estimate"])
        self.assertLessEqual(res_a["point_estimate"], res_a["ci_high"])

        p_a = paired_spatial_block_bootstrap_ci(lhs_chips, rhs_chips, metric="building_iou", n_iters=200, seed=42)
        p_b = paired_spatial_block_bootstrap_ci(lhs_chips, rhs_chips, metric="building_iou", n_iters=200, seed=42)
        self.assertEqual(p_a["status"], "computed")
        self.assertEqual(p_a["ci_low"], p_b["ci_low"])
        self.assertEqual(p_a["ci_high"], p_b["ci_high"])
        self.assertGreater(p_a["point_delta"], 0.0)

        # Absent block IDs -> omitted (never fall back to chip-level independence)
        no_block_chips = [
            {"name": "c0", "block_id": "", "block_source": "missing", "tp": 40, "fp": 5, "fn": 10, "tn": 200},
            {"name": "c1", "block_id": "", "block_source": "missing", "tp": 30, "fp": 8, "fn": 12, "tn": 200},
        ]
        omitted_missing = spatial_block_bootstrap_ci(no_block_chips, metric="building_iou", n_iters=100, seed=42)
        self.assertEqual(omitted_missing["status"], "omitted")
        self.assertEqual(omitted_missing["reason"], "missing_spatial_block_id")

        # Chip fallback block IDs -> omitted
        fallback_chips = [
            {"name": "c0", "block_id": "c0", "block_source": "chip_fallback", "tp": 40, "fp": 5, "fn": 10, "tn": 200},
            {"name": "c1", "block_id": "c1", "block_source": "chip_fallback", "tp": 30, "fp": 8, "fn": 12, "tn": 200},
        ]
        omitted_fb = spatial_block_bootstrap_ci(fallback_chips, metric="building_iou", n_iters=100, seed=42)
        self.assertEqual(omitted_fb["status"], "omitted")
        self.assertEqual(omitted_fb["reason"], "block_id_is_chip_fallback_not_manifest_block")

        # Single block -> omitted
        one_block = [
            {"name": "c0", "block_id": "blk_0", "block_source": "manifest_split_csv", "tp": 40, "fp": 5, "fn": 10, "tn": 200},
            {"name": "c1", "block_id": "blk_0", "block_source": "manifest_split_csv", "tp": 30, "fp": 8, "fn": 12, "tn": 200},
        ]
        omitted_one = spatial_block_bootstrap_ci(one_block, metric="building_iou", n_iters=100, seed=42)
        self.assertEqual(omitted_one["status"], "omitted")
        self.assertEqual(omitted_one["reason"], "insufficient_spatial_blocks:1")

    def test_no_label_and_partial_label_dataset_audits(self) -> None:
        """Audit no-label NC test vs partial converted masks vs unconverted raw 0/255 masks."""
        vegas_root = self.tmp_root / "vegas"
        _create_synthetic_dataset(vegas_root, nc=False)

        # Case 1: No-label NC test (only images, no masks or masks_mmseg)
        nc_nolabel = self.tmp_root / "nc_nolabel"
        _create_synthetic_dataset(nc_nolabel, nc=True, include_masks_mmseg=False, include_raw_masks=False)
        audit_nl = collect_results.audit_single_dataset(nc_nolabel, "nc", nc=True)
        self.assertTrue(audit_nl["split_csv_valid"])
        self.assertEqual(audit_nl["mask_audit"]["test"]["status"], "no_masks_on_disk")

        # Case 2: Raw 0/255 masks present without masks_mmseg
        nc_raw = self.tmp_root / "nc_raw"
        _create_synthetic_dataset(nc_raw, nc=True, include_masks_mmseg=False, include_raw_masks=True)
        audit_raw = collect_results.audit_single_dataset(nc_raw, "nc", nc=True)
        self.assertEqual(audit_raw["mask_audit"]["test"]["status"], "raw_unconverted_masks_only")

        # Case 3: Partial masks_mmseg/test
        nc_partial = self.tmp_root / "nc_partial"
        _create_synthetic_dataset(nc_partial, nc=True, include_masks_mmseg=True)
        (nc_partial / "masks_mmseg" / "test" / "test_00.png").unlink()
        audit_part = collect_results.audit_single_dataset(nc_partial, "nc", nc=True)
        self.assertEqual(audit_part["mask_audit"]["test"]["status"], "partial_or_mismatched_converted_masks")

    def test_end_to_end_synthetic_pipeline_and_headless_plotting(self) -> None:
        """Run full synthetic end-to-end pipeline (collect -> statistics -> plots -> report-notes) headlessly."""
        vegas_root = self.tmp_root / "vegas"
        nc_root = self.tmp_root / "nc"
        work_root = self.tmp_root / "work_dirs"
        out_dir = self.tmp_root / "synthetic_e2e_output"

        split_sha = _create_synthetic_dataset(vegas_root, nc=False)
        _create_synthetic_dataset(nc_root, nc=True)
        created = _populate_synthetic_formal_runs(work_root, split_sha=split_sha)

        # Create synthetic 5-panel visualization assets for qualitative panel reuse test
        vis_pixels = [[120 for _ in range(90)] for _ in range(20)]
        for exp in ("A", "B", "F"):
            info = created[(exp, 42)]
            vdir = Path(info["seg_dir"]) / (
                "final_evaluation/nc_charlotte_visualizations" if exp == "F" else "nc_visualizations"
            )
            _write_minimal_png(vdir / "000_test_00.png", 90, 20, vis_pixels, rgb=True)
        _write_minimal_png(
            Path(created[("F", 42)]["seg_dir"]) / "final_evaluation" / "nc_charlotte_cases" / "failure_00_iou0.400_test_03.png",
            90,
            20,
            vis_pixels,
            rgb=True,
        )

        # Explicitly run end-to-end via CLI entrypoint
        res = build_report_assets.main(
            [
                "all",
                "--result_roots",
                str(work_root),
                "--vegas_root",
                str(vegas_root),
                "--nc_root",
                str(nc_root),
                "--output_dir",
                str(out_dir),
            ]
        )

        expected_outputs = (
            "source_inventory.json",
            "data_audit.json",
            "normalized_runs.json",
            "run_audit.csv",
            "metrics_per_seed.csv",
            "summary_statistics.csv",
            "paired_deltas.csv",
            "per_chip_metrics.csv",
            "comparability_audit.csv",
            "statistics_summary.json",
            "figure_manifest.json",
            "captions.md",
            "evidence_notes.md",
            "limitations.md",
        )
        for fname in expected_outputs:
            self.assertTrue((out_dir / fname).is_file(), f"Missing expected output: {fname}")

        manifest = res["figure_manifest"]
        gen_ids = {f["figure_id"] for f in manifest["figures"] if f["status"] == "generated"}
        expected_figs = {
            "fig01_experimental_design",
            "fig02_data_splits",
            "fig03_vegas_val_and_test",
            "fig04_nc_charlotte_results",
            "fig05_paired_effects",
            "fig06_three_way_fairness",
            "fig07_training_curves",
            "fig08_pseudo_label_dynamics",
            "fig09_per_chip_distributions",
            "fig10_measured_runtime",
            "fig11_qualitative_nc_panels",
        }
        self.assertEqual(gen_ids, expected_figs)

        # Verify PDF/SVG/PNG outputs + source CSVs + poster subset
        for fentry in manifest["figures"]:
            fid = fentry["figure_id"]
            self.assertIsNotNone(fentry["source_csv"])
            self.assertTrue(Path(fentry["source_csv"]["path"]).is_file())
            fmts = {rf["format"] for rf in fentry["report_files"]}
            self.assertEqual(fmts, {"pdf", "svg", "png"})
            for rf in fentry["report_files"]:
                self.assertTrue(Path(rf["path"]).is_file())
            if fentry["in_poster_subset"]:
                p_fmts = {pf["format"] for pf in fentry["poster_files"]}
                self.assertEqual(p_fmts, {"pdf", "svg", "png"})
                for pf in fentry["poster_files"]:
                    self.assertTrue(Path(pf["path"]).is_file())
            else:
                self.assertEqual(fentry["poster_files"], [])

        # Confirm evidence notes and limitations cite figure IDs and mandatory disclosures
        ev_text = (out_dir / "evidence_notes.md").read_text(encoding="utf-8")
        lim_text = (out_dir / "limitations.md").read_text(encoding="utf-8")
        self.assertIn("fig04", ev_text)
        self.assertIn("not a guaranteed performance upper bound", ev_text.lower())
        self.assertIn("percentile", lim_text.lower())
        self.assertIn("solar", lim_text.lower())
        self.assertIn("spatial", lim_text.lower())

        # Confirm output_dir protection refuses writing inside vegas_root or work_root
        with self.assertRaises(ValueError):
            build_report_assets.main(
                [
                    "collect",
                    "--result_roots",
                    str(work_root),
                    "--vegas_root",
                    str(vegas_root),
                    "--nc_root",
                    str(nc_root),
                    "--output_dir",
                    str(vegas_root),
                ]
            )

    def test_evaluate_module_is_not_imported_during_collection_or_plotting(self) -> None:
        """Ensure evaluate_checkpoints is never imported by collect/statistics/plots/notes."""
        self.assertNotIn("evaluate_checkpoints", sys.modules)

    def test_evaluate_runtime_dir_hash_isolation(self) -> None:
        """Verify evaluate_checkpoints rejects missing or mismatched common/hashes between A and BC_DE_F."""
        import evaluate_checkpoints

        rt_a = self.tmp_root / "rt_A"
        (rt_a / "common").mkdir(parents=True, exist_ok=True)
        for rel in EXPECTED_COMMON_HASHES["A_reference"]["files"]:
            (rt_a / rel).write_text("# wrong content\n", encoding="utf-8")

        with self.assertRaises(ValueError):
            evaluate_checkpoints.verify_runtime_directory("A", None)
        with self.assertRaises(RuntimeError):
            evaluate_checkpoints.verify_runtime_directory("A", rt_a)

        # Create a fake runtime dir matching expected hashes via mocked sha256_file
        with patch.object(
            evaluate_checkpoints,
            "sha256_file",
            side_effect=lambda p: EXPECTED_COMMON_HASHES["A_reference"]["files"].get(
                f"common/{Path(p).name}", "other"
            ),
        ):
            info = evaluate_checkpoints.verify_runtime_directory("A", rt_a)
            self.assertEqual(info["runtime_profile"], "A_reference")
            self.assertTrue(info["verified"])

    @unittest.skipUnless(HAS_TORCH and HAS_PIL and HAS_NUMPY, "Requires torch, Pillow, and numpy for inference contract tests")
    def test_evaluate_checkpoints_strict_manifest_and_tiled_inference(self) -> None:
        """Validate strict no-label, partial-mask, raw-mask, and tiled inference contracts."""
        import numpy as np
        from PIL import Image
        import torch
        import torch.nn as nn
        import evaluate_checkpoints

        class TinyPerfectModel(nn.Module):
            def __init__(self, base_channels: int = 8):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(1))
                self.base_channels = base_channels

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                red = x[:, 0:1] * 0.229 + 0.485
                return torch.cat([0.5 - red, red - 0.5], dim=1) * 20.0 * self.weight

        # 1. Valid labeled NC Charlotte evaluation with strict checkpoint + tiled inference
        nc_labeled = self.tmp_root / "nc_labeled"
        _create_synthetic_dataset(nc_labeled, nc=True, include_masks_mmseg=True, size=(20, 24))
        ckpt_path = self.tmp_root / "tiny_b.pth"
        model = TinyPerfectModel(base_channels=8)
        sd = model.state_dict()
        torch.save(
            {
                "iter": 4000,
                "state_dict": sd,
                "teacher_state_dict": sd,
                "selected_model": "teacher",
                "best_iou": 0.9,
                "config": {"seed": 42, "base_channels": 8, "smoke_test": False, "overfit_test": False},
            },
            ckpt_path,
        )

        eval_out = self.tmp_root / "eval_labeled_out"
        res = evaluate_checkpoints.evaluate_checkpoint(
            experiment="B",
            checkpoint_path=ckpt_path,
            dataset_root=nc_labeled,
            output_dir=eval_out,
            dataset_kind="nc",
            split="test",
            seed=42,
            base_channels=8,
            device="cpu",
            tile_size=16,
            stride=8,
            num_vis_samples=2,
            model_factory=TinyPerfectModel,
        )
        self.assertIsNotNone(res["metrics"])
        self.assertAlmostEqual(res["metrics"]["building_iou"], 1.0, places=6)
        self.assertTrue((eval_out / "per_chip_counts.csv").is_file())
        self.assertEqual(len(res["representative_visualizations"]), 2)
        self.assertTrue(all(Path(v["path"]).is_file() for v in res["representative_visualizations"]))

        # 2. All-missing masks permits visualizations with metrics=null
        nc_nolabel = self.tmp_root / "nc_eval_nolabel"
        _create_synthetic_dataset(nc_nolabel, nc=True, include_masks_mmseg=False, include_raw_masks=False, size=(20, 24))
        eval_nl_out = self.tmp_root / "eval_nolabel_out"
        res_nl = evaluate_checkpoints.evaluate_checkpoint(
            experiment="B",
            checkpoint_path=ckpt_path,
            dataset_root=nc_nolabel,
            output_dir=eval_nl_out,
            dataset_kind="nc",
            split="test",
            seed=42,
            base_channels=8,
            device="cpu",
            tile_size=16,
            stride=8,
            num_vis_samples=2,
            model_factory=TinyPerfectModel,
        )
        self.assertIsNone(res_nl["metrics"])
        self.assertEqual(len(res_nl["representative_visualizations"]), 2)

        # 3. Raw 0/255 masks without masks_mmseg must be rejected as conversion error
        nc_raw = self.tmp_root / "nc_eval_raw"
        _create_synthetic_dataset(nc_raw, nc=True, include_masks_mmseg=False, include_raw_masks=True, size=(20, 24))
        with self.assertRaises(ValueError):
            evaluate_checkpoints.validate_and_load_eval_manifest(nc_raw, dataset_kind="nc", split="test")

        # 4. Partial masks must be rejected
        nc_part = self.tmp_root / "nc_eval_partial"
        _create_synthetic_dataset(nc_part, nc=True, include_masks_mmseg=True, size=(20, 24))
        (nc_part / "masks_mmseg" / "test" / "test_00.png").unlink()
        with self.assertRaises(ValueError):
            evaluate_checkpoints.validate_and_load_eval_manifest(nc_part, dataset_kind="nc", split="test")

        # 5. Image/mask dimension mismatch must be rejected
        nc_mismatch = self.tmp_root / "nc_eval_mismatch"
        _create_synthetic_dataset(nc_mismatch, nc=True, include_masks_mmseg=True, size=(20, 24))
        Image.fromarray(np.zeros((10, 10), dtype=np.uint8)).save(nc_mismatch / "masks_mmseg" / "test" / "test_00.png")
        with self.assertRaises(ValueError):
            evaluate_checkpoints.validate_and_load_eval_manifest(nc_mismatch, dataset_kind="nc", split="test")


if __name__ == "__main__":
    unittest.main(verbosity=2)
