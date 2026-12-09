"""Synthetic CPU-only unit and end-to-end tests for the reproducible analysis package.

All fixtures in this test module are explicitly synthetic and isolated inside
temporary directories. Nothing produced here represents real experimental results,
real TPU executions, or real-data accuracy. Tests require only Python stdlib,
NumPy, Matplotlib, and Pillow (no pytest, PyTorch, torch_xla, or MMSegmentation).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ANALYSIS_DIR = Path(__file__).resolve().parent
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

from PIL import Image

import analysis_core as core
import build_report_assets as orchestrator
import collect_results as collector
import compute_statistics as stats_mod
import evaluate_checkpoints as eval_cli
import make_figures as plotter


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_metrics_dict(
    tp: int,
    fp: int,
    fn: int,
    tn: int,
    samples: int = 4,
) -> dict:
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    bg = tn / (tn + fp + fn) if (tn + fp + fn) > 0 else 0.0
    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "building_iou": iou,
        "building_dice": dice,
        "building_f1": dice,
        "building_precision": prec,
        "building_recall": rec,
        "miou": (iou + bg) / 2.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "samples": samples,
    }


def _write_png(path: Path, rgb: tuple[int, int, int] | None = None, mask_val: int | None = None, size: tuple[int, int] = (32, 32)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if mask_val is not None:
        im = Image.new("L", size, color=int(mask_val))
    else:
        im = Image.new("RGB", size, color=rgb or (120, 130, 140))
    im.save(path)


def _create_synthetic_datasets(
    base_dir: Path,
    *,
    include_blocks: bool = True,
    nc_test_mask_mode: str = "complete_01",
) -> tuple[Path, Path, Path, str]:
    """Build synthetic Vegas and NC directory trees with manifests and small PNGs."""
    vegas_root = base_dir / "spacenet_vegas"
    nc_root = base_dir / "nc"

    # Vegas: 10 train, 2 val, 2 test
    v_rows = []
    for split, cnt in (("train", 10), ("val", 2), ("test", 2)):
        for i in range(cnt):
            name = f"vegas_{split}_{i:02d}.png"
            _write_png(vegas_root / "images" / split / name, rgb=(100 + i, 110, 120))
            _write_png(vegas_root / "masks_mmseg" / split / name, mask_val=1 if i % 2 == 0 else 0)
            row = {"chip": name, "split": split}
            if include_blocks:
                row["block"] = f"v_{split}_blk_{i // 2}"
            v_rows.append(row)
    with (vegas_root / "split.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(v_rows[0].keys()))
        w.writeheader()
        w.writerows(v_rows)

    (vegas_root / "stats.json").write_text(
        json.dumps({"note": "synthetic percentile stats placeholder", "p2": 10, "p98": 240}),
        encoding="utf-8",
    )

    semi_seeds = {}
    for seed in (42, 43, 44):
        shift = seed - 42
        l_idx = [shift, shift + 1]
        labeled = [
            {
                "image": f"images/train/vegas_train_{i:02d}.png",
                "mask": f"masks_mmseg/train/vegas_train_{i:02d}.png",
            }
            for i in l_idx
        ]
        unlabeled = [
            {"image": f"images/train/vegas_train_{i:02d}.png"}
            for i in range(10)
            if i not in l_idx
        ]
        semi_seeds[str(seed)] = {"labeled": labeled, "unlabeled": unlabeled}
    split_json = vegas_root / "semi_splits.json"
    split_json.write_text(json.dumps({"l_ratio": 0.2, "seeds": semi_seeds}, indent=2), encoding="utf-8")
    split_sha = _sha256_bytes(split_json.read_bytes())

    # NC: 4 train (Raleigh), 2 val (Durham), 4 test (Charlotte)
    nc_rows = []
    city_map = {"train": "Raleigh", "val": "Durham", "test": "Charlotte"}
    for split, cnt in (("train", 4), ("val", 2), ("test", 4)):
        for i in range(cnt):
            name = f"nc_{split}_{i:02d}.png"
            _write_png(nc_root / "images" / split / name, rgb=(90, 100 + i, 110))
            if split != "test":
                _write_png(nc_root / "masks_mmseg" / split / name, mask_val=1 if i % 2 == 0 else 0)
            else:
                if nc_test_mask_mode == "complete_01":
                    _write_png(nc_root / "masks_mmseg" / "test" / name, mask_val=1 if i % 2 == 0 else 0)
                elif nc_test_mask_mode == "partial_01":
                    if i < 2:
                        _write_png(nc_root / "masks_mmseg" / "test" / name, mask_val=1)
                elif nc_test_mask_mode == "raw_255_only":
                    _write_png(nc_root / "masks" / "test" / name, mask_val=255 if i % 2 == 0 else 0)
                elif nc_test_mask_mode == "no_masks":
                    pass
                else:
                    raise ValueError(f"Unsupported nc_test_mask_mode: {nc_test_mask_mode}")
            row = {"chip": name, "split": split, "city": city_map[split]}
            if include_blocks:
                row["block"] = f"nc_{split}_blk_{i // 2}"
            nc_rows.append(row)

    with (nc_root / "split.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(nc_rows[0].keys()))
        w.writeheader()
        w.writerows(nc_rows)

    return vegas_root, nc_root, split_json, split_sha


def _standard_sgd_cfg() -> dict:
    return {
        "name": "SGD",
        "lr": 0.001,
        "momentum": 0.0,
        "dampening": 0.0,
        "weight_decay": 0.0001,
        "nesterov": False,
        "foreach": False,
    }


def _standard_sched_cfg() -> dict:
    return {"name": "polynomial", "power": 0.9, "warmup_iters": 0}


def _write_history(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _write_dummy_five_panel(path: Path) -> None:
    _write_png(path, rgb=(40, 120, 180), size=(160, 40))


def _create_synthetic_runs(
    work_root: Path,
    vegas_root: Path,
    nc_root: Path,
    split_sha: str,
    seeds: tuple[int, ...] = (42, 43),
) -> dict[str, str]:
    """Create synthetic formal runs covering A, B, B-continued, C, D, E, F plus diagnostics."""
    hashes: dict[str, str] = {}
    vegas_train_pngs = sorted((vegas_root / "images" / "train").glob("*.png"))
    e_manifest_sha = core.sha256_text("\n".join(f"{p.name},{p.stat().st_size}" for p in vegas_train_pngs))
    raleigh_pngs = sorted((nc_root / "images" / "train").glob("*.png"))
    raleigh_manifest_sha = core.sha256_text("\n".join(f"images/train/{p.name}:{p.stat().st_size}" for p in raleigh_pngs))
    charlotte_pngs = sorted((nc_root / "images" / "test").glob("*.png"))
    charlotte_manifest_sha = core.sha256_text("\n".join(f"images/test/{p.name}:{p.stat().st_size}" for p in charlotte_pngs))

    for idx_s, seed in enumerate(seeds):
        offset = idx_s * 15
        # Experiment A
        a_dir = work_root / "exp_A" / f"seed_{seed}" / "formal"
        a_dir.mkdir(parents=True, exist_ok=True)
        (a_dir / "best_model.pth").write_bytes(f"SYNTH_A_CKPT_{seed}".encode("utf-8"))
        a_val = _make_metrics_dict(420 + offset, 180, 220, 1200, samples=2)
        a_nc = _make_metrics_dict(300 + offset, 220, 300, 1200, samples=4)
        a_cfg = {
            "seed": seed,
            "base_channels": 64,
            "img_size": 512,
            "batch_size": 4,
            "max_iters": 4000,
            "val_interval": 200,
            "lr": 0.001,
            "smoke_test": False,
            "overfit_test": False,
            "split_sha256": split_sha,
            "train_labeled": 2,
            "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
            "evaluation": "full_image_sliding_window",
            "optimizer_config": _standard_sgd_cfg(),
            "scheduler_config": _standard_sched_cfg(),
        }
        (a_dir / "run_config.json").write_text(json.dumps(a_cfg, indent=2), encoding="utf-8")
        _write_history(a_dir / "history.jsonl", [{"iter": 2000, "loss": 0.61, "vegas_val": a_val}, {"iter": 4000, "loss": 0.45, "vegas_val": a_val}])
        (a_dir / "metrics_summary.json").write_text(
            json.dumps(
                {
                    "experiment": "A",
                    "seed": seed,
                    "mode": "formal",
                    "config": a_cfg,
                    "best_vegas_building_iou": a_val["building_iou"],
                    "vegas_val_metrics": a_val,
                    "nc_charlotte_protocol1_metrics": a_nc,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        _write_dummy_five_panel(a_dir / "nc_visualizations" / "000_nc_test_00.png")

        # Experiment B (source checkpoint for B-continued and F)
        b_dir = work_root / "exp_B" / f"seed_{seed}" / "formal"
        b_dir.mkdir(parents=True, exist_ok=True)
        b_ckpt = b_dir / "best_model.pth"
        b_ckpt.write_bytes(f"SYNTH_B_CKPT_{seed}".encode("utf-8"))
        b_ckpt_sha = _sha256_bytes(b_ckpt.read_bytes())
        hashes[f"B_{seed}"] = b_ckpt_sha
        b_val = _make_metrics_dict(480 + offset, 160, 190, 1200, samples=2)
        b_nc = _make_metrics_dict(340 + offset, 200, 270, 1200, samples=4)
        b_cfg = {
            "seed": seed,
            "base_channels": 64,
            "img_size": 512,
            "batch_size": 4,
            "max_iters": 4000,
            "val_interval": 200,
            "lr": 0.001,
            "ema_decay": 0.99,
            "conf_thresh": 0.95,
            "unsup_weight": 1.0,
            "rampup_iters": 1000,
            "smoke_test": False,
            "overfit_test": False,
            "split_sha256": split_sha,
            "train_labeled": 2,
            "train_unlabeled": 8,
            "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
            "method": "mean_teacher",
            "evaluation": "full_image_sliding_window",
            "optimizer_config": _standard_sgd_cfg(),
            "scheduler_config": _standard_sched_cfg(),
        }
        (b_dir / "run_config.json").write_text(json.dumps(b_cfg, indent=2), encoding="utf-8")
        _write_history(
            b_dir / "history.jsonl",
            [
                {
                    "iter": 2000,
                    "loss": 0.55,
                    "loss_sup": 0.42,
                    "loss_unsup": 0.13,
                    "w_u": 1.0,
                    "valid_pseudo_ratio": 0.62,
                    "building_pseudo_ratio": 0.19,
                    "vegas_val": _make_metrics_dict(440 + offset, 170, 210, 1200, samples=2),
                    "vegas_val_student": _make_metrics_dict(430 + offset, 175, 215, 1200, samples=2),
                },
                {
                    "iter": 4000,
                    "loss": 0.39,
                    "loss_sup": 0.31,
                    "loss_unsup": 0.08,
                    "w_u": 1.0,
                    "valid_pseudo_ratio": 0.74,
                    "building_pseudo_ratio": 0.22,
                    "vegas_val": b_val,
                    "vegas_val_student": _make_metrics_dict(465 + offset, 165, 195, 1200, samples=2),
                },
            ],
        )
        (b_dir / "metrics_summary.json").write_text(
            json.dumps(
                {
                    "experiment": "B",
                    "seed": seed,
                    "mode": "formal",
                    "config": b_cfg,
                    "selected_model": "teacher",
                    "best_vegas_building_iou": b_val["building_iou"],
                    "vegas_val_metrics": b_val,
                    "nc_charlotte_protocol1_metrics": b_nc,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        _write_dummy_five_panel(b_dir / "nc_visualizations" / "000_nc_test_00.png")

        # Experiment B-continued
        bc_dir = work_root / "exp_B_continued" / f"seed_{seed}" / "formal"
        bc_dir.mkdir(parents=True, exist_ok=True)
        (bc_dir / "best_model.pth").write_bytes(f"SYNTH_BC_CKPT_{seed}".encode("utf-8"))
        bc_val = _make_metrics_dict(495 + offset, 155, 185, 1200, samples=2)
        bc_nc = _make_metrics_dict(350 + offset, 195, 260, 1200, samples=4)
        bc_cfg = {
            **b_cfg,
            "method": "mean_teacher_continued_control",
            "init_checkpoint_sha256": b_ckpt_sha,
            "additional_budget": 4000,
        }
        (bc_dir / "run_config.json").write_text(json.dumps(bc_cfg, indent=2), encoding="utf-8")
        _write_history(
            bc_dir / "history.jsonl",
            [
                {
                    "iter": 4000,
                    "loss": 0.36,
                    "loss_sup": 0.29,
                    "loss_unsup": 0.07,
                    "w_u": 1.0,
                    "valid_pseudo_ratio": 0.78,
                    "building_pseudo_ratio": 0.23,
                    "vegas_val": bc_val,
                    "vegas_val_student": _make_metrics_dict(480 + offset, 160, 190, 1200, samples=2),
                }
            ],
        )
        (bc_dir / "metrics_summary.json").write_text(
            json.dumps(
                {
                    "experiment": "B-continued",
                    "seed": seed,
                    "mode": "formal",
                    "config": bc_cfg,
                    "init_checkpoint_sha256": b_ckpt_sha,
                    "selected_model": "teacher",
                    "best_vegas_building_iou": bc_val["building_iou"],
                    "vegas_val_metrics": bc_val,
                    "nc_charlotte_protocol1_metrics": bc_nc,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        _write_dummy_five_panel(bc_dir / "nc_visualizations" / "000_nc_test_00.png")

        # Experiment C (pretrain/ + finetune/)
        c_pre = work_root / "exp_C" / f"seed_{seed}" / "formal" / "pretrain"
        c_ft = work_root / "exp_C" / f"seed_{seed}" / "formal" / "finetune"
        c_pre.mkdir(parents=True, exist_ok=True)
        c_ft.mkdir(parents=True, exist_ok=True)
        enc_file = c_pre / "simclr_encoder.pth"
        enc_file.write_bytes(f"SYNTH_SIMCLR_ENC_{seed}".encode("utf-8"))
        enc_sha = _sha256_bytes(enc_file.read_bytes())
        hashes[f"ENC_{seed}"] = enc_sha

        pt_cfg = {
            "seed": seed,
            "stage": "pretrain",
            "base_channels": 64,
            "img_size": 512,
            "batch_size": 4,
            "simclr_iters": 2000,
            "simclr_lr": 0.001,
            "split_sha256": split_sha,
            "architecture": "mmseg_1.2.2_unet_encoder_simclr",
            "optimizer_config": _standard_sgd_cfg(),
            "scheduler_config": _standard_sched_cfg(),
        }
        (c_pre / "pretrain_config.json").write_text(json.dumps(pt_cfg, indent=2), encoding="utf-8")
        _write_history(c_pre / "pretrain_history.jsonl", [{"iter": 1000, "loss": 1.85, "lr": 0.0006}, {"iter": 2000, "loss": 1.42, "lr": 0.0001}])

        (c_ft / "best_model.pth").write_bytes(f"SYNTH_C_FT_{seed}".encode("utf-8"))
        c_val = _make_metrics_dict(455 + offset, 170, 200, 1200, samples=2)
        c_nc = _make_metrics_dict(325 + offset, 210, 280, 1200, samples=4)
        c_ft_cfg = {
            "seed": seed,
            "stage": "finetune",
            "base_channels": 64,
            "img_size": 512,
            "batch_size": 4,
            "max_iters": 4000,
            "val_interval": 200,
            "lr": 0.001,
            "smoke_test": False,
            "overfit_test": False,
            "split_sha256": split_sha,
            "encoder_checkpoint_sha256": enc_sha,
            "train_labeled": 2,
            "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4_simclr_init",
            "evaluation": "full_image_sliding_window",
            "optimizer_config": _standard_sgd_cfg(),
            "scheduler_config": _standard_sched_cfg(),
        }
        (c_ft / "run_config.json").write_text(json.dumps(c_ft_cfg, indent=2), encoding="utf-8")
        _write_history(c_ft / "history.jsonl", [{"iter": 4000, "loss": 0.42, "vegas_val": c_val}])
        (c_ft / "metrics_summary.json").write_text(
            json.dumps(
                {
                    "experiment": "C",
                    "seed": seed,
                    "mode": "formal",
                    "config": c_ft_cfg,
                    "best_vegas_building_iou": c_val["building_iou"],
                    "vegas_val_metrics": c_val,
                    "nc_charlotte_protocol1_metrics": c_nc,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Experiment D (shares C's SimCLR encoder SHA256)
        d_dir = work_root / "exp_D" / f"seed_{seed}" / "formal"
        d_dir.mkdir(parents=True, exist_ok=True)
        (d_dir / "best_model.pth").write_bytes(f"SYNTH_D_CKPT_{seed}".encode("utf-8"))
        d_val = _make_metrics_dict(505 + offset, 150, 175, 1200, samples=2)
        d_nc = _make_metrics_dict(365 + offset, 190, 250, 1200, samples=4)
        d_cfg = {
            **b_cfg,
            "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4_simclr_init",
            "encoder_checkpoint_sha256": enc_sha,
        }
        (d_dir / "run_config.json").write_text(json.dumps(d_cfg, indent=2), encoding="utf-8")
        _write_history(
            d_dir / "history.jsonl",
            [
                {
                    "iter": 4000,
                    "loss": 0.35,
                    "loss_sup": 0.28,
                    "loss_unsup": 0.07,
                    "w_u": 1.0,
                    "valid_pseudo_ratio": 0.77,
                    "building_pseudo_ratio": 0.24,
                    "vegas_val": d_val,
                    "vegas_val_student": _make_metrics_dict(495 + offset, 155, 180, 1200, samples=2),
                }
            ],
        )
        (d_dir / "metrics_summary.json").write_text(
            json.dumps(
                {
                    "experiment": "D",
                    "seed": seed,
                    "mode": "formal",
                    "config": d_cfg,
                    "selected_model": "teacher",
                    "best_vegas_building_iou": d_val["building_iou"],
                    "vegas_val_metrics": d_val,
                    "nc_charlotte_protocol1_metrics": d_nc,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Experiment E (100% Vegas reference)
        e_dir = work_root / "exp_E" / f"seed_{seed}" / "formal"
        e_dir.mkdir(parents=True, exist_ok=True)
        (e_dir / "best_model.pth").write_bytes(f"SYNTH_E_CKPT_{seed}".encode("utf-8"))
        e_val = _make_metrics_dict(540 + offset, 140, 150, 1200, samples=2)
        e_nc = _make_metrics_dict(385 + offset, 185, 235, 1200, samples=4)
        e_cfg = {
            "seed": seed,
            "base_channels": 64,
            "img_size": 512,
            "batch_size": 4,
            "max_iters": 4000,
            "val_interval": 200,
            "lr": 0.001,
            "smoke_test": False,
            "overfit_test": False,
            "train_manifest_sha256": e_manifest_sha,
            "train_images_count": 10,
            "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
            "method": "fully_supervised",
            "evaluation": "full_image_sliding_window",
            "optimizer_config": _standard_sgd_cfg(),
            "scheduler_config": _standard_sched_cfg(),
        }
        (e_dir / "run_config.json").write_text(json.dumps(e_cfg, indent=2), encoding="utf-8")
        _write_history(e_dir / "history.jsonl", [{"iter": 4000, "loss": 0.30, "main_loss": 0.24, "aux_loss": 0.15, "vegas_val": e_val}])
        (e_dir / "metrics_summary.json").write_text(
            json.dumps(
                {
                    "experiment": "E",
                    "seed": seed,
                    "mode": "formal",
                    "config": e_cfg,
                    "best_vegas_building_iou": e_val["building_iou"],
                    "vegas_val_metrics": e_val,
                    "nc_charlotte_protocol1_metrics": e_nc,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Experiment F (training dir + final_eval_summary.json with per_chip + vegas_test)
        f_dir = work_root / "exp_F" / f"seed_{seed}" / "formal"
        f_eval_dir = f_dir / "final_evaluation"
        f_eval_dir.mkdir(parents=True, exist_ok=True)
        f_ckpt = f_dir / "best_model.pth"
        f_ckpt.write_bytes(f"SYNTH_F_CKPT_{seed}".encode("utf-8"))
        f_ckpt_sha = _sha256_bytes(f_ckpt.read_bytes())

        f_val = _make_metrics_dict(500 + offset, 152, 180, 1200, samples=2)
        f_vtest = _make_metrics_dict(490 + offset, 158, 188, 1200, samples=2)
        chip_counts = [
            (100 + offset // 4, 40, 50, 300),
            (110 + offset // 4, 45, 55, 300),
            (95 + offset // 4, 45, 60, 300),
            (95 + offset // 4, 50, 65, 300),
        ]
        f_per_chip = []
        tp_s = fp_s = fn_s = tn_s = 0
        for ci, (ctp, cfp, cfn, ctn) in enumerate(chip_counts):
            tp_s += ctp
            fp_s += cfp
            fn_s += cfn
            tn_s += ctn
            f_per_chip.append(
                {
                    "index": ci,
                    "name": f"nc_test_{ci:02d}",
                    "block": f"nc_test_blk_{ci // 2}",
                    "tp": ctp,
                    "fp": cfp,
                    "fn": cfn,
                    "tn": ctn,
                    "gt_building_pixels": ctp + cfn,
                    "pred_building_pixels": ctp + cfp,
                    "building_iou": ctp / (ctp + cfp + cfn),
                    "building_dice": (2 * ctp) / (2 * ctp + cfp + cfn),
                }
            )
        f_nc = _make_metrics_dict(tp_s, fp_s, fn_s, tn_s, samples=4)

        f_cfg = {
            "experiment": "F",
            "mode": "formal",
            "seed": seed,
            "base_channels": 64,
            "img_size": 512,
            "batch_size": 4,
            "max_iters": 4000,
            "val_interval": 200,
            "lr": 0.001,
            "ema_decay": 0.99,
            "conf_thresh": 0.95,
            "unsup_weight": 1.0,
            "rampup_iters": 1000,
            "rampup_type": "linear",
            "smoke_test": False,
            "overfit_test": False,
            "source_b_is_diagnostic": False,
            "init_checkpoint_sha256": b_ckpt_sha,
            "split_sha256": split_sha,
            "raleigh_manifest_sha256": raleigh_manifest_sha,
            "train_labeled_count": 2,
            "train_unlabeled_raleigh_count": 4,
            "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
            "method": "mean_teacher_nc_uda",
            "evaluation": "full_image_sliding_window",
            "optimizer_config": _standard_sgd_cfg(),
            "scheduler_config": _standard_sched_cfg(),
        }
        (f_dir / "run_config.json").write_text(json.dumps(f_cfg, indent=2), encoding="utf-8")
        _write_history(
            f_dir / "history.jsonl",
            [
                {
                    "iter": 2000,
                    "loss": 0.44,
                    "loss_sup": 0.32,
                    "loss_unsup": 0.12,
                    "lambda_u": 1.0,
                    "lr": 0.0005,
                    "valid_pseudo_ratio": 0.68,
                    "building_pseudo_ratio": 0.21,
                    "step_wall_sec": 1.25,
                    "val_wall_sec": 3.5,
                    "elapsed_wall_sec": 2500.0,
                    "vegas_val": _make_metrics_dict(480 + offset, 158, 185, 1200, samples=2),
                    "vegas_val_student": _make_metrics_dict(470 + offset, 162, 190, 1200, samples=2),
                },
                {
                    "iter": 4000,
                    "loss": 0.34,
                    "loss_sup": 0.27,
                    "loss_unsup": 0.07,
                    "lambda_u": 1.0,
                    "lr": 0.0001,
                    "valid_pseudo_ratio": 0.79,
                    "building_pseudo_ratio": 0.25,
                    "step_wall_sec": 1.20,
                    "val_wall_sec": 3.4,
                    "elapsed_wall_sec": 4800.0,
                    "vegas_val": f_val,
                    "vegas_val_student": _make_metrics_dict(488 + offset, 156, 184, 1200, samples=2),
                },
            ],
        )
        (f_dir / "metrics_summary.json").write_text(
            json.dumps(
                {
                    "experiment": "F",
                    "seed": seed,
                    "mode": "formal",
                    "protocol": core.PROTOCOL_2,
                    "config": f_cfg,
                    "init_checkpoint_sha256": b_ckpt_sha,
                    "selected_model": "teacher",
                    "best_iter": 4000,
                    "best_vegas_building_iou": f_val["building_iou"],
                    "vegas_val_metrics": f_val,
                    "total_training_wall_clock_sec": 4800.0,
                    "nc_charlotte_protocol2_metrics": None,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (f_eval_dir / "final_eval_summary.json").write_text(
            json.dumps(
                {
                    "evaluation_mode": "explicit_eval_only",
                    "evaluated_checkpoint_sha256": f_ckpt_sha,
                    "seed": seed,
                    "selected_model": "teacher",
                    "model_selection_split": "SpaceNet Vegas val (Teacher building_iou)",
                    "protocol": core.PROTOCOL_2,
                    "evaluation_config": {
                        "tile_size": 512,
                        "stride": 256,
                        "probability_threshold": 0.5,
                        "batch_size": 1,
                        "full_image_sliding_window": True,
                    },
                    "vegas_val_metrics": f_val,
                    "nc_charlotte_evaluation": {
                        "protocol": core.PROTOCOL_2,
                        "charlotte_image_count": 4,
                        "charlotte_manifest_sha256": charlotte_manifest_sha,
                        "reference_masks_available": True,
                        "metrics": f_nc,
                        "per_chip": f_per_chip,
                    },
                    "vegas_test_evaluation": {
                        "vegas_test_image_count": 2,
                        "metrics": f_vtest,
                    },
                    "source_checkpoint_config": f_cfg,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        _write_dummy_five_panel(f_eval_dir / "nc_charlotte_visualizations" / "000_nc_test_00.png")
        _write_dummy_five_panel(f_eval_dir / "nc_charlotte_cases" / "failure_00_iou0.250_nc_test_00.png")

    # Add a smoke run for A that must be excluded from publication outputs by default
    smoke_dir = work_root / "exp_A" / "seed_42" / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    smoke_cfg = {
        "seed": 42,
        "base_channels": 64,
        "img_size": 512,
        "batch_size": 2,
        "max_iters": 20,
        "val_interval": 10,
        "lr": 0.001,
        "smoke_test": True,
        "overfit_test": False,
        "split_sha256": split_sha,
        "train_labeled": 2,
        "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
        "optimizer_config": _standard_sgd_cfg(),
        "scheduler_config": _standard_sched_cfg(),
    }
    smoke_val = _make_metrics_dict(100, 100, 100, 500, samples=2)
    (smoke_dir / "run_config.json").write_text(json.dumps(smoke_cfg, indent=2), encoding="utf-8")
    _write_history(smoke_dir / "history.jsonl", [{"iter": 20, "loss": 0.9, "vegas_val": smoke_val}])
    (smoke_dir / "metrics_summary.json").write_text(
        json.dumps(
            {
                "experiment": "A",
                "seed": 42,
                "mode": "smoke",
                "config": smoke_cfg,
                "best_vegas_building_iou": smoke_val["building_iou"],
                "vegas_val_metrics": smoke_val,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return hashes


class AnalysisPackageTests(unittest.TestCase):
    def test_empty_no_result_execution_produces_planned_design_and_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "empty_analysis_out"
            cfg = core.load_analysis_config(None)
            cfg["output_dir"] = str(out_dir)

            res = orchestrator.run_all(cfg, output_dir=out_dir, overwrite=False, formats=["png", "pdf", "svg"])
            inv = res["collection"]["source_inventory"]
            self.assertEqual(inv["status"], "no_runs_collected")
            self.assertEqual(inv["canonical_eligible_count"], 0)
            self.assertEqual(len(res["collection"]["metrics_per_seed_rows"]), 0)
            self.assertEqual(len(res["statistics"]["summary_statistics_rows"]), 0)

            mf = res["plots"]["figure_manifest"]
            fig_by_id = {f["figure_id"]: f for f in mf["figures"]}
            self.assertEqual(fig_by_id["fig_01_experimental_design"]["status"], "generated")
            self.assertIn("Planned design only", fig_by_id["fig_01_experimental_design"]["caption"])
            self.assertEqual(fig_by_id["fig_03_vegas_val_and_test"]["status"], "omitted")
            self.assertEqual(fig_by_id["fig_04_nc_charlotte"]["status"], "omitted")

            for req_name in (
                "source_inventory.json",
                "data_audit.json",
                "run_audit.csv",
                "metrics_per_seed.csv",
                "summary_statistics.csv",
                "paired_deltas.csv",
                "comparability_audit.csv",
                "figure_manifest.json",
                "captions.md",
                "evidence_notes.md",
                "limitations.md",
            ):
                self.assertTrue((out_dir / req_name).is_file(), f"Missing deliverable: {req_name}")
            notes = (out_dir / "evidence_notes.md").read_text(encoding="utf-8")
            self.assertIn("NO VERIFIED FORMAL RUNS COLLECTED", notes)

    def test_schema_adapters_all_experiments_and_c_pretrain_separation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            vegas_root, nc_root, split_json, split_sha = _create_synthetic_datasets(base)
            work_root = base / "work_dirs"
            _create_synthetic_runs(work_root, vegas_root, nc_root, split_sha, seeds=(42,))

            # Also add a three_way_comparison_summary.json matching the same B, B-continued, F runs
            comp_dir = work_root / "exp_F" / "three_way_comparison"
            comp_dir.mkdir(parents=True, exist_ok=True)
            f_eval_doc = json.loads(
                (work_root / "exp_F" / "seed_42" / "formal" / "final_evaluation" / "final_eval_summary.json").read_text(encoding="utf-8")
            )
            b_sum = json.loads((work_root / "exp_B" / "seed_42" / "formal" / "metrics_summary.json").read_text(encoding="utf-8"))
            bc_sum = json.loads((work_root / "exp_B_continued" / "seed_42" / "formal" / "metrics_summary.json").read_text(encoding="utf-8"))
            f_sum = json.loads((work_root / "exp_F" / "seed_42" / "formal" / "metrics_summary.json").read_text(encoding="utf-8"))
            b_ckpt_sha = _sha256_bytes((work_root / "exp_B" / "seed_42" / "formal" / "best_model.pth").read_bytes())
            bc_ckpt_sha = _sha256_bytes((work_root / "exp_B_continued" / "seed_42" / "formal" / "best_model.pth").read_bytes())
            f_ckpt_sha = _sha256_bytes((work_root / "exp_F" / "seed_42" / "formal" / "best_model.pth").read_bytes())

            three_way_doc = {
                "evaluation_config": {"tile_size": 512, "stride": 256, "probability_threshold": 0.5, "split_sha256": split_sha},
                "per_seed": {
                    "42": {
                        "seed": 42,
                        "groups": {
                            "B": {
                                "status": "evaluated",
                                "checkpoint_sha256": b_ckpt_sha,
                                "split_sha256": split_sha,
                                "selected_model": "teacher",
                                "protocol": core.PROTOCOL_1,
                                "vegas_val_metrics": b_sum["vegas_val_metrics"],
                                "nc_charlotte_evaluation": {
                                    "protocol": core.PROTOCOL_1,
                                    "metrics": b_sum["nc_charlotte_protocol1_metrics"],
                                },
                            },
                            "B_continued": {
                                "status": "evaluated",
                                "checkpoint_sha256": bc_ckpt_sha,
                                "init_checkpoint_sha256": b_ckpt_sha,
                                "split_sha256": split_sha,
                                "selected_model": "teacher",
                                "protocol": core.PROTOCOL_1,
                                "vegas_val_metrics": bc_sum["vegas_val_metrics"],
                                "nc_charlotte_evaluation": {
                                    "protocol": core.PROTOCOL_1,
                                    "metrics": bc_sum["nc_charlotte_protocol1_metrics"],
                                },
                            },
                            "F": {
                                "status": "evaluated",
                                "checkpoint_sha256": f_ckpt_sha,
                                "init_checkpoint_sha256": b_ckpt_sha,
                                "split_sha256": split_sha,
                                "selected_model": "teacher",
                                "protocol": core.PROTOCOL_2,
                                "vegas_val_metrics": f_sum["vegas_val_metrics"],
                                "nc_charlotte_evaluation": f_eval_doc["nc_charlotte_evaluation"],
                                "vegas_test_evaluation": f_eval_doc["vegas_test_evaluation"],
                            },
                        },
                    }
                },
            }
            (comp_dir / "three_way_comparison_summary.json").write_text(json.dumps(three_way_doc, indent=2), encoding="utf-8")

            cfg = core.load_analysis_config(None)
            cfg["paths"] = {"result_roots": [str(work_root)], "vegas_root": str(vegas_root), "nc_root": str(nc_root), "split_json": str(split_json)}
            out_dir = base / "analysis_out"
            col = collector.run_collection(cfg, output_dir=out_dir, write_outputs=True)
            inv = col["source_inventory"]

            canonical_exps = {r["experiment"] for r in inv["canonical_runs"]}
            self.assertEqual(canonical_exps, set(core.EXPERIMENTS_ORDER))

            # C pretrain stage must remain excluded as a separate pretrain record, while finetune holds pretrain_history
            c_pretrain_runs = [r for r in inv["runs"] if r["experiment"] == "C" and r["stage"] == "pretrain"]
            self.assertEqual(len(c_pretrain_runs), 1)
            self.assertFalse(c_pretrain_runs[0]["publication_eligible"])
            self.assertIn("pretrain_stage_only_no_segmentation_eval", c_pretrain_runs[0]["exclusion_reasons"])

            c_ft = next(r for r in inv["canonical_runs"] if r["experiment"] == "C")
            self.assertIsNotNone(c_ft["pretrain_history"])
            self.assertNotEqual(c_ft["pretrain_history"]["rows"][0]["loss"], c_ft["history"]["rows"][0]["loss"])

            # Smoke run excluded by default
            smoke_runs = [r for r in inv["runs"] if r["mode"] == "smoke"]
            self.assertEqual(len(smoke_runs), 1)
            self.assertFalse(smoke_runs[0]["publication_eligible"])

            # Single-seed SD must be missing/blank (None / ""), never 0.0
            stat_res = stats_mod.run_statistics(cfg, input_dir=out_dir, output_dir=out_dir, write_outputs=True)
            for row in stat_res["summary_statistics_rows"]:
                self.assertEqual(row["n"], 1)
                self.assertIsNone(row["sd_sample_ddof1"])
            csv_rows = core.read_csv_rows(out_dir / "summary_statistics.csv")
            self.assertTrue(all(r["sd_sample_ddof1"] == "" for r in csv_rows))

    def test_malformed_nonfinite_incomplete_and_diagnostic_b_init_exclusions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            vegas_root, nc_root, split_json, split_sha = _create_synthetic_datasets(base)
            work_root = base / "work_dirs"

            # 1. Corrupt JSON + malformed JSONL + non-finite/out-of-range metric
            bad_a = work_root / "exp_A" / "seed_42" / "formal"
            bad_a.mkdir(parents=True, exist_ok=True)
            (bad_a / "run_config.json").write_text("{corrupt json", encoding="utf-8")
            (bad_a / "history.jsonl").write_text('{"iter": 4000, "loss": 0.5}\n{bad_line\n', encoding="utf-8")
            (bad_a / "metrics_summary.json").write_text(
                json.dumps({"experiment": "A", "seed": 42, "mode": "formal", "vegas_val_metrics": {"building_iou": 1.25}}),
                encoding="utf-8",
            )

            # 2. Incomplete training run (last_iter < max_iters)
            inc_e = work_root / "exp_E" / "seed_42" / "formal"
            inc_e.mkdir(parents=True, exist_ok=True)
            e_cfg = {
                "seed": 42, "base_channels": 64, "img_size": 512, "batch_size": 4,
                "max_iters": 4000, "val_interval": 200, "smoke_test": False, "overfit_test": False,
                "method": "fully_supervised", "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
                "optimizer_config": _standard_sgd_cfg(), "scheduler_config": _standard_sched_cfg(),
            }
            e_val = _make_metrics_dict(200, 100, 100, 500, samples=2)
            (inc_e / "run_config.json").write_text(json.dumps(e_cfg), encoding="utf-8")
            _write_history(inc_e / "history.jsonl", [{"iter": 1000, "loss": 0.7, "vegas_val": e_val}])
            (inc_e / "metrics_summary.json").write_text(
                json.dumps({"experiment": "E", "seed": 42, "mode": "formal", "config": e_cfg, "vegas_val_metrics": e_val}),
                encoding="utf-8",
            )

            # 3. Formal F initialized from a diagnostic B checkpoint
            bad_f = work_root / "exp_F" / "seed_42" / "formal"
            bad_f.mkdir(parents=True, exist_ok=True)
            f_cfg = {
                "seed": 42, "base_channels": 64, "img_size": 512, "batch_size": 4,
                "max_iters": 4000, "val_interval": 200, "smoke_test": False, "overfit_test": False,
                "source_b_is_diagnostic": True, "split_sha256": split_sha,
                "method": "mean_teacher_nc_uda", "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
                "optimizer_config": _standard_sgd_cfg(), "scheduler_config": _standard_sched_cfg(),
            }
            (bad_f / "run_config.json").write_text(json.dumps(f_cfg), encoding="utf-8")
            _write_history(bad_f / "history.jsonl", [{"iter": 4000, "loss": 0.4, "vegas_val": e_val}])
            (bad_f / "metrics_summary.json").write_text(
                json.dumps({"experiment": "F", "seed": 42, "mode": "formal", "config": f_cfg, "vegas_val_metrics": e_val}),
                encoding="utf-8",
            )

            # 4. Run inside an archive directory named "smoke" even if config says smoke_test=False
            smoke_named = work_root / "archive_smoke_copy" / "exp_B" / "seed_42" / "formal"
            smoke_named.mkdir(parents=True, exist_ok=True)
            b_cfg = {
                "seed": 42, "base_channels": 64, "img_size": 512, "batch_size": 4,
                "max_iters": 4000, "val_interval": 200, "smoke_test": False, "overfit_test": False,
                "split_sha256": split_sha, "method": "mean_teacher",
                "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
                "optimizer_config": _standard_sgd_cfg(), "scheduler_config": _standard_sched_cfg(),
            }
            (smoke_named / "run_config.json").write_text(json.dumps(b_cfg), encoding="utf-8")
            _write_history(smoke_named / "history.jsonl", [{"iter": 4000, "loss": 0.4, "vegas_val": e_val}])
            (smoke_named / "metrics_summary.json").write_text(
                json.dumps({"experiment": "B", "seed": 42, "config": b_cfg, "vegas_val_metrics": e_val}),
                encoding="utf-8",
            )

            cfg = core.load_analysis_config(None)
            cfg["paths"] = {"result_roots": [str(work_root)], "vegas_root": str(vegas_root), "nc_root": str(nc_root), "split_json": str(split_json)}
            col = collector.run_collection(cfg, output_dir=base / "out", write_outputs=True)
            inv = col["source_inventory"]
            self.assertEqual(inv["canonical_eligible_count"], 0)

            reasons_by_exp = {r["experiment"]: r["exclusion_reasons"] for r in inv["runs"]}
            self.assertIn("parse_errors_present", reasons_by_exp["A"])
            self.assertIn("invalid_metrics_vegas_val", reasons_by_exp["A"])
            self.assertIn("incomplete_training_iters:1000<4000", reasons_by_exp["E"])
            self.assertIn("formal_run_initialized_from_diagnostic_B_checkpoint", reasons_by_exp["F"])
            self.assertIn("non_formal_mode:smoke", reasons_by_exp["B"])

    def test_duplicate_identical_and_conflicting_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            vegas_root, nc_root, split_json, split_sha = _create_synthetic_datasets(base)
            root1 = base / "root1"
            root2 = base / "root2"
            _create_synthetic_runs(root1, vegas_root, nc_root, split_sha, seeds=(42,))

            # Copy identical Exp A into root2 -> should deduplicate cleanly keeping canonical copy
            a1 = root1 / "exp_A" / "seed_42" / "formal"
            a2 = root2 / "exp_A_copy" / "seed_42" / "formal"
            a2.mkdir(parents=True, exist_ok=True)
            for fname in ("run_config.json", "history.jsonl", "metrics_summary.json", "best_model.pth"):
                (a2 / fname).write_bytes((a1 / fname).read_bytes())

            # Copy conflicting Exp B into root2 (different metric & checkpoint) -> both must be rejected
            b1 = root1 / "exp_B" / "seed_42" / "formal"
            b2 = root2 / "exp_B_conflict" / "seed_42" / "formal"
            b2.mkdir(parents=True, exist_ok=True)
            for fname in ("run_config.json", "history.jsonl"):
                (b2 / fname).write_bytes((b1 / fname).read_bytes())
            (b2 / "best_model.pth").write_bytes(b"DIFFERENT_B_CKPT")
            b2_sum = json.loads((b1 / "metrics_summary.json").read_text(encoding="utf-8"))
            b2_sum["vegas_val_metrics"] = _make_metrics_dict(600, 100, 100, 1200, samples=2)
            b2_sum["best_vegas_building_iou"] = b2_sum["vegas_val_metrics"]["building_iou"]
            (b2 / "metrics_summary.json").write_text(json.dumps(b2_sum), encoding="utf-8")

            cfg = core.load_analysis_config(None)
            cfg["paths"] = {"result_roots": [str(root1), str(root2)], "vegas_root": str(vegas_root), "nc_root": str(nc_root), "split_json": str(split_json)}
            col = collector.run_collection(cfg, output_dir=base / "out", write_outputs=True)
            inv = col["source_inventory"]

            dup_by_key = {d["dedup_key"]: d for d in inv["duplicate_audit"]}
            self.assertEqual(dup_by_key["A|42|formal|segmentation"]["resolution"], "kept_canonical_identical_copy")
            self.assertEqual(dup_by_key["B|42|formal|segmentation"]["resolution"], "rejected_all_conflicting_duplicates")

            canonical_exps = {r["experiment"] for r in inv["canonical_runs"]}
            self.assertIn("A", canonical_exps)
            self.assertNotIn("B", canonical_exps)

    def test_pooled_vs_macro_metrics_and_zero_denominator_policies(self) -> None:
        # Pooled IoU = sum(TP)/(sum(TP)+sum(FP)+sum(FN)) != average per-chip IoU
        chip1 = {"tp": 90, "fp": 10, "fn": 0, "tn": 900, "building_iou": 0.9}
        chip2 = {"tp": 10, "fp": 190, "fn": 0, "tn": 800, "building_iou": 0.05}
        pooled_iou = (90 + 10) / (90 + 10 + 10 + 190 + 0 + 0)
        macro_iou = (0.9 + 0.05) / 2.0
        self.assertAlmostEqual(pooled_iou, 1.0 / 3.0)
        self.assertAlmostEqual(macro_iou, 0.475)
        self.assertNotAlmostEqual(pooled_iou, macro_iou)

        # Validation rejects macro IoU disguised as pooled metrics when counts are present
        fake_reported = _make_metrics_dict(100, 200, 0, 1700, samples=2)
        fake_reported["building_iou"] = macro_iou
        chk = core.validate_metric_dict(fake_reported, context="macro_vs_pooled")
        self.assertFalse(chk["valid"])
        self.assertFalse(chk["consistent_with_pooled_counts"])

        # Zero-denominator policy for pooled metrics (0.0)
        zero_pooled = core.compute_pooled_metrics_from_counts(0, 0, 0, 1000, zero_denom_value=0.0)
        self.assertEqual(zero_pooled["building_iou"], 0.0)
        self.assertIn("zero_denominator:building_iou", zero_pooled["zero_denominator_flags"])

    def test_validation_test_and_protocol_2b_separation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            vegas_root, nc_root, split_json, split_sha = _create_synthetic_datasets(base)
            work_root = base / "work_dirs"
            _create_synthetic_runs(work_root, vegas_root, nc_root, split_sha, seeds=(42, 43))

            # Add a separate Protocol 2b (Durham target-validation) F seed 44 run
            f_dur_dir = work_root / "exp_F_durham" / "seed_44" / "formal"
            f_dur_dir.mkdir(parents=True, exist_ok=True)
            b42_sha = _sha256_bytes((work_root / "exp_B" / "seed_42" / "formal" / "best_model.pth").read_bytes())
            val_m = _make_metrics_dict(460, 160, 190, 1200, samples=2)
            nc_m = _make_metrics_dict(360, 190, 240, 1200, samples=4)
            f_dur_cfg = {
                "experiment": "F", "mode": "formal", "seed": 44, "base_channels": 64,
                "img_size": 512, "batch_size": 4, "max_iters": 4000, "val_interval": 200,
                "smoke_test": False, "overfit_test": False, "split_sha256": split_sha,
                "init_checkpoint_sha256": b42_sha, "method": "mean_teacher_nc_uda",
                "architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
                "optimizer_config": _standard_sgd_cfg(), "scheduler_config": _standard_sched_cfg(),
            }
            (f_dur_dir / "run_config.json").write_text(json.dumps(f_dur_cfg), encoding="utf-8")
            _write_history(f_dur_dir / "history.jsonl", [{"iter": 4000, "loss": 0.37, "vegas_val": val_m}])
            (f_dur_dir / "metrics_summary.json").write_text(
                json.dumps(
                    {
                        "experiment": "F",
                        "seed": 44,
                        "mode": "formal",
                        "model_selection_split": "NC Durham val (target-validation)",
                        "config": f_dur_cfg,
                        "vegas_val_metrics": val_m,
                        "nc_charlotte_protocol2_metrics": nc_m,
                    }
                ),
                encoding="utf-8",
            )

            cfg = core.load_analysis_config(None)
            cfg["paths"] = {"result_roots": [str(work_root)], "vegas_root": str(vegas_root), "nc_root": str(nc_root), "split_json": str(split_json)}
            out_dir = base / "out"
            col = collector.run_collection(cfg, output_dir=out_dir, write_outputs=True)
            stat = stats_mod.run_statistics(cfg, input_dir=out_dir, output_dir=out_dir, write_outputs=True)

            # Protocol 2 and Protocol 2b must remain separate summary rows
            f_char_rows = [
                r
                for r in stat["summary_statistics_rows"]
                if r["experiment"] == "F" and r["cohort"] == "nc_charlotte" and r["metric"] == "building_iou"
            ]
            protos = {r["protocol"] for r in f_char_rows}
            self.assertEqual(protos, {core.PROTOCOL_2, core.PROTOCOL_2_DURHAM})

            # Vegas val vs Vegas test must remain separate cohorts
            cohorts = {r["cohort"] for r in col["metrics_per_seed_rows"]}
            self.assertIn("vegas_val", cohorts)
            self.assertIn("vegas_test", cohorts)
            self.assertIn("nc_charlotte", cohorts)

    def test_paired_eligibility_unmatched_seeds_and_lineage_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            vegas_root, nc_root, split_json, split_sha = _create_synthetic_datasets(base)
            work_root = base / "work_dirs"
            _create_synthetic_runs(work_root, vegas_root, nc_root, split_sha, seeds=(42, 43))

            # Break seed 43 F vs B-continued init_checkpoint_sha256 match
            f43_cfg_path = work_root / "exp_F" / "seed_43" / "formal" / "run_config.json"
            f43_cfg = json.loads(f43_cfg_path.read_text(encoding="utf-8"))
            f43_cfg["init_checkpoint_sha256"] = "0" * 64
            f43_cfg_path.write_text(json.dumps(f43_cfg, indent=2), encoding="utf-8")

            # Remove seed 43 A so B-A has only 1 eligible pair (seed 42) and seed 43 unmatched
            import shutil
            shutil.rmtree(work_root / "exp_A" / "seed_43")

            cfg = core.load_analysis_config(None)
            cfg["paths"] = {"result_roots": [str(work_root)], "vegas_root": str(vegas_root), "nc_root": str(nc_root), "split_json": str(split_json)}
            out_dir = base / "out"
            collector.run_collection(cfg, output_dir=out_dir, write_outputs=True)
            stat = stats_mod.run_statistics(cfg, input_dir=out_dir, output_dir=out_dir, write_outputs=True)

            comp_rows = stat["comparability_audit_rows"]
            f_bc_42 = next(r for r in comp_rows if r["comparison"] == "F_minus_B_continued" and r["seed"] == 42 and r["cohort"] == "nc_charlotte")
            f_bc_43 = next(r for r in comp_rows if r["comparison"] == "F_minus_B_continued" and r["seed"] == 43 and r["cohort"] == "nc_charlotte")
            self.assertEqual(f_bc_42["eligibility"], "eligible")
            self.assertTrue(f_bc_42["compute_controlled"])
            self.assertEqual(f_bc_43["eligibility"], "ineligible")
            self.assertIn("F_and_B_continued_init_checkpoint_sha256_mismatch", f_bc_43["reasons"])

            f_b_42 = next(r for r in comp_rows if r["comparison"] == "F_minus_B" and r["seed"] == 42 and r["cohort"] == "nc_charlotte")
            self.assertEqual(f_b_42["eligibility"], "eligible")
            self.assertFalse(f_b_42["compute_controlled"])

            # Check B_minus_A summary: n_pairs=1 -> sd_sample_delta_ddof1 must be None, excluded=[43, 44]
            ba_sum = next(
                r for r in stat["paired_deltas_rows"]
                if r["row_type"] == "summary" and r["comparison"] == "B_minus_A"
                and r["cohort"] == "nc_charlotte" and r["metric"] == "building_iou"
            )
            self.assertEqual(ba_sum["n_pairs"], 1)
            self.assertIsNone(ba_sum["sd_sample_delta_ddof1"])
            self.assertEqual(ba_sum["paired_seeds"], [42])
            self.assertEqual(ba_sum["excluded_or_unmatched_seeds"], [43, 44])

    def test_spatial_block_bootstrap_reproducibility_and_omission_guards(self) -> None:
        chips_a = [
            {"name": "c0", "block": "blk_1", "tp": 80, "fp": 20, "fn": 10, "tn": 500},
            {"name": "c1", "block": "blk_1", "tp": 70, "fp": 15, "fn": 25, "tn": 500},
            {"name": "c2", "block": "blk_2", "tp": 60, "fp": 25, "fn": 20, "tn": 500},
            {"name": "c3", "block": "blk_3", "tp": 90, "fp": 10, "fn": 15, "tn": 500},
        ]
        chips_b = [
            {"name": "c0", "block": "blk_1", "tp": 70, "fp": 25, "fn": 20, "tn": 500},
            {"name": "c1", "block": "blk_1", "tp": 65, "fp": 20, "fn": 30, "tn": 500},
            {"name": "c2", "block": "blk_2", "tp": 55, "fp": 30, "fn": 25, "tn": 500},
            {"name": "c3", "block": "blk_3", "tp": 85, "fp": 15, "fn": 20, "tn": 500},
        ]
        blk_map = {"c0": "blk_1", "c1": "blk_1", "c2": "blk_2", "c3": "blk_3"}

        ci1 = core.spatial_block_bootstrap_ci(chips_a, block_lookup=blk_map, bootstrap_iters=200, seed=77)
        ci2 = core.spatial_block_bootstrap_ci(chips_a, block_lookup=blk_map, bootstrap_iters=200, seed=77)
        self.assertTrue(ci1["computed"])
        self.assertEqual(ci1["num_blocks"], 3)
        self.assertEqual(ci1["metrics"]["building_iou"], ci2["metrics"]["building_iou"])

        pci1 = core.paired_spatial_block_bootstrap_ci(chips_a, chips_b, block_lookup=blk_map, bootstrap_iters=200, seed=77)
        pci2 = core.paired_spatial_block_bootstrap_ci(chips_a, chips_b, block_lookup=blk_map, bootstrap_iters=200, seed=77)
        self.assertTrue(pci1["computed"])
        self.assertEqual(pci1["metrics"]["building_iou"], pci2["metrics"]["building_iou"])

        # Absent blocks -> omit CI, never fall back to chip-level independence
        no_blk = core.spatial_block_bootstrap_ci([{"name": "c0", "tp": 10, "fp": 5, "fn": 5, "tn": 100}], block_lookup=None)
        self.assertFalse(no_blk["computed"])
        self.assertEqual(no_blk["omitted_reason"], "missing_manifest_spatial_block_ids")

        # Single block -> omit CI
        one_blk = core.spatial_block_bootstrap_ci(
            [{"name": "c0", "tp": 10, "fp": 5, "fn": 5, "tn": 100}, {"name": "c1", "tp": 20, "fp": 5, "fn": 5, "tn": 100}],
            block_lookup={"c0": "only_blk", "c1": "only_blk"},
        )
        self.assertFalse(one_blk["computed"])
        self.assertIn("insufficient_spatial_blocks", one_blk["omitted_reason"])

        # Missing counts -> omit CI
        miss_cnt = core.spatial_block_bootstrap_ci(
            [{"name": "c0", "tp": 10, "fp": None, "fn": 5, "tn": 100}],
            block_lookup={"c0": "b1"},
        )
        self.assertFalse(miss_cnt["computed"])
        self.assertEqual(miss_cnt["omitted_reason"], "missing_per_chip_count:fp")

        # When manifest lacks block column, statistics must strip chip-level fallback blocks and omit CI
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            vegas_root, nc_root, split_json, split_sha = _create_synthetic_datasets(base, include_blocks=False)
            work_root = base / "work_dirs"
            _create_synthetic_runs(work_root, vegas_root, nc_root, split_sha, seeds=(42,))
            cfg = core.load_analysis_config(None)
            cfg["paths"] = {"result_roots": [str(work_root)], "vegas_root": str(vegas_root), "nc_root": str(nc_root), "split_json": str(split_json)}
            out_dir = base / "out"
            collector.run_collection(cfg, output_dir=out_dir, write_outputs=True)
            stat = stats_mod.run_statistics(cfg, input_dir=out_dir, output_dir=out_dir, write_outputs=True)
            f_ci = stat["statistics_summary"]["spatial_block_bootstrap"]["per_run_cohort"]["F|seed_42|nc_charlotte"]
            self.assertFalse(f_ci["computed"])
            self.assertEqual(f_ci["omitted_reason"], "missing_manifest_spatial_block_ids")

    def test_no_label_partial_label_and_raw_mask_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # 1. All missing masks on NC Charlotte -> qualitative only
            _, nc_none, _, _ = _create_synthetic_datasets(base / "case_none", nc_test_mask_mode="no_masks")
            manifest_none = eval_cli._validate_and_collect_cohort_files(nc_none, split="test", expected_city="Charlotte", nc=True)
            self.assertFalse(manifest_none["reference_masks_available"])
            self.assertIsNone(manifest_none["mask_paths"])

            # 2. Partial masks -> rejected
            _, nc_partial, _, _ = _create_synthetic_datasets(base / "case_partial", nc_test_mask_mode="partial_01")
            with self.assertRaisesRegex(ValueError, "Partial masks detected"):
                eval_cli._validate_and_collect_cohort_files(nc_partial, split="test", expected_city="Charlotte", nc=True)

            # 3. Raw unconverted 0/255 masks -> rejected as conversion error
            _, nc_raw, _, _ = _create_synthetic_datasets(base / "case_raw", nc_test_mask_mode="raw_255_only")
            with self.assertRaisesRegex(ValueError, "Raw unconverted masks exist"):
                eval_cli._validate_and_collect_cohort_files(nc_raw, split="test", expected_city="Charlotte", nc=True)

            # Also check data_audit distinguishes 0/1 from 0/255 and missing masks
            cfg = core.load_analysis_config(None)
            cfg["paths"]["nc_root"] = str(nc_raw)
            da_raw = core.build_data_audit(cfg)
            self.assertEqual(da_raw["nc"]["mmseg_mask_completeness"]["test"], "unconverted_raw_masks_only")
            self.assertEqual(da_raw["nc"]["raw_mask_value_audit"]["test"]["status"], "raw_0_255")

    def test_end_to_end_synthetic_pipeline_plotting_and_overwrite_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            vegas_root, nc_root, split_json, split_sha = _create_synthetic_datasets(base)
            work_root = base / "work_dirs"
            _create_synthetic_runs(work_root, vegas_root, nc_root, split_sha, seeds=(42, 43, 44))

            cfg_path = base / "analysis_config.json"
            out_dir = base / "analysis_outputs"
            cfg = core.load_analysis_config(None)
            cfg["output_dir"] = str(out_dir)
            cfg["paths"] = {
                "result_roots": [str(work_root)],
                "vegas_root": str(vegas_root),
                "nc_root": str(nc_root),
                "split_json": str(split_json),
            }
            cfg["statistics"]["bootstrap_iters"] = 100
            cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

            # Execute CLI end-to-end (CPU-only, headless)
            rc = orchestrator.main(["all", "--config", str(cfg_path), "--output-dir", str(out_dir)])
            self.assertEqual(rc, 0)

            expected_files = (
                "source_inventory.json",
                "data_audit.json",
                "run_audit.csv",
                "metrics_per_seed.csv",
                "per_chip_metrics.csv",
                "summary_statistics.csv",
                "paired_deltas.csv",
                "comparability_audit.csv",
                "statistics_summary.json",
                "figure_manifest.json",
                "captions.md",
                "evidence_notes.md",
                "limitations.md",
            )
            for fname in expected_files:
                self.assertTrue((out_dir / fname).is_file(), f"Missing output {fname}")

            # Verify multi-seed sample SD (ddof=1) across 3 seeds is positive and finite
            sum_rows = core.read_csv_rows(out_dir / "summary_statistics.csv")
            b_char = next(
                r for r in sum_rows
                if r["experiment"] == "B" and r["cohort"] == "nc_charlotte" and r["metric"] == "building_iou"
            )
            self.assertEqual(int(b_char["n"]), 3)
            self.assertTrue(math.isfinite(float(b_char["sd_sample_ddof1"])))
            self.assertGreater(float(b_char["sd_sample_ddof1"]), 0.0)

            # Verify generated figures exist in PDF, SVG, and 300-dpi PNG for report and poster subsets
            mf = json.loads((out_dir / "figure_manifest.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(mf["generated_count"], 11)
            fig_map = {f["figure_id"]: f for f in mf["figures"]}
            for fid in (
                "fig_01_experimental_design",
                "fig_02_data_splits",
                "fig_03_vegas_val_and_test",
                "fig_04_nc_charlotte",
                "fig_05_paired_deltas",
                "fig_06_b_bcontinued_f_fairness",
                "fig_07_training_curves",
                "fig_08_pseudo_label_diagnostics",
                "fig_09_per_chip_distributions",
                "fig_10_runtime_summary",
                "fig_11_qualitative_nc_panels",
                "fig_12_posthoc_failure_cases",
            ):
                self.assertEqual(fig_map[fid]["status"], "generated", f"Expected {fid} generated")
                self.assertTrue((out_dir / fig_map[fid]["source_csv"]).is_file())
                fmts = {rf["format"] for rf in fig_map[fid]["report_files"]}
                self.assertEqual(fmts, {"pdf", "svg", "png"})
                for rf in fig_map[fid]["report_files"]:
                    self.assertTrue((out_dir / rf["path"]).is_file())
                    self.assertGreater((out_dir / rf["path"]).stat().st_size, 0)

            poster_dir = out_dir / "poster_figures"
            self.assertTrue((poster_dir / "fig_04_nc_charlotte.png").is_file())
            self.assertTrue((poster_dir / "fig_05_paired_deltas.pdf").is_file())

            # Verify overwrite guard refuses accidental overwrite, then succeeds with --overwrite
            with self.assertRaises(FileExistsError):
                orchestrator.main(["all", "--config", str(cfg_path), "--output-dir", str(out_dir)])
            rc2 = orchestrator.main(["all", "--config", str(cfg_path), "--output-dir", str(out_dir), "--overwrite"])
            self.assertEqual(rc2, 0)

            # Verify protected directory guard refuses writing inside result_root or dataset root
            with self.assertRaises(ValueError):
                orchestrator.run_all(cfg, output_dir=work_root / "nested_analysis")

            # Verify standalone evaluate CLI --help works without PyTorch/MMSeg
            with self.assertRaises(SystemExit) as ctx:
                eval_cli.main(["--help"])
            self.assertEqual(ctx.exception.code, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
