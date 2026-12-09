"""Shared configuration, provenance, normalized schema, validators, metrics, and compatibility rules.

CPU-only module using Python standard library only (no PyTorch, XLA, MMSeg, or
Matplotlib imports). Designed to reflect both the intended experimental plan
and the observed interfaces in the archived A/B/B-continued/C/D/E/F scripts.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Iterable, Mapping, Sequence


SCHEMA_VERSION = "1.0.0"

CANONICAL_EXPERIMENTS: tuple[str, ...] = (
    "A",
    "B",
    "B-continued",
    "C",
    "D",
    "E",
    "F",
)

METRIC_KEYS: tuple[str, ...] = (
    "building_iou",
    "building_dice",
    "building_f1",
    "building_precision",
    "building_recall",
    "miou",
)

COUNT_KEYS: tuple[str, ...] = ("tp", "fp", "fn", "tn", "samples")

REQUIRED_CONFIG_SECTIONS: tuple[str, ...] = (
    "paths",
    "seeds",
    "datasets",
    "runtime_isolation",
    "frozen_inference",
    "expected_protocol",
    "experiment_mappings",
    "collection_and_audit",
    "statistics",
    "qualitative",
    "plotting",
)

EXPECTED_SGD_CONFIG: dict[str, Any] = {
    "name": "SGD",
    "lr": 0.001,
    "momentum": 0.0,
    "dampening": 0.0,
    "weight_decay": 0.0001,
    "nesterov": False,
    "foreach": False,
}

EXPECTED_SCHEDULER_CONFIG: dict[str, Any] = {
    "name": "polynomial",
    "power": 0.9,
    "warmup_iters": 0,
}

# v2 training revision (experiments_A_to_F_complete_v2, 2026-12-05). v2 run configs carry
# `training_spec`; v1 configs have none and are treated as "v1".
V1_TRAINING_SPEC = "v1"
V2_TRAINING_SPEC = "v2-2026-12-05"
KNOWN_TRAINING_SPECS: tuple[str, ...] = (V1_TRAINING_SPEC, V2_TRAINING_SPEC)

# Defaults of the v2 training scripts. Override expected_protocol_v2.optimizer.lr (and any
# other value you changed) in analysis_config.json after the Vegas-val learning-rate search.
EXPECTED_SGD_CONFIG_V2: dict[str, Any] = {
    "name": "SGD",
    "lr": 0.01,
    "momentum": 0.9,
    "dampening": 0.0,
    "weight_decay": 0.0001,
    "nesterov": False,
    "foreach": False,
}

EXPECTED_SCHEDULER_CONFIG_V2: dict[str, Any] = {
    "name": "polynomial",
    "power": 0.9,
    "warmup_iters": 500,
    "warmup_start_factor": 0.1,
    "warmup_type": "linear",
    "per_step": True,
}

# Fields of run_config.json["v2_training"] that every paired/pooled v2 comparison must share.
V2_CORE_TRAINING_KEYS: tuple[str, ...] = ("training_spec", "norm_type", "gn_groups", "loss", "grad_clip_norm")

EXPECTED_COMMON_HASHES: dict[str, dict[str, Any]] = {
    "A_reference": {
        "archive": "MMSegmentation_UNet.zip",
        "files": {
            "common/__init__.py": "0ca866f70fdb457aeeea3e709b1fd01458af5eb2cbe3d997ce2ebf47ade5bca0",
            "common/datasets_and_eval.py": "a90574e5aa36a9fded1f9a94a0d0c91c7cd65a97967a99a26c2eab9819f7ebbc",
            "common/unet_model.py": "427581abefa71b59f8a1ab087aed5692ac172c9ef3de104ffb56de58f3915048",
            "common/xla_compat.py": "72698c5b6f3379e45fe6e9997ad5ecd541f329d6e55ce937866bdb9163446dc5",
        },
    },
    "BC_DE_F_runtime": {
        "archives": [
            "experiments_BC_final.zip",
            "experiments_DE_smoke.zip",
            "experiments_F_smoke.zip",
        ],
        "files": {
            "common/__init__.py": "0ca866f70fdb457aeeea3e709b1fd01458af5eb2cbe3d997ce2ebf47ade5bca0",
            "common/datasets_and_eval.py": "c30d660c2e48ceaa81915f2c51b07c66f44c7be63ed5785ce6aaab80bf297504",
            "common/unet_model.py": "427581abefa71b59f8a1ab087aed5692ac172c9ef3de104ffb56de58f3915048",
            "common/xla_compat.py": "72698c5b6f3379e45fe6e9997ad5ecd541f329d6e55ce937866bdb9163446dc5",
        },
    },
    "v2_runtime": {
        "package": "experiments_A_to_F_complete_v2",
        "note": "BC_DE_F_runtime common files unchanged plus the additive v2 modules (used for all v2 groups)",
        "files": {
            "common/__init__.py": "0ca866f70fdb457aeeea3e709b1fd01458af5eb2cbe3d997ce2ebf47ade5bca0",
            "common/datasets_and_eval.py": "c30d660c2e48ceaa81915f2c51b07c66f44c7be63ed5785ce6aaab80bf297504",
            "common/unet_model.py": "427581abefa71b59f8a1ab087aed5692ac172c9ef3de104ffb56de58f3915048",
            "common/xla_compat.py": "72698c5b6f3379e45fe6e9997ad5ecd541f329d6e55ce937866bdb9163446dc5",
            "common/v2_schedules.py": "deea1196de776d047f412d7f87515f25817597f5400d90436942d24b690dc55a",
            "common/v2_training.py": "d5e434a2f0040483d932d5424916950269e6a9f0d183d6398e5a14b47619586b",
        },
    },
}

# Exact source-code schema registry citing archive/member and writer locations.
SOURCE_SCHEMA_REGISTRY: dict[str, dict[str, Any]] = {
    "A": {
        "archive": "MMSegmentation_UNet.zip",
        "member": "experiments_tpu_generated/exp_A_supervised_fewshot.py",
        "writer_functions": "main() lines 163-317",
        "common_profile": "A_reference",
        "output_layout": "seed_<seed>/<mode>/",
        "files": {
            "run_config": "run_config.json",
            "model_config": "model_config.json",
            "history": "history.jsonl",
            "summary": "metrics_summary.json",
            "checkpoints": ["latest_model.pth", "best_model.pth"],
        },
        "history_fields": ["iter", "loss", "vegas_val", "overfit_train (overfit only)"],
        "summary_fields": [
            "experiment",
            "seed",
            "mode",
            "config",
            "best_vegas_building_iou",
            "vegas_val_metrics",
            "nc_charlotte_protocol1_metrics (formal with masks)",
            "nc_status (diagnostic or no-mask)",
        ],
        "selected_branch": "single",
        "zero_denom_policy": "return_zero (common/datasets_and_eval.py evaluate_segmentation)",
    },
    "B": {
        "archive": "experiments_BC_final.zip",
        "member": "experiments_BC/exp_B_vegas_semisup.py",
        "writer_functions": "main() lines 239-445",
        "common_profile": "BC_DE_F_runtime",
        "output_layout": "seed_<seed>/<mode>/",
        "files": {
            "run_config": "run_config.json",
            "model_config": "model_config.json",
            "history": "history.jsonl",
            "summary": "metrics_summary.json",
            "checkpoints": ["latest_model.pth", "best_model.pth"],
        },
        "history_fields": [
            "iter",
            "loss",
            "loss_sup",
            "loss_unsup",
            "w_u",
            "valid_pseudo_ratio",
            "building_pseudo_ratio",
            "vegas_val (Teacher)",
            "vegas_val_student",
            "overfit_train_teacher / overfit_train_student (overfit only)",
        ],
        "summary_fields": [
            "experiment",
            "seed",
            "mode",
            "config",
            "selected_model ('teacher')",
            "best_vegas_building_iou",
            "vegas_val_metrics",
            "nc_charlotte_protocol1_metrics",
            "nc_status",
        ],
        "selected_branch": "teacher",
        "zero_denom_policy": "return_zero (common/datasets_and_eval.py evaluate_segmentation)",
    },
    "B-continued": {
        "archive": "experiments_BC_final.zip",
        "member": "experiments_BC/exp_B_continued_control.py",
        "writer_functions": "main() lines 214-441",
        "common_profile": "BC_DE_F_runtime",
        "output_layout": "seed_<seed>/<mode>/",
        "files": {
            "run_config": "run_config.json",
            "model_config": "model_config.json",
            "history": "history.jsonl",
            "summary": "metrics_summary.json",
            "checkpoints": ["latest_model.pth", "best_model.pth"],
        },
        "history_fields": [
            "iter",
            "loss",
            "loss_sup",
            "loss_unsup",
            "w_u",
            "valid_pseudo_ratio",
            "building_pseudo_ratio",
            "vegas_val (Teacher)",
            "vegas_val_student",
        ],
        "summary_fields": [
            "experiment ('B-continued')",
            "seed",
            "mode",
            "config",
            "init_checkpoint",
            "init_checkpoint_sha256",
            "source_b_selected_model",
            "source_b_best_iou",
            "selected_model ('teacher')",
            "best_vegas_building_iou",
            "vegas_val_metrics",
            "nc_charlotte_protocol1_metrics",
        ],
        "selected_branch": "teacher",
        "known_source_gaps": [
            "Imports collate_labeled, compute_unsupervised_loss, update_teacher_ema from exp_B_vegas_semisup.",
            "Does not save numpy_rng or DataLoader generator state in checkpoint.",
            "Lacks --eval_only flag and runs NC Charlotte evaluation at the end of formal training.",
        ],
        "zero_denom_policy": "return_zero (common/datasets_and_eval.py evaluate_segmentation)",
    },
    "C": {
        "archive": "experiments_BC_final.zip",
        "member": "experiments_BC/exp_C_simclr_pretrain_and_fewshot.py",
        "writer_functions": "run_pretrain_stage() lines 165-321; run_finetune_stage() lines 324-565",
        "common_profile": "BC_DE_F_runtime",
        "output_layout": "seed_<seed>/<mode>/{pretrain,finetune}/",
        "files": {
            "pretrain_config": "pretrain/pretrain_config.json",
            "pretrain_history": "pretrain/pretrain_history.jsonl",
            "pretrain_checkpoints": ["pretrain/latest_pretrain.pth", "pretrain/simclr_encoder.pth"],
            "run_config": "finetune/run_config.json",
            "model_config": "finetune/model_config.json",
            "history": "finetune/history.jsonl",
            "summary": "finetune/metrics_summary.json",
            "checkpoints": ["finetune/latest_model.pth", "finetune/best_model.pth"],
        },
        "pretrain_history_fields": ["iter", "loss", "lr"],
        "history_fields": ["iter", "loss", "vegas_val"],
        "summary_fields": [
            "experiment ('C')",
            "seed",
            "mode",
            "config (includes encoder_checkpoint_sha256)",
            "best_vegas_building_iou",
            "vegas_val_metrics",
            "nc_charlotte_protocol1_metrics",
        ],
        "selected_branch": "single",
        "zero_denom_policy": "return_zero (common/datasets_and_eval.py evaluate_segmentation)",
    },
    "D": {
        "archive": "experiments_DE_smoke.zip",
        "member": "experiments_DE_smoke/exp_D_simclr_semisup.py",
        "writer_functions": "main() lines 281-529",
        "common_profile": "BC_DE_F_runtime",
        "output_layout": "seed_<seed>/<mode>/",
        "files": {
            "run_config": "run_config.json",
            "model_config": "model_config.json",
            "history": "history.jsonl",
            "summary": "metrics_summary.json",
            "checkpoints": ["latest_model.pth", "best_model.pth"],
        },
        "history_fields": [
            "iter",
            "loss",
            "loss_sup",
            "loss_unsup",
            "w_u",
            "valid_pseudo_ratio",
            "building_pseudo_ratio",
            "vegas_val (Teacher)",
            "vegas_val_student",
        ],
        "summary_fields": [
            "experiment ('D')",
            "seed",
            "mode",
            "config (includes encoder_checkpoint_sha256, encoder_pretrain_config)",
            "selected_model ('teacher')",
            "best_vegas_building_iou",
            "vegas_val_metrics",
            "nc_charlotte_protocol1_metrics",
        ],
        "selected_branch": "teacher",
        "zero_denom_policy": "return_zero (common/datasets_and_eval.py evaluate_segmentation)",
    },
    "E": {
        "archive": "experiments_DE_smoke.zip",
        "member": "experiments_DE_smoke/exp_E_full_supervised.py",
        "writer_functions": "main() lines 187-368",
        "common_profile": "BC_DE_F_runtime",
        "output_layout": "seed_<seed>/<mode>/",
        "files": {
            "run_config": "run_config.json",
            "model_config": "model_config.json",
            "history": "history.jsonl",
            "summary": "metrics_summary.json",
            "checkpoints": ["latest_model.pth", "best_model.pth"],
        },
        "history_fields": ["iter", "loss", "main_loss", "aux_loss", "vegas_val"],
        "summary_fields": [
            "experiment ('E')",
            "seed",
            "mode",
            "config (includes train_manifest_sha256, train_images_count)",
            "best_vegas_building_iou",
            "vegas_val_metrics",
            "nc_charlotte_protocol1_metrics",
        ],
        "selected_branch": "single",
        "zero_denom_policy": "return_zero (common/datasets_and_eval.py evaluate_segmentation)",
    },
    "F": {
        "archive": "experiments_F_smoke.zip",
        "member": "experiments_F_smoke/exp_F_nc_uda.py",
        "writer_functions": (
            "main() lines 1138-1404; run_eval_only_mode() lines 783-876; "
            "run_three_way_comparison() lines 891-1135"
        ),
        "common_profile": "BC_DE_F_runtime",
        "output_layout": "seed_<seed>/<mode>/ and optional three_way_comparison/",
        "files": {
            "run_config": "run_config.json",
            "model_config": "model_config.json",
            "history": "history.jsonl",
            "summary": "metrics_summary.json",
            "eval_only_summary": "final_evaluation/final_eval_summary.json",
            "three_way_summary": "three_way_comparison/three_way_comparison_summary.json",
            "checkpoints": ["latest_model.pth", "best_model.pth"],
        },
        "history_fields": [
            "iter",
            "loss",
            "loss_sup",
            "loss_unsup",
            "lambda_u (note: named lambda_u in F vs w_u in B/B-continued/D)",
            "lr",
            "valid_pseudo_ratio",
            "building_pseudo_ratio",
            "processed_labeled_images",
            "processed_unlabeled_raleigh_images",
            "step_wall_sec",
            "val_wall_sec",
            "elapsed_wall_sec",
            "vegas_val (Teacher)",
            "vegas_val_student",
        ],
        "summary_fields": [
            "experiment ('F')",
            "seed",
            "mode",
            "diagnostic",
            "protocol",
            "config",
            "init_checkpoint_sha256",
            "selected_model ('teacher')",
            "best_iter",
            "best_vegas_building_iou",
            "vegas_val_metrics",
            "total_training_wall_clock_sec",
            "nc_charlotte_protocol2_metrics",
            "final_eval_only_summary (populated by --eval_only)",
            "disclosures",
        ],
        "selected_branch": "teacher",
        "zero_denom_policy": (
            "pooled: return_zero (common/datasets_and_eval.py evaluate_segmentation); "
            "per_chip empty union in evaluate_with_per_chip_breakdown: 1.0"
        ),
    },
}

DEFAULT_CONFIG: dict[str, Any] = {
    "schema_version": SCHEMA_VERSION,
    "description": (
        "Default reproducible analysis configuration for roof-proxy segmentation "
        "(Experiments A-F and B-continued)."
    ),
    "paths": {
        "result_roots": [],
        "vegas_root": "data/processed/spacenet_vegas",
        "nc_root": "data/processed/nc",
        "split_json": None,
        "output_dir": "analysis_output",
        "overwrite_analysis": False,
        "follow_symlinks": False,
    },
    "seeds": {
        "expected_seeds": [42, 43, 44],
        "expected_l_ratio": 0.2,
        "l_ratio_tolerance": 1e-8,
    },
    "datasets": {
        "spacenet_vegas": {
            "splits": ["train", "val", "test"],
            "expected_counts_readme_note": (
                "Plan references ~120 development images (91 train / 20 val / 9 test); "
                "verify actual counts from local split.csv and disk."
            ),
            "mask_dirs": {"converted": "masks_mmseg", "raw": "masks"},
            "valid_converted_labels": [0, 1],
            "raw_labels": [0, 255],
            "ignore_index": 255,
        },
        "nc": {
            "splits": ["train", "val", "test"],
            "city_by_split": {"train": "raleigh", "val": "durham", "test": "charlotte"},
            "roles": {
                "train": "unlabeled_adaptation_only_protocol2",
                "val": "target_domain_validation_separate_protocol_only",
                "test": "final_held_out_evaluation_only",
            },
            "mask_dirs": {"converted": "masks_mmseg", "raw": "masks"},
            "valid_converted_labels": [0, 1],
            "raw_labels": [0, 255],
            "ignore_index": 255,
        },
    },
    "runtime_isolation": {
        "runtime_dirs": {
            "A": None,
            "B": None,
            "B-continued": None,
            "C": None,
            "D": None,
            "E": None,
            "F": None,
        },
        "expected_common_sha256_profiles": deepcopy(EXPECTED_COMMON_HASHES),
    },
    "frozen_inference": {
        "tile_size": 512,
        "stride": 256,
        "probability_threshold": 0.5,
        "batch_size": 1,
        "full_image_sliding_window": True,
        "normalization": {
            "mean_rgb": [0.485, 0.456, 0.406],
            "std_rgb": [0.229, 0.224, 0.225],
        },
        "ignore_index": 255,
        "zero_denominator_policy": "return_zero",
        "weights_only_load": True,
        "strict_state_dict_load": True,
    },
    "expected_protocol": {
        "optimizer": deepcopy(EXPECTED_SGD_CONFIG),
        "scheduler": deepcopy(EXPECTED_SCHEDULER_CONFIG),
        "formal_budget": {
            "max_iters": 4000,
            "val_interval": 200,
            "batch_size": 4,
            "img_size": 512,
            "base_channels": 64,
        },
        "simclr_pretrain_budget": {
            "simclr_iters": 2000,
            "simclr_lr": 0.001,
            "temperature": 0.5,
            "proj_dim": 128,
            "batch_size": 4,
            "img_size": 512,
        },
        "mean_teacher": {
            "ema_decay": 0.99,
            "conf_thresh": 0.95,
            "unsup_weight": 1.0,
            "rampup_iters": 1000,
            "rampup_type": "linear",
        },
        "model_selection_source_default": "vegas_val",
    },
    "expected_protocol_v2": {
        "training_spec": V2_TRAINING_SPEC,
        "optimizer": deepcopy(EXPECTED_SGD_CONFIG_V2),
        "scheduler": deepcopy(EXPECTED_SCHEDULER_CONFIG_V2),
        "formal_budget": {
            "max_iters": 12000,
            "continuation_max_iters": 6000,
            "val_interval": 500,
            "batch_size": 8,
            "img_size": 512,
            "base_channels": 64,
        },
        "simclr_pretrain_budget": {
            "simclr_iters": 2000,
            "simclr_lr": 0.01,
            "simclr_momentum": 0.9,
            "simclr_warmup_iters": 200,
            "temperature": 0.5,
            "proj_dim": 128,
        },
        "mean_teacher": {
            "ema_decay": 0.99,
            "conf_thresh": 0.95,
            "conf_thresh_building": 0.8,
            "unsup_weight": 1.0,
            "unsup_start_iter_B_D": 1500,
            "rampup_iters_B_D": 1500,
            "unsup_start_iter_continuation": 0,
            "rampup_iters_continuation": 1000,
        },
        "loss": {"type": "ce_dice", "dice_weight": 1.0},
        "grad_clip_norm": 5.0,
        "norm_type": "BN",
    },
    "experiment_mappings": {
        "A": {
            "canonical_name": "A",
            "aliases": ["exp_A", "A_supervised_fewshot"],
            "description": "Random-init MMSegmentation UNet + FCNHead supervised baseline on 20% Vegas L",
            "runtime_profile": "A_reference",
            "expected_architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
            "expected_method": None,
            "expected_protocol": "Protocol 1 (Direct Cross-Domain)",
            "expected_selected_branch": "single",
            "model_selection_split": "vegas_val",
            "uses_nc_training_images": False,
            "uses_nc_labels_for_selection": False,
            "is_reference_only": False,
            "is_upper_bound": False,
            "source_schema": {
                "summary_files": ["metrics_summary.json"],
                "run_config_files": ["run_config.json"],
                "model_config_files": ["model_config.json"],
                "history_files": ["history.jsonl"],
                "vegas_val_pointer": "vegas_val_metrics",
                "best_vegas_val_iou_pointer": "best_vegas_building_iou",
                "nc_charlotte_pointer": "nc_charlotte_protocol1_metrics",
            },
        },
        "B": {
            "canonical_name": "B",
            "aliases": ["exp_B", "B_vegas_semisup"],
            "description": "Mean Teacher semi-supervised learning on 20% Vegas L + 80% Vegas U",
            "runtime_profile": "BC_DE_F_runtime",
            "expected_architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
            "expected_method": "mean_teacher",
            "expected_protocol": "Protocol 1 (Direct Cross-Domain)",
            "expected_selected_branch": "teacher",
            "model_selection_split": "vegas_val",
            "uses_nc_training_images": False,
            "uses_nc_labels_for_selection": False,
            "is_reference_only": False,
            "is_upper_bound": False,
            "source_schema": {
                "summary_files": ["metrics_summary.json"],
                "run_config_files": ["run_config.json"],
                "model_config_files": ["model_config.json"],
                "history_files": ["history.jsonl"],
                "vegas_val_pointer": "vegas_val_metrics",
                "best_vegas_val_iou_pointer": "best_vegas_building_iou",
                "nc_charlotte_pointer": "nc_charlotte_protocol1_metrics",
            },
        },
        "B-continued": {
            "canonical_name": "B-continued",
            "aliases": ["B_continued", "exp_B_continued", "B_continued_control"],
            "description": "Compute-matched Vegas Mean Teacher continuation initialized from B best_model.pth",
            "runtime_profile": "BC_DE_F_runtime",
            "expected_architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
            "expected_method": "mean_teacher_continued_control",
            "expected_protocol": "Protocol 1 (Direct Cross-Domain)",
            "expected_selected_branch": "teacher",
            "model_selection_split": "vegas_val",
            "uses_nc_training_images": False,
            "uses_nc_labels_for_selection": False,
            "is_reference_only": False,
            "is_upper_bound": False,
            "requires_source_b_checkpoint": True,
            "source_schema": {
                "summary_files": ["metrics_summary.json"],
                "run_config_files": ["run_config.json"],
                "model_config_files": ["model_config.json"],
                "history_files": ["history.jsonl"],
                "vegas_val_pointer": "vegas_val_metrics",
                "best_vegas_val_iou_pointer": "best_vegas_building_iou",
                "nc_charlotte_pointer": "nc_charlotte_protocol1_metrics",
            },
        },
        "C": {
            "canonical_name": "C",
            "aliases": ["exp_C", "C_simclr_fewshot"],
            "description": "SimCLR encoder pretraining on Vegas L+U images followed by supervised fine-tuning on 20% Vegas L",
            "runtime_profile": "BC_DE_F_runtime",
            "expected_architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4_simclr_init",
            "expected_pretrain_architecture": "mmseg_1.2.2_unet_encoder_simclr",
            "expected_method": None,
            "expected_protocol": "Protocol 1 (Direct Cross-Domain)",
            "expected_selected_branch": "single",
            "model_selection_split": "vegas_val",
            "uses_nc_training_images": False,
            "uses_nc_labels_for_selection": False,
            "is_reference_only": False,
            "is_upper_bound": False,
            "requires_simclr_encoder": True,
            "source_schema": {
                "pretrain_subdir": "pretrain",
                "pretrain_config_files": ["pretrain/pretrain_config.json"],
                "pretrain_history_files": ["pretrain/pretrain_history.jsonl"],
                "pretrain_encoder_files": ["pretrain/simclr_encoder.pth"],
                "finetune_subdir": "finetune",
                "summary_files": ["finetune/metrics_summary.json", "metrics_summary.json"],
                "run_config_files": ["finetune/run_config.json", "run_config.json"],
                "model_config_files": ["finetune/model_config.json", "model_config.json"],
                "history_files": ["finetune/history.jsonl", "history.jsonl"],
                "vegas_val_pointer": "vegas_val_metrics",
                "best_vegas_val_iou_pointer": "best_vegas_building_iou",
                "nc_charlotte_pointer": "nc_charlotte_protocol1_metrics",
            },
        },
        "D": {
            "canonical_name": "D",
            "aliases": ["exp_D", "D_simclr_semisup"],
            "description": "SimCLR pretrained encoder from C + Mean Teacher semi-supervised learning on 20% Vegas L + 80% Vegas U",
            "runtime_profile": "BC_DE_F_runtime",
            "expected_architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4_simclr_init",
            "expected_method": "mean_teacher",
            "expected_protocol": "Protocol 1 (Direct Cross-Domain)",
            "expected_selected_branch": "teacher",
            "model_selection_split": "vegas_val",
            "uses_nc_training_images": False,
            "uses_nc_labels_for_selection": False,
            "is_reference_only": False,
            "is_upper_bound": False,
            "requires_simclr_encoder": True,
            "source_schema": {
                "summary_files": ["metrics_summary.json"],
                "run_config_files": ["run_config.json"],
                "model_config_files": ["model_config.json"],
                "history_files": ["history.jsonl"],
                "vegas_val_pointer": "vegas_val_metrics",
                "best_vegas_val_iou_pointer": "best_vegas_building_iou",
                "nc_charlotte_pointer": "nc_charlotte_protocol1_metrics",
            },
        },
        "E": {
            "canonical_name": "E",
            "aliases": ["exp_E", "E_full_supervised"],
            "description": "Random-init fully supervised reference trained on 100% Vegas train labels (not guaranteed an upper bound)",
            "runtime_profile": "BC_DE_F_runtime",
            "expected_architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
            "expected_method": "fully_supervised",
            "expected_protocol": "Protocol 1 (Direct Cross-Domain)",
            "expected_selected_branch": "single",
            "model_selection_split": "vegas_val",
            "uses_nc_training_images": False,
            "uses_nc_labels_for_selection": False,
            "is_reference_only": True,
            "is_upper_bound": False,
            "source_schema": {
                "summary_files": ["metrics_summary.json"],
                "run_config_files": ["run_config.json"],
                "model_config_files": ["model_config.json"],
                "history_files": ["history.jsonl"],
                "vegas_val_pointer": "vegas_val_metrics",
                "best_vegas_val_iou_pointer": "best_vegas_building_iou",
                "nc_charlotte_pointer": "nc_charlotte_protocol1_metrics",
            },
        },
        "F": {
            "canonical_name": "F",
            "aliases": ["exp_F", "F_nc_uda"],
            "description": "Unsupervised domain adaptation initialized from B best_model.pth using Vegas L + unlabeled NC Raleigh images",
            "runtime_profile": "BC_DE_F_runtime",
            "expected_architecture": "mmseg_1.2.2_unet_fcn_bn_aux0.4",
            "expected_method": "mean_teacher_nc_uda",
            "expected_protocol": "Protocol 2 (NC Raleigh Unsupervised Domain Adaptation)",
            "expected_selected_branch": "teacher",
            "model_selection_split": "vegas_val",
            "uses_nc_training_images": True,
            "uses_nc_labels_for_selection": False,
            "is_reference_only": False,
            "is_upper_bound": False,
            "requires_source_b_checkpoint": True,
            "source_schema": {
                "summary_files": ["metrics_summary.json"],
                "eval_only_files": ["final_evaluation/final_eval_summary.json"],
                "three_way_files": ["three_way_comparison/three_way_comparison_summary.json"],
                "run_config_files": ["run_config.json"],
                "model_config_files": ["model_config.json"],
                "history_files": ["history.jsonl"],
                "vegas_val_pointer": "vegas_val_metrics",
                "best_vegas_val_iou_pointer": "best_vegas_building_iou",
                "nc_charlotte_pointer": "nc_charlotte_protocol2_metrics",
                "eval_only_nc_pointer": "nc_charlotte_evaluation.metrics",
                "eval_only_per_chip_pointer": "nc_charlotte_evaluation.per_chip",
                "eval_only_vegas_test_pointer": "vegas_test_evaluation.metrics",
            },
        },
    },
    "collection_and_audit": {
        "exclude_modes_from_publication": ["smoke", "overfit", "tuning", "incomplete", "unknown"],
        # "auto": v2 if any formal v2 run was collected, else v1. Or force "v1" / "v2-2026-12-05".
        # Runs of the other training spec are excluded so v1 and v2 are never pooled or paired.
        "publication_training_spec": "auto",
        "reject_archive_named_smoke": True,
        "require_complete_iterations_for_formal": True,
        "duplicate_resolution_policy": "deduplicate_identical_reject_conflicting",
        "explicit_overrides": [],
        "paired_comparisons": [
            {
                "comparison_id": "B_minus_A",
                "lhs": "B",
                "rhs": "A",
                "claim_scope": "value_of_vegas_unlabeled_data",
                "require_same_split_sha256": True,
            },
            {
                "comparison_id": "C_minus_A",
                "lhs": "C",
                "rhs": "A",
                "claim_scope": "value_of_simclr_pretraining",
                "require_same_split_sha256": True,
            },
            {
                "comparison_id": "D_minus_B",
                "lhs": "D",
                "rhs": "B",
                "claim_scope": "value_of_simclr_with_mean_teacher",
                "require_same_split_sha256": True,
            },
            {
                "comparison_id": "D_minus_C",
                "lhs": "D",
                "rhs": "C",
                "claim_scope": "value_of_mean_teacher_after_simclr",
                "require_same_split_sha256": True,
                "require_shared_simclr_encoder": True,
            },
            {
                "comparison_id": "F_minus_B",
                "lhs": "F",
                "rhs": "B",
                "claim_scope": "adaptation_plus_additional_training_iterations",
                "require_same_split_sha256": True,
                "require_f_init_equals_b_ckpt": True,
            },
            {
                "comparison_id": "F_minus_B-continued",
                "lhs": "F",
                "rhs": "B-continued",
                "claim_scope": "compute_controlled_nc_raleigh_adaptation",
                "require_same_split_sha256": True,
                "require_shared_source_b_ckpt": True,
                "require_matched_continuation_schedule": True,
            },
            {
                "comparison_id": "B-continued_minus_B",
                "lhs": "B-continued",
                "rhs": "B",
                "claim_scope": "effect_of_additional_vegas_iterations",
                "require_same_split_sha256": True,
                "require_b_continued_init_equals_b_ckpt": True,
            },
        ],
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
        "table_value_range": [0.0, 1.0],
        "sample_sd_ddof": 1,
        "bootstrap": {
            "enabled": True,
            "n_iters": 1000,
            "seed": 42,
            "confidence_level": 0.95,
            "require_spatial_blocks": True,
            "min_blocks": 2,
        },
    },
    "qualitative": {
        "num_representative_samples": 5,
        "selection_rule": "deterministic_sorted_chip_filename_before_metric_inspection",
        "fixed_sample_ids": [],
        "posthoc_typical_count": 3,
        "posthoc_failure_count": 3,
        "existing_visualization_dirs": [
            "nc_visualizations",
            "final_evaluation/nc_charlotte_visualizations",
            "final_evaluation/nc_charlotte_cases",
        ],
    },
    "plotting": {
        "formats": ["pdf", "svg", "png"],
        "png_dpi": 300,
        "font_family": "DejaVu Sans",
        "report_font_size": 10,
        "poster_font_size": 14,
        "metrics_plot_scale": "percent",
        "delta_plot_unit": "percentage_points",
        "palette": {
            "A": "#0072B2",
            "B": "#E69F00",
            "B-continued": "#D55E00",
            "C": "#56B4E9",
            "D": "#009E73",
            "E": "#7F7F7F",
            "F": "#CC79A7",
        },
        "split_palette": {
            "train": "#0072B2",
            "labeled": "#009E73",
            "unlabeled": "#E69F00",
            "val": "#56B4E9",
            "test": "#CC79A7",
        },
        "probability_cmap": "viridis",
        "probability_vmin": 0.0,
        "probability_vmax": 1.0,
        "figure_sizes_inches": {
            "report_standard": [8.0, 5.0],
            "report_wide": [10.5, 5.5],
            "poster_compact": [7.5, 4.8],
        },
        "poster_figures_subset": [
            "fig01_experimental_design",
            "fig02_data_splits",
            "fig04_nc_charlotte_results",
            "fig05_paired_effects",
            "fig06_three_way_fairness",
        ],
    },
}


def deep_merge_dicts(base: Mapping[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge nested dictionaries without mutating inputs."""
    merged = deepcopy(dict(base))
    for key, val in updates.items():
        if isinstance(val, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge_dicts(merged[key], val)
        else:
            merged[key] = deepcopy(val)
    return merged


def load_config(
    config_path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load and validate an analysis configuration JSON against DEFAULT_CONFIG."""
    cfg = deepcopy(DEFAULT_CONFIG)
    if config_path is not None:
        path = Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"Analysis config file not found: {path}")
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            raise ValueError(f"Analysis config must be a JSON object: {path}")
        cfg = deep_merge_dicts(cfg, raw)
    if overrides:
        cfg = deep_merge_dicts(cfg, overrides)
    validate_config(cfg)
    return cfg


def validate_config(cfg: Mapping[str, Any]) -> None:
    """Validate structure and essential invariants of the analysis configuration."""
    missing = [sec for sec in REQUIRED_CONFIG_SECTIONS if sec not in cfg]
    if missing:
        raise ValueError(f"Analysis config missing required sections: {missing}")
    paths = cfg["paths"]
    if not isinstance(paths.get("result_roots"), list):
        raise ValueError("paths.result_roots must be a list")
    if not paths.get("output_dir"):
        raise ValueError("paths.output_dir must be a non-empty string")

    seeds = cfg["seeds"]
    expected_seeds = seeds.get("expected_seeds", [])
    if not isinstance(expected_seeds, list) or not expected_seeds:
        raise ValueError("seeds.expected_seeds must be a non-empty list of integers")
    for s in expected_seeds:
        if not isinstance(s, int) or isinstance(s, bool):
            raise ValueError(f"Invalid seed in expected_seeds: {s!r}")

    stats_cfg = cfg["statistics"]
    if stats_cfg.get("sample_sd_ddof", 1) != 1:
        raise ValueError("statistics.sample_sd_ddof must be 1 for sample SD")
    boot = stats_cfg.get("bootstrap", {})
    if boot.get("n_iters", 0) < 0:
        raise ValueError("statistics.bootstrap.n_iters must be non-negative")

    mappings = cfg["experiment_mappings"]
    for exp_name in CANONICAL_EXPERIMENTS:
        if exp_name not in mappings:
            raise ValueError(f"experiment_mappings missing canonical experiment {exp_name!r}")


def ensure_output_dir(output_dir: str | Path, overwrite: bool = False) -> Path:
    """Create a fresh analysis output directory or require overwrite=True if non-empty."""
    out = Path(output_dir)
    if out.exists():
        if not out.is_dir():
            raise NotADirectoryError(f"Output path exists and is not a directory: {out}")
        existing_entries = list(out.iterdir())
        if existing_entries and not overwrite:
            raise FileExistsError(
                f"Analysis output directory {out} is non-empty. "
                "Specify a new --output_dir or pass --overwrite_analysis explicitly."
            )
    out.mkdir(parents=True, exist_ok=True)
    return out


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file in chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Compute SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json_canonical(obj: Any) -> str:
    """Compute deterministic SHA-256 hash of JSON-serializable data."""
    dumped = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256_text(dumped)


def get_json_pointer(doc: Any, pointer: str, default: Any = None) -> Any:
    """Resolve a dotted or slash-separated JSON pointer safely."""
    if pointer is None or pointer == "":
        return doc
    parts = [p for p in pointer.replace("/", ".").split(".") if p]
    cur = doc
    for part in parts:
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return default
    return cur


def canonicalize_experiment_name(raw_name: str | None, cfg: Mapping[str, Any] | None = None) -> str | None:
    """Map raw experiment name or alias to canonical A/B/B-continued/C/D/E/F."""
    if raw_name is None:
        return None
    cleaned = str(raw_name).strip()
    if not cleaned:
        return None
    mappings = (cfg or DEFAULT_CONFIG)["experiment_mappings"]
    if cleaned in mappings:
        return cleaned
    lowered = cleaned.lower().replace(" ", "_")
    for canon, spec in mappings.items():
        if canon.lower() == lowered or canon.lower().replace("-", "_") == lowered:
            return canon
        for alias in spec.get("aliases", []):
            if str(alias).lower() == lowered:
                return canon
    return None


def infer_experiment_from_metadata(
    summary_doc: Mapping[str, Any] | None = None,
    run_config_doc: Mapping[str, Any] | None = None,
    path_hint: str | Path | None = None,
    cfg: Mapping[str, Any] | None = None,
) -> tuple[str | None, str]:
    """Infer canonical experiment identity and record the provenance source."""
    if summary_doc and summary_doc.get("experiment"):
        canon = canonicalize_experiment_name(summary_doc.get("experiment"), cfg)
        if canon:
            return canon, "summary.experiment"
    if run_config_doc and run_config_doc.get("experiment"):
        canon = canonicalize_experiment_name(run_config_doc.get("experiment"), cfg)
        if canon:
            return canon, "run_config.experiment"

    # Method + architecture signatures from observed scripts
    if run_config_doc:
        method = run_config_doc.get("method")
        arch = run_config_doc.get("architecture", "")
        if method == "mean_teacher_nc_uda" or "raleigh_manifest_sha256" in run_config_doc:
            return "F", "run_config.method_or_raleigh_manifest"
        if method == "mean_teacher_continued_control":
            return "B-continued", "run_config.method"
        if method == "fully_supervised" or "train_manifest_sha256" in run_config_doc:
            return "E", "run_config.method_or_train_manifest"
        if method == "mean_teacher":
            if "simclr" in str(arch).lower() or run_config_doc.get("encoder_checkpoint_sha256"):
                return "D", "run_config.method_and_encoder_checkpoint"
            return "B", "run_config.method"
        if run_config_doc.get("stage") == "finetune" or (
            "simclr" in str(arch).lower() and run_config_doc.get("encoder_checkpoint_sha256")
        ):
            return "C", "run_config.stage_or_simclr_arch"
        if arch == "mmseg_1.2.2_unet_fcn_bn_aux0.4" and "train_labeled" in run_config_doc:
            return "A", "run_config.architecture_and_train_labeled"

    if path_hint is not None:
        parts = [p.lower() for p in Path(path_hint).parts]
        for part in reversed(parts):
            if re.search(r"(^|_)exp_b_continued($|_)", part) or "b_continued" in part or "b-continued" in part:
                return "B-continued", "path_hint"
            for letter in ("a", "b", "c", "d", "e", "f"):
                if re.search(rf"(^|_)exp_{letter}($|_)", part) or part == letter:
                    return letter.upper(), "path_hint"

    return None, "unresolved"


def infer_run_mode(
    summary_doc: Mapping[str, Any] | None = None,
    run_config_doc: Mapping[str, Any] | None = None,
    path_hint: str | Path | None = None,
) -> tuple[str, str]:
    """Infer mode (formal/smoke/overfit/unknown) without turning missing evidence into formal."""
    for source_name, doc in (("summary", summary_doc), ("run_config", run_config_doc)):
        if not doc:
            continue
        raw_mode = doc.get("mode")
        if isinstance(raw_mode, str) and raw_mode.strip().lower() in {"formal", "smoke", "overfit", "tuning"}:
            return raw_mode.strip().lower(), f"{source_name}.mode"
        if doc.get("smoke_test") is True:
            return "smoke", f"{source_name}.smoke_test"
        if doc.get("overfit_test") is True:
            return "overfit", f"{source_name}.overfit_test"
        if doc.get("tuning_run") is True:
            return "tuning", f"{source_name}.tuning_run"
        nested_cfg = doc.get("config")
        if isinstance(nested_cfg, Mapping):
            if nested_cfg.get("smoke_test") is True:
                return "smoke", f"{source_name}.config.smoke_test"
            if nested_cfg.get("overfit_test") is True:
                return "overfit", f"{source_name}.config.overfit_test"
            if nested_cfg.get("tuning_run") is True:
                return "tuning", f"{source_name}.config.tuning_run"
            if nested_cfg.get("smoke_test") is False and nested_cfg.get("overfit_test") is False:
                return "formal", f"{source_name}.config.flags_false"

    if path_hint is not None:
        parts = [p.lower() for p in Path(path_hint).parts]
        for token in ("smoke", "overfit", "tuning", "formal"):
            if token in parts:
                return token, "path_hint"
        joined = "/".join(parts)
        if "smoke" in joined:
            return "smoke", "path_hint_substring"
        if "overfit" in joined:
            return "overfit", "path_hint_substring"

    return "unknown", "missing"


def check_archive_or_path_smoke(path: str | Path) -> bool:
    """Detect whether an archive or path name indicates a smoke/diagnostic run."""
    parts = [p.lower() for p in Path(path).parts]
    return any("smoke" in p or "overfit" in p for p in parts)


def normalize_selected_branch(
    experiment: str | None,
    summary_doc: Mapping[str, Any] | None = None,
    run_config_doc: Mapping[str, Any] | None = None,
) -> str:
    """Determine selected model branch (teacher/student/single/unknown)."""
    if summary_doc and summary_doc.get("selected_model"):
        return str(summary_doc["selected_model"]).strip().lower()
    if run_config_doc and run_config_doc.get("selected_model_branch"):
        return str(run_config_doc["selected_model_branch"]).strip().lower()
    if experiment in {"B", "B-continued", "D", "F"}:
        return "teacher"
    if experiment in {"A", "C", "E"}:
        return "single"
    return "unknown"


def normalize_model_selection_source(
    experiment: str | None,
    summary_doc: Mapping[str, Any] | None = None,
    run_config_doc: Mapping[str, Any] | None = None,
    eval_only_doc: Mapping[str, Any] | None = None,
) -> str:
    """Determine what dataset/split selected the model checkpoint."""
    if eval_only_doc and eval_only_doc.get("model_selection_split"):
        raw = str(eval_only_doc["model_selection_split"]).lower()
        if "durham" in raw:
            return "nc_durham_val"
        if "charlotte" in raw:
            return "nc_charlotte_test_leakage"
        if "vegas" in raw and "val" in raw:
            return "vegas_val"
    if run_config_doc:
        proto = str(run_config_doc.get("protocol", "")).lower()
        if "durham" in proto:
            return "nc_durham_val"
        if "charlotte" in proto and "select" in proto:
            return "nc_charlotte_test_leakage"
        if "vegas val" in proto or "vegas_val" in proto:
            return "vegas_val"
    if summary_doc and ("vegas_val_metrics" in summary_doc or "best_vegas_building_iou" in summary_doc):
        return "vegas_val"
    if experiment in CANONICAL_EXPERIMENTS:
        return "vegas_val"
    return "unknown"


def normalize_protocol_label(
    experiment: str | None,
    model_selection_source: str,
    summary_doc: Mapping[str, Any] | None = None,
    run_config_doc: Mapping[str, Any] | None = None,
    eval_only_doc: Mapping[str, Any] | None = None,
) -> str:
    """Assign normalized NC evaluation protocol while isolating Durham-selected runs."""
    if model_selection_source == "nc_charlotte_test_leakage":
        return "invalid_charlotte_selection_leakage"
    if model_selection_source == "nc_durham_val":
        return "Protocol 2-TargetVal (Uses NC Durham Validation Labels)"
    for doc in (eval_only_doc, summary_doc, run_config_doc):
        if doc and doc.get("protocol"):
            raw = str(doc["protocol"])
            if "Protocol 1" in raw:
                return "Protocol 1 (Direct Cross-Domain)"
            if "Protocol 2" in raw:
                return "Protocol 2 (NC Raleigh Unsupervised Domain Adaptation)"
    if experiment in {"A", "B", "B-continued", "C", "D", "E"}:
        return "Protocol 1 (Direct Cross-Domain)"
    if experiment == "F":
        return "Protocol 2 (NC Raleigh Unsupervised Domain Adaptation)"
    return "unknown"


def is_finite_number(val: Any) -> bool:
    """Return True if val is a finite int/float (excluding bool)."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def validate_metric_value(name: str, val: Any, allow_none: bool = True) -> tuple[float | None, list[str]]:
    """Validate a scalar segmentation metric in [0, 1]."""
    issues: list[str] = []
    if val is None:
        if not allow_none:
            issues.append(f"Metric {name} is None")
        return None, issues
    if not is_finite_number(val):
        issues.append(f"Metric {name} is non-finite or non-numeric: {val!r}")
        return None, issues
    fval = float(val)
    if fval < 0.0 or fval > 1.0:
        issues.append(f"Metric {name}={fval} is out of [0, 1] range")
        return None, issues
    return fval, issues


def compute_pooled_metrics_from_counts(
    tp: int,
    fp: int,
    fn: int,
    tn: int,
    zero_denom_policy: str = "return_zero",
) -> dict[str, Any]:
    """Compute pooled building IoU, Dice/F1, precision, recall, and mIoU from pixel counts.

    Documented zero-denominator policy:
    - 'return_zero': matches common/datasets_and_eval.py evaluate_segmentation() (n/d if d else 0.0).
    - 'return_none': returns None when denominator is zero.
    """
    for k, v in (("tp", tp), ("fp", fp), ("fn", fn), ("tn", tn)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"Invalid pixel count {k}={v!r}; expected non-negative integer")
    if zero_denom_policy not in {"return_zero", "return_none"}:
        raise ValueError(f"Unsupported zero_denom_policy: {zero_denom_policy!r}")

    def ratio(num: int, denom: int) -> float | None:
        if denom == 0:
            return 0.0 if zero_denom_policy == "return_zero" else None
        return float(num) / float(denom)

    iou = ratio(tp, tp + fp + fn)
    bg_iou = ratio(tn, tn + fp + fn)
    dice = ratio(2 * tp, 2 * tp + fp + fn)
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    if iou is not None and bg_iou is not None:
        miou: float | None = 0.5 * (iou + bg_iou)
    else:
        miou = None

    return {
        "building_iou": iou,
        "building_dice": dice,
        "building_f1": dice,
        "building_precision": precision,
        "building_recall": recall,
        "miou": miou,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def check_metric_consistency(
    reported_metrics: Mapping[str, Any] | None,
    tol: float = 1e-9,
    zero_denom_policy: str = "return_zero",
) -> dict[str, Any]:
    """Verify reported pooled metrics against recomputed values from tp/fp/fn/tn when available."""
    if not reported_metrics:
        return {"checked": False, "consistent": None, "reasons": ["no_metrics_dict"], "recomputed": None}

    issues: list[str] = []
    parsed: dict[str, float | None] = {}
    for m in METRIC_KEYS:
        if m in reported_metrics:
            val, m_issues = validate_metric_value(m, reported_metrics.get(m), allow_none=True)
            parsed[m] = val
            issues.extend(m_issues)

    has_counts = all(k in reported_metrics and reported_metrics[k] is not None for k in ("tp", "fp", "fn", "tn"))
    if not has_counts:
        return {
            "checked": False,
            "consistent": None if not issues else False,
            "reasons": issues or ["missing_pixel_counts_for_recomputation"],
            "recomputed": None,
        }

    try:
        tp = int(reported_metrics["tp"])
        fp = int(reported_metrics["fp"])
        fn = int(reported_metrics["fn"])
        tn = int(reported_metrics["tn"])
        recomputed = compute_pooled_metrics_from_counts(
            tp, fp, fn, tn, zero_denom_policy=zero_denom_policy
        )
    except (TypeError, ValueError) as exc:
        issues.append(f"invalid_pixel_counts: {exc}")
        return {"checked": True, "consistent": False, "reasons": issues, "recomputed": None}

    if tp + fp + fn + tn == 0:
        issues.append("zero_total_valid_pixels")

    for m in METRIC_KEYS:
        if m in parsed and parsed[m] is not None and recomputed[m] is not None:
            diff = abs(parsed[m] - recomputed[m])
            if diff > tol:
                issues.append(
                    f"consistency_mismatch:{m}:reported={parsed[m]} vs recomputed={recomputed[m]}"
                )

    return {
        "checked": True,
        "consistent": len(issues) == 0,
        "reasons": issues,
        "recomputed": recomputed,
    }


def summarize_series(values: Sequence[float], ddof: int = 1) -> dict[str, Any]:
    """Compute mean and sample SD (ddof=1) without ever returning SD=0 for n=1."""
    clean: list[float] = []
    for v in values:
        if v is None:
            continue
        if not is_finite_number(v):
            raise ValueError(f"Non-finite value in series summary: {v!r}")
        clean.append(float(v))

    n = len(clean)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    mean_val = sum(clean) / n
    if n < 2:
        sd_val: float | None = None
    else:
        ss = sum((x - mean_val) ** 2 for x in clean)
        sd_val = math.sqrt(ss / (n - ddof))
    return {
        "n": n,
        "mean": mean_val,
        "sd": sd_val,
        "min": min(clean),
        "max": max(clean),
    }


def _percentile_linear(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile matching numpy.percentile default."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Cannot compute percentile of empty sequence")
    if n == 1:
        return float(sorted_vals[0])
    pos = (q / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _aggregate_blocks(per_chip_rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, tuple[int, int, int, int]], str | None]:
    """Aggregate chip TP/FP/FN/TN into spatial blocks; refuse fallback when block IDs are missing."""
    if not per_chip_rows:
        return {}, "no_per_chip_counts"

    blocks: dict[str, list[int]] = {}
    for row in per_chip_rows:
        block_id = row.get("block_id") if "block_id" in row else row.get("block")
        block_source = row.get("block_source", "")
        if block_id is None or str(block_id).strip() == "":
            return {}, "missing_spatial_block_id"
        if block_source == "chip_fallback":
            return {}, "block_id_is_chip_fallback_not_manifest_block"
        for k in ("tp", "fp", "fn", "tn"):
            if row.get(k) is None or not isinstance(row[k], int) or isinstance(row[k], bool):
                return {}, f"missing_or_invalid_chip_count:{k}"
        bkey = str(block_id)
        acc = blocks.setdefault(bkey, [0, 0, 0, 0])
        acc[0] += int(row["tp"])
        acc[1] += int(row["fp"])
        acc[2] += int(row["fn"])
        acc[3] += int(row["tn"])

    if len(blocks) < 2:
        return {}, f"insufficient_spatial_blocks:{len(blocks)}"
    return {k: (v[0], v[1], v[2], v[3]) for k, v in sorted(blocks.items())}, None


def spatial_block_bootstrap_ci(
    per_chip_rows: Sequence[Mapping[str, Any]],
    metric: str = "building_iou",
    n_iters: int = 1000,
    seed: int = 42,
    confidence_level: float = 0.95,
    zero_denom_policy: str = "return_zero",
) -> dict[str, Any]:
    """Resample whole spatial blocks with replacement and recompute pooled metrics."""
    if metric not in METRIC_KEYS:
        raise ValueError(f"Unsupported metric for bootstrap: {metric!r}")
    if n_iters < 1:
        return {
            "status": "omitted",
            "reason": "bootstrap_disabled_or_zero_iters",
            "n_blocks": 0,
            "n_iters": n_iters,
            "ci_low": None,
            "ci_high": None,
            "point_estimate": None,
        }

    blocks, err = _aggregate_blocks(per_chip_rows)
    if err is not None:
        return {
            "status": "omitted",
            "reason": err,
            "n_blocks": len(blocks),
            "n_iters": n_iters,
            "ci_low": None,
            "ci_high": None,
            "point_estimate": None,
        }

    block_keys = sorted(blocks.keys())
    n_blocks = len(block_keys)
    totals = [sum(blocks[k][i] for k in block_keys) for i in range(4)]
    point_est = compute_pooled_metrics_from_counts(
        *totals, zero_denom_policy=zero_denom_policy
    )[metric]

    rng = random.Random(seed)
    boot_vals: list[float] = []
    skipped = 0
    for _ in range(n_iters):
        sampled_keys = [block_keys[rng.randrange(n_blocks)] for _ in range(n_blocks)]
        tp = sum(blocks[k][0] for k in sampled_keys)
        fp = sum(blocks[k][1] for k in sampled_keys)
        fn = sum(blocks[k][2] for k in sampled_keys)
        tn = sum(blocks[k][3] for k in sampled_keys)
        m_val = compute_pooled_metrics_from_counts(
            tp, fp, fn, tn, zero_denom_policy=zero_denom_policy
        )[metric]
        if m_val is None or not is_finite_number(m_val):
            skipped += 1
        else:
            boot_vals.append(float(m_val))

    if not boot_vals:
        return {
            "status": "omitted",
            "reason": "all_bootstrap_samples_undefined",
            "n_blocks": n_blocks,
            "n_iters": n_iters,
            "ci_low": None,
            "ci_high": None,
            "point_estimate": point_est,
        }

    boot_vals.sort()
    alpha = 1.0 - confidence_level
    ci_low = _percentile_linear(boot_vals, 100.0 * (alpha / 2.0))
    ci_high = _percentile_linear(boot_vals, 100.0 * (1.0 - alpha / 2.0))
    return {
        "status": "computed",
        "reason": None,
        "method": "spatial_block_bootstrap",
        "n_blocks": n_blocks,
        "n_iters": n_iters,
        "valid_iters": len(boot_vals),
        "skipped_iters": skipped,
        "seed": seed,
        "confidence_level": confidence_level,
        "point_estimate": point_est,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def paired_spatial_block_bootstrap_ci(
    lhs_per_chip_rows: Sequence[Mapping[str, Any]],
    rhs_per_chip_rows: Sequence[Mapping[str, Any]],
    metric: str = "building_iou",
    n_iters: int = 1000,
    seed: int = 42,
    confidence_level: float = 0.95,
    zero_denom_policy: str = "return_zero",
) -> dict[str, Any]:
    """Paired spatial block bootstrap using identical sampled block IDs for both models."""
    if metric not in METRIC_KEYS:
        raise ValueError(f"Unsupported metric for paired bootstrap: {metric!r}")
    if n_iters < 1:
        return {
            "status": "omitted",
            "reason": "bootstrap_disabled_or_zero_iters",
            "n_blocks": 0,
            "ci_low": None,
            "ci_high": None,
            "point_delta": None,
        }

    lhs_blocks, lhs_err = _aggregate_blocks(lhs_per_chip_rows)
    if lhs_err is not None:
        return {
            "status": "omitted",
            "reason": f"lhs:{lhs_err}",
            "n_blocks": len(lhs_blocks),
            "ci_low": None,
            "ci_high": None,
            "point_delta": None,
        }

    rhs_blocks, rhs_err = _aggregate_blocks(rhs_per_chip_rows)
    if rhs_err is not None:
        return {
            "status": "omitted",
            "reason": f"rhs:{rhs_err}",
            "n_blocks": len(rhs_blocks),
            "ci_low": None,
            "ci_high": None,
            "point_delta": None,
        }

    if set(lhs_blocks.keys()) != set(rhs_blocks.keys()):
        return {
            "status": "omitted",
            "reason": "spatial_block_set_mismatch_between_paired_models",
            "n_blocks": 0,
            "ci_low": None,
            "ci_high": None,
            "point_delta": None,
        }

    block_keys = sorted(lhs_blocks.keys())
    n_blocks = len(block_keys)
    lhs_tot = [sum(lhs_blocks[k][i] for k in block_keys) for i in range(4)]
    rhs_tot = [sum(rhs_blocks[k][i] for k in block_keys) for i in range(4)]
    lhs_pt = compute_pooled_metrics_from_counts(*lhs_tot, zero_denom_policy=zero_denom_policy)[metric]
    rhs_pt = compute_pooled_metrics_from_counts(*rhs_tot, zero_denom_policy=zero_denom_policy)[metric]
    point_delta = (lhs_pt - rhs_pt) if (lhs_pt is not None and rhs_pt is not None) else None

    rng = random.Random(seed)
    deltas: list[float] = []
    skipped = 0
    for _ in range(n_iters):
        sampled_keys = [block_keys[rng.randrange(n_blocks)] for _ in range(n_blocks)]
        l_tp = sum(lhs_blocks[k][0] for k in sampled_keys)
        l_fp = sum(lhs_blocks[k][1] for k in sampled_keys)
        l_fn = sum(lhs_blocks[k][2] for k in sampled_keys)
        l_tn = sum(lhs_blocks[k][3] for k in sampled_keys)

        r_tp = sum(rhs_blocks[k][0] for k in sampled_keys)
        r_fp = sum(rhs_blocks[k][1] for k in sampled_keys)
        r_fn = sum(rhs_blocks[k][2] for k in sampled_keys)
        r_tn = sum(rhs_blocks[k][3] for k in sampled_keys)

        l_val = compute_pooled_metrics_from_counts(
            l_tp, l_fp, l_fn, l_tn, zero_denom_policy=zero_denom_policy
        )[metric]
        r_val = compute_pooled_metrics_from_counts(
            r_tp, r_fp, r_fn, r_tn, zero_denom_policy=zero_denom_policy
        )[metric]
        if l_val is None or r_val is None or not (is_finite_number(l_val) and is_finite_number(r_val)):
            skipped += 1
        else:
            deltas.append(float(l_val) - float(r_val))

    if not deltas:
        return {
            "status": "omitted",
            "reason": "all_paired_bootstrap_samples_undefined",
            "n_blocks": n_blocks,
            "ci_low": None,
            "ci_high": None,
            "point_delta": point_delta,
        }

    deltas.sort()
    alpha = 1.0 - confidence_level
    ci_low = _percentile_linear(deltas, 100.0 * (alpha / 2.0))
    ci_high = _percentile_linear(deltas, 100.0 * (1.0 - alpha / 2.0))
    return {
        "status": "computed",
        "reason": None,
        "method": "paired_spatial_block_bootstrap",
        "n_blocks": n_blocks,
        "n_iters": n_iters,
        "valid_iters": len(deltas),
        "skipped_iters": skipped,
        "seed": seed,
        "confidence_level": confidence_level,
        "point_delta": point_delta,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def run_training_spec(run: Mapping[str, Any]) -> str:
    """Training-code revision of a normalized run ('v1' when no training_spec was recorded)."""
    spec = run.get("training_spec")
    return str(spec) if spec else V1_TRAINING_SPEC


def resolve_publication_training_spec(
    runs: Sequence[Mapping[str, Any]],
    cfg: Mapping[str, Any] | None = None,
) -> str:
    """Resolve collection_and_audit.publication_training_spec ('auto' -> newest spec among formal runs)."""
    conf = cfg or DEFAULT_CONFIG
    audit_cfg = conf["collection_and_audit"]
    if audit_cfg.get("resolved_publication_training_spec"):
        return str(audit_cfg["resolved_publication_training_spec"])
    setting = str(audit_cfg.get("publication_training_spec", "auto"))
    if setting != "auto":
        if setting not in KNOWN_TRAINING_SPECS:
            raise ValueError(
                f"collection_and_audit.publication_training_spec must be 'auto' or one of {KNOWN_TRAINING_SPECS}, got {setting!r}"
            )
        return setting
    formal_specs = {run_training_spec(r) for r in runs if str(r.get("mode", "")).lower() == "formal"}
    return V2_TRAINING_SPEC if V2_TRAINING_SPEC in formal_specs else V1_TRAINING_SPEC


def with_resolved_training_spec(cfg: Mapping[str, Any], spec: str) -> dict[str, Any]:
    """Copy of cfg whose publication checks use one fixed training spec."""
    conf = deepcopy(dict(cfg))
    conf["collection_and_audit"]["resolved_publication_training_spec"] = spec
    return conf


def expected_protocol_for_spec(cfg: Mapping[str, Any], spec: str) -> Mapping[str, Any]:
    return cfg["expected_protocol_v2"] if spec == V2_TRAINING_SPEC else cfg["expected_protocol"]


def v2_core_training(run: Mapping[str, Any]) -> dict[str, Any] | None:
    """Settings two v2 runs must share to be paired or pooled (None for v1 runs)."""
    v2 = run.get("v2_training")
    if not isinstance(v2, Mapping):
        return None
    return {k: v2.get(k) for k in V2_CORE_TRAINING_KEYS}


def make_empty_run_record(run_id: str) -> dict[str, Any]:
    """Create a normalized run record template with explicit 'unknown'/None defaults."""
    return {
        "run_id": run_id,
        "experiment": None,
        "seed": None,
        "mode": "unknown",
        "stage": "unknown",
        "protocol": "unknown",
        "dataset_splits_evaluated": [],
        "selected_branch": "unknown",
        "model_selection_source": "unknown",
        "checkpoint_path": None,
        "checkpoint_sha256": None,
        "init_checkpoint_path": None,
        "init_checkpoint_sha256": None,
        "encoder_checkpoint_path": None,
        "encoder_checkpoint_sha256": None,
        "split_sha256": None,
        "train_manifest_sha256": None,
        "raleigh_manifest_sha256": None,
        "vegas_split_csv_sha256": None,
        "nc_split_csv_sha256": None,
        "eval_manifests": {},
        "architecture": None,
        "method": None,
        "base_channels": None,
        "img_size": None,
        "batch_size": None,
        "max_iters": None,
        "val_interval": None,
        "actual_last_iter": None,
        "is_complete": False,
        "optimizer_config": None,
        "scheduler_config": None,
        "mean_teacher_config": None,
        "simclr_pretrain_config": None,
        "training_spec": None,
        "v2_training": None,
        "inference_settings": None,
        "compute_budget": {
            "source_pretrain_iters": None,
            "segmentation_iters": None,
            "additional_adaptation_iters": None,
            "total_training_wall_clock_sec": None,
            "history_elapsed_wall_sec": None,
        },
        "runtime_common_hashes": None,
        "environment_versions": None,
        "metrics": {},
        "per_chip": {},
        "history": [],
        "pretrain_history": [],
        "visualizations": {},
        "source_files": [],
        "consistency_checks": {},
        "publication_included": False,
        "exclusion_reasons": [],
        "warnings": [],
    }


def _extract_optimizer_issues(run: Mapping[str, Any], expected_opt: Mapping[str, Any]) -> list[str]:
    issues: list[str] = []
    opt = run.get("optimizer_config")
    if not isinstance(opt, Mapping):
        issues.append("missing_optimizer_config")
        return issues
    for key, exp_val in expected_opt.items():
        if key not in opt:
            issues.append(f"missing_optimizer_field:{key}")
        elif opt[key] != exp_val:
            issues.append(f"optimizer_mismatch:{key}:expected={exp_val!r}:actual={opt[key]!r}")
    if "betas" in opt or "eps" in opt:
        issues.append("forbidden_adam_optimizer_keys_present")
    return issues


def _extract_scheduler_issues(run: Mapping[str, Any], expected_sched: Mapping[str, Any]) -> list[str]:
    issues: list[str] = []
    sched = run.get("scheduler_config")
    if not isinstance(sched, Mapping):
        issues.append("missing_scheduler_config")
        return issues
    for key, exp_val in expected_sched.items():
        if key not in sched:
            issues.append(f"missing_scheduler_field:{key}")
        elif sched[key] != exp_val:
            issues.append(f"scheduler_mismatch:{key}:expected={exp_val!r}:actual={sched[key]!r}")
    return issues


def assess_run_publication_status(
    run: Mapping[str, Any],
    cfg: Mapping[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """Determine whether a normalized run record is eligible for publication tables."""
    conf = cfg or DEFAULT_CONFIG
    audit_cfg = conf["collection_and_audit"]
    reasons: list[str] = []

    exp = run.get("experiment")
    if exp not in CANONICAL_EXPERIMENTS:
        reasons.append(f"unknown_or_unsupported_experiment:{exp!r}")

    if run.get("seed") is None or isinstance(run.get("seed"), bool) or not isinstance(run.get("seed"), int):
        reasons.append("missing_or_invalid_seed")

    mode = str(run.get("mode", "unknown")).lower()
    excluded_modes = {str(m).lower() for m in audit_cfg.get("exclude_modes_from_publication", [])}
    if mode in excluded_modes or mode != "formal":
        reasons.append(f"excluded_mode:{mode}")

    if audit_cfg.get("reject_archive_named_smoke", True):
        for sf in run.get("source_files", []):
            fpath = sf.get("path", "")
            if check_archive_or_path_smoke(fpath):
                reasons.append(f"diagnostic_path_or_archive_name:{fpath}")
                break

    if audit_cfg.get("require_complete_iterations_for_formal", True):
        if not run.get("is_complete"):
            reasons.append(
                f"incomplete_run:actual_iter={run.get('actual_last_iter')}:max_iters={run.get('max_iters')}"
            )

    sel_src = run.get("model_selection_source", "unknown")
    if sel_src == "nc_charlotte_test_leakage":
        reasons.append("protocol_violation:charlotte_test_used_for_model_selection")
    elif sel_src == "unknown":
        reasons.append("unverifiable_model_selection_source")

    proto = run.get("protocol", "unknown")
    if proto == "unknown" or str(proto).startswith("invalid_"):
        reasons.append(f"unverifiable_or_invalid_protocol:{proto}")

    spec = run_training_spec(run)
    if spec not in KNOWN_TRAINING_SPECS:
        reasons.append(f"unknown_training_spec:{spec}")
    required_spec = audit_cfg.get("resolved_publication_training_spec")
    if not required_spec and audit_cfg.get("publication_training_spec", "auto") != "auto":
        required_spec = audit_cfg.get("publication_training_spec")
    if required_spec and spec != required_spec:
        reasons.append(f"training_spec_mismatch:expected={required_spec}:actual={spec}")
    expected_proto = expected_protocol_for_spec(conf, spec)
    opt_issues = _extract_optimizer_issues(run, expected_proto["optimizer"])
    reasons.extend(opt_issues)
    sched_issues = _extract_scheduler_issues(run, expected_proto["scheduler"])
    reasons.extend(sched_issues)
    if spec == V2_TRAINING_SPEC and not isinstance(run.get("v2_training"), Mapping):
        reasons.append("missing_v2_training_metadata")

    # Check consistency flags on reported metrics
    for cohort, check in (run.get("consistency_checks") or {}).items():
        if check.get("consistent") is False:
            reasons.append(f"metric_consistency_failure:{cohort}:{','.join(check.get('reasons', []))}")

    # Require verifiable split/manifest provenance for formal runs
    if exp in {"A", "B", "B-continued", "C", "D", "F"} and not run.get("split_sha256"):
        reasons.append("missing_split_sha256")
    if exp == "E" and not run.get("train_manifest_sha256"):
        reasons.append("missing_train_manifest_sha256")
    if exp == "F" and not run.get("raleigh_manifest_sha256"):
        reasons.append("missing_raleigh_manifest_sha256")

    # Preserve deterministic unique reasons
    deduped_reasons = list(dict.fromkeys(reasons))
    return (len(deduped_reasons) == 0), deduped_reasons


def _architecture_family(arch: str | None) -> str | None:
    if not arch:
        return None
    if arch.startswith("mmseg_1.2.2_unet_fcn_bn_aux0.4"):
        return "mmseg_1.2.2_unet_fcn_bn_aux0.4"
    # v2 GroupNorm variants, e.g. mmseg_1.2.2_unet_fcn_gn32_aux0.4[_simclr_init]
    if arch.startswith("mmseg_1.2.2_unet_fcn_gn") and arch.endswith("_simclr_init"):
        return arch[: -len("_simclr_init")]
    return arch


def _inference_signature(run: Mapping[str, Any], cohort: str) -> tuple[Any, ...]:
    inf = run.get("inference_settings") or {}
    return (
        inf.get("tile_size") or run.get("img_size"),
        inf.get("stride") or ((inf.get("tile_size") or run.get("img_size")) // 2 if (inf.get("tile_size") or run.get("img_size")) else None),
        inf.get("probability_threshold", 0.5),
        inf.get("full_image_sliding_window", True),
        cohort,
    )


def evaluate_pair_eligibility(
    lhs_run: Mapping[str, Any] | None,
    rhs_run: Mapping[str, Any] | None,
    comparison_spec: Mapping[str, Any],
    dataset_cohort: str,
    cfg: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assess whether two runs form an eligible paired comparison on a dataset cohort.

    Returns status in {'eligible', 'ineligible', 'unknown'} with explicit reasons.
    """
    conf = cfg or DEFAULT_CONFIG
    comp_id = comparison_spec["comparison_id"]
    reasons: list[str] = []
    unknowns: list[str] = []

    if lhs_run is None or rhs_run is None:
        missing_side = "lhs" if lhs_run is None else "rhs"
        if lhs_run is None and rhs_run is None:
            missing_side = "both"
        return {
            "comparison_id": comp_id,
            "dataset_cohort": dataset_cohort,
            "status": "unknown",
            "reasons": [f"missing_run:{missing_side}"],
            "claim_scope": comparison_spec.get("claim_scope"),
        }

    # Both must pass publication eligibility
    lhs_ok, lhs_excl = assess_run_publication_status(lhs_run, conf)
    rhs_ok, rhs_excl = assess_run_publication_status(rhs_run, conf)
    if not lhs_ok:
        reasons.extend([f"lhs_ineligible:{r}" for r in lhs_excl])
    if not rhs_ok:
        reasons.extend([f"rhs_ineligible:{r}" for r in rhs_excl])

    # Same training-code revision; v2 pairs must also share normalization/loss/clipping
    l_spec, r_spec = run_training_spec(lhs_run), run_training_spec(rhs_run)
    if l_spec != r_spec:
        reasons.append(f"training_spec_mismatch:{l_spec} vs {r_spec}")
    elif l_spec == V2_TRAINING_SPEC:
        l_core, r_core = v2_core_training(lhs_run), v2_core_training(rhs_run)
        if l_core is None or r_core is None:
            unknowns.append("missing_v2_training_metadata")
        else:
            for key in V2_CORE_TRAINING_KEYS:
                if l_core.get(key) != r_core.get(key):
                    reasons.append(f"v2_training_mismatch:{key}:{l_core.get(key)!r} vs {r_core.get(key)!r}")
        for field in ("optimizer_config",):
            if lhs_run.get(field) != rhs_run.get(field):
                reasons.append(f"field_mismatch:{field}:{lhs_run.get(field)!r} vs {rhs_run.get(field)!r}")
        l_sched = {k: v for k, v in (lhs_run.get("scheduler_config") or {}).items() if k != "reset_stage_step"}
        r_sched = {k: v for k, v in (rhs_run.get("scheduler_config") or {}).items() if k != "reset_stage_step"}
        if l_sched != r_sched:
            reasons.append(f"field_mismatch:scheduler_config:{l_sched!r} vs {r_sched!r}")

    # Shared seed
    if lhs_run.get("seed") != rhs_run.get("seed"):
        reasons.append(f"seed_mismatch:{lhs_run.get('seed')} vs {rhs_run.get('seed')}")

    # Metrics present on target cohort
    lhs_m = (lhs_run.get("metrics") or {}).get(dataset_cohort)
    rhs_m = (rhs_run.get("metrics") or {}).get(dataset_cohort)
    if not lhs_m or not rhs_m:
        unknowns.append(f"missing_cohort_metrics:{dataset_cohort}")

    # Architecture family, base_channels, img_size, batch_size, optimizer, scheduler
    if _architecture_family(lhs_run.get("architecture")) != _architecture_family(rhs_run.get("architecture")):
        reasons.append(
            f"architecture_mismatch:{lhs_run.get('architecture')} vs {rhs_run.get('architecture')}"
        )
    for field in ("base_channels", "img_size", "batch_size", "model_selection_source"):
        lv, rv = lhs_run.get(field), rhs_run.get(field)
        if lv is None or rv is None:
            unknowns.append(f"missing_field:{field}")
        elif lv != rv:
            reasons.append(f"field_mismatch:{field}:{lv!r} vs {rv!r}")

    # Inference settings & evaluation manifest
    if _inference_signature(lhs_run, dataset_cohort) != _inference_signature(rhs_run, dataset_cohort):
        reasons.append(
            f"inference_settings_mismatch:{_inference_signature(lhs_run, dataset_cohort)} vs "
            f"{_inference_signature(rhs_run, dataset_cohort)}"
        )

    l_eval_man = (lhs_run.get("eval_manifests") or {}).get(dataset_cohort)
    r_eval_man = (rhs_run.get("eval_manifests") or {}).get(dataset_cohort)
    if l_eval_man and r_eval_man and l_eval_man != r_eval_man:
        reasons.append(f"eval_manifest_hash_mismatch:{l_eval_man} vs {r_eval_man}")

    # Split hash matching when required
    if comparison_spec.get("require_same_split_sha256", True):
        ls, rs = lhs_run.get("split_sha256"), rhs_run.get("split_sha256")
        if not ls or not rs:
            unknowns.append("missing_split_sha256")
        elif ls != rs:
            reasons.append(f"split_sha256_mismatch:{ls} vs {rs}")

    # Budget matching for non-continuation comparisons (A/B/C/D)
    if comp_id in {"B_minus_A", "C_minus_A", "D_minus_B", "D_minus_C"}:
        if lhs_run.get("max_iters") != rhs_run.get("max_iters"):
            reasons.append(f"seg_budget_mismatch:{lhs_run.get('max_iters')} vs {rhs_run.get('max_iters')}")

    # Comparison-specific requirements
    if comparison_spec.get("require_shared_simclr_encoder"):
        le, re_ = lhs_run.get("encoder_checkpoint_sha256"), rhs_run.get("encoder_checkpoint_sha256")
        if not le or not re_:
            unknowns.append("missing_encoder_checkpoint_sha256")
        elif le != re_:
            reasons.append(f"simclr_encoder_sha256_mismatch:{le} vs {re_}")

    if comparison_spec.get("require_f_init_equals_b_ckpt"):
        f_init = lhs_run.get("init_checkpoint_sha256")
        b_ckpt = rhs_run.get("checkpoint_sha256")
        if not f_init or not b_ckpt:
            unknowns.append("missing_f_init_or_b_checkpoint_sha256")
        elif f_init != b_ckpt:
            reasons.append(f"f_init_sha256_mismatch_with_b:{f_init} vs {b_ckpt}")

    if comparison_spec.get("require_b_continued_init_equals_b_ckpt"):
        bc_init = lhs_run.get("init_checkpoint_sha256")
        b_ckpt = rhs_run.get("checkpoint_sha256")
        if not bc_init or not b_ckpt:
            unknowns.append("missing_b_continued_init_or_b_checkpoint_sha256")
        elif bc_init != b_ckpt:
            reasons.append(f"b_continued_init_sha256_mismatch_with_b:{bc_init} vs {b_ckpt}")

    if comparison_spec.get("require_shared_source_b_ckpt"):
        li, ri = lhs_run.get("init_checkpoint_sha256"), rhs_run.get("init_checkpoint_sha256")
        if not li or not ri:
            unknowns.append("missing_init_checkpoint_sha256_for_F_vs_B_continued")
        elif li != ri:
            reasons.append(f"source_b_checkpoint_sha256_mismatch:{li} vs {ri}")

    if comparison_spec.get("require_matched_continuation_schedule"):
        for field in ("max_iters", "val_interval"):
            if lhs_run.get(field) != rhs_run.get(field):
                reasons.append(f"continuation_budget_mismatch:{field}:{lhs_run.get(field)} vs {rhs_run.get(field)}")
        l_mt = lhs_run.get("mean_teacher_config") or {}
        r_mt = rhs_run.get("mean_teacher_config") or {}
        mt_keys = ["ema_decay", "conf_thresh", "unsup_weight", "rampup_iters"]
        if l_spec == r_spec == V2_TRAINING_SPEC:
            mt_keys += ["conf_thresh_building", "unsup_start_iter"]
        for mt_key in mt_keys:
            if l_mt.get(mt_key) is None or r_mt.get(mt_key) is None:
                unknowns.append(f"missing_mean_teacher_param:{mt_key}")
            elif l_mt.get(mt_key) != r_mt.get(mt_key):
                reasons.append(
                    f"mean_teacher_param_mismatch:{mt_key}:{l_mt.get(mt_key)} vs {r_mt.get(mt_key)}"
                )

    if reasons:
        status = "ineligible"
    elif unknowns:
        status = "unknown"
    else:
        status = "eligible"

    return {
        "comparison_id": comp_id,
        "dataset_cohort": dataset_cohort,
        "status": status,
        "reasons": list(dict.fromkeys(reasons + unknowns)),
        "claim_scope": comparison_spec.get("claim_scope"),
    }


def deterministic_representative_selection(
    chip_names: Iterable[str],
    num_samples: int = 5,
    fixed_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Select fixed representative image IDs deterministically prior to inspecting metrics."""
    available = sorted({Path(str(c)).stem for c in chip_names if str(c).strip()})
    if fixed_ids:
        requested = [Path(str(fid)).stem for fid in fixed_ids]
        matched = [fid for fid in requested if fid in available]
        missing = [fid for fid in requested if fid not in available]
        return {
            "selection_rule": "explicit_fixed_sample_ids_configured_before_inspection",
            "selected_ids": matched,
            "missing_requested_ids": missing,
            "available_count": len(available),
        }
    selected = available[: max(0, int(num_samples))]
    return {
        "selection_rule": "deterministic_sorted_chip_filename_before_metric_inspection",
        "selected_ids": selected,
        "missing_requested_ids": [],
        "available_count": len(available),
    }


def build_mandatory_disclosures() -> dict[str, str]:
    """Return mandatory scientific and data-quality disclosures from the experimental plan."""
    return {
        "proxy_labels": (
            "Labels come from building footprints as proxy labels for roof areas; "
            "this project does not detect solar panels or validate exact roof area or solar capacity."
        ),
        "percentile_stretching": (
            "Existing SpaceNet Vegas preprocessing estimates percentile-stretch parameters over all "
            "downloaded images rather than solely on the training split; when pre-generated PNGs are "
            "reused without re-stretching, this leakage limitation must be disclosed."
        ),
        "spatial_buffering": (
            "Existing split.csv block assignments verify block-ID disjointness across train/val/test, "
            "but do not establish physical spatial buffer distances unless verified with coordinates."
        ),
        "development_subset_scale": (
            "The ~120-image SpaceNet Vegas development subset is intended for pipeline and protocol "
            "verification; with limited samples, neither SimCLR nor semi-supervised learning is "
            "guaranteed to outperform baselines."
        ),
        "domain_and_annotation_shift": (
            "SpaceNet Vegas and North Carolina (Raleigh/Durham/Charlotte) differ in geography, imaging "
            "conditions, and annotation conventions; cross-domain shifts must be analyzed alongside "
            "qualitative failure cases."
        ),
        "reference_group_e": (
            "Experiment E (100% Vegas labeled) is a fully supervised reference, not a guaranteed "
            "performance upper bound."
        ),
        "statistical_inference_limits": (
            "A single random seed cannot estimate seed-to-seed variability. Report the actual available "
            "seed count; do not claim statistical significance solely from a small seed count or overlapping error bars."
        ),
    }
