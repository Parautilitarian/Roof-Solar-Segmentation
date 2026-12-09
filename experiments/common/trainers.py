"""v3.1 shared training loops.

run_supervised   : A, C fine-tune, E. An EMA copy of the weights is the main (selected) model;
                   the raw weights are the auxiliary model.
run_mean_teacher : B, D, B-continued, F, F-CT, F-NY. Teacher is the main model, Student auxiliary.

Training reads CA train/val (and, for F, the CT/NY adapt images). No test set and no
target-domain mask is opened here; final evaluation is evaluate_final.py.
Speed: DataLoader workers with a resumable sampler (no replay on resume), optional .npy
cache, batched tile inference, host synchronisation every --log_interval steps only.
"""
import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from common.datasets_and_eval import (EvalImageDataset, LabeledCropDataset, OverfitEvalDataset,
                                      UnlabeledPairDataset, collate_first, collate_labeled,
                                      evaluate_segmentation)
from common.image_store import ImageStore
from common.protocol_v3 import (add_data_args, check_source_b, data_signature, digest, load_metadata,
                                split_records)
from common.sampling import ResumableStream, domain_draws_before, domain_for_step
from common.v2_training import (TRAINING_SPEC, PseudoLabelMonitor, add_v2_mean_teacher_args,
                                add_v2_model_args, add_v2_optim_args, apply_diagnostic_overrides,
                                architecture_name, build_sgd, build_unet_from_args, check_same_norm,
                                class_confidence_mask, grad_norm_and_clip, lr_for_step, scheduler_config,
                                set_lr, sgd_config, unsup_weight_at, v2_training_config, validate_v2_args)
from common.xla_compat import get_device, mark_step, optimizer_step, save_checkpoint

# Runtime-only arguments: they may change between an interrupted run and its resume.
# The pseudo-label alert settings only control a log warning, never training.
VOLATILE_KEYS = {"resume", "work_dir", "num_workers", "eval_workers", "cache_dir", "log_interval",
                 "tile_batch", "device", "xla_graph_mode", "aux_eval", "stage", "simclr_weights",
                 "pseudo_alert_min_ratio", "pseudo_alert_patience"}


# --------------------------------------------------------------------------- arguments
def build_parser(description, *, mean_teacher=False, rampup_default=1500):
    p = argparse.ArgumentParser(description=description)
    add_data_args(p)
    p.add_argument("--split_json", default=None, help="L/U split file; default <ca_root>/semi_splits.json")
    p.add_argument("--label_ratio", type=float, default=0.2, help="Must equal l_ratio declared by --split_json")
    p.add_argument("--work_dir", required=True)
    p.add_argument("--device", choices=["tpu", "cpu", "cuda"], default="tpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_iters", type=int, default=8000)
    p.add_argument("--val_interval", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=4, help="Per branch (labeled and unlabeled)")
    p.add_argument("--img_size", type=int, default=512)
    p.add_argument("--base_channels", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--ema_decay", type=float, default=0.99,
                   help="Teacher EMA (Mean Teacher) or EMA copy (A, C, E); determined on B, shared by all")
    p.add_argument("--fg_crop_prob", type=float, default=0.0,
                   help="Labeled branch only: probability of a crop centred near a PV pixel (0 = uniform)")
    p.add_argument("--overfit_count", type=int, default=4, help="PV-containing L images for --overfit_test")
    p.add_argument("--resume", default=None, help="This run's latest_model.pth")
    perf = p.add_argument_group("speed options (do not change results)")
    perf.add_argument("--num_workers", type=int, default=8, help="DataLoader workers per training stream")
    perf.add_argument("--eval_workers", type=int, default=2, help="Workers decoding validation images")
    perf.add_argument("--cache_dir", default=None, help="Optional memory-mapped .npy cache directory")
    perf.add_argument("--log_interval", type=int, default=20,
                      help="Host sync, non-finite checks and log rows every N steps")
    perf.add_argument("--tile_batch", type=int, default=8, help="Tiles per forward in sliding-window evaluation")
    perf.add_argument("--aux_eval", choices=("final", "every"), default="final",
                      help="Evaluate the auxiliary weights (raw/Student) at the last step only, or at every validation")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--smoke_test", action="store_true", help="20-step diagnostic")
    mode.add_argument("--overfit_test", action="store_true", help="200-step diagnostic on PV-centred crops")
    mode.add_argument("--tuning_run", action="store_true", help="CA-val-only tuning run (output under seed_<s>/tuning)")
    add_v2_optim_args(p)
    add_v2_model_args(p)
    if mean_teacher:
        p.add_argument("--conf_thresh", type=float, default=0.95, help="Background pseudo-label threshold")
        p.add_argument("--unsup_weight", type=float, default=1.0, help="Maximum lambda_u")
        p.add_argument("--rampup_iters", type=int, default=rampup_default)
        p.add_argument("--xla_graph_mode", choices=("staged", "combined"), default="staged")
        add_v2_mean_teacher_args(p, unsup_start_iter=0)
    return p


def run_mode(args):
    if args.smoke_test:
        return "smoke"
    if args.overfit_test:
        return "overfit"
    return "tuning" if args.tuning_run else "formal"


def finalize_args(args, *, mean_teacher=False):
    if args.smoke_test:
        args.max_iters, args.val_interval = 20, 10
        if mean_teacher:
            args.rampup_iters = 10
    elif args.overfit_test:
        args.max_iters, args.val_interval = 200, 20
        if mean_teacher:
            args.rampup_iters = 50
    apply_diagnostic_overrides(args)
    validate_v2_args(args, mean_teacher=mean_teacher)
    if not 0.0 <= args.ema_decay < 1.0:
        raise ValueError("--ema_decay must be in [0, 1)")
    if not 0.0 <= args.fg_crop_prob <= 1.0:
        raise ValueError("--fg_crop_prob must be in [0, 1]")
    if not 0.0 < args.label_ratio < 1.0:
        raise ValueError("--label_ratio must be in (0, 1)")
    if min(args.max_iters, args.val_interval, args.batch_size, args.log_interval, args.tile_batch) < 1 \
            or args.img_size < 16 or args.num_workers < 0 or args.eval_workers < 0:
        raise ValueError("Invalid iteration, batch, crop, logging or worker settings")
    if not 1 <= args.overfit_count <= 8:
        raise ValueError("--overfit_count must be in [1, 8]")
    args.mode = run_mode(args)
    return args


def split_path_of(args):
    return Path(args.split_json) if args.split_json else Path(args.ca_root) / "semi_splits.json"


def build_model(args):
    """Single construction point (tests patch build_unet_from_args in this module)."""
    return build_unet_from_args(args)


# --------------------------------------------------------------------------- run helpers
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_output(args, subdir=None):
    out = Path(args.work_dir) / f"seed_{args.seed}" / args.mode
    if subdir:
        out = out / subdir
    out.mkdir(parents=True, exist_ok=True)
    latest = out / "latest_model.pth"
    if args.resume:
        if Path(args.resume).resolve() != latest.resolve() or not latest.is_file():
            raise ValueError(f"--resume must be this run's latest checkpoint: {latest}")
    elif latest.exists():
        raise FileExistsError(f"Existing run: {out}. Use a new work_dir or --resume {latest}")
    return out


def _normalize(value):
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def fingerprint(config):
    return _normalize({k: v for k, v in config.items() if k not in VOLATILE_KEYS})


def check_resume(checkpoint, config):
    old, new = fingerprint(checkpoint.get("config", {})), fingerprint(config)
    diff = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
    if diff:
        raise ValueError(f"Resume configuration mismatch: {diff[:8]}. Start a new work_dir for a new configuration.")
    for group in checkpoint["optimizer"]["param_groups"]:
        if "betas" in group or "eps" in group:
            raise ValueError("Adam/AdamW optimizer state cannot resume an SGD run")


def rng_state(device):
    state = dict(python=random.getstate(), torch=torch.get_rng_state(),
                 cuda=torch.cuda.get_rng_state_all() if device.type == "cuda" else None, xla=None)
    if device.type == "xla":
        import torch_xla.core.xla_model as xm
        state["xla"] = xm.get_rng_state(device)
    return state


def restore_rng(state, device):
    python_state = state.get("python")
    if python_state is not None:
        random.setstate(tuple(tuple(x) if isinstance(x, list) else x for x in python_state))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state.get("cuda"):
        torch.cuda.set_rng_state_all(state["cuda"])
    if device.type == "xla" and state.get("xla") is not None:
        import torch_xla.core.xla_model as xm
        xm.set_rng_state(state["xla"], device)


def init_device_rng(seed, device):
    if device.type == "xla":
        import torch_xla.core.xla_model as xm
        xm.set_rng_state(int(seed), device)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def stream_loader(dataset, batch_size, seed, start_draw, num_workers, collate_fn=None, pin=False):
    sampler = ResumableStream(len(dataset), seed, start_draw=start_draw)
    kwargs = dict(batch_size=batch_size, sampler=sampler, num_workers=num_workers,
                  collate_fn=collate_fn, drop_last=True, pin_memory=pin)
    if num_workers > 0:
        kwargs.update(persistent_workers=True, prefetch_factor=4)
    return DataLoader(dataset, **kwargs)


def eval_loader(dataset, workers):
    kwargs = dict(batch_size=1, shuffle=False, collate_fn=collate_first, num_workers=workers)
    if workers > 0:
        kwargs.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(dataset, **kwargs)


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path, rows):
    with Path(path).open("a", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def truncate_jsonl(path, max_iter):
    """Drop log rows written after the checkpoint we resume from (no duplicated steps)."""
    rows = [r for r in read_jsonl(path) if int(r.get("iter", 0)) <= int(max_iter)]
    if Path(path).is_file():
        Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


class KeyedSubset(Dataset):
    """Subset that forwards (index, draw_seed) keys from ResumableStream."""

    def __init__(self, dataset, indices):
        self.dataset, self.indices = dataset, list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, key):
        idx, seed = key if isinstance(key, tuple) else (int(key), 0)
        return self.dataset[(self.indices[idx], seed)]


def overfit_records(root, records, count):
    """First `count` labeled images (by name) whose reference mask contains PV."""
    meta = load_metadata(root)
    chosen = [r for r in sorted(records, key=lambda r: Path(r["image"]).name)
              if meta.get(Path(r["image"]).name, {}).get("fg_pixels", 1) > 0][:count]
    if not chosen:
        raise ValueError("No PV-containing labeled image for the overfit check")
    return chosen


@torch.no_grad()
def update_teacher_ema(student, teacher, decay):
    """Teacher = decay*Teacher + (1-decay)*Student for parameters and float buffers; ints copied."""
    for p_s, p_t in zip(student.parameters(), teacher.parameters()):
        p_t.mul_(decay).add_(p_s, alpha=1.0 - decay)
    for b_s, b_t in zip(student.buffers(), teacher.buffers()):
        if torch.is_floating_point(b_s):
            b_t.mul_(decay).add_(b_s, alpha=1.0 - decay)
        else:
            b_t.copy_(b_s)


def compute_unsupervised_loss(student_logits, pseudo_labels, valid_mask):
    """Masked CE over valid pseudo-label pixels; exactly 0 (finite gradient) when none are valid."""
    pixel_loss = F.cross_entropy(student_logits.float(), pseudo_labels, reduction="none")
    weight = valid_mask.float()
    num_valid = weight.sum()
    return (pixel_loss * weight).sum() / torch.clamp(num_valid, min=1.0), num_valid


def frozen_copy(model):
    copy_ = copy.deepcopy(model)
    for param in copy_.parameters():
        param.requires_grad_(False)
    return copy_


def base_config(args, *, experiment, method, split_hash, optimizer_config, scheduler_cfg,
                mean_teacher, extra=None):
    cfg = dict(vars(args))
    cfg.update(
        experiment=experiment,
        method=method,
        data_signature=data_signature(args.ca_root),
        split_sha256=split_hash,
        architecture=architecture_name(args.norm_type, args.gn_groups),
        evaluation="full_image_sliding_window_tile512_stride256_threshold0.5",
        optimizer_config=optimizer_config,
        scheduler_config=scheduler_cfg,
        training_spec=TRAINING_SPEC,
        v2_training=v2_training_config(args, mean_teacher=mean_teacher),
        test_access="none during training; evaluate_final.py evaluates CA/CT/NY test once",
    )
    cfg.update(extra or {})
    return cfg


def load_source_b(args, split_hash):
    """Weights of experiment B's CA-val-best Teacher plus checks (B-continued, F, B-BN)."""
    path = Path(args.init_checkpoint).resolve()
    if path.name != "best_model.pth" or not path.is_file():
        raise ValueError(f"Pass experiment B's best_model.pth as --init_checkpoint, got {path}")
    checkpoint = load_checkpoint(path)
    cfg = checkpoint.get("config", {})
    if checkpoint.get("selected_model") != "teacher":
        raise ValueError("Source checkpoint is not B's selected Teacher")
    check_same_norm(cfg, args, "source experiment B checkpoint")
    current = dict(vars(args), split_sha256=split_hash, training_spec=TRAINING_SPEC)
    check_source_b(cfg, current, data_signature(args.ca_root))
    return checkpoint["state_dict"], digest(path), cfg


def _finite_or_raise(values, steps, what):
    if not np.isfinite(values).all():
        bad = [s for s, row in zip(steps, values) if not np.isfinite(row).all()]
        raise FloatingPointError(f"Non-finite {what} at step(s) {bad[:5]}; stopping before any checkpoint is written")


def _summary(out, args, config, experiment, best_iou, best_iter, selection):
    history = read_jsonl(out / "history.jsonl")
    best_row = next((r for r in history if r["iter"] == best_iter), None)
    last = history[-1] if history else {}
    summary = dict(experiment=experiment, seed=args.seed, mode=args.mode, config=config, selection=selection,
                   best_iter=best_iter, best_ca_pv_iou=best_iou,
                   ca_val_metrics=best_row["ca_val"] if best_row else None,
                   final_iter=last.get("iter"), final_ca_val_metrics=last.get("ca_val"),
                   final_ca_val_aux_metrics=last.get("ca_val_aux"),
                   target_status="Not accessed during training; run evaluate_final.py once all settings are fixed")
    (out / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Finished {experiment}: {out}", flush=True)
    return summary


# --------------------------------------------------------------------------- supervised (A, C, E)
def run_supervised(args, *, experiment, method, labeled_records, init_model, split_hash,
                   extra_config=None, out=None, labeled_stream_seed=None):
    root = Path(args.ca_root)
    out = out or prepare_output(args)
    seed_everything(args.seed)
    device = get_device(args.device)
    store = ImageStore(args.cache_dir)
    records = overfit_records(root, labeled_records, args.overfit_count) if args.overfit_test else labeled_records
    train_ds = LabeledCropDataset(root, records, args.img_size, store,
                                  fg_crop_prob=0.0 if args.overfit_test else args.fg_crop_prob,
                                  overfit=args.overfit_test, coord_seed=args.seed)
    if len(train_ds) < args.batch_size:
        raise ValueError("Fewer labeled images than --batch_size")
    val_loader = eval_loader(EvalImageDataset(root, split_records(root, "val"), store), args.eval_workers)
    overfit_loader = eval_loader(OverfitEvalDataset(train_ds), 0) if args.overfit_test else None

    torch.manual_seed(args.seed)  # identical initial weights across A, B, C (non-encoder), D, E
    model = init_model()
    ema = frozen_copy(model)
    model, ema = model.to(device), ema.to(device)
    ema.eval()
    optimizer_config = sgd_config(args)
    optimizer = build_sgd(model.parameters(), optimizer_config)
    selection = dict(main="ema_ca_val_best", aux="raw_last_step" if args.aux_eval == "final" else "raw_every_validation")
    config = base_config(args, experiment=experiment, method=method, split_hash=split_hash,
                         optimizer_config=optimizer_config, scheduler_cfg=scheduler_config(args),
                         mean_teacher=False,
                         extra=dict(train_labeled=len(train_ds), selection=selection, **(extra_config or {})))
    (out / "model_config.json").write_text(json.dumps(getattr(model, "config", {}), indent=2), encoding="utf-8")

    start, best_iou, best_iter = 0, -1.0, 0
    if args.resume:
        ckpt = load_checkpoint(args.resume)
        check_resume(ckpt, config)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        ema.load_state_dict(ckpt["ema_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        start, best_iou, best_iter = int(ckpt["iter"]), float(ckpt["best_iou"]), int(ckpt["best_iter"])
        restore_rng(ckpt["rng"], device)
        for name in ("train_log.jsonl", "history.jsonl"):
            truncate_jsonl(out / name, start)
    else:
        init_device_rng(args.seed, device)
    (out / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    stream_seed = args.seed if labeled_stream_seed is None else labeled_stream_seed
    iterator = iter(stream_loader(train_ds, args.batch_size, stream_seed, start * args.batch_size,
                                  args.num_workers, collate_labeled, pin=device.type == "cuda"))
    print(f"[{experiment}] train L={len(train_ds)}; mode={args.mode}; start={start}", flush=True)
    buffer = []
    for step in range(start + 1, args.max_iters + 1):
        model.train()
        batch = next(iterator)
        images, masks = batch["image"].to(device), batch["mask"].to(device)
        lr = lr_for_step(args, step)
        set_lr(optimizer, lr)
        optimizer.zero_grad(set_to_none=True)
        parts = model.compute_loss(images, masks)
        parts["loss"].backward()
        grad_norm = grad_norm_and_clip(list(model.parameters()), args.grad_clip_norm)
        optimizer_step(optimizer, barrier=False)
        update_teacher_ema(model, ema, args.ema_decay)
        buffer.append((step, lr, torch.stack((parts["loss"].detach().float(),
                                              parts["main_loss"].detach().float(), grad_norm.float()))))
        mark_step()
        val_step = step % args.val_interval == 0 or step == args.max_iters
        if val_step or step % args.log_interval == 0 or step == start + 1:
            values = torch.stack([b[2] for b in buffer]).cpu().numpy()
            steps = [b[0] for b in buffer]
            _finite_or_raise(values, steps, "loss or gradient norm")
            rows = [dict(iter=s, lr=l, loss=float(v[0]), main_loss=float(v[1]), grad_norm=float(v[2]))
                    for (s, l, _), v in zip(buffer, values)]
            append_jsonl(out / "train_log.jsonl", rows)
            last = rows[-1]
            print(f"iter={last['iter']}/{args.max_iters} loss={last['loss']:.6f} lr={last['lr']:.6g} "
                  f"grad_norm={last['grad_norm']:.4f}", flush=True)
            buffer = []
        if val_step:
            final = step == args.max_iters
            main = evaluate_segmentation(ema, val_loader, device, args.img_size, args.tile_batch)
            aux = (evaluate_segmentation(model, val_loader, device, args.img_size, args.tile_batch)
                   if args.aux_eval == "every" or final else None)
            row = dict(iter=step, lr=lr, ca_val=main, ca_val_aux=aux)
            if overfit_loader is not None:
                row["overfit_train_raw"] = evaluate_segmentation(model, overfit_loader, device, args.img_size, args.tile_batch)
                row["overfit_train_ema"] = evaluate_segmentation(ema, overfit_loader, device, args.img_size, args.tile_batch)
            improved = main["pv_iou"] > best_iou
            if improved:
                best_iou, best_iter = main["pv_iou"], step
            common = dict(iter=step, config=config, best_iou=best_iou, best_iter=best_iter)
            if improved:
                save_checkpoint(dict(common, state_dict=ema.state_dict(), selected_model="ema", val_metrics=main),
                                out / "best_model.pth")
            if final:
                save_checkpoint(dict(common, state_dict=ema.state_dict(), selected_model="ema_last_step",
                                     aux_state_dict=model.state_dict(), aux_model="raw_last_step",
                                     val_metrics=main, aux_val_metrics=aux), out / "final_model.pth")
            save_checkpoint(dict(common, model_state_dict=model.state_dict(), ema_state_dict=ema.state_dict(),
                                 optimizer=optimizer.state_dict(), rng=rng_state(device)), out / "latest_model.pth")
            append_jsonl(out / "history.jsonl", [row])
            print(json.dumps(row), flush=True)
    return _summary(out, args, config, experiment, best_iou, best_iter, selection)


# --------------------------------------------------------------------------- Mean Teacher
def run_mean_teacher(args, *, experiment, method, labeled_records, unlabeled_domains, init_student,
                     split_hash, extra_config=None, out=None, labeled_stream_seed=None,
                     unlabeled_stream_seed=None, continuation=False, control_check=None,
                     write_target_history=False):
    """unlabeled_domains: [(name, image_paths), ...]; alternate one full batch per step in this order."""
    root = Path(args.ca_root)
    out = out or prepare_output(args)
    seed_everything(args.seed)
    device = get_device(args.device)
    store = ImageStore(args.cache_dir)
    records = overfit_records(root, labeled_records, args.overfit_count) if args.overfit_test else labeled_records
    train_l = LabeledCropDataset(root, records, args.img_size, store,
                                 fg_crop_prob=0.0 if args.overfit_test else args.fg_crop_prob,
                                 overfit=args.overfit_test, coord_seed=args.seed)
    domains, train_u = [], []
    for name, paths in unlabeled_domains:
        ds = UnlabeledPairDataset(paths, args.img_size, store)
        if args.overfit_test:
            ds = KeyedSubset(ds, range(min(args.overfit_count, len(ds))))
        if len(ds) < args.batch_size:
            raise ValueError(f"Unlabeled source {name} has fewer images than --batch_size")
        domains.append(name)
        train_u.append(ds)
    if len(train_l) < args.batch_size or not domains:
        raise ValueError("Need at least one full labeled batch and one unlabeled source")
    val_loader = eval_loader(EvalImageDataset(root, split_records(root, "val"), store), args.eval_workers)
    overfit_loader = eval_loader(OverfitEvalDataset(train_l), 0) if args.overfit_test else None

    torch.manual_seed(args.seed)
    student = init_student()
    teacher = frozen_copy(student)
    student, teacher = student.to(device), teacher.to(device)
    teacher.eval()
    optimizer_config = sgd_config(args)
    optimizer = build_sgd(student.parameters(), optimizer_config)
    selection = (dict(main="teacher_last_step", secondary="teacher_ca_val_best", aux="student_last_step")
                 if continuation else
                 dict(main="teacher_ca_val_best", aux="student_last_step" if args.aux_eval == "final" else "student_every_validation"))
    extra = dict(train_labeled=len(train_l), train_unlabeled={d: len(ds) for d, ds in zip(domains, train_u)},
                 unlabeled_sampling=f"one full unlabeled batch per step, alternating {'/'.join(domains)}",
                 selection=selection, **(extra_config or {}))
    config = base_config(args, experiment=experiment, method=method, split_hash=split_hash,
                         optimizer_config=optimizer_config,
                         scheduler_cfg=scheduler_config(args, reset_stage_step=continuation),
                         mean_teacher=True, extra=extra)
    if control_check is not None:
        control_check(config)
    (out / "model_config.json").write_text(json.dumps(getattr(student, "config", {}), indent=2), encoding="utf-8")

    start, best_iou, best_iter = 0, -1.0, 0
    if args.resume:
        ckpt = load_checkpoint(args.resume)
        check_resume(ckpt, config)
        student.load_state_dict(ckpt["student_state_dict"], strict=True)
        teacher.load_state_dict(ckpt["teacher_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        start, best_iou, best_iter = int(ckpt["iter"]), float(ckpt["best_iou"]), int(ckpt["best_iter"])
        restore_rng(ckpt["rng"], device)
        for name in ("train_log.jsonl", "history.jsonl", "target_history.jsonl"):
            truncate_jsonl(out / name, start)
    else:
        init_device_rng(args.seed, device)
    (out / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    bs, k = args.batch_size, len(domains)
    l_seed = args.seed if labeled_stream_seed is None else labeled_stream_seed
    u_seed = args.seed + 1000 if unlabeled_stream_seed is None else unlabeled_stream_seed
    workers_u = args.num_workers if k == 1 else (max(1, args.num_workers // k) if args.num_workers else 0)
    it_l = iter(stream_loader(train_l, bs, l_seed, start * bs, args.num_workers, collate_labeled,
                              pin=device.type == "cuda"))
    it_u = {name: iter(stream_loader(ds, bs, u_seed + 1000 * i, domain_draws_before(start, i, k) * bs,
                                     workers_u, pin=device.type == "cuda"))
            for i, (name, ds) in enumerate(zip(domains, train_u))}
    print(f"[{experiment}] L={len(train_l)} U={ {d: len(ds) for d, ds in zip(domains, train_u)} }; "
          f"mode={args.mode}; start={start}", flush=True)

    monitor = PseudoLabelMonitor(args.pseudo_alert_min_ratio, args.pseudo_alert_patience)
    staged = device.type == "xla" and args.xla_graph_mode == "staged"
    pixels_per_batch = bs * args.img_size * args.img_size
    buffer = []
    for step in range(start + 1, args.max_iters + 1):
        student.train()
        teacher.eval()
        batch_l = next(it_l)
        domain = domain_for_step(step, domains)
        batch_u = next(it_u[domain])
        lr = lr_for_step(args, step)
        set_lr(optimizer, lr)
        optimizer.zero_grad(set_to_none=True)
        loss_sup = student.compute_loss(batch_l["image"].to(device), batch_l["mask"].to(device))["loss"]
        if staged:
            mark_step()
        weak, strong = batch_u["weak_img"].to(device), batch_u["strong_img"].to(device)
        pad_valid = batch_u["valid_mask"].to(device)
        with torch.no_grad():
            probs = F.softmax(teacher(weak), dim=1)
            max_probs, pseudo = torch.max(probs, dim=1)
            valid = class_confidence_mask(max_probs, pseudo, args.conf_thresh, args.conf_thresh_pv) & pad_valid
        if staged:
            mark_step()
        loss_unsup, n_valid = compute_unsupervised_loss(student(strong), pseudo, valid)
        weight = unsup_weight_at(step, args.unsup_weight, args.unsup_start_iter, args.rampup_iters)
        total = loss_sup + torch.tensor(weight, dtype=loss_unsup.dtype).to(device) * loss_unsup
        total.backward()
        if staged:
            mark_step()
        grad_norm = grad_norm_and_clip(list(student.parameters()), args.grad_clip_norm)
        optimizer_step(optimizer, barrier=False)
        if staged:
            mark_step()
        update_teacher_ema(student, teacher, args.ema_decay)
        pv_count = ((pseudo == 1) & valid).sum()
        buffer.append((step, domain, lr, weight, torch.stack((
            total.detach().float(), loss_sup.detach().float(), loss_unsup.detach().float(),
            n_valid.float(), pv_count.float(), grad_norm.float()))))
        mark_step()
        val_step = step % args.val_interval == 0 or step == args.max_iters
        if val_step or step % args.log_interval == 0 or step == start + 1:
            values = torch.stack([b[4] for b in buffer]).cpu().numpy()
            steps = [b[0] for b in buffer]
            _finite_or_raise(values[:, [0, 1, 2, 5]], steps, "loss or gradient norm")
            rows, target_rows = [], []
            for (s, dom, l, w, _), v in zip(buffer, values):
                valid_ratio = float(v[3]) / pixels_per_batch
                pv_ratio = float(v[4]) / max(1.0, float(v[3]))
                alert = monitor.update(s, w, pv_ratio)
                if alert:
                    print(alert, flush=True)
                seen = {d: domain_draws_before(s, i, k) * bs for i, d in enumerate(domains)}
                rows.append(dict(iter=s, domain=dom, lr=l, w_u=w, loss=float(v[0]), loss_sup=float(v[1]),
                                 loss_unsup=float(v[2]), valid_pseudo_ratio=valid_ratio, pv_pseudo_ratio=pv_ratio,
                                 grad_norm=float(v[5]), pseudo_label_alert=monitor.active,
                                 labeled_images_seen=s * bs, unlabeled_images_seen=seen))
                target_rows.append(dict(iter=s, domain=dom, loss_unsup=float(v[2]),
                                        valid_pseudo_ratio=valid_ratio, pv_pseudo_ratio=pv_ratio,
                                        labeled_images_seen=s * bs, target_images_seen=seen))
            append_jsonl(out / "train_log.jsonl", rows)
            if write_target_history:
                append_jsonl(out / "target_history.jsonl", target_rows)
            r = rows[-1]
            print(f"iter={r['iter']}/{args.max_iters} loss={r['loss']:.6f} sup={r['loss_sup']:.6f} "
                  f"unsup={r['loss_unsup']:.6f} w_u={r['w_u']:.4f} valid={r['valid_pseudo_ratio']:.2%} "
                  f"pv={r['pv_pseudo_ratio']:.2%} lr={r['lr']:.6g} grad_norm={r['grad_norm']:.4f}", flush=True)
            buffer = []
        if val_step:
            final = step == args.max_iters
            main = evaluate_segmentation(teacher, val_loader, device, args.img_size, args.tile_batch)
            aux = (evaluate_segmentation(student, val_loader, device, args.img_size, args.tile_batch)
                   if args.aux_eval == "every" or final else None)
            row = dict(iter=step, lr=lr, ca_val=main, ca_val_aux=aux)
            if overfit_loader is not None:
                row["overfit_train_student"] = evaluate_segmentation(student, overfit_loader, device, args.img_size, args.tile_batch)
                row["overfit_train_teacher"] = evaluate_segmentation(teacher, overfit_loader, device, args.img_size, args.tile_batch)
            improved = main["pv_iou"] > best_iou
            if improved:
                best_iou, best_iter = main["pv_iou"], step
            common = dict(iter=step, config=config, best_iou=best_iou, best_iter=best_iter)
            if improved:
                save_checkpoint(dict(common, state_dict=teacher.state_dict(), selected_model="teacher",
                                     val_metrics=main), out / "best_model.pth")
            if final:
                save_checkpoint(dict(common, state_dict=teacher.state_dict(), selected_model="teacher_last_step",
                                     aux_state_dict=student.state_dict(), aux_model="student_last_step",
                                     val_metrics=main, aux_val_metrics=aux), out / "final_model.pth")
            save_checkpoint(dict(common, student_state_dict=student.state_dict(), teacher_state_dict=teacher.state_dict(),
                                 optimizer=optimizer.state_dict(), rng=rng_state(device)), out / "latest_model.pth")
            append_jsonl(out / "history.jsonl", [row])
            print(json.dumps(row), flush=True)
    return _summary(out, args, config, experiment, best_iou, best_iter, selection)
