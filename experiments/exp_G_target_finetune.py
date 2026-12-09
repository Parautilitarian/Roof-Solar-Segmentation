"""v3.1 experiment G (protocol 3, optional): fine-tune a trained model on a few labeled CT or NY tiles.

One call = one fine-tuning run: (--source, --target_domain, --label_budget, --seed).
  1. Starting point: the main model that evaluate_final.py evaluates for that source,
       A, B, C, D, E   -> best_model.pth   (CA-val-best EMA weights / Teacher)
       B_continued, F  -> final_model.pth  (last-step Teacher)
       scratch         -> random initialisation (identical to A's initial weights for the seed)
     found under --run_root (the formal RUN_ROOT of run_formal_v3.sh).
  2. Labeled target tiles: --label_budget tiles of the target ADAPT pool (never test tiles). The subset
     depends only on (domain, seed, budget, sampling) and is nested (5 within 10 within 20), so every
     source sees exactly the same tiles. Subsets are recorded in --label_file and checked on reuse.
  3. Supervised fine-tuning for --max_iters steps (default 1000), same loss, SGD, poly schedule and EMA as
     A. There is no target validation set: the main model is the EMA copy at the last step.
  4. Evaluation of that model on the test sets in --eval_domains (target test by default; CA test shows
     forgetting) with the evaluate_final.py rule: tile 512, stride 256, threshold 0.5, array coverage 0.5.
     Per-image rows use the evaluate_final.py format, so analysis/compute_finetune_statistics.py can pair
     them with the pre-fine-tuning rows in <run_root>/final_eval.
Protocol 3 uses target labels; its results are reported separately from protocols 1 and 2.
Launched by run_finetune_v3.sh (never by run_formal_v3.sh). Re-running a finished run only adds missing
evaluations; an interrupted run resumes from latest_model.pth (--resume).
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from common import trainers
from common.datasets_and_eval import (EvalImageDataset, LabeledCropDataset, collate_labeled, confusion,
                                      pooled_metrics, predict_full_image)
from common.image_store import ImageStore
from common.objects import object_stats
from common.protocol_v3 import (ca_city, data_signature, digest, load_metadata, read_json, safe_file,
                                split_rows, test_records, verify_processed)
from common.v2_training import (TRAINING_SPEC, build_eval_unet_from_config, build_sgd, check_same_norm,
                                grad_norm_and_clip, lr_for_step, scheduler_config, set_lr, sgd_config)

# source -> (run directory, subdirectory, checkpoint, experiment in its config, selected_model)
SOURCES = {
    "A": ("exp_A", "", "best_model.pth", "A", "ema"),
    "B": ("exp_B", "", "best_model.pth", "B", "teacher"),
    "C": ("exp_C", "finetune", "best_model.pth", "C", "ema"),
    "D": ("exp_D", "", "best_model.pth", "D", "teacher"),
    "E": ("exp_E", "", "best_model.pth", "E", "ema"),
    "B_continued": ("exp_B_continued", "", "final_model.pth", "B_continued", "teacher_last_step"),
    "F": ("exp_F", "", "final_model.pth", "F", "teacher_last_step"),
}
DOMAIN_INDEX = {"CA": 0, "CT": 1, "NY": 2}
STREAM_OFFSET = {"CT": 8000, "NY": 8500}   # labeled stream seed = seed + offset (same for every source)
LABEL_SALT = 3                              # protocol 3; part of the subset seed
LABEL_FILE_VERSION = "v3.1-protocol3-target-labels"
TILE, STRIDE, THRESHOLD, COVERAGE = 512, 256, 0.5, 0.5
# Evaluation-only or location arguments: kept out of run_config.json, so adding a test set later or moving
# the run root neither blocks a resume nor marks a finished run as different.
NOT_IN_CONFIG = ("run_root", "label_file", "eval_domains", "size_bins", "max_eval_images", "skip_eval")


# --------------------------------------------------------------------------- arguments
def parse_args(argv=None):
    p = trainers.build_parser(__doc__)
    p.set_defaults(max_iters=1000)
    g = p.add_argument_group("experiment G (protocol 3)")
    g.add_argument("--run_root", required=True, help="Formal RUN_ROOT holding exp_A ... exp_F")
    g.add_argument("--source", required=True, choices=list(SOURCES) + ["scratch"])
    g.add_argument("--target_domain", required=True, choices=["CT", "NY"])
    g.add_argument("--label_budget", type=int, required=True, help="Labeled target adapt tiles (e.g. 5, 10, 20)")
    g.add_argument("--label_sampling", choices=["stratified", "pv_only"], default="stratified",
                   help="stratified: keep the adapt pool's share of empty-mask tiles; pv_only: PV tiles only")
    g.add_argument("--label_file", required=True, help="JSON recording the labeled subsets (shared by all G runs)")
    g.add_argument("--eval_domains", nargs="+", choices=["CA", "CT", "NY"], default=None,
                   help="Test sets to evaluate after fine-tuning (default: the target domain only)")
    g.add_argument("--size_bins", default=None, help="Default <run_root>/array_size_bins.json")
    g.add_argument("--max_eval_images", type=int, default=0, help="Smoke runs only: images per test set (0 = all)")
    g.add_argument("--skip_eval", action="store_true", help="Train only; a later call evaluates")
    return p.parse_args(argv)


def check_args(args):
    if args.mode not in ("formal", "smoke"):
        raise ValueError("Experiment G supports formal runs and --smoke_test only")
    if args.label_budget < 1:
        raise ValueError("--label_budget must be positive")
    if args.label_budget < args.batch_size:
        raise ValueError("--label_budget must be at least --batch_size")
    if args.max_eval_images < 0 or (args.mode == "formal" and args.max_eval_images):
        raise ValueError("--max_eval_images is for smoke runs only")
    args.eval_domains = list(dict.fromkeys(args.eval_domains or [args.target_domain]))
    args.run_root = str(Path(args.run_root).resolve())
    args.label_file = str(Path(args.label_file).resolve())
    args.size_bins = str(Path(args.size_bins or Path(args.run_root) / "array_size_bins.json").resolve())


# --------------------------------------------------------------------------- labeled target subset
def _round_half_up(x):
    return int(math.floor(x + 0.5))


def target_label_subset(root, domain, seed, budget, sampling):
    """Chips of the labeled subset: a pure function of (adapt pool, seed, budget, sampling).

    Tiles are split by metadata fg_pixels into PV and empty-mask pools; each pool is shuffled with
    a seed fixed by (seed, domain). The subset takes the first n_pv PV tiles and the first n_empty
    empty tiles, so larger budgets contain smaller ones. Test tiles are never in the pool.
    """
    rows = [r for r in split_rows(root) if r.get("role") == "adapt" and r.get("split") == "train"]
    meta = load_metadata(root)
    chips = sorted(r["chip"] for r in rows)
    if not chips:
        raise ValueError(f"No {domain} adapt tiles")
    fg = {c: meta.get(c, {}).get("fg_pixels") for c in chips}
    if any(v is None for v in fg.values()):
        raise ValueError(f"{domain} metadata.jsonl lacks fg_pixels for adapt tiles")
    pv = [c for c in chips if int(fg[c]) > 0]
    empty = [c for c in chips if int(fg[c]) == 0]
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), DOMAIN_INDEX[domain], LABEL_SALT]))
    pv_order = [pv[i] for i in rng.permutation(len(pv))]
    empty_order = [empty[i] for i in rng.permutation(len(empty))]
    n_empty = 0 if sampling == "pv_only" else _round_half_up(budget * len(empty) / len(chips))
    n_pv = budget - n_empty
    if n_pv < 1:
        n_pv, n_empty = 1, budget - 1
    if n_pv > len(pv) or n_empty > len(empty):
        raise ValueError(f"{domain} adapt pool too small for {budget} tiles ({len(pv)} PV, {len(empty)} empty)")
    chosen = sorted(pv_order[:n_pv] + empty_order[:n_empty])
    info = dict(n_pv_tiles=n_pv, n_empty_tiles=n_empty, pool_pv=len(pv), pool_empty=len(empty))
    return chosen, info


def record_label_subset(label_file, domain, signature, sampling, seed, budget, chips, info):
    """Add the subset to the shared label file, or check it against the recorded one."""
    path = Path(label_file)
    doc = read_json(path) if path.is_file() else dict(
        version=LABEL_FILE_VERSION,
        rule=("adapt tiles only; PV and empty-mask pools by metadata fg_pixels, each shuffled with "
              "SeedSequence([seed, domain_index, 3]); first n_pv PV + first n_empty empty tiles; "
              "stratified: n_empty = round(budget * empty share); nested across budgets"),
        domains={})
    if doc.get("version") != LABEL_FILE_VERSION:
        raise ValueError(f"Unexpected label file version in {path}")
    part = doc["domains"].setdefault(domain, dict(data_signature=signature, subsets={}))
    if part["data_signature"] != signature:
        raise ValueError(f"{domain} data changed since the labeled subsets in {path} were drawn")
    slot = part["subsets"].setdefault(sampling, {}).setdefault(str(seed), {})
    entry = dict(chips=chips, **info)
    if str(budget) in slot:
        if slot[str(budget)] != entry:
            raise ValueError(f"{path}: recorded {domain} subset (seed {seed}, k={budget}) differs from the rule")
        return
    for other, old in slot.items():  # nested check against budgets drawn earlier
        small, large = (old["chips"], chips) if int(other) < budget else (chips, old["chips"])
        if not set(small) <= set(large):
            raise ValueError(f"{domain} subsets for seed {seed} are not nested ({other} vs {budget})")
    slot[str(budget)] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    tmp.replace(path)


def label_records(root, chips):
    rows = {r["chip"]: r for r in split_rows(root)}
    records = []
    for chip in chips:
        row = rows[chip]
        if row.get("role") != "adapt" or row.get("split") != "train":
            raise ValueError(f"{chip} is not an adapt tile; test tiles are never used for training")
        safe_file(root, row["image"], "images/train")
        safe_file(root, row["mask"], "masks_mmseg/train")
        records.append(dict(image=row["image"], mask=row["mask"], chip=chip))
    return records


# --------------------------------------------------------------------------- source model
def source_run(run_root, source, seed, mode):
    directory, sub, *_ = SOURCES[source]
    run = Path(run_root) / directory / f"seed_{seed}" / mode
    return run / sub if sub else run


def load_source(args, ca_signature, signatures):
    if args.source == "scratch":
        return None, dict(source_checkpoint=None, source_checkpoint_sha256=None,
                          source_selected_model="random_init_same_as_A", source_split_sha256=None)
    run = source_run(args.run_root, args.source, args.seed, args.mode)
    if not (run / "metrics_summary.json").is_file():
        raise FileNotFoundError(f"Source {args.source} (seed {args.seed}) has not finished: {run}")
    _, _, file_name, experiment, selected = SOURCES[args.source]
    path = run / file_name
    checkpoint = trainers.load_checkpoint(path)
    cfg = checkpoint.get("config", {})
    if cfg.get("experiment") != experiment or checkpoint.get("selected_model") != selected:
        raise ValueError(f"{path} is not the main model of experiment {args.source}")
    if cfg.get("training_spec") != TRAINING_SPEC:
        raise ValueError(f"{path} was trained with {cfg.get('training_spec')!r}, not {TRAINING_SPEC}")
    for key in ("seed", "mode", "base_channels", "img_size"):
        if cfg.get(key) != getattr(args, key):
            raise ValueError(f"Source {args.source}: {key} is {cfg.get(key)!r}, this run uses {getattr(args, key)!r}")
    if cfg.get("data_signature") != ca_signature:
        raise ValueError(f"Source {args.source} was trained on different CA data")
    for d, sig in (cfg.get("target_data_signature") or {}).items():
        if d in signatures and sig != signatures[d]:
            raise ValueError(f"Source {args.source} adapted on different {d} data")
    check_same_norm(cfg, args, f"source {args.source} checkpoint")
    return checkpoint["state_dict"], dict(
        source_checkpoint=path.relative_to(Path(args.run_root)).as_posix(), source_checkpoint_sha256=digest(path),
        source_selected_model=selected,
        source_iter=checkpoint.get("iter"), source_split_sha256=cfg.get("split_sha256"))


# --------------------------------------------------------------------------- evaluation
def aggregate(rows):
    tp, fp, fn, tn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "tn"))
    out = pooled_metrics(tp, fp, fn, tn, samples=len(rows))
    obj = {k: sum(r["objects"][k] for r in rows) for k in ("n_ref", "n_ref_detected", "n_pred", "n_pred_correct")}
    by_bin = np.sum([r["objects"]["n_ref_by_bin"] for r in rows], axis=0).tolist()
    det_bin = np.sum([r["objects"]["detected_by_bin"] for r in rows], axis=0).tolist()
    out["array_recall"] = obj["n_ref_detected"] / obj["n_ref"] if obj["n_ref"] else 0.0
    out["array_precision"] = obj["n_pred_correct"] / obj["n_pred"] if obj["n_pred"] else 0.0
    out["array_recall_by_size"] = {b: (d / n if n else None) for b, d, n in zip(("small", "medium", "large"), det_bin, by_bin)}
    out["array_counts"] = dict(obj, n_ref_by_bin=by_bin, detected_by_bin=det_bin)
    empty = [r for r in rows if r["ref_empty"]]
    out["empty_reference_images"] = len(empty)
    out["empty_reference_correct"] = sum(1 for r in empty if r["pred_pv_pixels"] == 0)
    return out


def evaluate(args, out, roots, signatures, device, store):
    """Evaluate final_model.pth (EMA at the last step) on each requested test set not yet done."""
    final_path = out / "final_model.pth"
    sha = digest(final_path)
    bins = read_json(args.size_bins)["thresholds"]
    settings = dict(tile=TILE, stride=STRIDE, threshold=THRESHOLD, coverage=COVERAGE, size_bins=bins,
                    max_eval_images=args.max_eval_images)
    todo = []
    for d in args.eval_domains:
        path = out / "metrics" / f"{d}.json"
        old = read_json(path) if path.is_file() else {}
        if old.get("checkpoint_sha256") != sha or old.get("settings") != json.loads(json.dumps(settings)):
            todo.append(d)
    if not todo:
        return
    checkpoint = trainers.load_checkpoint(final_path)
    model = build_eval_unet_from_config(checkpoint["config"], args.base_channels)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model = model.to(device).eval()
    (out / "per_image").mkdir(exist_ok=True)
    (out / "metrics").mkdir(exist_ok=True)
    for d in todo:
        started = time.time()
        records = test_records(roots[d], d)
        if args.max_eval_images:
            records = records[:args.max_eval_images]
        meta = load_metadata(roots[d])
        rows = []
        loader = trainers.eval_loader(EvalImageDataset(roots[d], records, store), args.eval_workers)
        for item in loader:
            chip = item["chip"]
            image, mask = item["image"].numpy(), item["mask"].numpy()
            prob = predict_full_image(model, image, device, TILE, STRIDE, args.tile_batch)
            tp, fp, fn, tn = confusion(prob, mask)
            pred, valid = prob >= THRESHOLD, mask != 255
            row = dict(experiment="G", source=args.source, ft_domain=args.target_domain,
                       label_budget=args.label_budget, seed=args.seed, rule="main", protocol=3, domain=d,
                       chip=chip, tp=tp, fp=fp, fn=fn, tn=tn,
                       ref_pv_pixels=int(((mask == 1) & valid).sum()), pred_pv_pixels=int((pred & valid).sum()),
                       objects=object_stats(mask == 1, pred, bins, valid, COVERAGE),
                       block=meta.get(chip, {}).get("block"))
            row["ref_empty"] = row["ref_pv_pixels"] == 0
            if d == "CA":
                row["city"] = ca_city(meta.get(chip, {}))
            rows.append(row)
        (out / "per_image" / f"{d}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        metrics = dict(source=args.source, ft_domain=args.target_domain, label_budget=args.label_budget,
                       seed=args.seed, domain=d, checkpoint_sha256=sha, settings=settings,
                       data_signature=signatures[d], metrics=aggregate(rows), seconds=round(time.time() - started, 1))
        (out / "metrics" / f"{d}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        m = metrics["metrics"]
        print(f"[G] {args.source} {args.target_domain} k={args.label_budget} seed={args.seed} -> {d} test: "
              f"pv_iou={m['pv_iou']:.4f} dice={m['pv_dice']:.4f} array_recall={m['array_recall']:.3f} "
              f"n={m['samples']} ({metrics['seconds']} s)", flush=True)
    del model


# --------------------------------------------------------------------------- training
def train(args, out, config, root, records, state, device, store):
    trainers.seed_everything(args.seed)
    train_ds = LabeledCropDataset(root, records, args.img_size, store, fg_crop_prob=args.fg_crop_prob,
                                  coord_seed=args.seed)
    torch.manual_seed(args.seed)  # scratch: the same initial weights as A for this seed
    model = trainers.build_model(args)
    if state is not None:
        model.load_state_dict(state, strict=True)
    ema = trainers.frozen_copy(model)  # the EMA copy starts from the source weights
    model, ema = model.to(device), ema.to(device)
    ema.eval()
    optimizer = build_sgd(model.parameters(), config["optimizer_config"])
    (out / "model_config.json").write_text(json.dumps(getattr(model, "config", {}), indent=2), encoding="utf-8")

    start = 0
    if args.resume:
        ckpt = trainers.load_checkpoint(args.resume)
        trainers.check_resume(ckpt, config)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        ema.load_state_dict(ckpt["ema_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        start = int(ckpt["iter"])
        trainers.restore_rng(ckpt["rng"], device)
        trainers.truncate_jsonl(out / "train_log.jsonl", start)
    else:
        trainers.init_device_rng(args.seed, device)
    (out / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    stream_seed = config["labeled_stream_seed"]
    iterator = iter(trainers.stream_loader(train_ds, args.batch_size, stream_seed, start * args.batch_size,
                                           args.num_workers, collate_labeled, pin=device.type == "cuda"))
    print(f"[G] source={args.source} target={args.target_domain} k={args.label_budget} "
          f"({args.label_sampling}) seed={args.seed} mode={args.mode} start={start}/{args.max_iters}", flush=True)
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
        trainers.optimizer_step(optimizer, barrier=False)
        trainers.update_teacher_ema(model, ema, args.ema_decay)
        buffer.append((step, lr, torch.stack((parts["loss"].detach().float(),
                                              parts["main_loss"].detach().float(), grad_norm.float()))))
        trainers.mark_step()
        save_step = step % args.val_interval == 0 or step == args.max_iters
        if save_step or step % args.log_interval == 0 or step == start + 1:
            values = torch.stack([b[2] for b in buffer]).cpu().numpy()
            steps = [b[0] for b in buffer]
            if not np.isfinite(values).all():
                raise FloatingPointError(f"Non-finite loss or gradient norm near step {steps[-1]}; no checkpoint written")
            rows = [dict(iter=s, lr=l, loss=float(v[0]), main_loss=float(v[1]), grad_norm=float(v[2]))
                    for (s, l, _), v in zip(buffer, values)]
            trainers.append_jsonl(out / "train_log.jsonl", rows)
            last = rows[-1]
            print(f"iter={last['iter']}/{args.max_iters} loss={last['loss']:.6f} lr={last['lr']:.6g} "
                  f"grad_norm={last['grad_norm']:.4f}", flush=True)
            buffer = []
        if save_step:
            common = dict(iter=step, config=config)
            if step == args.max_iters:
                trainers.save_checkpoint(dict(common, state_dict=ema.state_dict(), selected_model="ema_last_step",
                                              aux_state_dict=model.state_dict(), aux_model="raw_last_step"),
                                         out / "final_model.pth")
            trainers.save_checkpoint(dict(common, model_state_dict=model.state_dict(), ema_state_dict=ema.state_dict(),
                                          optimizer=optimizer.state_dict(), rng=trainers.rng_state(device)),
                                     out / "latest_model.pth")
    del model, ema, optimizer


# --------------------------------------------------------------------------- main
def main(argv=None):
    args = trainers.finalize_args(parse_args(argv))
    check_args(args)
    roots = {d: Path(getattr(args, f"{d.lower()}_root")) for d in ("CA", "CT", "NY")}
    needed = sorted({"CA", args.target_domain, *args.eval_domains}, key=DOMAIN_INDEX.get)
    for d in needed:
        verify_processed(roots[d], d)
    signatures = {d: data_signature(roots[d]) for d in needed}
    root = roots[args.target_domain]

    chips, subset_info = target_label_subset(root, args.target_domain, args.seed, args.label_budget,
                                             args.label_sampling)
    record_label_subset(args.label_file, args.target_domain, signatures[args.target_domain], args.label_sampling,
                        args.seed, args.label_budget, chips, subset_info)
    records = label_records(root, chips)
    state, source_info = load_source(args, signatures["CA"], signatures)

    out = Path(args.work_dir) / f"seed_{args.seed}" / args.mode
    out.mkdir(parents=True, exist_ok=True)
    finished = (out / "final_model.pth").is_file()
    latest = out / "latest_model.pth"
    if args.resume and (Path(args.resume).resolve() != latest.resolve() or not latest.is_file()):
        raise ValueError(f"--resume must be this run's latest checkpoint: {latest}")
    if not finished and latest.exists() and not args.resume:
        raise FileExistsError(f"Interrupted run in {out}; rerun with --resume {latest}")

    optimizer_config = sgd_config(args)
    config = trainers.base_config(
        args, experiment="G", method="target_label_finetune", split_hash=source_info["source_split_sha256"],
        optimizer_config=optimizer_config, scheduler_cfg=scheduler_config(args), mean_teacher=False,
        extra=dict(protocol=3, selection=dict(main="ema_last_step", aux="raw_last_step"),
                   label_chips=chips, label_subset=subset_info, train_labeled=len(records),
                   target_data_signature={args.target_domain: signatures[args.target_domain]},
                   labeled_stream_seed=args.seed + STREAM_OFFSET[args.target_domain],
                   test_access="none during training; evaluated once after the last step",
                   **source_info))
    for key in NOT_IN_CONFIG:
        config.pop(key, None)

    device = trainers.get_device(args.device)
    store = ImageStore(args.cache_dir)
    if finished:
        saved = trainers.load_checkpoint(out / "final_model.pth")["config"]
        if trainers.fingerprint(saved) != trainers.fingerprint(config):
            diff = sorted(k for k in set(saved) | set(config)
                          if trainers.fingerprint(saved).get(k) != trainers.fingerprint(config).get(k))
            raise ValueError(f"{out} was trained with different settings {diff[:8]}; use a new FT_ROOT")
        print(f"[G] training already finished: {out}", flush=True)
    else:
        train(args, out, config, root, records, state, device, store)

    done = []
    if not args.skip_eval:
        evaluate(args, out, roots, signatures, device, store)
        done = args.eval_domains
    previous = read_json(out / "metrics_summary.json") if (out / "metrics_summary.json").is_file() else {}
    evaluated = sorted(set(previous.get("evaluated_domains", [])) | set(done), key=DOMAIN_INDEX.get)
    results = {d: read_json(out / "metrics" / f"{d}.json")["metrics"] for d in evaluated
               if (out / "metrics" / f"{d}.json").is_file()}
    summary = dict(experiment="G", protocol=3, seed=args.seed, mode=args.mode, source=args.source,
                   target_domain=args.target_domain, label_budget=args.label_budget,
                   label_sampling=args.label_sampling, label_chips=chips, final_iter=args.max_iters,
                   selection="ema_last_step", evaluated_domains=evaluated,
                   test_pv_iou={d: m["pv_iou"] for d, m in results.items()}, config=config)
    (out / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[G] done: {out}", flush=True)
    return summary


if __name__ == "__main__":
    main()
