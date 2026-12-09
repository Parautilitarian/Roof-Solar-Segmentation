"""v3.1 B-BN (protocol 2 reference): B's selected Teacher with no gradient update; only the BN
running statistics are re-estimated (cumulative average) on CT and NY adapt images.

Two domains alternate 1:1, --bn_batches_per_domain batches each (batch 4, uniform random 512
crops, no labels). Separates the part of F's gain that comes from normalization statistics.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from common import trainers
from common.datasets_and_eval import EvalImageDataset, ImageCropDataset, evaluate_segmentation
from common.image_store import ImageStore
from common.protocol_v3 import (adaptation_paths, add_data_args, data_signature, split_records,
                                verify_processed)
from common.sampling import domain_draws_before, domain_for_step
from common.v2_training import TRAINING_SPEC, add_v2_model_args
from common.xla_compat import get_device, mark_step, save_checkpoint


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_data_args(p)
    p.add_argument("--init_checkpoint", required=True, help="Experiment B best_model.pth (same seed)")
    p.add_argument("--split_json", default=None)
    p.add_argument("--label_ratio", type=float, default=0.2)
    p.add_argument("--work_dir", required=True)
    p.add_argument("--device", choices=["tpu", "cpu", "cuda"], default="tpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--img_size", type=int, default=512)
    p.add_argument("--base_channels", type=int, default=64)
    p.add_argument("--bn_batches_per_domain", type=int, default=200)
    p.add_argument("--target_domains", default="CT,NY", choices=["CT,NY", "CT", "NY"])
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--eval_workers", type=int, default=2)
    p.add_argument("--cache_dir", default=None)
    p.add_argument("--tile_batch", type=int, default=8)
    p.add_argument("--log_interval", type=int, default=20, help="Accepted for a uniform command line; unused")
    p.add_argument("--smoke_test", action="store_true", help="2 batches per domain")
    add_v2_model_args(p)
    return p.parse_args(argv)


def bn_modules(model):
    return [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


def main(argv=None):
    args = parse_args(argv)
    args.mode = "smoke" if args.smoke_test else "formal"
    if args.smoke_test:
        args.bn_batches_per_domain = 2
    args.init_checkpoint = str(Path(args.init_checkpoint).resolve())
    out = Path(args.work_dir) / f"seed_{args.seed}" / args.mode
    out.mkdir(parents=True, exist_ok=True)
    if (out / "final_model.pth").exists():
        raise FileExistsError(f"Existing B-BN result: {out}")
    verify_processed(args.ca_root, "CA")
    split_path = trainers.split_path_of(args)
    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
    state, init_hash, _ = trainers.load_source_b(args, split_hash)
    domains = args.target_domains.split(",")
    roots = {"CT": args.ct_root, "NY": args.ny_root}
    store = ImageStore(args.cache_dir)
    datasets = [ImageCropDataset(adaptation_paths(roots[d], d), args.img_size, store) for d in domains]
    trainers.seed_everything(args.seed)
    device = get_device(args.device)
    torch.manual_seed(args.seed)
    model = trainers.build_model(args)
    model.load_state_dict(state, strict=True)
    model = model.to(device)
    bns = bn_modules(model)
    if not bns:
        raise ValueError("B-BN needs BatchNorm layers (norm_type BN)")
    original_momentum = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = 1.0  # constant (no XLA recompilation); running stats = current batch stats
    sums = [(torch.zeros_like(m.running_mean), torch.zeros_like(m.running_var)) for m in bns]
    model.eval()
    for m in bns:
        m.train()
    k = len(domains)
    workers = args.num_workers if k == 1 else (max(1, args.num_workers // k) if args.num_workers else 0)
    iters = {d: iter(trainers.stream_loader(ds, args.batch_size, args.seed + 6000 + 1000 * i,
                                            domain_draws_before(0, i, k) * args.batch_size, workers))
             for i, (d, ds) in enumerate(zip(domains, datasets))}
    total = args.bn_batches_per_domain * k
    with torch.no_grad():
        for step in range(1, total + 1):
            model(next(iters[domain_for_step(step, domains)])["image"].to(device))
            for (sum_mean, sum_var), m in zip(sums, bns):
                sum_mean.add_(m.running_mean)
                sum_var.add_(m.running_var)
            mark_step()
        for (sum_mean, sum_var), m, momentum in zip(sums, bns, original_momentum):
            m.running_mean.copy_(sum_mean / total)  # cumulative average of per-batch statistics
            m.running_var.copy_(sum_var / total)
            m.momentum = momentum
        mark_step()
    model.eval()
    val = trainers.eval_loader(EvalImageDataset(args.ca_root, split_records(args.ca_root, "val"), store), args.eval_workers)
    ca_val = evaluate_segmentation(model, val, device, args.img_size, args.tile_batch)
    config = dict(vars(args), experiment="B_BN", method="bn_statistics_reestimation", protocol=2,
                  training_spec=TRAINING_SPEC, data_signature=data_signature(args.ca_root),
                  target_data_signature={d: data_signature(roots[d]) for d in domains},
                  split_sha256=split_hash, init_checkpoint_sha256=init_hash,
                  bn_update="cumulative average over all batches, no gradient, other layers in eval mode",
                  target_sampling=f"{'/'.join(domains)} alternating 1:1, {args.bn_batches_per_domain} batches each",
                  selection=dict(main="bn_adapted"))
    save_checkpoint(dict(state_dict=model.state_dict(), selected_model="bn_adapted", config=config,
                         val_metrics=ca_val), out / "final_model.pth")
    (out / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    summary = dict(experiment="B_BN", seed=args.seed, mode=args.mode, config=config, ca_val_metrics=ca_val,
                   target_status="Adapt images only; test sets evaluated by evaluate_final.py")
    (out / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Finished B_BN: {out}; CA val pv_iou={ca_val['pv_iou']:.4f}", flush=True)
    return summary


if __name__ == "__main__":
    main()
