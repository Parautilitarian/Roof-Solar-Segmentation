"""v3.1 C: SimCLR pretraining of the native U-Net encoder on CA train images (L + U, no labels),
then supervised fine-tuning on CA L. Non-encoder parameters start from the same-seed A
initialization. Main model: EMA copy selected on CA val. No test data accessed.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import trainers
from common.datasets_and_eval import SimCLRViewsDataset
from common.image_store import ImageStore
from common.protocol_v3 import data_signature, read_semi_split_records, verify_processed
from common.simclr_init import load_simclr_encoder
from common.v2_training import (TRAINING_SPEC, architecture_name, build_sgd, encoder_architecture_name,
                                grad_norm_and_clip, lr_at, scheduler_config, set_lr, sgd_config)
from common.xla_compat import get_device, mark_step, optimizer_step, save_checkpoint


def parse_args(argv=None):
    p = trainers.build_parser(__doc__)
    p.add_argument("--simclr_iters", type=int, default=8000)
    p.add_argument("--simclr_lr", type=float, default=1e-2)
    p.add_argument("--simclr_momentum", type=float, default=0.9)
    p.add_argument("--simclr_warmup_iters", type=int, default=200)
    p.add_argument("--simclr_batch_size", type=int, default=None, help="Defaults to --batch_size")
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--proj_dim", type=int, default=128)
    p.add_argument("--pretrained_encoder", default=None, help="Existing simclr_encoder.pth: skip pretraining")
    p.add_argument("--stage", choices=["both", "pretrain_only", "finetune_only"], default="both")
    return p.parse_args(argv)


class SimCLRProjector(nn.Module):
    def __init__(self, in_dim, hidden_dim=256, proj_dim=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden_dim, bias=False), nn.LayerNorm(hidden_dim),
                                 nn.ReLU(inplace=True), nn.Linear(hidden_dim, proj_dim, bias=False))

    def forward(self, x):
        return self.net(x)


class SimCLRModule(nn.Module):
    """Native MMSeg U-Net encoder stages + projection head; no decoder is trained."""

    def __init__(self, unet_wrapper, proj_dim=128):
        super().__init__()
        self.encoder = unet_wrapper.segmentor.backbone.encoder
        base = unet_wrapper.config["backbone"]["base_channels"]
        self.projector = SimCLRProjector(base * (2 ** (len(self.encoder) - 1)), 256, proj_dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        x = F.pad(x, (0, (-w) % 16, 0, (-h) % 16))
        for stage in self.encoder:
            x = stage(x)
        return self.projector(F.adaptive_avg_pool2d(x, (1, 1)).flatten(1))


def compute_nt_xent_loss(z1, z2, temperature=0.5):
    n = z1.size(0)
    if n < 2:
        raise ValueError(f"SimCLR batch size must be at least 2, got {n}")
    reps = torch.cat([F.normalize(z1, dim=1), F.normalize(z2, dim=1)], dim=0)
    sim = torch.matmul(reps, reps.T) / temperature
    sim = sim.masked_fill(torch.eye(2 * n, dtype=torch.bool, device=z1.device), -1e9)
    targets = torch.cat([torch.arange(n, 2 * n, device=z1.device), torch.arange(0, n, device=z1.device)])
    return F.cross_entropy(sim, targets)


def run_pretrain(args, split_path, split_hash, out_dir, resume_path):
    root = Path(args.ca_root)
    pre = out_dir / "pretrain"
    pre.mkdir(parents=True, exist_ok=True)
    latest, encoder_path = pre / "latest_pretrain.pth", pre / "simclr_encoder.pth"
    if encoder_path.exists():
        raise FileExistsError(f"{encoder_path} exists; pass it with --pretrained_encoder")
    if resume_path is None and latest.exists():
        raise FileExistsError(f"Existing pretraining run; resume with --resume {latest}")
    labeled, unlabeled, _ = read_semi_split_records(root, split_path, args.seed, args.label_ratio)
    paths = sorted(root / r["image"] for r in labeled + unlabeled)
    batch_size = args.simclr_batch_size or args.batch_size
    if batch_size < 2:
        raise ValueError("SimCLR needs batch size >= 2")
    dataset = SimCLRViewsDataset(paths, args.img_size, ImageStore(args.cache_dir))
    if args.overfit_test:
        dataset = trainers.KeyedSubset(dataset, range(min(4, len(dataset))))
    if len(dataset) < batch_size:
        raise ValueError("Fewer pretraining images than the SimCLR batch size")
    trainers.seed_everything(args.seed)
    device = get_device(args.device)
    torch.manual_seed(args.seed)
    simclr = SimCLRModule(trainers.build_model(args), args.proj_dim).to(device)
    optimizer_config = sgd_config(args, lr=args.simclr_lr, momentum=args.simclr_momentum,
                                  nesterov=args.nesterov and args.simclr_momentum > 0)
    optimizer = build_sgd(simclr.parameters(), optimizer_config)
    config = dict(vars(args), experiment="C", stage="pretrain", data_signature=data_signature(root),
                  split_sha256=split_hash, train_images_count=len(paths),
                  architecture=encoder_architecture_name(args.norm_type, args.gn_groups),
                  optimizer_config=optimizer_config,
                  scheduler_config=scheduler_config(args, warmup_iters=args.simclr_warmup_iters, max_iters=args.simclr_iters),
                  training_spec=TRAINING_SPEC, simclr_batch_size_effective=batch_size,
                  negatives_per_sample=2 * batch_size - 2)
    start = 0
    if resume_path is not None:
        if Path(resume_path).resolve() != latest.resolve():
            raise ValueError(f"Pretraining resume must use {latest}")
        ckpt = trainers.load_checkpoint(resume_path)
        trainers.check_resume(ckpt, config)
        simclr.load_state_dict(ckpt["state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        start = int(ckpt["iter"])
        trainers.restore_rng(ckpt["rng"], device)
        trainers.truncate_jsonl(pre / "pretrain_history.jsonl", start)
    else:
        trainers.init_device_rng(args.seed, device)
    (pre / "pretrain_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    iterator = iter(trainers.stream_loader(dataset, batch_size, args.seed + 4000, start * batch_size, args.num_workers))
    print(f"[C pretrain] {len(paths)} CA train images; {args.simclr_iters} steps; start={start}", flush=True)
    buffer = []
    for step in range(start + 1, args.simclr_iters + 1):
        simclr.train()
        batch = next(iterator)
        lr = lr_at(step, args.simclr_lr, args.simclr_iters, args.simclr_warmup_iters, args.warmup_start_factor)
        set_lr(optimizer, lr)
        optimizer.zero_grad(set_to_none=True)
        loss = compute_nt_xent_loss(simclr(batch["view1"].to(device)), simclr(batch["view2"].to(device)),
                                    args.temperature)
        loss.backward()
        grad_norm = grad_norm_and_clip(list(simclr.parameters()), args.grad_clip_norm)
        optimizer_step(optimizer, barrier=False)
        buffer.append((step, lr, torch.stack((loss.detach().float(), grad_norm.float()))))
        mark_step()
        save_step = step % args.val_interval == 0 or step == args.simclr_iters
        if save_step or step % args.log_interval == 0 or step == start + 1:
            values = torch.stack([b[2] for b in buffer]).cpu().numpy()
            if not np.isfinite(values).all():
                raise FloatingPointError(f"Non-finite SimCLR loss/gradient near step {step}; nothing saved")
            rows = [dict(iter=s, lr=l, loss=float(v[0]), grad_norm=float(v[1])) for (s, l, _), v in zip(buffer, values)]
            trainers.append_jsonl(pre / "pretrain_history.jsonl", rows)
            print(f"[C pretrain] iter={step}/{args.simclr_iters} loss={rows[-1]['loss']:.6f} lr={lr:.6g}", flush=True)
            buffer = []
        if save_step:
            save_checkpoint(dict(iter=step, state_dict=simclr.state_dict(), optimizer=optimizer.state_dict(),
                                 config=config, rng=trainers.rng_state(device)), latest)
    save_checkpoint(dict(encoder_state_dict=simclr.encoder.state_dict(), config=config,
                         simclr_iters=args.simclr_iters, seed=args.seed), encoder_path)
    print(f"[C pretrain] encoder exported to {encoder_path}", flush=True)
    return encoder_path


def main(argv=None):
    args = trainers.finalize_args(parse_args(argv))
    if args.smoke_test:
        args.simclr_iters = 20
    elif args.overfit_test:
        args.simclr_iters = 50
    if args.smoke_test or args.overfit_test:
        args.simclr_warmup_iters = min(args.simclr_warmup_iters, max(1, args.simclr_iters // 10))
    if args.simclr_warmup_iters >= args.simclr_iters:
        args.simclr_warmup_iters = args.simclr_iters // 10
    if args.simclr_warmup_iters < 0 or not 0.0 <= args.simclr_momentum < 1.0:
        raise ValueError("Invalid SimCLR warmup or momentum")
    verify_processed(args.ca_root, "CA")
    split_path = trainers.split_path_of(args)
    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
    out_dir = Path(args.work_dir) / f"seed_{args.seed}" / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    resume = Path(args.resume).resolve() if args.resume else None
    pretrain_resume = resume if resume == (out_dir / "pretrain" / "latest_pretrain.pth").resolve() else None
    encoder = args.pretrained_encoder
    if args.stage in {"both", "pretrain_only"} and encoder is None:
        encoder = run_pretrain(args, split_path, split_hash, out_dir, pretrain_resume)
    if args.stage == "pretrain_only":
        return None
    if encoder is None:
        raise ValueError("Fine-tuning needs --pretrained_encoder or --stage both")
    args.pretrained_encoder = str(Path(encoder).resolve())
    args.resume = None if pretrain_resume is not None else args.resume
    enc_state, enc_hash, _ = load_simclr_encoder(args.pretrained_encoder, args, split_hash)
    labeled, _, _ = read_semi_split_records(args.ca_root, split_path, args.seed, args.label_ratio)

    def init():
        model = trainers.build_model(args)
        model.load_encoder_weights(enc_state)
        return model

    out = trainers.prepare_output(args, subdir="finetune")
    return trainers.run_supervised(
        args, experiment="C", method="supervised_ema_simclr_init", labeled_records=labeled, init_model=init,
        split_hash=split_hash, out=out,
        extra_config=dict(encoder_checkpoint_sha256=enc_hash,
                          architecture=architecture_name(args.norm_type, args.gn_groups, suffix="_simclr_init")))


if __name__ == "__main__":
    main()
