"""Can the U-Net learn PV at all? A minimal training check outside the experiment loop.

Takes 4 CA train images with the most PV pixels, cuts one PV-centred crop from each (--crop, default
256), and trains a fresh UNetV2 on these 4 crops for --steps steps with plain SGD, once per device and
momentum. Every 10 steps it prints the training loss, the mean PV probability on PV pixels, the share
of PV pixels predicted as PV (eval mode), false PV on background, and how far a backbone weight has
moved from its initial value.

A working pipeline overfits these crops within a few dozen steps (PV pixels predicted -> near 100%).
  CPU learns, XLA does not  -> problem in the TPU path
  neither learns            -> problem in the model or loss
  both learn                -> model and optimizer work; look at the training regime (lr, momentum,
                               class balance, schedule) of the experiment scripts
No experiment file, checkpoint or test data is touched. Example:
  python diagnose_learning.py --devices cpu xla --momenta 0.9 0.0
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.datasets_and_eval import to_tensor  # noqa: E402
from common.image_store import ImageStore, pv_coordinates  # noqa: E402
from common.protocol_v3 import DEFAULT_DATA, load_metadata, split_rows  # noqa: E402
from common.sampling import centered_origin, crop_with_padding, pv_center  # noqa: E402
from common.v2_training import UNetV2  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ca_root", default=str(DEFAULT_DATA / "CA"))
    p.add_argument("--cache_dir", default=os.environ.get("CACHE_DIR") or None)
    p.add_argument("--devices", nargs="+", choices=["cpu", "xla", "cuda"], default=["cpu", "xla"])
    p.add_argument("--momenta", nargs="+", type=float, default=[0.9, 0.0])
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--loss_type", choices=["ce", "ce_dice"], default="ce")
    p.add_argument("--norm_type", choices=["BN", "GN"], default="BN")
    p.add_argument("--probe", default=None, metavar="CHECKPOINT",
                   help="CPU only: load a run's checkpoint (latest_model.pth, best_model.pth or final_model.pth) "
                        "and report PV probabilities on PV-centred crops of CA train and CA val")
    p.add_argument("--probe_images", type=int, default=4)
    p.add_argument("--check_bn", action="store_true",
                   help="Only compare StableBatchNorm2d with torch.nn.BatchNorm2d on CPU (train, running stats, eval)")
    p.add_argument("--inspect", action="store_true",
                   help="Also locate NaN in eval-mode predictions: initial eval, BN buffers, CPU eval of the "
                        "trained weights, first layer with NaN output, train-mode forward")
    return p.parse_args(argv)


def load_crops(root, size, cache_dir, split="train", count=4):
    root = Path(root)
    meta = load_metadata(root)
    rows = [r for r in split_rows(root) if r["split"] == split]
    rows = sorted(rows, key=lambda r: -int(meta[r["chip"]]["fg_pixels"]))[:count]
    store = ImageStore(cache_dir)
    images, masks = [], []
    for r in rows:
        image = np.asarray(store.image(root / r["image"]))
        mask = np.asarray(store.mask(root / r["mask"]))
        cy, cx = pv_center(pv_coordinates(mask))
        y0, x0 = centered_origin(mask.shape[0], mask.shape[1], size, cy, cx)
        images.append(to_tensor(crop_with_padding(image, y0, x0, size, 0)))
        masks.append(torch.from_numpy(crop_with_padding(mask, y0, x0, size, 255).astype(np.int64)))
        print(f"crop from {r['chip']} at y={y0} x={x0}", flush=True)
    return torch.stack(images), torch.stack(masks)


def summarize(prob, y):
    pv, bg = y == 1, y == 0
    nan = int(torch.isnan(prob).sum())
    return (f"NaN probabilities {nan}/{prob.numel()} | PV pixels predicted {float((prob[pv] >= .5).float().mean()):.1%} | "
            f"background predicted PV {float((prob[bg] >= .5).float().mean()):.2%}")


def eval_probs(model, xd, xm):
    model.eval()
    with torch.no_grad():
        prob = model(xd).softmax(1)[:, 1]
        if xm is not None:
            xm.mark_step()
    return prob.float().cpu()


def inspect(model, x, y, xd, xm, args):
    """Where do eval-mode NaN come from? Runs after training (state is left modified)."""
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    bad, var_min = [], []
    for k, v in state.items():
        if not v.is_floating_point():
            continue
        n_nan, n_inf = int(torch.isnan(v).sum()), int(torch.isinf(v).sum())
        n_neg = int((v < 0).sum()) if k.endswith("running_var") else 0
        if k.endswith("running_var"):
            var_min.append(float(v.min()))
        if n_nan or n_inf or n_neg:
            bad.append(f"{k}: NaN {n_nan}, Inf {n_inf}, negative {n_neg}")
    print(f"[inspect] tensors with NaN/Inf or negative running_var: {len(bad)}; smallest running_var "
          f"{min(var_min) if var_min else None}", flush=True)
    for line in bad[:12]:
        print("   ", line, flush=True)
    cpu_model = UNetV2(base_channels=64, norm_type=args.norm_type, loss_type=args.loss_type)
    cpu_model.load_state_dict(state, strict=True)
    print("[inspect] CPU eval of the trained weights:", summarize(eval_probs(cpu_model, x, None), y), flush=True)
    outputs = []
    hooks = [m.register_forward_hook(lambda mod, inp, out, name=name: outputs.append((name, out)))
             for name, m in model.named_modules() if len(list(m.children())) == 0]
    model.eval()
    with torch.no_grad():
        model(xd)
    for h in hooks:
        h.remove()
    if xm is not None:
        xm.mark_step()
    first = None
    for name, out in outputs:
        if torch.is_tensor(out) and out.is_floating_point() and bool(torch.isnan(out).any().cpu()):
            first = name
            break
    print(f"[inspect] first layer with NaN output in eval mode on this device: {first}", flush=True)
    model.train()
    with torch.no_grad():
        prob = model(xd).softmax(1)[:, 1]
        if xm is not None:
            xm.mark_step()
    print("[inspect] train-mode forward (batch statistics):", summarize(prob.float().cpu(), y), flush=True)


def run(device_name, momentum, x, y, args):
    xm = None
    if device_name == "xla":
        import torch_xla.core.xla_model as xm
        device = xm.xla_device()
    else:
        device = torch.device(device_name)
    torch.manual_seed(0)
    model = UNetV2(base_channels=64, norm_type=args.norm_type, loss_type=args.loss_type).to(device)
    backbone = [p for n, p in model.named_parameters() if "backbone" in n and p.ndim == 4]
    watched = backbone[len(backbone) // 2]
    w0 = watched.detach().cpu().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=momentum, weight_decay=1e-4)
    xd, yd = x.to(device), y.to(device)
    pv, bg = y == 1, (y == 0)
    if args.inspect:
        print(f"[{device_name} momentum={momentum}] before training, eval mode:",
              summarize(eval_probs(model, xd, xm), y), flush=True)
    started = time.time()
    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = model.compute_loss(xd, yd)["main_loss"]
        loss.backward()
        optimizer.step()
        if xm is not None:
            xm.mark_step()
        if step == 1 or step % 10 == 0:
            model.eval()
            with torch.no_grad():
                prob = model(xd).softmax(1)[:, 1]
                if xm is not None:
                    xm.mark_step()
                prob = prob.float().cpu()
            drift = float((watched.detach().cpu() - w0).norm() / w0.norm())
            print(f"[{device_name} momentum={momentum}] step {step:3d}: loss {float(loss.detach().cpu()):.4f} | "
                  f"mean PV prob on PV pixels {float(prob[pv].mean()):.3f} | PV pixels predicted "
                  f"{float((prob[pv] >= .5).float().mean()):.1%} | background predicted PV "
                  f"{float((prob[bg] >= .5).float().mean()):.2%} | backbone weight moved {drift:.2e} | "
                  f"{time.time() - started:.0f} s", flush=True)
    if args.inspect:
        inspect(model, x, y, xd, xm, args)


def auc(scores_pos, scores_neg, max_neg=200000, seed=0):
    """Probability that a random PV pixel scores above a random background pixel (ties count half)."""
    rng = np.random.default_rng(seed)
    neg = scores_neg if len(scores_neg) <= max_neg else rng.choice(scores_neg, max_neg, replace=False)
    scores = np.concatenate([scores_pos, neg])
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores) + 1)
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    sums = np.bincount(inverse, weights=ranks)
    ranks = (sums / counts)[inverse]
    n_pos, n_neg = len(scores_pos), len(neg)
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def probe(args):
    """How far is a trained checkpoint from predicting PV? CPU only; reads CA train/val crops."""
    from common.v2_training import build_eval_unet_from_config
    ckpt = torch.load(args.probe, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    keys = [k for k in ("state_dict", "ema_state_dict", "teacher_state_dict", "model_state_dict",
                        "student_state_dict", "aux_state_dict") if k in ckpt]
    print(f"checkpoint {args.probe}: iter {ckpt.get('iter')}, experiment {cfg.get('experiment')}, "
          f"spec {cfg.get('training_spec')}, weights {keys}", flush=True)
    for split in ("train", "val"):
        x, y = load_crops(args.ca_root, 512, args.cache_dir, split, args.probe_images)
        pv, bg = (y == 1).numpy(), (y == 0).numpy()
        print(f"CA {split}: PV share in these crops {pv.mean():.1%}", flush=True)
        for key in keys:
            model = build_eval_unet_from_config(cfg, cfg["base_channels"])
            model.load_state_dict(ckpt[key], strict=True)
            model.eval()
            with torch.no_grad():
                prob = model(x).softmax(1)[:, 1].numpy()
            p_pv, p_bg = prob[pv], prob[bg]
            print(f"  [{split} {key}] NaN {int(np.isnan(prob).sum())} | PV pixels: median prob "
                  f"{np.median(p_pv):.3f}, 90th pct {np.percentile(p_pv, 90):.3f}, max {p_pv.max():.3f}, "
                  f">=0.5 {np.mean(p_pv >= .5):.1%}, >=0.2 {np.mean(p_pv >= .2):.1%} | background: 99.9th pct "
                  f"{np.percentile(p_bg, 99.9):.3f}, >=0.5 {np.mean(p_bg >= .5):.3%} | AUC {auc(p_pv, p_bg):.3f}",
                  flush=True)


def check_bn():
    """StableBatchNorm2d must reproduce nn.BatchNorm2d (CPU float32) for every momentum rule."""
    from torch import nn
    from common.v2_training import StableBatchNorm2d
    worst = 0.0
    for momentum in (0.1, 1.0, None):
        torch.manual_seed(0)
        ref = nn.BatchNorm2d(8, momentum=momentum)
        with torch.no_grad():
            ref.weight.uniform_(0.5, 1.5)
            ref.bias.uniform_(-1.0, 1.0)
        new = StableBatchNorm2d(8, momentum=momentum)
        new.load_state_dict(ref.state_dict())
        for _ in range(3):
            x = torch.randn(4, 8, 16, 16) * 30 + 50
            ref.train(); new.train()
            out = float((ref(x) - new(x)).abs().max())
            worst = max(worst, out)
        stats = max(float((ref.running_mean - new.running_mean).abs().max()),
                    float((ref.running_var - new.running_var).abs().max() / ref.running_var.abs().max()))
        ref.eval(); new.eval()
        x = torch.randn(4, 8, 16, 16) * 30 + 50
        ev = float((ref(x) - new(x)).abs().max())
        same_count = int(ref.num_batches_tracked) == int(new.num_batches_tracked)
        print(f"momentum={momentum}: train output diff {out:.2e}, running stats diff {stats:.2e}, "
              f"eval output diff {ev:.2e}, batch counter equal {same_count}", flush=True)
        worst = max(worst, stats, ev)
    print("StableBatchNorm2d matches nn.BatchNorm2d" if worst < 1e-3 else f"MISMATCH (worst {worst:.2e})", flush=True)


def main(argv=None):
    args = parse_args(argv)
    if args.check_bn:
        check_bn()
        return
    if args.probe:
        probe(args)
        return
    if "xla" in args.devices:
        # Register the XLA device before the first backward: the autograd engine sizes its per-device
        # queues once, so a CPU backward before importing torch_xla breaks later XLA backwards.
        import torch_xla.core.xla_model  # noqa: F401
    x, y = load_crops(args.ca_root, args.crop, args.cache_dir)
    share = float((y == 1).float().mean())
    base = -(share * np.log(max(share, 1e-12)) + (1 - share) * np.log(max(1 - share, 1e-12)))
    print(f"PV share in the 4 crops: {share:.1%}; loss of a constant predictor: {base:.4f}", flush=True)
    for device_name in args.devices:
        for momentum in args.momenta:
            run(device_name, momentum, x, y, args)


if __name__ == "__main__":
    main()
