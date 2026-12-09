"""v3.2 model, optimizer and schedule helpers (historical v2 names kept).
Defaults: SGD lr=0.001, momentum=0, no warmup, CE, no gradient clipping.
Optional ablations must be fixed using CA val and shared across comparisons.
"""
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn

from common.unet_model import UNetWithFCNHead, model_config
from common.v2_schedules import (  # noqa: F401  (re-exported for experiment scripts)
    POLY_POWER,
    PseudoLabelMonitor,
    lr_at,
    parse_class_weights,
    unsup_weight_at,
)

# v3.2: BatchNorm layers use StableBatchNorm2d (see below); v3.1 TPU checkpoints have corrupted
# running variances and must not be mixed with v3.2 runs.
TRAINING_SPEC = "v3.2-ca-ct-ny"
AUX_WEIGHT = 0.4
IGNORE_INDEX = 255


class StableBatchNorm2d(nn.BatchNorm2d):
    """BatchNorm2d with float32 two-pass batch statistics.

    On the course TPU (torch_xla 2.6) the native BatchNorm produced negative running variances
    (e.g. -1.58 after 20 steps); eval mode then takes the square root of a negative number and
    every prediction becomes NaN. Here the batch variance is the mean of squared deviations from
    the batch mean, which cannot be negative. The arithmetic is the PyTorch definition (biased
    variance to normalize, unbiased variance for the running estimate, same momentum rule), and the
    parameter and buffer names are unchanged, so checkpoints and B-BN work as before.
    """

    def forward(self, x):
        if x.dim() != 4:
            raise ValueError(f"StableBatchNorm2d expects NCHW input, got {tuple(x.shape)}")
        shape = (1, -1, 1, 1)
        use_batch = self.training or not self.track_running_stats
        if use_batch:
            xf = x.float()
            mean = xf.mean(dim=(0, 2, 3))
            var = (xf - mean.view(shape)).pow(2).mean(dim=(0, 2, 3))
            if self.training and self.track_running_stats:
                n = x.numel() // x.shape[1]
                with torch.no_grad():
                    self.num_batches_tracked.add_(1)
                    if self.momentum is None:
                        momentum = 1.0 / self.num_batches_tracked.to(torch.float32)
                    else:
                        momentum = self.momentum
                    unbiased = var.detach() * (n / max(n - 1, 1))
                    self.running_mean.mul_(1 - momentum).add_(mean.detach() * momentum)
                    self.running_var.mul_(1 - momentum).add_(unbiased * momentum)
        else:
            mean, var = self.running_mean.float(), self.running_var.float()
        y = (x.float() - mean.view(shape)) * torch.rsqrt(var.view(shape) + self.eps)
        if self.affine:
            y = y * self.weight.view(shape) + self.bias.view(shape)
        return y.to(x.dtype)


def use_stable_batchnorm(module):
    """Replace every plain nn.BatchNorm2d inside module by StableBatchNorm2d (state copied)."""
    for name, child in module.named_children():
        if type(child) is nn.BatchNorm2d:
            stable = StableBatchNorm2d(child.num_features, eps=child.eps, momentum=child.momentum,
                                       affine=child.affine, track_running_stats=child.track_running_stats)
            stable.load_state_dict(child.state_dict(), strict=True)
            stable.train(child.training)
            if child.affine:
                stable.weight.requires_grad_(child.weight.requires_grad)
                stable.bias.requires_grad_(child.bias.requires_grad)
            setattr(module, name, stable)
        else:
            use_stable_batchnorm(child)
    return module


# --------------------------------------------------------------------------- CLI
def add_v2_optim_args(p, *, warmup_iters=0):
    g = p.add_argument_group("optimizer")
    g.add_argument("--momentum", type=float, default=0.0, help="SGD momentum (v1 used 0.0)")
    g.add_argument("--weight_decay", type=float, default=1e-4, help="SGD weight decay")
    g.add_argument("--nesterov", action="store_true", help="Use Nesterov momentum")
    g.add_argument("--warmup_iters", type=int, default=warmup_iters,
                   help="Linear warmup steps before polynomial decay (0 = v1 schedule)")
    g.add_argument("--warmup_start_factor", type=float, default=0.1,
                   help="Warmup starts at lr * this factor")
    g.add_argument("--grad_clip_norm", type=float, default=0.0,
                   help="Clip total gradient L2 norm to this value; <=0 disables clipping (norm is still logged)")


def add_v2_model_args(p):
    g = p.add_argument_group("model and loss")
    g.add_argument("--norm_type", choices=("BN", "GN"), default="BN",
                   help="BN (v1) or GroupNorm; must be identical across all compared groups")
    g.add_argument("--gn_groups", type=int, default=32, help="GroupNorm groups when --norm_type GN")
    g.add_argument("--loss_type", choices=("ce", "ce_dice"), default="ce",
                   help="Supervised loss per head: ce (v1) or ce + dice_weight * soft Dice (pv class)")
    g.add_argument("--dice_weight", type=float, default=1.0, help="Weight of the soft Dice term")
    g.add_argument("--ce_class_weights", default=None,
                   help="Optional CE class weights 'background,pv', e.g. '1,2'")


def add_v2_mean_teacher_args(p, *, unsup_start_iter):
    g = p.add_argument_group("Mean Teacher")
    g.add_argument("--conf_thresh_pv", type=float, default=0.95,
                   help="Pseudo-label confidence threshold for pv pixels; --conf_thresh applies to "
                        "background. Set both equal to recover the v1 single threshold.")
    g.add_argument("--unsup_start_iter", type=int, default=unsup_start_iter,
                   help="Supervised-only steps before the unsupervised loss starts its linear ramp-up")
    g.add_argument("--pseudo_alert_min_ratio", type=float, default=1e-4,
                   help="Warn when the pv share of valid pseudo-labels stays below this value "
                        "(CA train PV share is about 7.7e-4, so the default 1e-4 flags a near-zero share)")
    g.add_argument("--pseudo_alert_patience", type=int, default=500,
                   help="Consecutive steps (with lambda_u>0) before the background-only warning fires")


def add_tuning_arg(p):
    p.add_argument("--tuning_run", action="store_true",
                   help="CA-val-only hyperparameter search run: never opens target test data; "
                        "outputs go to <work_dir>/seed_<seed>/tuning")


def apply_diagnostic_overrides(args):
    """Keep smoke/overfit runs short but still exercise every v2 code path."""
    if getattr(args, "overfit_test", False):
        # Overfit subsets hold 4 images (F: --overfit_count); keep at least one full batch.
        args.batch_size = min(args.batch_size, 4)
    if getattr(args, "smoke_test", False) or getattr(args, "overfit_test", False):
        args.warmup_iters = min(args.warmup_iters, max(1, args.max_iters // 10))
        if hasattr(args, "unsup_start_iter"):
            args.unsup_start_iter = 0
        if hasattr(args, "pseudo_alert_patience"):
            args.pseudo_alert_patience = max(1, min(args.pseudo_alert_patience, args.max_iters // 2))


def validate_v2_args(args, *, mean_teacher=False):
    if not 0.0 <= args.momentum < 1.0:
        raise ValueError(f"--momentum must be in [0, 1), got {args.momentum}")
    if args.nesterov and args.momentum <= 0.0:
        raise ValueError("--nesterov requires --momentum > 0")
    if args.weight_decay < 0:
        raise ValueError("--weight_decay must be >= 0")
    if args.warmup_iters < 0:
        raise ValueError("--warmup_iters must be >= 0")
    if args.warmup_iters >= args.max_iters:
        new = args.max_iters // 10
        print(f"[v2] --warmup_iters={args.warmup_iters} >= --max_iters={args.max_iters}; "
              f"using warmup_iters={new} for this run (recorded in run_config.json)", flush=True)
        args.warmup_iters = new
    if not 0.0 < args.warmup_start_factor <= 1.0:
        raise ValueError("--warmup_start_factor must be in (0, 1]")
    if args.dice_weight < 0:
        raise ValueError("--dice_weight must be >= 0")
    parse_class_weights(args.ce_class_weights)
    if args.norm_type == "GN" and (args.gn_groups < 1 or args.base_channels % args.gn_groups):
        raise ValueError(f"--base_channels={args.base_channels} must be divisible by --gn_groups={args.gn_groups}")
    if mean_teacher:
        for name in ("conf_thresh", "conf_thresh_pv"):
            value = getattr(args, name)
            if not 0.5 <= value <= 1.0:
                raise ValueError(f"--{name} must be in [0.5, 1.0] for 2-class softmax, got {value}")
        if args.unsup_start_iter < 0 or args.unsup_start_iter >= args.max_iters:
            raise ValueError(f"--unsup_start_iter must be in [0, max_iters), got {args.unsup_start_iter}")
        if args.rampup_iters < 0:
            raise ValueError("--rampup_iters must be >= 0")
        if not 0.0 <= args.ema_decay < 1.0:
            raise ValueError(f"--ema_decay must be in [0, 1), got {args.ema_decay}")


# --------------------------------------------------------------------------- configs
def architecture_name(norm_type="BN", gn_groups=32, suffix=""):
    norm = "bn" if norm_type == "BN" else f"gn{gn_groups}"
    return f"mmseg_1.2.2_unet_fcn_{norm}_aux0.4{suffix}"


def encoder_architecture_name(norm_type="BN", gn_groups=32):
    base = "mmseg_1.2.2_unet_encoder_simclr"
    return base if norm_type == "BN" else f"{base}_gn{gn_groups}"


def norm_of(cfg):
    """(norm_type, gn_groups) recorded in a run/pretrain config; v1 configs are BN."""
    cfg = cfg or {}
    return cfg.get("norm_type", "BN"), cfg.get("gn_groups", 32)


def sgd_config(args, *, lr=None, momentum=None, weight_decay=None, nesterov=None):
    return dict(
        name="SGD",
        lr=float(args.lr if lr is None else lr),
        momentum=float(args.momentum if momentum is None else momentum),
        dampening=0.0,
        weight_decay=float(args.weight_decay if weight_decay is None else weight_decay),
        nesterov=bool(args.nesterov if nesterov is None else nesterov),
        foreach=False,
    )


def build_sgd(parameters, optimizer_config):
    return torch.optim.SGD(parameters, **{k: v for k, v in optimizer_config.items() if k != "name"})


def scheduler_config(args, *, warmup_iters=None, warmup_start_factor=None, reset_stage_step=False, max_iters=None):
    cfg = dict(
        max_iters=int(args.max_iters if max_iters is None else max_iters),
        name="polynomial",
        power=POLY_POWER,
        warmup_iters=int(args.warmup_iters if warmup_iters is None else warmup_iters),
        warmup_start_factor=float(args.warmup_start_factor if warmup_start_factor is None else warmup_start_factor),
        warmup_type="linear",
        per_step=True,
    )
    if reset_stage_step:
        cfg["reset_stage_step"] = True
    return cfg


def loss_config(args):
    ce_dice = args.loss_type == "ce_dice"
    return dict(
        type=args.loss_type,
        dice_weight=float(args.dice_weight) if ce_dice else 0.0,
        dice="soft Dice on pv class, batch-level, ignore 255" if ce_dice else None,
        ce_class_weights=parse_class_weights(args.ce_class_weights),
        aux_weight=AUX_WEIGHT,
    )


def mean_teacher_config(args):
    return dict(
        conf_thresh_background=float(args.conf_thresh),
        conf_thresh_pv=float(args.conf_thresh_pv),
        unsup_weight=float(args.unsup_weight),
        unsup_start_iter=int(args.unsup_start_iter),
        rampup_iters=int(args.rampup_iters),
        rampup_type="linear_after_unsup_start",
        ema_decay=float(args.ema_decay),
    )


def v2_training_config(args, *, mean_teacher=False):
    cfg = dict(
        training_spec=TRAINING_SPEC,
        norm_type=args.norm_type,
        gn_groups=args.gn_groups if args.norm_type == "GN" else None,
        loss=loss_config(args),
        grad_clip_norm=float(args.grad_clip_norm) if args.grad_clip_norm > 0 else None,
    )
    if mean_teacher:
        cfg["mean_teacher"] = mean_teacher_config(args)
    return cfg


def require_v2_source(cfg, what):
    if (cfg or {}).get("training_spec") != TRAINING_SPEC:
        raise ValueError(
            f"{what} was not produced by the v2 training code (training_spec={(cfg or {}).get('training_spec')!r}). "
            f"v2 continuation/adaptation runs must start from a v2 ({TRAINING_SPEC}) checkpoint so that "
            "B, B-continued and F share one optimizer/loss/normalization protocol."
        )


# --------------------------------------------------------------------------- step helpers
def set_lr(optimizer, lr):
    for group in optimizer.param_groups:
        group["lr"] = lr


def lr_for_step(args, step, *, base_lr=None, max_iters=None, warmup_iters=None, warmup_start_factor=None):
    return lr_at(
        step,
        args.lr if base_lr is None else base_lr,
        args.max_iters if max_iters is None else max_iters,
        args.warmup_iters if warmup_iters is None else warmup_iters,
        args.warmup_start_factor if warmup_start_factor is None else warmup_start_factor,
    )


def grad_norm_and_clip(parameters, max_norm):
    """Total L2 gradient norm (tensor, no host sync); scales grads in place if max_norm > 0.

    Same arithmetic as torch.nn.utils.clip_grad_norm_, written with static-shape ops for XLA.
    """
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        raise RuntimeError("No gradients found; call backward() before grad_norm_and_clip()")
    total = torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(g.detach().float(), 2) for g in grads]), 2
    )
    if max_norm is not None and max_norm > 0:
        coef = torch.clamp(max_norm / (total + 1e-6), max=1.0)
        for g in grads:
            g.detach().mul_(coef.to(dtype=g.dtype))
    return total.detach()


def class_confidence_mask(max_probs, pseudo_targets, thr_background, thr_pv):
    """High-confidence selection with a separate threshold for pv pseudo-labels."""
    return torch.where(pseudo_targets == 1, max_probs >= thr_pv, max_probs >= thr_background)


def soft_dice_loss_pv(logits, masks, ignore_index=IGNORE_INDEX, eps=1.0):
    probs = F.softmax(logits.float(), dim=1)[:, 1]
    valid = (masks != ignore_index).float()
    target = (masks == 1).float()
    inter = (probs * target * valid).sum()
    denom = (probs * valid).sum() + (target * valid).sum()
    return 1.0 - (2.0 * inter + eps) / (denom + eps)


# --------------------------------------------------------------------------- model
def _model_config_v2(in_channels, num_classes, base_channels, dropout, norm_type, gn_groups, auxiliary):
    cfg = model_config(in_channels, num_classes, base_channels, dropout, "BN", auxiliary)
    if norm_type == "BN":
        return cfg
    if norm_type != "GN":
        raise ValueError(f"norm_type must be BN or GN, got {norm_type!r}")
    gn = dict(type="GN", num_groups=gn_groups, requires_grad=True)
    cfg["backbone"]["norm_cfg"] = deepcopy(gn)
    cfg["decode_head"]["norm_cfg"] = deepcopy(gn)
    if cfg.get("auxiliary_head") is not None:
        cfg["auxiliary_head"]["norm_cfg"] = deepcopy(gn)
    return cfg


class UNetV2(UNetWithFCNHead):
    """UNetWithFCNHead with optional GroupNorm and CE + Dice supervised loss.

    forward(), encode(), encoder, _pad() and load_encoder_weights() are inherited unchanged;
    parameter/buffer names match the v1 model for the same norm_type.
    """

    def __init__(self, in_channels=3, num_classes=2, base_channels=64, dropout=.1,
                 norm_type="BN", gn_groups=32, auxiliary=True,
                 loss_type="ce", dice_weight=1.0, ce_class_weights=None):
        nn.Module.__init__(self)
        try:
            import mmseg
            from mmseg.models import EncoderDecoder
            from mmengine.registry import init_default_scope
        except (ImportError, AssertionError, OSError) as exc:
            raise RuntimeError(
                "Cannot import native MMSegmentation. Run check_environment.py. "
                "Use mmsegmentation==1.2.2, mmengine>=0.5,<1, compiled mmcv>=2.0,<2.2."
            ) from exc
        if mmseg.__version__ != "1.2.2":
            raise RuntimeError(f"Expected mmsegmentation 1.2.2, got {mmseg.__version__}")
        if loss_type not in {"ce", "ce_dice"}:
            raise ValueError(f"loss_type must be ce or ce_dice, got {loss_type!r}")
        init_default_scope("mmseg")
        self.config = _model_config_v2(in_channels, num_classes, base_channels, dropout,
                                       norm_type, gn_groups, auxiliary)
        build = deepcopy(self.config)
        build.pop("type")
        self.segmentor = EncoderDecoder(**build)
        self.segmentor.init_weights()
        if norm_type == "BN":
            use_stable_batchnorm(self.segmentor)
        self.norm_type = norm_type
        self.gn_groups = gn_groups
        self.loss_type = loss_type
        self.dice_weight = float(dice_weight)
        self.ce_class_weights = list(ce_class_weights) if ce_class_weights else None

    def _head_loss(self, logits, masks):
        weight = None
        if self.ce_class_weights is not None:
            weight = torch.tensor(self.ce_class_weights, dtype=logits.dtype, device=logits.device)
        ce = F.cross_entropy(logits, masks, weight=weight, ignore_index=IGNORE_INDEX)
        if self.loss_type == "ce_dice" and self.dice_weight > 0:
            dice = soft_dice_loss_pv(logits, masks)
            return ce + self.dice_weight * dice, ce, dice
        return ce, ce, ce.new_zeros(())

    def compute_loss(self, images, masks):
        padded, (h, w) = self._pad(images)
        features = self.segmentor.extract_feat(padded)
        logits = self.segmentor.decode_head(features)[..., :h, :w]
        main, main_ce, main_dice = self._head_loss(logits, masks)
        aux = main.new_zeros(())
        if self.segmentor.with_auxiliary_head:
            aux_logits = self.segmentor.auxiliary_head(features)
            aux_logits = F.interpolate(aux_logits, size=padded.shape[-2:], mode="bilinear", align_corners=False)
            aux, _, _ = self._head_loss(aux_logits[..., :h, :w], masks)
        return dict(loss=main + AUX_WEIGHT * aux, main_loss=main, auxiliary_loss=aux,
                    main_ce=main_ce, main_dice=main_dice)


def build_unet_from_args(args):
    return UNetV2(
        base_channels=args.base_channels,
        norm_type=args.norm_type,
        gn_groups=args.gn_groups,
        loss_type=args.loss_type,
        dice_weight=args.dice_weight,
        ce_class_weights=parse_class_weights(args.ce_class_weights),
    )


def build_eval_unet_from_config(cfg, base_channels):
    """Inference-only model whose normalization matches a saved run config (v1 configs are BN)."""
    norm_type, gn_groups = norm_of(cfg)
    return UNetV2(base_channels=base_channels, norm_type=norm_type, gn_groups=gn_groups)


def check_same_norm(cfg, args, what):
    """Raise unless the saved config used the same normalization as the current run."""
    src_norm, src_groups = norm_of(cfg)
    same = src_norm == args.norm_type and (src_norm == "BN" or src_groups == args.gn_groups)
    if not same:
        raise ValueError(
            f"Normalization mismatch: {what} used norm_type={src_norm}"
            f"{'' if src_norm == 'BN' else f' (gn_groups={src_groups})'}, current run uses "
            f"--norm_type {args.norm_type}{'' if args.norm_type == 'BN' else f' --gn_groups {args.gn_groups}'}"
        )
