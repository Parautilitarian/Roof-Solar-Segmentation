"""Torch-free schedule helpers for the v2 training revision (2026-12-05).

Kept free of torch/mmseg imports so the arithmetic can be unit-tested anywhere.

v2 learning-rate schedule (per optimizer step, 1-based):
    poly(step)   = (1 - (step - 1) / max_iters) ** power
    warm(step)   = start + (1 - start) * step / warmup_iters   for step <= warmup_iters
                 = 1                                            afterwards
    lr(step)     = base_lr * warm(step) * poly(step)
With warmup_iters = 0 this reduces exactly to the v1 polynomial schedule.

v2 unsupervised-weight schedule for Mean Teacher:
    lambda_u(step) = 0                                              for step <= start_iter
                   = max_w * min(1, (step - start_iter) / rampup)  afterwards
With start_iter = 0 this reduces exactly to the v1 linear ramp-up.
"""

POLY_POWER = 0.9


def lr_at(step, base_lr, max_iters, warmup_iters=0, warmup_start_factor=0.1, power=POLY_POWER):
    if max_iters < 1:
        raise ValueError(f"max_iters must be >= 1, got {max_iters}")
    if not 1 <= step <= max_iters:
        raise ValueError(f"step must be in [1, {max_iters}], got {step}")
    if warmup_iters < 0:
        raise ValueError(f"warmup_iters must be >= 0, got {warmup_iters}")
    if not 0.0 < warmup_start_factor <= 1.0:
        raise ValueError(f"warmup_start_factor must be in (0, 1], got {warmup_start_factor}")
    poly = (1.0 - (step - 1) / max_iters) ** power
    if warmup_iters > 0 and step <= warmup_iters:
        warm = warmup_start_factor + (1.0 - warmup_start_factor) * (step / warmup_iters)
    else:
        warm = 1.0
    return base_lr * warm * poly


def unsup_weight_at(step, max_weight, start_iter=0, rampup_iters=1000):
    if start_iter < 0 or rampup_iters < 0:
        raise ValueError("start_iter and rampup_iters must be >= 0")
    if step <= start_iter:
        return 0.0
    if rampup_iters == 0:
        return float(max_weight)
    return float(max_weight) * min(1.0, (step - start_iter) / rampup_iters)


def parse_class_weights(text):
    """'1,2' -> [1.0, 2.0]; None/'' -> None. Exactly two positive weights (background, pv)."""
    if text is None or str(text).strip() == "":
        return None
    parts = [float(x) for x in str(text).split(",")]
    if len(parts) != 2 or any(not (w > 0) for w in parts):
        raise ValueError(f"--ce_class_weights needs two positive values 'background,pv', got {text!r}")
    return parts


class PseudoLabelMonitor:
    """Warns when Mean Teacher pseudo-labels stay (almost) background-only.

    Counts consecutive steps with lambda_u > 0 whose pv share among valid
    pseudo-label pixels is below ``min_pv_ratio``. Emits a warning when the
    count reaches ``patience`` and again every ``patience`` steps while it persists.
    It never stops training; it only makes the failure mode visible in logs/history.
    """

    def __init__(self, min_pv_ratio=1e-3, patience=500):
        if patience < 1:
            raise ValueError("patience must be >= 1")
        self.min_pv_ratio = float(min_pv_ratio)
        self.patience = int(patience)
        self.consecutive = 0
        self.active = False
        self.total_alerts = 0

    def update(self, step, unsup_weight, pv_ratio):
        if unsup_weight > 0 and pv_ratio < self.min_pv_ratio:
            self.consecutive += 1
        else:
            self.consecutive = 0
            self.active = False
        if self.consecutive and self.consecutive % self.patience == 0:
            self.active = True
            self.total_alerts += 1
            return (
                f"[WARN pseudo-labels] step={step}: pv share among valid pseudo-labels has stayed "
                f"below {self.min_pv_ratio:.2%} for {self.consecutive} consecutive steps with lambda_u>0. "
                "The unlabeled branch is teaching background only; consider a lower --conf_thresh_pv "
                "or a later --unsup_start_iter (decide on CA val only)."
            )
        return None
