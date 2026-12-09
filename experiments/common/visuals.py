"""Visual sample selection and comparison figures (NumPy, Pillow, Matplotlib; no torch).

Typical samples are fixed from the test manifests and reference masks before any prediction.
Failure windows come from experiment B (visualization seed) predictions and are used for
display only; they never feed back into training or selection.
"""
from pathlib import Path

import numpy as np
from PIL import Image

from .sampling import centered_origin, pv_center


def typical_selection(records, root, store, seed, domain_index, count=5, size=512):
    """Fixed random test chips; window centred on the PV pixel nearest the PV centroid."""
    chips = sorted(records, key=lambda r: r["chip"])
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(domain_index), 17]))
    picked = sorted(rng.choice(len(chips), size=min(count, len(chips)), replace=False).tolist())
    out = []
    for i in picked:
        rec = chips[i]
        mask = np.asarray(store.mask(Path(root) / rec["mask"]))
        h, w = mask.shape
        ys, xs = np.nonzero(mask == 1)
        if len(ys):
            cy, cx = pv_center(np.stack([ys, xs], axis=1))
        else:
            cy, cx = h // 2, w // 2
        y0, x0 = centered_origin(h, w, size, cy, cx)
        out.append(dict(kind="typical", chip=rec["chip"], y0=y0, x0=x0, size=size, has_pv=bool(len(ys))))
    return out


def best_window(binary, size=512, stride=64):
    """(count, y0, x0) of the size x size window with the most True pixels (stride grid)."""
    binary = np.asarray(binary, dtype=bool)
    h, w = binary.shape
    if h < size or w < size:
        return int(binary.sum()), 0, 0
    integral = np.zeros((h + 1, w + 1), dtype=np.int32)
    integral[1:, 1:] = binary.astype(np.int32).cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
    ys = np.array(sorted(set(range(0, h - size + 1, stride)) | {h - size}))
    xs = np.array(sorted(set(range(0, w - size + 1, stride)) | {w - size}))
    yy, xx = np.ix_(ys, xs)
    sums = integral[yy + size, xx + size] - integral[yy, xx + size] - integral[yy + size, xx] + integral[yy, xx]
    i, j = np.unravel_index(int(np.argmax(sums)), sums.shape)
    return int(sums[i, j]), int(ys[i]), int(xs[j])


class FailureCollector:
    """Keeps the top-N windows by missed PV (FN) and by false PV (FP), one per chip and type."""

    def __init__(self, count=3, size=512):
        self.count, self.size = int(count), int(size)
        self.items = {"fn": [], "fp": []}

    def add(self, chip, prob, mask):
        pred = prob >= .5
        valid = mask != 255
        gt = (mask == 1) & valid
        for kind, binary in (("fn", gt & ~pred), ("fp", pred & ~gt & valid)):
            n, y0, x0 = best_window(binary, self.size)
            if n <= 0:
                continue
            crop = prob_to_u8(prob[y0:y0 + self.size, x0:x0 + self.size])
            self.items[kind].append(dict(kind=f"failure_{kind}", chip=chip, y0=y0, x0=x0, size=self.size,
                                         error_pixels=n, crop=crop))
            self.items[kind].sort(key=lambda d: (-d["error_pixels"], d["chip"]))
            del self.items[kind][self.count:]

    def selection(self):
        return [{k: v for k, v in d.items() if k != "crop"} for kind in ("fn", "fp") for d in self.items[kind]]

    def crops(self):
        return [d for kind in ("fn", "fp") for d in self.items[kind]]


def prob_to_u8(prob):
    return np.clip(np.rint(np.asarray(prob, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)


def window_cache_name(experiment, domain, window):
    return f"{experiment}__{domain}__{Path(window['chip']).stem}__{window['y0']}_{window['x0']}.npy"


def _boundary(binary, width=2):
    binary = np.asarray(binary, dtype=bool)
    interior = binary.copy()
    for _ in range(width):
        shrunk = interior.copy()
        shrunk[1:] &= interior[:-1]
        shrunk[:-1] &= interior[1:]
        shrunk[:, 1:] &= interior[:, :-1]
        shrunk[:, :-1] &= interior[:, 1:]
        interior = shrunk
    return binary & ~interior


def overlay(image_crop, reference, prediction):
    out = image_crop.astype(np.float32) / 255.0
    out[_boundary(reference)] = [0.0, 1.0, 1.0]   # reference outline: cyan
    out[_boundary(prediction)] = [1.0, 0.0, 0.0]  # prediction outline: red
    return out


def thumbnail(image, max_side=600):
    im = Image.fromarray(np.ascontiguousarray(image))
    im.thumbnail((max_side, max_side))
    return np.asarray(im), image.shape[1] / im.size[0]


def comparison_figure(path, title, image, mask, window, model_probs):
    """Row 0: thumbnail with window, image crop, reference. One row per model:
    prediction, outlines (cyan reference, red prediction), PV probability."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    y0, x0, s = window["y0"], window["x0"], window["size"]
    crop = np.asarray(image[y0:y0 + s, x0:x0 + s])
    ref = np.asarray(mask[y0:y0 + s, x0:x0 + s]) == 1
    rows = 1 + len(model_probs)
    fig, axes = plt.subplots(rows, 3, figsize=(10.5, 3.4 * rows), squeeze=False)
    thumb, scale = thumbnail(np.asarray(image))
    axes[0][0].imshow(thumb)
    axes[0][0].add_patch(Rectangle((x0 / scale, y0 / scale), s / scale, s / scale, fill=False, color="red", lw=1.5))
    axes[0][0].set_title("Whole image")
    axes[0][1].imshow(crop)
    axes[0][1].set_title("Image (512 px window)")
    axes[0][2].imshow(ref, vmin=0, vmax=1, cmap="gray")
    axes[0][2].set_title("Reference")
    for r, (name, prob_u8) in enumerate(model_probs, start=1):
        prob = prob_u8.astype(np.float32) / 255.0
        pred = prob >= .5
        axes[r][0].imshow(pred, vmin=0, vmax=1, cmap="gray")
        axes[r][0].set_title(f"{name}: prediction")
        axes[r][1].imshow(overlay(crop, ref, pred))
        axes[r][1].set_title(f"{name}: outlines")
        axes[r][2].imshow(prob, vmin=0, vmax=1, cmap="viridis")
        axes[r][2].set_title(f"{name}: PV probability")
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
