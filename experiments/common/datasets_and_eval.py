"""v3.1 datasets and full-image evaluation.

On-disk labels are preconverted masks_mmseg PNGs with only 0/1; 255 appears only as
training padding. Unlabeled datasets receive image paths only and never open masks.
Every training sample is a pure function of (index, draw seed) from common.sampling,
so results do not depend on num_workers and resuming needs no replay.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
from torch.utils.data import Dataset, default_collate

from .image_store import ImageStore, image_size, pv_coordinates
from .sampling import (apply_geometry, centered_origin, choose_crop_origin, crop_with_padding,
                       geometry_params, pv_center)
from .xla_compat import mark_step

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_MEAN_T = torch.from_numpy(MEAN)[:, None, None]
_STD_T = torch.from_numpy(STD)[:, None, None]


def _writable(arr):
    """Pillow and memory-mapped arrays are read-only; torch.from_numpy warns about those."""
    arr = np.ascontiguousarray(arr)
    return arr if arr.flags.writeable else arr.copy()


def to_tensor(image_u8):
    x = torch.from_numpy(_writable(image_u8)).permute(2, 0, 1).float().div_(255.0)
    return (x - _MEAN_T) / _STD_T


def color_jitter(image_u8, rng, strength, blur=False):
    """Brightness, contrast and saturation factors in [1-s, 1+s]; optional Gaussian blur."""
    factors = rng.uniform(1 - strength, 1 + strength, size=3)
    do_blur = bool(rng.random() < .5) if blur else False
    radius = float(rng.uniform(.1, 2.0)) if blur else 0.0
    image = Image.fromarray(np.ascontiguousarray(image_u8))
    for enhancer, factor in zip((ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color), factors):
        image = enhancer(image).enhance(float(factor))
    if do_blur:
        image = image.filter(ImageFilter.GaussianBlur(radius))
    return np.asarray(image)


def _resolve(root, value, prefix):
    root = Path(root).resolve()
    path = (root / value).resolve()
    if not path.is_relative_to(root / prefix):
        raise ValueError(f"Path must be inside {prefix}: {value}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _check_mask_values(mask, where):
    bad = (mask != 0) & (mask != 1) & (mask != 255)
    if bad.any():
        raise ValueError(f"Invalid label values in {where}")


def _key(key):
    return key if isinstance(key, tuple) else (int(key), 0)


class LabeledCropDataset(Dataset):
    """Labeled 512 crops. Train mode: optional foreground-aware origin, flips/rotations, color.

    Overfit mode: one fixed crop per image centred on a PV pixel, no augmentation.
    Only headers are read at construction unless PV coordinates are needed.
    """

    def __init__(self, root, records, size=512, store=None, fg_crop_prob=0.0, overfit=False,
                 coord_seed=0, max_pv_points=50000):
        self.root = Path(root)
        self.records = list(records)
        self.size = int(size)
        self.store = store or ImageStore()
        self.fg_crop_prob = float(fg_crop_prob)
        self.overfit = bool(overfit)
        if not self.records:
            raise ValueError(f"Empty labeled dataset: {self.root}")
        if not 0.0 <= self.fg_crop_prob <= 1.0:
            raise ValueError("fg_crop_prob must be in [0, 1]")
        self.paths = []
        for r in self.records:
            ip = _resolve(self.root, r["image"], "images")
            mp = _resolve(self.root, r["mask"], "masks_mmseg")
            if ip.name != mp.name or image_size(ip) != image_size(mp):
                raise ValueError(f"Image/mask pairing or size mismatch: {ip}")
            self.paths.append((ip, mp))
        self.pv_coords = None
        self.origins = None
        if self.fg_crop_prob > 0 or self.overfit:
            self.pv_coords = [pv_coordinates(self.store.mask(mp), max_pv_points, coord_seed + i)
                              for i, (_, mp) in enumerate(self.paths)]
        if self.overfit:
            self.origins = []
            for (ip, mp), coords in zip(self.paths, self.pv_coords):
                if len(coords) == 0:
                    raise ValueError(f"Overfit images must contain PV: {mp}")
                w, h = image_size(mp)
                cy, cx = pv_center(coords)
                self.origins.append(centered_origin(h, w, self.size, cy, cx))

    def __len__(self):
        return len(self.records)

    def fixed_crop(self, idx):
        ip, mp = self.paths[idx]
        y0, x0 = self.origins[idx]
        image = crop_with_padding(self.store.image(ip), y0, x0, self.size, 0)
        mask = crop_with_padding(self.store.mask(mp), y0, x0, self.size, 255)
        return image, mask, ip.stem

    def __getitem__(self, key):
        idx, dseed = _key(key)
        if self.overfit:
            image, mask, name = self.fixed_crop(idx)
        else:
            ip, mp = self.paths[idx]
            image_full, mask_full = self.store.image(ip), self.store.mask(mp)
            if image_full.shape[:2] != mask_full.shape:
                raise ValueError(f"Image/mask size mismatch: {ip}")
            rng = np.random.default_rng(dseed)
            h, w = mask_full.shape
            coords = self.pv_coords[idx] if self.pv_coords is not None else None
            y0, x0, _ = choose_crop_origin(rng, h, w, self.size, coords, self.fg_crop_prob)
            image = crop_with_padding(image_full, y0, x0, self.size, 0)
            mask = crop_with_padding(mask_full, y0, x0, self.size, 255)
            geo = geometry_params(rng)
            image, mask = apply_geometry(image, geo), apply_geometry(mask, geo)
            image = color_jitter(image, rng, .2)
            name = ip.stem
        _check_mask_values(mask, name)
        return dict(image=to_tensor(image), mask=torch.from_numpy(mask.astype(np.int64)), name=name)  # astype copies


class OverfitEvalDataset(Dataset):
    """The fixed overfit crops as uint8 arrays for evaluate_* functions."""

    def __init__(self, labeled):
        if not labeled.overfit:
            raise ValueError("OverfitEvalDataset needs an overfit LabeledCropDataset")
        self.labeled = labeled

    def __len__(self):
        return len(self.labeled)

    def __getitem__(self, idx):
        image, mask, name = self.labeled.fixed_crop(idx)
        return dict(image=torch.from_numpy(_writable(image)), mask=torch.from_numpy(_writable(mask)), chip=name)


class UnlabeledPairDataset(Dataset):
    """Weak/strong views sharing one crop and one geometry (pixel aligned). Images only."""

    def __init__(self, image_paths, size=512, store=None, weak=.1, strong=.4):
        self.paths = [Path(p) for p in image_paths]
        if not self.paths or not all(p.is_file() for p in self.paths):
            raise ValueError("Missing/empty unlabeled image list")
        if any("masks_mmseg" in p.parts for p in self.paths):
            raise ValueError("Unlabeled datasets must not reference masks")
        self.size, self.store = int(size), store or ImageStore()
        self.weak, self.strong = float(weak), float(strong)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, key):
        idx, dseed = _key(key)
        full = self.store.image(self.paths[idx])
        rng = np.random.default_rng(dseed)
        h, w = full.shape[:2]
        y0, x0, _ = choose_crop_origin(rng, h, w, self.size)
        base = crop_with_padding(full, y0, x0, self.size, 0)
        valid = np.zeros((self.size, self.size), dtype=bool)
        valid[:max(0, min(self.size, h - y0)), :max(0, min(self.size, w - x0))] = True
        geo = geometry_params(rng)
        base, valid = apply_geometry(base, geo), apply_geometry(valid, geo)
        weak = color_jitter(base, rng, self.weak)
        strong = color_jitter(base, rng, self.strong, blur=True)
        return dict(weak_img=to_tensor(weak), strong_img=to_tensor(strong),
                    valid_mask=torch.from_numpy(_writable(valid)))


class ImageCropDataset(UnlabeledPairDataset):
    """Plain uniform random crops (no color jitter), used to re-estimate BN statistics."""

    def __getitem__(self, key):
        idx, dseed = _key(key)
        full = self.store.image(self.paths[idx])
        rng = np.random.default_rng(dseed)
        h, w = full.shape[:2]
        y0, x0, _ = choose_crop_origin(rng, h, w, self.size)
        return dict(image=to_tensor(crop_with_padding(full, y0, x0, self.size, 0)))


class SimCLRViewsDataset(UnlabeledPairDataset):
    """Two independent random resized square views per image; no label access."""

    def __getitem__(self, key):
        idx, dseed = _key(key)
        full = self.store.image(self.paths[idx])
        rng = np.random.default_rng(dseed)
        h, w = full.shape[:2]
        views = []
        for _ in range(2):
            side = max(1, int(min(h, w) * rng.uniform(.45, 1.0)))
            y, x = int(rng.integers(0, h - side + 1)), int(rng.integers(0, w - side + 1))
            region = np.ascontiguousarray(full[y:y + side, x:x + side])
            view = np.asarray(Image.fromarray(region).resize((self.size, self.size), Image.Resampling.BILINEAR))
            view = apply_geometry(view, geometry_params(rng))
            views.append(to_tensor(color_jitter(view, rng, .4, blur=True)))
        return dict(view1=views[0], view2=views[1])


class EvalImageDataset(Dataset):
    """Full-resolution image (+ mask) as uint8 tensors; batch with collate_first."""

    def __init__(self, root, records, store=None, with_mask=True):
        self.root, self.records = Path(root), list(records)
        self.store, self.with_mask = store or ImageStore(), bool(with_mask)
        if not self.records:
            raise ValueError("Empty evaluation set")
        for r in self.records:
            _resolve(self.root, r["image"], "images")
            if self.with_mask:
                _resolve(self.root, r["mask"], "masks_mmseg")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        image = _writable(self.store.image(self.root / r["image"]))
        item = dict(image=torch.from_numpy(image), chip=Path(r["image"]).name)
        if self.with_mask:
            mask = _writable(self.store.mask(self.root / r["mask"]))
            if mask.shape != image.shape[:2]:
                raise ValueError(f"Image/mask size mismatch: {r['image']}")
            item["mask"] = torch.from_numpy(mask)
        return item


def collate_first(batch):
    return batch[0]


def collate_labeled(samples):
    batch = default_collate(samples)
    if not (batch["mask"] != 255).any().item():
        raise ValueError("Labeled batch has no valid labeled pixels")
    return batch


# --------------------------------------------------------------------------- inference
def _positions(length, tile, stride):
    return sorted(set(list(range(0, length - tile + 1, stride)) + [length - tile]))


@torch.no_grad()
def predict_full_image(model, image_u8, device, tile_size=512, stride=None, tile_batch=8):
    """Sliding-window PV probability (window tile_size, stride tile_size/2, overlap averaged).

    Tiles are sent as uint8 in fixed-size batches (the last batch is zero-padded, so XLA
    compiles one shape) and normalized on the device. Identical rule to v3, only batched.
    """
    image_u8 = np.asarray(image_u8)
    stride = stride or tile_size // 2
    if tile_size < 16 or not 0 < stride <= tile_size or tile_batch < 1:
        raise ValueError("Invalid tile/stride/batch")
    h, w = image_u8.shape[:2]
    if h < tile_size or w < tile_size:
        # Rare path kept identical to v3: pad the normalized image with zeros.
        norm = to_tensor(image_u8)
        ph, pw = max(h, tile_size), max(w, tile_size)
        norm = torch.nn.functional.pad(norm, (0, pw - w, 0, ph - h))
        source, normalized = norm, True
    else:
        ph, pw, source, normalized = h, w, image_u8, False
    coords = [(y, x) for y in _positions(ph, tile_size, stride) for x in _positions(pw, tile_size, stride)]
    probs = np.zeros((ph, pw), dtype=np.float32)
    counts = np.zeros((ph, pw), dtype=np.float32)
    mean = torch.from_numpy(MEAN).view(1, 3, 1, 1).to(device)
    std = torch.from_numpy(STD).view(1, 3, 1, 1).to(device)
    for start in range(0, len(coords), tile_batch):
        chunk = coords[start:start + tile_batch]
        if normalized:
            batch = torch.zeros((tile_batch, 3, tile_size, tile_size), dtype=torch.float32)
            for j, (y, x) in enumerate(chunk):
                batch[j] = source[:, y:y + tile_size, x:x + tile_size]
            x_dev = batch.to(device)
        else:
            tiles = np.zeros((tile_batch, tile_size, tile_size, 3), dtype=np.uint8)
            for j, (y, x) in enumerate(chunk):
                tiles[j] = source[y:y + tile_size, x:x + tile_size]
            x_dev = torch.from_numpy(tiles).to(device).permute(0, 3, 1, 2).float().div(255.0)
            x_dev = (x_dev - mean) / std
        logits = model(x_dev)
        if tuple(logits.shape) != (tile_batch, 2, tile_size, tile_size):
            raise ValueError(f"Expected two-class tile logits, got {tuple(logits.shape)}")
        prob = logits.softmax(1)[:, 1]
        mark_step()
        prob = prob.detach().float().cpu().numpy()
        for j, (y, x) in enumerate(chunk):
            probs[y:y + tile_size, x:x + tile_size] += prob[j]
            counts[y:y + tile_size, x:x + tile_size] += 1
    return (probs / counts)[:h, :w]


def confusion(prob, mask):
    pred = prob >= .5
    valid = mask != 255
    gt = (mask == 1) & valid
    p = pred & valid
    tp = int(np.count_nonzero(gt & p))
    fp = int(np.count_nonzero(~gt & p))
    fn = int(np.count_nonzero(gt & ~p))
    tn = int(np.count_nonzero(valid)) - tp - fp - fn
    return tp, fp, fn, tn


def pooled_metrics(tp, fp, fn, tn, samples=None):
    def ratio(n, d):
        return n / d if d else 0.0
    iou, bg = ratio(tp, tp + fp + fn), ratio(tn, tn + fp + fn)
    dice = ratio(2 * tp, 2 * tp + fp + fn)
    out = dict(pv_iou=iou, pv_dice=dice, pv_f1=dice, pv_precision=ratio(tp, tp + fp),
               pv_recall=ratio(tp, tp + fn), miou=(iou + bg) / 2,
               tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))
    if samples is not None:
        out["samples"] = int(samples)
    return out


@torch.no_grad()
def evaluate_segmentation(model, loader, device, tile_size=512, tile_batch=8, per_image_hook=None):
    """Pooled PV metrics over a loader of uint8 items (EvalImageDataset/OverfitEvalDataset).

    per_image_hook(chip, image_u8, mask_u8, prob) may record extra per-image results.
    """
    model.eval()
    totals = np.zeros(4, dtype=np.int64)
    samples = 0
    for item in loader:
        if "mask" not in item:
            raise ValueError("No reference mask: metrics are unavailable")
        image = item["image"].numpy()
        mask = item["mask"].numpy()
        _check_mask_values(mask, item["chip"])
        prob = predict_full_image(model, image, device, tile_size, tile_batch=tile_batch)
        totals += confusion(prob, mask)
        if per_image_hook is not None:
            per_image_hook(item["chip"], image, mask, prob)
        samples += 1
    if samples == 0 or totals.sum() == 0:
        raise ValueError("Empty evaluation or no valid pixels")
    return pooled_metrics(*map(int, totals), samples=samples)
