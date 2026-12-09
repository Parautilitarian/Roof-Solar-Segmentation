"""Image/mask access with an optional memory-mapped .npy cache (NumPy + Pillow only).

Without a cache every read decodes the full PNG (a 5000x5000 PNG takes a noticeable
fraction of a second). With cache_dir set, the first read decodes once and stores an
uncompressed .npy next to nothing else; later reads memory-map it so a 512x512 crop
touches only the bytes it needs. Writes are atomic, so DataLoader workers may race safely.
Disk use is about 75 MB per 5000x5000 RGB image plus 25 MB per mask.
"""
import hashlib
import os
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = max(Image.MAX_IMAGE_PIXELS or 0, 60_000_000)


def decode_image(path):
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"))
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError(f"Expected 8-bit RGB image: {path}")
    return arr


def decode_mask(path):
    with Image.open(path) as im:
        arr = np.asarray(im)
    if arr.ndim != 2 or arr.dtype != np.uint8:
        raise ValueError(f"Expected single-channel uint8 mask: {path}")
    return arr


def image_size(path):
    """(width, height) from the PNG header without decoding pixels."""
    with Image.open(path) as im:
        return im.size


class ImageStore:
    def __init__(self, cache_dir=None):
        self.cache_dir = Path(cache_dir).resolve() if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_file(self, path, kind):
        path = Path(path).resolve()
        st = path.stat()
        key = hashlib.sha1(f"{kind}|{path}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{kind}_{key}.npy"

    def _get(self, path, kind, decoder):
        if self.cache_dir is None:
            return decoder(path)
        cached = self._cache_file(path, kind)
        if not cached.is_file():
            arr = decoder(path)
            tmp = cached.with_name(f"{cached.stem}.{os.getpid()}.tmp.npy")
            np.save(tmp, arr)
            os.replace(tmp, cached)
        return np.load(cached, mmap_mode="r")

    def image(self, path):
        return self._get(path, "img", decode_image)

    def mask(self, path):
        return self._get(path, "msk", decode_mask)


def pv_coordinates(mask, max_points=50000, seed=0):
    """(y, x) of PV pixels (value 1), deterministically subsampled to at most max_points."""
    ys, xs = np.nonzero(np.asarray(mask) == 1)
    if len(ys) > max_points:
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), len(ys), 31]))
        keep = np.sort(rng.choice(len(ys), size=max_points, replace=False))
        ys, xs = ys[keep], xs[keep]
    return np.stack([ys, xs], axis=1).astype(np.int32)
