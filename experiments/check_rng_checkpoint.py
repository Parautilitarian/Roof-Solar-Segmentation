"""Quick determinism check without torch: resumed sampling and per-draw augmentation equal
an uninterrupted stream (the property that makes resume exact for any num_workers)."""
import numpy as np

from common.sampling import ResumableStream, apply_geometry, choose_crop_origin, geometry_params


def sample(stream, steps):
    it = iter(stream)
    out = []
    for _ in range(steps):
        index, seed = next(it)
        rng = np.random.default_rng(seed)
        out.append((index, choose_crop_origin(rng, 5000, 5000, 512), geometry_params(rng)))
    return out


full = sample(ResumableStream(60, 42), 50)
resumed = sample(ResumableStream(60, 42, start_draw=30), 20)
assert full[30:] == resumed, "resumed stream differs"
assert apply_geometry(np.arange(16).reshape(4, 4), (True, False, 1)).shape == (4, 4)
print("Resumable sampling and per-draw augmentation: passed")
