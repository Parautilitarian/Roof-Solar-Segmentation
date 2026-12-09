"""Resumable, worker-independent sampling and per-draw augmentation randomness (NumPy only).

Draw j of a stream maps to (dataset index, draw seed) by arithmetic alone: epoch j // n
uses a fixed permutation seeded by (stream seed, epoch), and the draw seed drives the
augmentation RNG of that sample. Batches are therefore identical for any num_workers,
and resuming at step s only needs start_draw = s * batch_size (no replay, no decoding).
"""
import numpy as np


def draw_seed(stream_seed, draw):
    """64-bit seed for one draw; independent of worker count and process."""
    state = np.random.SeedSequence([int(stream_seed), int(draw), 7]).generate_state(1, dtype=np.uint64)
    return int(state[0])


class ResumableStream:
    """Infinite sampler yielding (index, draw_seed); usable as a torch DataLoader sampler."""

    def __init__(self, n, seed, start_draw=0):
        if int(n) < 1:
            raise ValueError("ResumableStream needs a nonempty dataset")
        if int(start_draw) < 0:
            raise ValueError("start_draw must be >= 0")
        self.n = int(n)
        self.seed = int(seed)
        self.start_draw = int(start_draw)

    def permutation(self, epoch):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(epoch), 104729]))
        return rng.permutation(self.n)

    def key(self, draw):
        epoch, pos = divmod(int(draw), self.n)
        return int(self.permutation(epoch)[pos]), draw_seed(self.seed, draw)

    def __iter__(self):
        draw, epoch, perm = self.start_draw, None, None
        while True:
            e, pos = divmod(draw, self.n)
            if e != epoch:
                epoch, perm = e, self.permutation(e)
            yield int(perm[pos]), draw_seed(self.seed, draw)
            draw += 1


def domain_draws_before(step, domain_index, n_domains):
    """Unlabeled batches taken from domain i during steps 1..step when domains alternate."""
    step, i, k = int(step), int(domain_index), int(n_domains)
    if k < 1 or not 0 <= i < k:
        raise ValueError("invalid domain index")
    return max(0, (step - i + k - 1) // k)


def domain_for_step(step, domains):
    return domains[(int(step) - 1) % len(domains)]


# --------------------------------------------------------------------------- crops
def choose_crop_origin(rng, height, width, size, pv_coords=None, fg_prob=0.0):
    """Uniform crop origin, or (with probability fg_prob) centred near a random PV pixel.

    The fg branch only applies to labeled data; callers must never pass coordinates
    for unlabeled images. Returns (y0, x0, used_fg).
    """
    max_y, max_x = max(0, int(height) - size), max(0, int(width) - size)
    use_fg = bool(rng.random() < float(fg_prob))
    if use_fg and pv_coords is not None and len(pv_coords) > 0:
        cy, cx = (int(v) for v in pv_coords[int(rng.integers(len(pv_coords)))])
        jitter = size // 4
        cy += int(rng.integers(-jitter, jitter + 1))
        cx += int(rng.integers(-jitter, jitter + 1))
        y0 = int(np.clip(cy - size // 2, 0, max_y))
        x0 = int(np.clip(cx - size // 2, 0, max_x))
        return y0, x0, True
    return int(rng.integers(0, max_y + 1)), int(rng.integers(0, max_x + 1)), False


def centered_origin(height, width, size, cy, cx):
    max_y, max_x = max(0, int(height) - size), max(0, int(width) - size)
    return int(np.clip(int(cy) - size // 2, 0, max_y)), int(np.clip(int(cx) - size // 2, 0, max_x))


def pv_center(pv_coords):
    """PV pixel closest to the PV centroid (always a PV pixel)."""
    coords = np.asarray(pv_coords)
    if len(coords) == 0:
        raise ValueError("No PV pixels")
    centroid = coords.mean(axis=0)
    k = int(np.argmin(((coords - centroid) ** 2).sum(axis=1)))
    return int(coords[k, 0]), int(coords[k, 1])


def crop_with_padding(arr, y0, x0, size, fill):
    """Fixed-size crop; pads with `fill` where the image is smaller than the crop."""
    h, w = arr.shape[:2]
    piece = np.asarray(arr[y0:y0 + size, x0:x0 + size])
    if piece.shape[0] == size and piece.shape[1] == size:
        return np.array(piece, copy=True)
    out_shape = (size, size) + tuple(arr.shape[2:])
    out = np.full(out_shape, fill, dtype=arr.dtype)
    out[:piece.shape[0], :piece.shape[1]] = piece
    return out


def geometry_params(rng):
    return bool(rng.random() < .5), bool(rng.random() < .5), int(rng.integers(0, 4))


def apply_geometry(arr, params):
    flip_lr, flip_ud, rot = params
    if flip_lr:
        arr = arr[:, ::-1]
    if flip_ud:
        arr = arr[::-1]
    if rot:
        arr = np.rot90(arr, rot, axes=(0, 1))
    return np.ascontiguousarray(arr)
