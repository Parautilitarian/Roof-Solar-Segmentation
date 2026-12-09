"""Nested lower label ratios from the CA 20% split (stdlib only).

For each seed the 20% L is shuffled once with a seed-only RNG and the first round(n*ratio)
images form the new L, so 5% is a subset of 10%, which is a subset of 20%. U is every other
CA train image. Written to a new file; data/processed/CA is never modified.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

from common.protocol_v3 import DEFAULT_DATA, read_json, read_semi_split_records


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ca_root", default=str(DEFAULT_DATA / "CA"))
    p.add_argument("--base_split", default=None, help="Default <ca_root>/semi_splits.json")
    p.add_argument("--ratio", type=float, required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)
    root = Path(args.ca_root)
    base_path = Path(args.base_split) if args.base_split else root / "semi_splits.json"
    base = read_json(base_path)
    base_ratio = float(base["l_ratio"])
    if not 0 < args.ratio < base_ratio:
        raise ValueError(f"--ratio must be in (0, {base_ratio})")
    pool = sorted(f"images/train/{p.name}" for p in (root / "images/train").glob("*.png"))
    n_labeled = max(1, round(len(pool) * args.ratio))
    seeds = {}
    for seed in sorted(base["seeds"], key=int):
        labeled, _, _ = read_semi_split_records(root, base_path, int(seed))
        order = sorted(labeled, key=lambda r: r["image"])
        if n_labeled > len(order):
            raise ValueError("Requested ratio needs more images than the base L")
        random.Random(int(seed) * 7919 + 17).shuffle(order)  # depends on the seed only: prefixes are nested
        chosen = sorted(order[:n_labeled], key=lambda r: r["image"])
        taken = {r["image"] for r in chosen}
        seeds[seed] = dict(labeled=chosen, unlabeled=[{"image": img} for img in pool if img not in taken])
    document = dict(l_ratio=args.ratio, seeds=seeds,
                    nested_from=dict(file=str(base_path), l_ratio=base_ratio,
                                     sha256=hashlib.sha256(base_path.read_bytes()).hexdigest()))
    output = Path(args.output)
    if output.is_file() and json.loads(output.read_text(encoding="utf-8")) != document:
        raise ValueError(f"{output} exists with different content")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2), encoding="utf-8")
    for seed in seeds:
        read_semi_split_records(root, output, int(seed), args.ratio)
    print(f"{output}: l_ratio={args.ratio}, L={n_labeled} per seed, nested in {base_path.name}")


if __name__ == "__main__":
    main()
