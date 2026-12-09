"""Size-bin thresholds for array-level recall: tertiles of 8-connected reference array areas
over CA train masks. Uses CA train labels only; the launcher runs it once before training."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.image_store import decode_mask  # noqa: E402
from common.objects import component_areas  # noqa: E402
from common.protocol_v3 import DEFAULT_DATA, digest, split_records, verify_processed  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ca_root", default=str(DEFAULT_DATA / "CA"))
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)
    root, output = Path(args.ca_root), Path(args.output)
    verify_processed(root, "CA")
    signature = digest(root / "split.csv")
    if output.is_file():
        old = json.loads(output.read_text(encoding="utf-8"))
        if old.get("split_csv_sha256") != signature:
            raise ValueError(f"{output} was computed from a different CA split; use a new run root")
        print(f"Keeping existing {output}: thresholds={old['thresholds']}")
        return old
    areas, images = [], 0
    for rec in split_records(root, "train"):
        areas.append(component_areas(decode_mask(root / rec["mask"]) == 1))
        images += 1
    areas = np.concatenate(areas) if areas else np.zeros(0)
    if len(areas) < 3:
        raise ValueError("Too few reference arrays in CA train to define size bins")
    t1, t2 = (float(v) for v in np.quantile(areas, [1 / 3, 2 / 3]))
    result = dict(thresholds=[t1, t2], units="pixels at 0.3 m", rule="small <= t1 < medium <= t2 < large",
                  n_arrays=int(len(areas)), n_images=images, connectivity=8, source="CA train reference masks",
                  split_csv_sha256=signature, created=time.strftime("%Y-%m-%d %H:%M:%S"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
