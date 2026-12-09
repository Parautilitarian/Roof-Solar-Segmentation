"""Training-run overview (CA val only). Test-set results come from evaluate_final.py and
analysis/compute_statistics.py; this script never reads them."""
import argparse
import csv
import json
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_root", type=Path)
    args = p.parse_args(argv)
    rows = []
    for path in sorted(args.run_root.rglob("metrics_summary.json")):
        if "tuning" in path.parts or "final_eval" in path.parts:
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("mode") != "formal":
            continue
        rows.append(dict(experiment=doc.get("experiment"), seed=doc.get("seed"), best_iter=doc.get("best_iter"),
                         best_ca_val_pv_iou=doc.get("best_ca_pv_iou"),
                         final_ca_val_pv_iou=(doc.get("final_ca_val_metrics") or {}).get("pv_iou"),
                         final_ca_val_aux_pv_iou=(doc.get("final_ca_val_aux_metrics") or {}).get("pv_iou"),
                         source=str(path)))
    if not rows:
        raise ValueError("No completed formal runs found")
    out = args.run_root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "training_ca_val.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
