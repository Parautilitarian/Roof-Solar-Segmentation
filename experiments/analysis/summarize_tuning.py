"""Tuning log: every CA-val-only tuning run, its candidate settings and best CA val PV IoU.

Reads <run_root>/tuning/**/metrics_summary.json (mode == tuning). Never reads test results.
The plan requires reporting each group's candidate ranges and number of tuning runs.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

PARAMS = ("lr", "momentum", "norm_type", "fg_crop_prob", "loss_type", "dice_weight", "ce_class_weights", "ema_decay", "conf_thresh",
          "conf_thresh_pv", "unsup_weight", "rampup_iters", "simclr_lr", "label_ratio", "max_iters")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_root", type=Path)
    args = p.parse_args(argv)
    rows = []
    for path in sorted((args.run_root / "tuning").rglob("metrics_summary.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("mode") != "tuning":
            continue
        cfg = doc.get("config", {})
        rows.append(dict(experiment=doc.get("experiment"), run=str(path.parent.relative_to(args.run_root)),
                         best_ca_val_pv_iou=doc.get("best_ca_pv_iou"), best_iter=doc.get("best_iter"),
                         **{k: cfg.get(k) for k in PARAMS}))
    if not rows:
        raise ValueError("No tuning runs found")
    out = args.run_root / "tuning"
    with (out / "tuning_log.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    best = {}
    for r in rows:
        if r["experiment"] not in best or (r["best_ca_val_pv_iou"] or -1) > (best[r["experiment"]]["best_ca_val_pv_iou"] or -1):
            best[r["experiment"]] = r
    candidates = {e: {k: sorted({json.dumps(r[k]) for r in rows if r["experiment"] == e}) for k in PARAMS}
                  for e in best}
    report = dict(runs_per_experiment=dict(Counter(r["experiment"] for r in rows)), best_per_experiment=best,
                  candidate_values=candidates, runs=rows)
    if "A" in best and "E" in best:
        report["a_vs_e_ca_val_gap"] = best["E"]["best_ca_val_pv_iou"] - best["A"]["best_ca_val_pv_iou"]
    (out / "tuning_log.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for e, r in sorted(best.items()):
        print(f"{e}: best CA val PV IoU {r['best_ca_val_pv_iou']:.4f} ({r['run']}); runs={report['runs_per_experiment'][e]}")
    if "a_vs_e_ca_val_gap" in report:
        print(f"E - A (CA val): {report['a_vs_e_ca_val_gap']:.4f}; record the 10%/5% label-ratio decision before any test evaluation")
    return report


if __name__ == "__main__":
    main()
