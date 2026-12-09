"""v3.1 statistics from final_eval per-image rows (NumPy only; no test-time tuning).

* Pooled metrics per experiment / selection rule / seed / test set (CA, CT, NY).
* Mean and sample std over seeds; CA test also by city; CT/NY equal-weight macro average.
* Spatial-block bootstrap (1000 resamples, fixed seed) for PV IoU, seed-mean IoU and paired
  differences. Units: CT spatial blocks from split.csv; CA and NY 3 km x 3 km grid cells from
  the tile geotransform (CA test has 3 blocks, NY is split east/west, so blocks are too few).
  Paired differences use the same resampled units for both models.
Three seeds are not used for significance tests: report intervals and direction consistency.
"""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.protocol_v3 import DEFAULT_DATA, load_metadata  # noqa: E402

DOMAINS = ("CA", "CT", "NY")
FT_US = 1200.0 / 3937.0
CRS_UNIT_M = {"EPSG:26910": 1.0, "EPSG:26911": 1.0, "EPSG:26918": 1.0, "EPSG:2229": FT_US, "EPSG:2263": FT_US}
PAIRS = [  # (experiment, rule) minus (experiment, rule)
    (("B", "main"), ("A", "main")), (("C", "main"), ("A", "main")), (("D", "main"), ("B", "main")),
    (("D", "main"), ("C", "main")), (("F", "main"), ("B_continued", "main")), (("F", "main"), ("B", "main")),
    (("B_BN", "main"), ("B", "main")), (("B_continued", "main"), ("B", "main")),
    (("F_CT", "main"), ("B_continued", "main")), (("F_NY", "main"), ("B_continued", "main")),
    (("F", "secondary"), ("B_continued", "secondary"))]
METRICS = ("pv_iou", "pv_dice", "pv_precision", "pv_recall", "miou", "array_recall", "array_precision")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_root", type=Path)
    for d in DOMAINS:
        p.add_argument(f"--{d.lower()}_root", default=str(DEFAULT_DATA / d))
    p.add_argument("--resamples", type=int, default=1000)
    p.add_argument("--bootstrap_seed", type=int, default=20261207)
    p.add_argument("--cell_m", type=float, default=3000.0)
    return p.parse_args(argv)


def unit_of(domain, row, meta_row, cell_m):
    if domain == "CT":
        return f"CT:{row.get('block') or row['chip']}", "block"
    t, crs = meta_row.get("transform"), meta_row.get("crs")
    factor = None
    if meta_row.get("output_gsd_m") and meta_row.get("gsd"):
        factor = float(meta_row["output_gsd_m"]) / float(meta_row["gsd"][0])
    elif crs in CRS_UNIT_M:
        factor = CRS_UNIT_M[crs]
    if not t or factor is None:
        return f"{domain}:chip:{row['chip']}", "chip_fallback"
    x, y = float(t[2]) * factor, float(t[5]) * factor
    return f"{domain}:{crs}:{math.floor(x / cell_m)}:{math.floor(y / cell_m)}", "grid"


def ratio(n, d):
    return n / d if d else 0.0


def pixel_metrics(tp, fp, fn, tn):
    iou, bg = ratio(tp, tp + fp + fn), ratio(tn, tn + fp + fn)
    return dict(pv_iou=iou, pv_dice=ratio(2 * tp, 2 * tp + fp + fn), pv_precision=ratio(tp, tp + fp),
                pv_recall=ratio(tp, tp + fn), miou=(iou + bg) / 2)


def entry_metrics(rows):
    s = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "tn")}
    out = pixel_metrics(s["tp"], s["fp"], s["fn"], s["tn"])
    o = {k: sum(r["objects"][k] for r in rows) for k in ("n_ref", "n_ref_detected", "n_pred", "n_pred_correct")}
    out["array_recall"] = ratio(o["n_ref_detected"], o["n_ref"])
    out["array_precision"] = ratio(o["n_pred_correct"], o["n_pred"])
    by_bin = np.sum([r["objects"]["n_ref_by_bin"] for r in rows], axis=0)
    det = np.sum([r["objects"]["detected_by_bin"] for r in rows], axis=0)
    for b, name in enumerate(("small", "medium", "large")):
        out[f"array_recall_{name}"] = ratio(float(det[b]), float(by_bin[b])) if by_bin[b] else None
    nonempty = [r for r in rows if not r["ref_empty"] and r["tp"] + r["fp"] + r["fn"]]
    out["per_image_iou_mean_nonempty"] = float(np.mean([r["tp"] / (r["tp"] + r["fp"] + r["fn"]) for r in nonempty])) if nonempty else None
    empty = [r for r in rows if r["ref_empty"]]
    out["empty_images"] = len(empty)
    out["empty_images_correct"] = sum(1 for r in empty if r["pred_pv_pixels"] == 0)
    out["samples"] = len(rows)
    return out


def iou_from(sums):
    denom = sums[..., 0] + sums[..., 1] + sums[..., 2]
    return np.where(denom > 0, sums[..., 0] / np.maximum(denom, 1), 0.0)


def ci(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def main(argv=None):
    args = parse_args(argv)
    final = args.run_root / "final_eval"
    files = sorted((final / "per_image").glob("*.jsonl"))
    if not files:
        raise ValueError(f"No per-image results in {final}; run evaluate_final.py first")
    roots = {d: Path(getattr(args, f"{d.lower()}_root")) for d in DOMAINS}
    groups = defaultdict(list)
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                groups[(r["experiment"], r["rule"], r["domain"], int(r["seed"]))].append(r)
    meta = {d: load_metadata(roots[d]) for d in DOMAINS if any(k[2] == d for k in groups)}

    # Fixed resampling units and weights per test set (identical for every model)
    units, unit_kind, weights = {}, {}, {}
    for di, d in enumerate(DOMAINS):
        chips = sorted({r["chip"] for (e, ru, dd, s), rows in groups.items() if dd == d for r in rows})
        if not chips:
            continue
        sample_row = {r["chip"]: r for (e, ru, dd, s), rows in groups.items() if dd == d for r in rows}
        mapping, kinds = {}, set()
        for c in chips:
            u, k = unit_of(d, sample_row[c], meta[d].get(c, {}), args.cell_m)
            mapping[c] = u
            kinds.add(k)
        names = sorted(set(mapping.values()))
        index = {u: i for i, u in enumerate(names)}
        units[d] = {c: index[mapping[c]] for c in chips}
        unit_kind[d] = dict(kinds=sorted(kinds), n_units=len(names), n_images=len(chips))
        rng = np.random.default_rng(np.random.SeedSequence([args.bootstrap_seed, di]))
        draws = rng.integers(0, len(names), size=(args.resamples, len(names)))
        weights[d] = np.stack([np.bincount(row, minlength=len(names)) for row in draws]).astype(np.float64)

    def unit_sums(rows, d):
        n_units = unit_kind[d]["n_units"]
        sums = np.zeros((n_units, 3))
        for r in rows:
            sums[units[d][r["chip"]]] += (r["tp"], r["fp"], r["fn"])
        return sums

    boot = {}  # (exp, rule, domain, seed) -> resampled IoU vector
    per_seed = []
    for key in sorted(groups):
        e, ru, d, s = key
        rows = groups[key]
        m = entry_metrics(rows)
        boot[key] = iou_from(weights[d] @ unit_sums(rows, d))
        lo, hi = ci(boot[key])
        per_seed.append(dict(experiment=e, rule=ru, domain=d, seed=s, protocol=rows[0]["protocol"], **m,
                             pv_iou_ci_low=lo, pv_iou_ci_high=hi))

    summary = []
    by_model = defaultdict(list)
    for r in per_seed:
        by_model[(r["experiment"], r["rule"], r["domain"])].append(r)
    for (e, ru, d), rows in sorted(by_model.items()):
        item = dict(experiment=e, rule=ru, domain=d, seeds=" ".join(str(r["seed"]) for r in rows), n_seeds=len(rows),
                    samples=rows[0]["samples"])
        for metric in METRICS:
            values = [r[metric] for r in rows]
            item[f"{metric}_mean"] = statistics.mean(values)
            item[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else None
        seed_mean = np.mean([boot[(e, ru, d, r["seed"])] for r in rows], axis=0)
        item["pv_iou_mean_ci_low"], item["pv_iou_mean_ci_high"] = ci(seed_mean)
        summary.append(item)

    macro = []
    for (e, ru) in sorted({(e, ru) for (e, ru, d) in by_model}):
        seeds = sorted({r["seed"] for r in by_model.get((e, ru, "CT"), [])} & {r["seed"] for r in by_model.get((e, ru, "NY"), [])})
        if not seeds:
            continue
        vals = [(next(r for r in by_model[(e, ru, "CT")] if r["seed"] == s)["pv_iou"]
                 + next(r for r in by_model[(e, ru, "NY")] if r["seed"] == s)["pv_iou"]) / 2 for s in seeds]
        dist = np.mean([(boot[(e, ru, "CT", s)] + boot[(e, ru, "NY", s)]) / 2 for s in seeds], axis=0)
        lo, hi = ci(dist)
        macro.append(dict(experiment=e, rule=ru, seeds=" ".join(map(str, seeds)), ct_ny_macro_pv_iou_mean=statistics.mean(vals),
                          ct_ny_macro_pv_iou_std=statistics.stdev(vals) if len(vals) > 1 else None,
                          ci_low=lo, ci_high=hi))

    comparisons = []
    for (e1, r1), (e2, r2) in PAIRS:
        for d in DOMAINS:
            s1 = {s for (e, ru, dd, s) in boot if (e, ru, dd) == (e1, r1, d)}
            s2 = {s for (e, ru, dd, s) in boot if (e, ru, dd) == (e2, r2, d)}
            seeds = sorted(s1 & s2)
            if not seeds:
                continue
            point = {s: next(x["pv_iou"] for x in per_seed if (x["experiment"], x["rule"], x["domain"], x["seed"]) == (e1, r1, d, s))
                     - next(x["pv_iou"] for x in per_seed if (x["experiment"], x["rule"], x["domain"], x["seed"]) == (e2, r2, d, s))
                     for s in seeds}
            diffs = {s: boot[(e1, r1, d, s)] - boot[(e2, r2, d, s)] for s in seeds}
            row = dict(comparison=f"{e1}[{r1}] - {e2}[{r2}]", domain=d, seeds=" ".join(map(str, seeds)),
                       mean_diff=statistics.mean(point.values()))
            row["mean_diff_ci_low"], row["mean_diff_ci_high"] = ci(np.mean(list(diffs.values()), axis=0))
            row["direction_consistent"] = len({np.sign(v) for v in point.values()}) == 1
            for s in seeds:
                lo, hi = ci(diffs[s])
                row[f"seed{s}_diff"], row[f"seed{s}_ci"] = point[s], f"[{lo:.4f}, {hi:.4f}]"
            comparisons.append(row)

    by_city = []
    for key in sorted(groups):
        e, ru, d, s = key
        if d != "CA":
            continue
        cities = defaultdict(list)
        for r in groups[key]:
            cities[r.get("city") or "unknown"].append(r)
        for city, rows in sorted(cities.items()):
            by_city.append(dict(experiment=e, rule=ru, seed=s, city=city, **entry_metrics(rows)))

    out = args.run_root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("per_seed", per_seed), ("summary", summary), ("ct_ny_macro", macro),
                       ("comparisons", comparisons), ("ca_by_city", by_city)):
        if rows:
            fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in rows[0], list(rows[0]).index(k) if k in rows[0] else 0, k))
            with (out / f"{name}.csv").open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
    report = dict(resamples=args.resamples, bootstrap_seed=args.bootstrap_seed, cell_m=args.cell_m,
                  resampling_units=unit_kind, per_seed=per_seed, summary=summary, ct_ny_macro=macro,
                  comparisons=comparisons, ca_by_city=by_city,
                  notes=["Three seeds are not used for significance tests.",
                         "Oxnard and Modesto have few CA test tiles; per-city values are descriptive.",
                         "Intervals reflect test-set sampling (resampled spatial units); seed std reflects training randomness."])
    (out / "statistics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Statistics written to {out}", flush=True)
    return report


if __name__ == "__main__":
    main()
