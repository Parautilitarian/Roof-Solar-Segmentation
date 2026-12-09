"""v3.1 protocol 3 statistics: experiment G (few-label target fine-tuning) against the models before it.

Reads
  <ft_root>/G_<source>_<CT|NY>_k<k>/seed_<s>/<mode>/per_image/<test>.jsonl    (exp_G_target_finetune.py)
  <run_root>/final_eval/per_image/<source>__seed<s>__main__<test>.jsonl         (evaluate_final.py, optional)
The second set gives the "before fine-tuning" numbers; without it only after-fine-tuning tables are made.

Writes <ft_root>/analysis/ (separate from the protocol 1/2 analysis):
  per_seed.csv     pooled metrics per model, test set and seed, with a bootstrap interval for PV IoU
  summary.csv      mean and sample std over seeds; interval of the seed-mean PV IoU
  overview.csv     one row per source and label budget: CT/NY/CA PV IoU before and after fine-tuning
  ct_ny_macro.csv  equal-weight CT/NY average before and after fine-tuning, and its change
  comparisons.csv  paired differences (same seed, same test images, same resampled units):
                     gain          after - before, per test set (target test; CA test = forgetting;
                                   the other target test = transfer to the second new region)
                     after_pair    source X - source Y after fine-tuning with the same labels
                     gap_change    (X - Y after) - (X - Y before): does fine-tuning close the gap?
                     labels_vs_uda B fine-tuned with k labels - F (no target labels)
                     budget_step   the same source with the next larger label budget
  statistics.json  everything above plus the resampling units
Bootstrap units, resampling seed and metrics come from analysis/compute_statistics.py, so intervals use
the same resampled spatial units as the protocol 1/2 statistics. Three seeds: no significance tests.
"""
import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compute_statistics as cs  # noqa: E402  (same units, metrics and bootstrap)
from common.protocol_v3 import DEFAULT_DATA, load_metadata  # noqa: E402

DOMAINS = cs.DOMAINS
SOURCES = ("A", "B", "C", "D", "E", "B_continued", "F")
SOURCE_ORDER = ("scratch",) + SOURCES
PAIRS_AFTER = [("B", "A"), ("C", "A"), ("D", "B"), ("D", "C"), ("E", "A"), ("B_continued", "B"),
               ("F", "B_continued"), ("F", "B")] + [(s, "scratch") for s in SOURCES]
METRICS = cs.METRICS


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ft_root", type=Path, required=True, help="FT_ROOT of run_finetune_v3.sh")
    p.add_argument("--run_root", type=Path, default=None, help="Formal RUN_ROOT (for <run_root>/final_eval)")
    p.add_argument("--mode", choices=["formal", "smoke"], default="formal")
    for d in DOMAINS:
        p.add_argument(f"--{d.lower()}_root", default=str(DEFAULT_DATA / d))
    p.add_argument("--resamples", type=int, default=1000)
    p.add_argument("--bootstrap_seed", type=int, default=20261207)
    p.add_argument("--cell_m", type=float, default=3000.0)
    return p.parse_args(argv)


def model_name(key):
    source, ft_domain, k = key
    return source if ft_domain is None else f"{source}+FT_{ft_domain}_k{k}"


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load(args):
    """groups[(model key, test domain, seed)] -> per-image rows; plus data signatures per test domain."""
    groups, signatures, notes = defaultdict(list), defaultdict(set), []
    for path in sorted(args.ft_root.glob(f"G_*/seed_*/{args.mode}/per_image/*.jsonl")):
        rows = read_rows(path)
        if not rows:
            continue
        r0 = rows[0]
        key = ((r0["source"], r0["ft_domain"], int(r0["label_budget"])), r0["domain"], int(r0["seed"]))
        groups[key] = rows
        metrics_path = path.parent.parent / "metrics" / f"{r0['domain']}.json"
        if metrics_path.is_file():
            signatures[r0["domain"]].add(json.dumps(json.loads(metrics_path.read_text(encoding="utf-8"))["data_signature"], sort_keys=True))
    if not groups:
        raise ValueError(f"No fine-tuning results under {args.ft_root} (mode {args.mode}); run run_finetune_v3.sh")
    final = args.run_root / "final_eval" if args.run_root else None
    if final and (final / "per_image").is_dir():
        for path in sorted((final / "per_image").glob("*__main__*.jsonl")):
            rows = read_rows(path)
            if not rows or rows[0]["experiment"] not in SOURCES:
                continue
            r0 = rows[0]
            groups[((r0["experiment"], None, None), r0["domain"], int(r0["seed"]))] = rows
            metrics_path = final / "metrics" / f"{path.stem}.json"
            if metrics_path.is_file():
                signatures[r0["domain"]].add(json.dumps(json.loads(metrics_path.read_text(encoding="utf-8"))["data_signature"], sort_keys=True))
    else:
        notes.append("No <run_root>/final_eval results: before-fine-tuning numbers and paired gains are omitted "
                     "(run run_final_eval_v3.sh first).")
    for d, sigs in signatures.items():
        if len(sigs) > 1:
            raise ValueError(f"{d} test data differ between fine-tuning and final evaluation results")
    return groups, notes


def main(argv=None):
    args = parse_args(argv)
    groups, notes = load(args)
    roots = {d: Path(getattr(args, f"{d.lower()}_root")) for d in DOMAINS}
    present = {k[1] for k in groups}
    meta = {d: load_metadata(roots[d]) for d in DOMAINS if d in present}

    # Resampling units and weights per test set: the procedure of compute_statistics.py
    units, unit_kind, weights = {}, {}, {}
    for di, d in enumerate(DOMAINS):
        rows_d = {r["chip"]: r for (m, dd, s), rows in groups.items() if dd == d for r in rows}
        if not rows_d:
            continue
        chips = sorted(rows_d)
        mapping, kinds = {}, set()
        for c in chips:
            u, kind = cs.unit_of(d, rows_d[c], meta[d].get(c, {}), args.cell_m)
            mapping[c] = u
            kinds.add(kind)
        names = sorted(set(mapping.values()))
        index = {u: i for i, u in enumerate(names)}
        units[d] = {c: index[mapping[c]] for c in chips}
        unit_kind[d] = dict(kinds=sorted(kinds), n_units=len(names), n_images=len(chips))
        rng = np.random.default_rng(np.random.SeedSequence([args.bootstrap_seed, di]))
        draws = rng.integers(0, len(names), size=(args.resamples, len(names)))
        weights[d] = np.stack([np.bincount(row, minlength=len(names)) for row in draws]).astype(np.float64)

    boot, point, chipset, per_seed = {}, {}, {}, []
    for key in sorted(groups, key=lambda k: (SOURCE_ORDER.index(k[0][0]), str(k[0][1]), k[0][2] or 0, DOMAINS.index(k[1]), k[2])):
        model, d, s = key
        rows = groups[key]
        sums = np.zeros((unit_kind[d]["n_units"], 3))
        for r in rows:
            sums[units[d][r["chip"]]] += (r["tp"], r["fp"], r["fn"])
        boot[key] = cs.iou_from(weights[d] @ sums)
        m = cs.entry_metrics(rows)
        point[key] = m
        chipset[key] = frozenset(r["chip"] for r in rows)
        lo, hi = cs.ci(boot[key])
        source, ft_domain, k = model
        per_seed.append(dict(model=model_name(model), stage="after" if ft_domain else "before", source=source,
                             ft_domain=ft_domain or "", label_budget=k or "", test=d, seed=s, **m,
                             pv_iou_ci_low=lo, pv_iou_ci_high=hi))

    seeds_of = defaultdict(set)
    for (model, d, s) in groups:
        seeds_of[(model, d)].add(s)

    summary = []
    for (model, d) in sorted(seeds_of, key=lambda x: (SOURCE_ORDER.index(x[0][0]), str(x[0][1]), x[0][2] or 0, DOMAINS.index(x[1]))):
        seeds = sorted(seeds_of[(model, d)])
        item = dict(model=model_name(model), stage="after" if model[1] else "before", source=model[0],
                    ft_domain=model[1] or "", label_budget=model[2] or "", test=d,
                    seeds=" ".join(map(str, seeds)), n_seeds=len(seeds), samples=point[(model, d, seeds[0])]["samples"])
        for metric in METRICS:
            values = [point[(model, d, s)][metric] for s in seeds]
            item[f"{metric}_mean"] = statistics.mean(values)
            item[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else None
        item["pv_iou_mean_ci_low"], item["pv_iou_mean_ci_high"] = cs.ci(np.mean([boot[(model, d, s)] for s in seeds], axis=0))
        summary.append(item)

    def combine(kind, name, d, terms, extra=None):
        """Paired linear combination of models on test set d: sum(coef * PV IoU)."""
        seeds = sorted(set.intersection(*[seeds_of.get((m, d), set()) for _, m in terms]))
        seeds = [s for s in seeds if len({chipset[(m, d, s)] for _, m in terms}) == 1]
        if not seeds:
            return None
        values = {s: sum(c * point[(m, d, s)]["pv_iou"] for c, m in terms) for s in seeds}
        dists = {s: sum(c * boot[(m, d, s)] for c, m in terms) for s in seeds}
        row = dict(kind=kind, comparison=name, test=d, **(extra or {}), seeds=" ".join(map(str, seeds)),
                   mean_diff=statistics.mean(values.values()))
        row["mean_diff_ci_low"], row["mean_diff_ci_high"] = cs.ci(np.mean(list(dists.values()), axis=0))
        row["direction_consistent"] = len({np.sign(v) for v in values.values()}) == 1
        for s in seeds:
            lo, hi = cs.ci(dists[s])
            row[f"seed{s}_diff"], row[f"seed{s}_ci"] = values[s], f"[{lo:.4f}, {hi:.4f}]"
        return row

    after_models = sorted({m for (m, d, s) in groups if m[1]}, key=lambda m: (m[1], m[2], SOURCE_ORDER.index(m[0])))
    budgets = defaultdict(set)  # (source, ft_domain) -> budgets
    for m in after_models:
        budgets[(m[0], m[1])].add(m[2])
    comparisons = []

    def add(row):
        if row:
            comparisons.append(row)

    for m in after_models:  # gain: after - before on every evaluated test set
        source, ft_domain, k = m
        if source == "scratch":
            continue
        for d in DOMAINS:
            if (m, d) in seeds_of:
                role = "target" if d == ft_domain else ("forgetting_CA" if d == "CA" else "other_target")
                add(combine("gain", f"{model_name(m)} - {source}", d, [(1, m), (-1, (source, None, None))],
                            dict(source=source, ft_domain=ft_domain, label_budget=k, test_role=role)))
    for ft_domain in ("CT", "NY"):
        ks = sorted({m[2] for m in after_models if m[1] == ft_domain})
        for k in ks:
            for x, y in PAIRS_AFTER:
                mx, my = (x, ft_domain, k), (y, ft_domain, k)
                for d in DOMAINS:
                    add(combine("after_pair", f"{model_name(mx)} - {model_name(my)}", d, [(1, mx), (-1, my)],
                                dict(ft_domain=ft_domain, label_budget=k)))
                    if y != "scratch":
                        add(combine("gap_change", f"({x} - {y}) after FT_{ft_domain}_k{k} minus before", d,
                                    [(1, mx), (-1, my), (-1, (x, None, None)), (1, (y, None, None))],
                                    dict(ft_domain=ft_domain, label_budget=k)))
            add(combine("labels_vs_uda", f"{model_name(('B', ft_domain, k))} - F", ft_domain,
                        [(1, ("B", ft_domain, k)), (-1, ("F", None, None))], dict(ft_domain=ft_domain, label_budget=k)))
    for (source, ft_domain), ks in sorted(budgets.items(), key=lambda x: (x[0][1], SOURCE_ORDER.index(x[0][0]))):
        ks = sorted(ks)
        for k1, k2 in zip(ks, ks[1:]):
            m1, m2 = (source, ft_domain, k1), (source, ft_domain, k2)
            add(combine("budget_step", f"{model_name(m2)} - {model_name(m1)}", ft_domain, [(1, m2), (-1, m1)],
                        dict(source=source, ft_domain=ft_domain, label_budget=k2)))

    # CT/NY macro: before = (CT test + NY test) / 2; after = (FT_CT on CT test + FT_NY on NY test) / 2
    macro = []
    for source in SOURCE_ORDER:
        ks = sorted(budgets.get((source, "CT"), set()) & budgets.get((source, "NY"), set()))
        before_ct, before_ny = (source, None, None), (source, None, None)
        has_before = source != "scratch" and seeds_of.get((before_ct, "CT")) and seeds_of.get((before_ny, "NY"))
        for k in ks:
            a_ct, a_ny = (source, "CT", k), (source, "NY", k)
            seeds = sorted(seeds_of.get((a_ct, "CT"), set()) & seeds_of.get((a_ny, "NY"), set()))
            if not seeds:
                continue
            after_vals = [(point[(a_ct, "CT", s)]["pv_iou"] + point[(a_ny, "NY", s)]["pv_iou"]) / 2 for s in seeds]
            after_dist = np.mean([(boot[(a_ct, "CT", s)] + boot[(a_ny, "NY", s)]) / 2 for s in seeds], axis=0)
            row = dict(source=source, label_budget=k, seeds=" ".join(map(str, seeds)),
                       after_macro_pv_iou_mean=statistics.mean(after_vals),
                       after_macro_pv_iou_std=statistics.stdev(after_vals) if len(after_vals) > 1 else None)
            row["after_ci_low"], row["after_ci_high"] = cs.ci(after_dist)
            if has_before:
                paired = [s for s in seeds if s in seeds_of[(before_ct, "CT")] and s in seeds_of[(before_ny, "NY")]
                          and chipset[(before_ct, "CT", s)] == chipset[(a_ct, "CT", s)]
                          and chipset[(before_ny, "NY", s)] == chipset[(a_ny, "NY", s)]]
                if paired:
                    before_vals = [(point[(before_ct, "CT", s)]["pv_iou"] + point[(before_ny, "NY", s)]["pv_iou"]) / 2 for s in paired]
                    gain_dist = np.mean([(boot[(a_ct, "CT", s)] - boot[(before_ct, "CT", s)]
                                          + boot[(a_ny, "NY", s)] - boot[(before_ny, "NY", s)]) / 2 for s in paired], axis=0)
                    row.update(before_seeds=" ".join(map(str, paired)), before_macro_pv_iou_mean=statistics.mean(before_vals),
                               macro_gain_mean=statistics.mean(
                                   [(point[(a_ct, "CT", s)]["pv_iou"] + point[(a_ny, "NY", s)]["pv_iou"]) / 2
                                    - (point[(before_ct, "CT", s)]["pv_iou"] + point[(before_ny, "NY", s)]["pv_iou"]) / 2
                                    for s in paired]))
                    row["macro_gain_ci_low"], row["macro_gain_ci_high"] = cs.ci(gain_dist)
            macro.append(row)

    # Overview: seed means of PV IoU, one row per source and budget
    mean_iou = {(r["model"], r["test"]): r["pv_iou_mean"] for r in summary}
    overview = []
    for source in SOURCE_ORDER:
        ks = sorted(budgets.get((source, "CT"), set()) | budgets.get((source, "NY"), set()))
        for k in ks:
            row = dict(source=source, label_budget=k)
            for d in DOMAINS:
                row[f"{d}_before"] = mean_iou.get((source, d)) if source != "scratch" else None
            for ft in ("CT", "NY"):
                name = model_name((source, ft, k))
                for d in DOMAINS:
                    row[f"{d}_after_FT_{ft}"] = mean_iou.get((name, d))
            for ft in ("CT", "NY"):
                after, before = row[f"{ft}_after_FT_{ft}"], row[f"{ft}_before"]
                row[f"{ft}_gain"] = after - before if after is not None and before is not None else None
            overview.append(row)

    out = args.ft_root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("per_seed", per_seed), ("summary", summary), ("overview", overview),
                       ("ct_ny_macro", macro), ("comparisons", comparisons)):
        if rows:
            fields = list(dict.fromkeys(k for r in rows for k in r))
            with (out / f"{name}.csv").open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
    report = dict(protocol=3, mode=args.mode, resamples=args.resamples, bootstrap_seed=args.bootstrap_seed,
                  cell_m=args.cell_m, resampling_units=unit_kind, per_seed=per_seed, summary=summary,
                  overview=overview, ct_ny_macro=macro, comparisons=comparisons,
                  notes=notes + ["Protocol 3 uses target labels; report it separately from protocols 1 and 2.",
                                 "Three seeds are not used for significance tests; each seed also draws its own labeled tiles.",
                                 "Intervals reflect test-set sampling (resampled spatial units); seed std reflects training and label-subset randomness."])
    (out / "statistics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for note in notes:
        print(note, flush=True)
    print(f"Protocol 3 statistics written to {out}", flush=True)
    return report


if __name__ == "__main__":
    main()
