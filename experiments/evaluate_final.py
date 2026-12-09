"""v3.1 final evaluation, run once after every training setting is fixed.

Evaluates the selected checkpoints of all completed formal runs on CA test, CT test and
NY test (same sliding-window rule as CA val: tile 512, stride 256, threshold 0.5):
  A, B, C, D, E          main = CA-val-best EMA/Teacher   (aux = last-step raw/Student, --include_aux)
  B_continued, F, F_CT, F_NY  main = Teacher at the last step, secondary = CA-val-best Teacher
  B_BN                   main = BN-re-estimated B Teacher
Outputs under <run_root>/final_eval: per-image rows (pixel and array-level counts), pooled
metrics per model and test set, the fixed visual selection and comparison figures.
Bootstrap intervals and paired differences: analysis/compute_statistics.py.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from common.datasets_and_eval import EvalImageDataset, confusion, pooled_metrics, predict_full_image
from common.image_store import ImageStore
from common.objects import object_stats
from common.protocol_v3 import (add_data_args, data_signature, digest, load_metadata, read_json, test_records,
                                verify_processed, ca_city)
from common.trainers import eval_loader, load_checkpoint
from common.v2_training import TRAINING_SPEC, build_eval_unet_from_config
from common.visuals import (FailureCollector, comparison_figure, prob_to_u8, typical_selection,
                            window_cache_name)
from common.xla_compat import get_device

EXPERIMENTS = [  # name, directory, subdirectory, protocol
    ("B", "exp_B", "", 1), ("A", "exp_A", "", 1), ("C", "exp_C", "finetune", 1), ("D", "exp_D", "", 1),
    ("E", "exp_E", "", 1), ("B_continued", "exp_B_continued", "", 1), ("F", "exp_F", "", 2),
    ("F_CT", "exp_F_CT", "", 2), ("F_NY", "exp_F_NY", "", 2), ("B_BN", "exp_B_BN", "", 2)]
CONTINUATION = {"B_continued", "F", "F_CT", "F_NY"}
DOMAINS = ("CA", "CT", "NY")
FIGURE_GROUPS = {"protocol1": ["A", "B", "E"], "protocol2": ["B", "B_continued", "B_BN", "F"]}
TILE, STRIDE, THRESHOLD, COVERAGE = 512, 256, 0.5, 0.5


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_data_args(p)
    p.add_argument("--run_root", required=True)
    p.add_argument("--device", choices=["tpu", "cpu", "cuda"], default="tpu")
    p.add_argument("--tile_batch", type=int, default=8)
    p.add_argument("--eval_workers", type=int, default=2)
    p.add_argument("--cache_dir", default=None)
    p.add_argument("--include_aux", action="store_true", help="Also evaluate last-step raw/Student weights")
    p.add_argument("--size_bins", default=None, help="Default <run_root>/array_size_bins.json")
    p.add_argument("--vis_seed", type=int, default=42)
    p.add_argument("--typical_count", type=int, default=5)
    p.add_argument("--failure_count", type=int, default=3)
    p.add_argument("--skip_figures", action="store_true")
    return p.parse_args(argv)


def discover(run_root, include_aux):
    entries, skipped = [], []
    for name, directory, subdir, protocol in EXPERIMENTS:
        for seed_dir in sorted((Path(run_root) / directory).glob("seed_*")):
            run = seed_dir / "formal" / subdir if subdir else seed_dir / "formal"
            summary_path = run / "metrics_summary.json"
            if not summary_path.is_file():
                continue
            summary = read_json(summary_path)
            if summary.get("mode") != "formal" or summary.get("config", {}).get("training_spec") != TRAINING_SPEC:
                skipped.append(str(run))
                continue
            seed = int(summary["seed"])
            if name in CONTINUATION:
                rules = [("main", run / "final_model.pth", "state_dict"), ("secondary", run / "best_model.pth", "state_dict")]
            elif name == "B_BN":
                rules = [("main", run / "final_model.pth", "state_dict")]
            else:
                rules = [("main", run / "best_model.pth", "state_dict")]
                if include_aux:
                    rules.append(("aux", run / "final_model.pth", "aux_state_dict"))
            for rule, path, key in rules:
                if not path.is_file():
                    raise FileNotFoundError(f"Completed run lacks {path}")
                entries.append(dict(experiment=name, seed=seed, rule=rule, protocol=protocol, checkpoint=str(path),
                                    state_key=key, id=f"{name}__seed{seed}__{rule}"))
    return entries, skipped


def ordered(entries, vis_seed):
    first = [e for e in entries if e["experiment"] == "B" and e["seed"] == vis_seed and e["rule"] == "main"]
    return first + [e for e in entries if e not in first]


def aggregate(rows):
    tp, fp, fn, tn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "tn"))
    out = pooled_metrics(tp, fp, fn, tn, samples=len(rows))
    obj = {k: sum(r["objects"][k] for r in rows) for k in ("n_ref", "n_ref_detected", "n_pred", "n_pred_correct")}
    by_bin = np.sum([r["objects"]["n_ref_by_bin"] for r in rows], axis=0).tolist()
    det_bin = np.sum([r["objects"]["detected_by_bin"] for r in rows], axis=0).tolist()
    out["array_recall"] = obj["n_ref_detected"] / obj["n_ref"] if obj["n_ref"] else 0.0
    out["array_precision"] = obj["n_pred_correct"] / obj["n_pred"] if obj["n_pred"] else 0.0
    out["array_recall_by_size"] = {b: (d / n if n else None) for b, d, n in zip(("small", "medium", "large"), det_bin, by_bin)}
    out["array_counts"] = dict(obj, n_ref_by_bin=by_bin, detected_by_bin=det_bin)
    nonempty = [r for r in rows if not r["ref_empty"]]
    ious = [r["tp"] / (r["tp"] + r["fp"] + r["fn"]) for r in nonempty if r["tp"] + r["fp"] + r["fn"]]
    out["per_image_pv_iou_mean_nonempty"] = float(np.mean(ious)) if ious else None
    empty = [r for r in rows if r["ref_empty"]]
    out["empty_reference_images"] = len(empty)
    out["empty_reference_correct"] = sum(1 for r in empty if r["pred_pv_pixels"] == 0)
    out["empty_reference_fp_pixels"] = int(sum(r["fp"] for r in empty))
    return out


def main(argv=None):
    args = parse_args(argv)
    run_root = Path(args.run_root)
    out = run_root / "final_eval"
    for sub in ("per_image", "metrics", "vis_cache", "figures"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    roots = {"CA": Path(args.ca_root), "CT": Path(args.ct_root), "NY": Path(args.ny_root)}
    for d in DOMAINS:
        verify_processed(roots[d], d)
    signatures = {d: data_signature(roots[d]) for d in DOMAINS}
    lock_path = out / "eval_lock.json"
    if lock_path.is_file():
        if read_json(lock_path)["data_signature"] != signatures:
            raise ValueError("Test data changed since the first final evaluation; this protocol evaluates once")
    else:
        lock_path.write_text(json.dumps(dict(data_signature=signatures, started=time.strftime("%Y-%m-%d %H:%M:%S"),
                                             rule=dict(tile=TILE, stride=STRIDE, threshold=THRESHOLD)), indent=2),
                             encoding="utf-8")
    bins_path = Path(args.size_bins) if args.size_bins else run_root / "array_size_bins.json"
    if not bins_path.is_file():
        raise FileNotFoundError(f"{bins_path} missing; run analysis/array_size_bins.py (CA train masks only)")
    bins = read_json(bins_path)["thresholds"]
    store = ImageStore(args.cache_dir)
    records = {d: test_records(roots[d], d) for d in DOMAINS}
    meta = {d: load_metadata(roots[d]) for d in DOMAINS}

    vis_path = out / "vis_selection.json"
    vis = read_json(vis_path) if vis_path.is_file() else dict(seed=args.vis_seed, typical={}, failure={})
    if vis["seed"] != args.vis_seed:
        raise ValueError("vis_seed differs from the existing visual selection")
    for i, d in enumerate(DOMAINS):  # fixed before any prediction is made
        if d not in vis["typical"]:
            vis["typical"][d] = typical_selection(records[d], roots[d], store, args.vis_seed, i, args.typical_count)
    vis_path.write_text(json.dumps(vis, indent=2), encoding="utf-8")

    entries, skipped = discover(run_root, args.include_aux)
    if skipped:
        print(f"Skipped non-formal or non-{TRAINING_SPEC} runs: {skipped}", flush=True)
    if not entries:
        raise ValueError(f"No completed formal {TRAINING_SPEC} runs under {run_root}")
    device = get_device(args.device)
    settings = dict(tile=TILE, stride=STRIDE, threshold=THRESHOLD, coverage=COVERAGE, size_bins=bins)
    figure_models = {m for group in FIGURE_GROUPS.values() for m in group}
    for entry in ordered(entries, args.vis_seed):
        sha = digest(entry["checkpoint"])
        todo = [d for d in DOMAINS if not _done(out, entry, d, sha, settings)]
        if not todo:
            continue
        ckpt = load_checkpoint(entry["checkpoint"])
        cfg = ckpt["config"]
        if cfg.get("data_signature") != signatures["CA"]:
            raise ValueError(f"{entry['id']} was trained on different CA data than is evaluated now")
        for d, sig in (cfg.get("target_data_signature") or {}).items():
            if sig != signatures[d]:
                raise ValueError(f"{entry['id']} adapted on different {d} data than is evaluated now")
        model = build_eval_unet_from_config(cfg, cfg["base_channels"])
        model.load_state_dict(ckpt[entry["state_key"]], strict=True)
        model = model.to(device).eval()
        collect_vis = entry["seed"] == args.vis_seed and entry["rule"] == "main" and entry["experiment"] in figure_models
        for d in todo:
            started = time.time()
            is_failure_source = collect_vis and entry["experiment"] == "B" and d not in vis["failure"]
            failures = FailureCollector(args.failure_count, TILE) if is_failure_source else None
            windows = {}
            if collect_vis:
                for w in vis["typical"][d] + vis["failure"].get(d, []):
                    windows.setdefault(w["chip"], []).append(w)
            rows = []
            loader = eval_loader(EvalImageDataset(roots[d], records[d], store), args.eval_workers)
            for item in loader:
                chip = item["chip"]
                image, mask = item["image"].numpy(), item["mask"].numpy()
                prob = predict_full_image(model, image, device, TILE, STRIDE, args.tile_batch)
                tp, fp, fn, tn = confusion(prob, mask)
                pred, valid = prob >= THRESHOLD, mask != 255
                row = dict(experiment=entry["experiment"], seed=entry["seed"], rule=entry["rule"],
                           protocol=entry["protocol"], domain=d, chip=chip, tp=tp, fp=fp, fn=fn, tn=tn,
                           ref_pv_pixels=int(((mask == 1) & valid).sum()), pred_pv_pixels=int((pred & valid).sum()),
                           objects=object_stats(mask == 1, pred, bins, valid, COVERAGE),
                           block=meta[d].get(chip, {}).get("block"))
                row["ref_empty"] = row["ref_pv_pixels"] == 0
                if d == "CA":
                    row["city"] = ca_city(meta[d].get(chip, {}))
                rows.append(row)
                for w in windows.get(chip, []):
                    np.save(out / "vis_cache" / window_cache_name(entry["experiment"], d, w),
                            prob_to_u8(prob[w["y0"]:w["y0"] + w["size"], w["x0"]:w["x0"] + w["size"]]))
                if failures is not None:
                    failures.add(chip, prob, mask)
            if failures is not None:
                vis["failure"][d] = failures.selection()
                for w in failures.crops():
                    np.save(out / "vis_cache" / window_cache_name("B", d, w), w["crop"])
                vis_path.write_text(json.dumps(vis, indent=2), encoding="utf-8")
            per_image = out / "per_image" / f"{entry['id']}__{d}.jsonl"
            per_image.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            metrics = dict(entry, domain=d, checkpoint_sha256=sha, settings=settings, data_signature=signatures[d],
                           metrics=aggregate(rows), seconds=round(time.time() - started, 1))
            (out / "metrics" / f"{entry['id']}__{d}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            m = metrics["metrics"]
            print(f"{entry['id']} {d}: pv_iou={m['pv_iou']:.4f} dice={m['pv_dice']:.4f} "
                  f"array_recall={m['array_recall']:.3f} n={m['samples']} ({metrics['seconds']} s)", flush=True)
        del model
    if not args.skip_figures:
        make_figures(out, vis, roots, records, store)
    print(f"Final evaluation complete: {out}. Next: python analysis/compute_statistics.py {run_root}", flush=True)


def _done(out, entry, domain, sha, settings):
    path = out / "metrics" / f"{entry['id']}__{domain}.json"
    if not path.is_file():
        return False
    old = read_json(path)
    return old.get("checkpoint_sha256") == sha and old.get("settings") == json.loads(json.dumps(settings))


def make_figures(out, vis, roots, records, store):
    made = 0
    for d in DOMAINS:
        by_chip = {r["chip"]: r for r in records[d]}
        for w in vis["typical"].get(d, []) + vis["failure"].get(d, []):
            rec = by_chip[w["chip"]]
            image, mask = None, None
            for group, models in FIGURE_GROUPS.items():
                probs = []
                for m in models:
                    path = out / "vis_cache" / window_cache_name(m, d, w)
                    if path.is_file():
                        probs.append((m, np.load(path)))
                if not probs:
                    continue
                if image is None:
                    image = np.asarray(store.image(roots[d] / rec["image"]))
                    mask = np.asarray(store.mask(roots[d] / rec["mask"]))
                name = f"{w['kind']}_{Path(w['chip']).stem}_{w['y0']}_{w['x0']}.png"
                title = f"{d} test, {w['kind']}, {w['chip']} window y={w['y0']} x={w['x0']} ({group}, seed {vis['seed']})"
                comparison_figure(out / "figures" / d / group / name, title, image, mask, w, probs)
                made += 1
    print(f"Figures written: {made}", flush=True)


if __name__ == "__main__":
    main()
