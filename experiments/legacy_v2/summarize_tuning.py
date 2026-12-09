"""Summarize v2 --tuning_run results (Vegas val only) found under a sweep directory.

Usage: python summarize_tuning.py <WORK_BASE>
Looks for <WORK_BASE>/**/seed_*/tuning/history.jsonl and prints one row per run:
experiment, lr, batch size, best Vegas val building IoU (and its step), last IoU,
whether the curve was still rising over the last two evaluations, and the last grad norm.
No torch import; safe to run on any machine with Python 3.
"""
import json
import sys
from pathlib import Path


def summarize(base):
    rows = []
    for hist in sorted(Path(base).rglob("seed_*/tuning/history.jsonl")):
        run_dir = hist.parent
        cfg_path = run_dir / "run_config.json"
        if not cfg_path.is_file():
            cfg_path = run_dir / "finetune" / "run_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        records = [json.loads(x) for x in hist.read_text(encoding="utf-8").splitlines() if x.strip()]
        records = [r for r in records if "vegas_val" in r]
        if not records:
            continue
        ious = [float(r["vegas_val"]["building_iou"]) for r in records]
        best_i = max(range(len(ious)), key=ious.__getitem__)
        exp = next((p.name for p in hist.parents if p.name.startswith("exp_")), cfg.get("method", "?"))
        rows.append(dict(
            experiment=exp,
            lr=cfg.get("lr"),
            batch_size=cfg.get("batch_size"),
            momentum=(cfg.get("optimizer_config") or {}).get("momentum"),
            best_iou=ious[best_i],
            best_iter=records[best_i]["iter"],
            last_iou=ious[-1],
            still_rising=len(ious) >= 2 and ious[-1] > ious[-2],
            last_grad_norm=records[-1].get("grad_norm"),
            run_dir=str(run_dir),
        ))
    return rows


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        raise SystemExit("Usage: python summarize_tuning.py <WORK_BASE>")
    rows = summarize(argv[0])
    if not rows:
        print("No tuning runs with history.jsonl found.")
        return rows
    rows.sort(key=lambda r: (r["experiment"], -r["best_iou"]))
    header = f"{'exp':<8}{'lr':>9}{'bs':>5}{'mom':>6}{'best IoU':>10}{'@iter':>8}{'last IoU':>10}{'rising':>8}{'gnorm':>9}"
    print(header)
    print("-" * len(header))
    for r in rows:
        gn = "" if r["last_grad_norm"] is None else f"{r['last_grad_norm']:.3f}"
        print(f"{r['experiment']:<8}{str(r['lr']):>9}{str(r['batch_size']):>5}{str(r['momentum']):>6}"
              f"{r['best_iou']*100:>9.2f}%{r['best_iter']:>8}{r['last_iou']*100:>9.2f}%"
              f"{('yes' if r['still_rising'] else 'no'):>8}{gn:>9}")
    print("\nChoose lr per the Vegas val best IoU (never NC). If 'rising' is yes, the budget was too short.")
    return rows


if __name__ == "__main__":
    main()
