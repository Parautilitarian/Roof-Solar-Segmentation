"""Headless report and poster figure generation, source CSV export, provenance manifest, and captions.

Generates vector PDF/SVG and 300-dpi PNG figures using Matplotlib's Agg backend.
Never fabricates missing results or zero-fills absent groups, and gracefully produces
a planned-design diagram and availability/omission manifest when no runs are verified.
"""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import math
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

try:
    from . import analysis_core as core
except ImportError:
    import analysis_core as core


FIGURE_ORDER: tuple[str, ...] = (
    "fig_01_experimental_design",
    "fig_02_data_splits",
    "fig_03_vegas_val_and_test",
    "fig_04_nc_charlotte",
    "fig_05_paired_deltas",
    "fig_06_b_bcontinued_f_fairness",
    "fig_07_training_curves",
    "fig_08_pseudo_label_diagnostics",
    "fig_09_per_chip_distributions",
    "fig_10_runtime_summary",
    "fig_11_qualitative_nc_panels",
    "fig_12_posthoc_failure_cases",
)

DEFAULT_PALETTE: dict[str, str] = {
    "A": "#56B4E9",
    "B": "#0072B2",
    "B-continued": "#009E73",
    "C": "#E69F00",
    "D": "#D55E00",
    "E": "#7F7F7F",
    "F": "#CC79A7",
}

SHORT_LABELS: dict[str, str] = {
    "A": "A\n(Few-Shot)",
    "B": "B\n(Vegas MT)",
    "B-continued": "B-cont.\n(Control)",
    "C": "C\n(SimCLR+Sup)",
    "D": "D\n(SimCLR+MT)",
    "E": "E\n(Full Ref.)",
    "F": "F\n(NC UDA)",
}


def _to_float(val: Any) -> float | None:
    if val is None or val == "" or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _to_int(val: Any) -> int | None:
    if val is None or val == "" or isinstance(val, bool):
        return None
    try:
        f = float(val)
        if not math.isfinite(f):
            return None
        return int(f)
    except (TypeError, ValueError):
        return None


def _to_bool(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if val is None or val == "":
        return None
    s = str(val).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return None


def _to_json_val(val: Any) -> Any:
    if isinstance(val, (list, dict)):
        return val
    if val is None or val == "":
        return None
    if isinstance(val, str):
        try:
            import json

            return json.loads(val)
        except Exception:
            return val
    return val


def _apply_rc_style(config: dict[str, Any], variant: str = "report") -> None:
    plot_cfg = config.get("plotting", {})
    font_family = str(plot_cfg.get("font_family") or "DejaVu Sans")
    base_size = float(
        plot_cfg.get("poster_font_size", 14)
        if variant == "poster"
        else plot_cfg.get("report_font_size", 10)
    )
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [font_family, "DejaVu Sans", "Arial"],
            "font.size": base_size,
            "axes.titlesize": base_size * 1.15,
            "axes.labelsize": base_size,
            "xtick.labelsize": base_size * 0.9,
            "ytick.labelsize": base_size * 0.9,
            "legend.fontsize": base_size * 0.85,
            "figure.titlesize": base_size * 1.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "path",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def _palette(config: dict[str, Any]) -> dict[str, str]:
    merged = dict(DEFAULT_PALETTE)
    custom = (config.get("plotting") or {}).get("palette") or {}
    for k, v in custom.items():
        if v:
            merged[str(k)] = str(v)
    return merged


def _save_figure_variants(
    fig_id: str,
    render_fn: Any,
    out_dir: Path,
    config: dict[str, Any],
    formats: list[str],
    png_dpi: int,
    poster_subset: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    plot_cfg = config.get("plotting", {})
    rep_dir = out_dir / str(plot_cfg.get("report_figures_subdir") or "report_figures")
    pos_dir = out_dir / str(plot_cfg.get("poster_figures_subdir") or "poster_figures")
    rep_dir.mkdir(parents=True, exist_ok=True)
    if fig_id in poster_subset:
        pos_dir.mkdir(parents=True, exist_ok=True)

    report_files: list[dict[str, Any]] = []
    poster_files: list[dict[str, Any]] = []

    variants = [("report", rep_dir, report_files)]
    if fig_id in poster_subset:
        variants.append(("poster", pos_dir, poster_files))

    for variant, target_dir, target_list in variants:
        _apply_rc_style(config, variant=variant)
        fig = render_fn(variant)
        try:
            for fmt in formats:
                fmt_clean = str(fmt).lower().lstrip(".")
                fpath = target_dir / f"{fig_id}.{fmt_clean}"
                save_kwargs: dict[str, Any] = {"bbox_inches": "tight", "pad_inches": 0.15}
                if fmt_clean == "png":
                    save_kwargs["dpi"] = png_dpi
                fig.savefig(fpath, format=fmt_clean, **save_kwargs)
                target_list.append(
                    {
                        "path": str(fpath.relative_to(out_dir)).replace("\\", "/"),
                        "format": fmt_clean,
                        "sha256": core.sha256_file(fpath),
                        "variant": variant,
                    }
                )
        finally:
            plt.close(fig)

    return report_files, poster_files


def _load_inputs(
    config: dict[str, Any],
    input_dir: Path | None,
    output_dir: Path,
    source_inventory: dict[str, Any] | None,
    data_audit: dict[str, Any] | None,
    summary_statistics_rows: list[dict[str, Any]] | None,
    paired_deltas_rows: list[dict[str, Any]] | None,
    comparability_audit_rows: list[dict[str, Any]] | None,
    per_chip_rows: list[dict[str, Any]] | None,
    metrics_per_seed_rows: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    search_dir = input_dir if input_dir is not None else output_dir
    inv = source_inventory
    da = data_audit
    sum_rows = summary_statistics_rows
    pd_rows = paired_deltas_rows
    ca_rows = comparability_audit_rows
    pc_rows = per_chip_rows
    mps_rows = metrics_per_seed_rows

    if inv is None and (search_dir / "source_inventory.json").is_file():
        loaded, err = core.safe_read_json(search_dir / "source_inventory.json")
        if err or not isinstance(loaded, dict):
            raise ValueError(f"Failed to read source_inventory.json: {err}")
        inv = loaded
    if da is None and (search_dir / "data_audit.json").is_file():
        loaded, err = core.safe_read_json(search_dir / "data_audit.json")
        if err or not isinstance(loaded, dict):
            raise ValueError(f"Failed to read data_audit.json: {err}")
        da = loaded

    if inv is None or da is None:
        if input_dir is not None and inv is None:
            raise FileNotFoundError(f"Missing source_inventory.json in {search_dir}")
        try:
            from . import collect_results as collector
        except ImportError:
            import collect_results as collector

        col = collector.run_collection(config, output_dir=output_dir, write_outputs=False)
        if inv is None:
            inv = col["source_inventory"]
        if da is None:
            da = col["data_audit"]
        if mps_rows is None:
            mps_rows = col["metrics_per_seed_rows"]
        if pc_rows is None:
            pc_rows = col["per_chip_rows"]

    if sum_rows is None and (search_dir / "summary_statistics.csv").is_file():
        sum_rows = core.read_csv_rows(search_dir / "summary_statistics.csv")
    if pd_rows is None and (search_dir / "paired_deltas.csv").is_file():
        pd_rows = core.read_csv_rows(search_dir / "paired_deltas.csv")
    if ca_rows is None and (search_dir / "comparability_audit.csv").is_file():
        ca_rows = core.read_csv_rows(search_dir / "comparability_audit.csv")
    if pc_rows is None and (search_dir / "per_chip_metrics.csv").is_file():
        pc_rows = core.read_csv_rows(search_dir / "per_chip_metrics.csv")
    if mps_rows is None and (search_dir / "metrics_per_seed.csv").is_file():
        mps_rows = core.read_csv_rows(search_dir / "metrics_per_seed.csv")

    if sum_rows is None or pd_rows is None or ca_rows is None:
        try:
            from . import compute_statistics as stats_mod
        except ImportError:
            import compute_statistics as stats_mod

        st = stats_mod.run_statistics(
            config,
            input_dir=input_dir,
            output_dir=output_dir,
            write_outputs=False,
            source_inventory=inv,
            data_audit=da,
        )
        if sum_rows is None:
            sum_rows = st["summary_statistics_rows"]
        if pd_rows is None:
            pd_rows = st["paired_deltas_rows"]
        if ca_rows is None:
            ca_rows = st["comparability_audit_rows"]

    if mps_rows is None:
        try:
            from . import collect_results as collector
        except ImportError:
            import collect_results as collector

        _, derived_pc = collector._build_metrics_and_per_chip_rows(inv.get("canonical_runs") or [], da)
        mps_rows, _ = collector._build_metrics_and_per_chip_rows(inv.get("canonical_runs") or [], da)
        if pc_rows is None:
            pc_rows = derived_pc

    return {
        "source_inventory": inv,
        "data_audit": da,
        "summary_rows": sum_rows or [],
        "paired_rows": pd_rows or [],
        "comparability_rows": ca_rows or [],
        "per_chip_rows": pc_rows or [],
        "metrics_per_seed_rows": mps_rows or [],
    }


def _clean_managed_subdirs(out_dir: Path, config: dict[str, Any]) -> None:
    plot_cfg = config.get("plotting", {})
    subdirs = [
        out_dir / str(plot_cfg.get("report_figures_subdir") or "report_figures"),
        out_dir / str(plot_cfg.get("poster_figures_subdir") or "poster_figures"),
        out_dir / "figure_sources",
    ]
    for sd in subdirs:
        if sd.is_dir():
            for child in sd.iterdir():
                if child.is_file():
                    child.unlink()


# ---------------------------------------------------------------------------
# Figure 1: Experimental Design & Protocol Diagram (with Planned-Design Fallback)
# ---------------------------------------------------------------------------


def _build_fig_01(
    inv: dict[str, Any],
    data_audit: dict[str, Any],
    config: dict[str, Any],
) -> tuple[bool, str | None, list[str], list[dict[str, Any]], Any, dict[str, Any]]:
    canonical = inv.get("canonical_runs") or []
    verified_exps = sorted(
        {str(r.get("experiment")) for r in canonical if r.get("experiment")},
        key=lambda e: core.EXPERIMENTS_ORDER.index(e) if e in core.EXPERIMENTS_ORDER else 999,
    )
    all_verified = set(core.EXPERIMENTS_ORDER).issubset(set(verified_exps))
    pal = _palette(config)

    vegas_counts = (data_audit.get("vegas") or {}).get("on_disk_image_counts") or {}
    nc_counts = (data_audit.get("nc") or {}).get("on_disk_image_counts") or {}
    v_str = (
        f"Vegas on-disk: {vegas_counts.get('train', '?')}/{vegas_counts.get('val', '?')}/{vegas_counts.get('test', '?')}"
        if (data_audit.get("vegas") or {}).get("exists")
        else "Vegas planned: 91/20/9 (unverified locally)"
    )
    nc_str = (
        f"NC on-disk: Ral {nc_counts.get('train', '?')} / Dur {nc_counts.get('val', '?')} / Cha {nc_counts.get('test', '?')}"
        if (data_audit.get("nc") or {}).get("exists")
        else "NC planned: Raleigh (U) / Durham (Val) / Charlotte (Held-Out)"
    )

    csv_rows: list[dict[str, Any]] = []
    avail = inv.get("availability_matrix") or {}
    expected_seeds = (config.get("collection") or {}).get("expected_seeds") or [42, 43, 44]
    for exp in core.EXPERIMENTS_ORDER:
        exp_seeds = avail.get(exp) or {}
        elig_seeds = [s for s in expected_seeds if (exp_seeds.get(str(s)) or {}).get("status") == "eligible"]
        csv_rows.append(
            {
                "experiment": exp,
                "display_name": core.EXPERIMENT_DISPLAY_NAMES.get(exp, exp),
                "verified_eligible_seeds": len(elig_seeds),
                "expected_seeds": len(expected_seeds),
                "status": "verified" if elig_seeds else "planned_unverified",
            }
        )

    def render(variant: str) -> plt.Figure:
        figsize = (12.5, 6.8) if variant == "poster" else (11.5, 6.2)
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.axis("off")

        if not canonical:
            title = "Planned Experimental Design & Protocols (No Verified Formal Runs)"
            status_badge = "PLANNED DESIGN ONLY — NO FORMAL RESULTS VERIFIED"
            badge_fc = "#FFF3CD"
            badge_ec = "#B8860B"
        elif not all_verified:
            title = f"Experimental Design & Protocol Architecture (Verified: {', '.join(verified_exps)})"
            status_badge = f"PARTIAL VERIFICATION — VERIFIED: {', '.join(verified_exps)}"
            badge_fc = "#E8F4FA"
            badge_ec = "#0072B2"
        else:
            title = "Experimental Design: Semi-Supervised & Cross-Domain Roof Proxy Segmentation"
            status_badge = "ALL 7 EXPERIMENTAL GROUPS REPRESENTED IN VERIFIED RUNS"
            badge_fc = "#E6F5EE"
            badge_ec = "#009E73"

        ax.text(50, 96.5, title, ha="center", va="top", fontweight="bold", fontsize=plt.rcParams["figure.titlesize"])
        ax.text(
            50,
            90.5,
            status_badge,
            ha="center",
            va="center",
            fontsize=plt.rcParams["font.size"] * 0.85,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_fc, edgecolor=badge_ec, linewidth=1.2),
        )

        def draw_box(x, y, w, h, text, fc="#F7F9FB", ec="#444444", lw=1.2, fs_scale=0.82, bold=False):
            rect = mpatches.FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.6,rounding_size=1.2",
                facecolor=fc,
                edgecolor=ec,
                linewidth=lw,
            )
            ax.add_patch(rect)
            ax.text(
                x + w / 2,
                y + h / 2,
                text,
                ha="center",
                va="center",
                fontsize=plt.rcParams["font.size"] * fs_scale,
                fontweight="bold" if bold else "normal",
                color="#1A1A1A",
            )

        def arrow(x1, y1, x2, y2, color="#444444", style="-|>"):
            ax.annotate(
                "",
                xy=(x2, y2),
                xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=1.3, shrinkA=2, shrinkB=2),
            )

        # Column 1: Data Sources
        draw_box(2, 67, 23, 17, f"SpaceNet Vegas\n{v_str}\n20% L / 80% U (per-seed)\nMasks: 0/1 (ignore=255)", fc="#EEF5FC", ec="#0072B2", bold=True)
        draw_box(2, 42, 23, 18, f"NC Domain Data\n{nc_str}\nRaleigh: Unlabeled Only\nCharlotte: Held-Out Test", fc="#FDF2F8", ec="#CC79A7", bold=True)
        draw_box(2, 14, 23, 21, "Shared Training Rules\nMMSeg 1.2.2 UNet + FCNHead\nAux Head (0.4), SGD lr=0.001\nPoly(0.9), crop 512, bs=4\nVegas Val Model Selection", fc="#F5F5F5", ec="#555555")

        # Column 2: Stage 1 / Source Vegas Groups
        def exp_status_tag(exp_name: str) -> str:
            return "[Verified]" if exp_name in verified_exps else "[Planned]"

        draw_box(31, 74, 26, 10, f"A: Few-Shot Sup (20% L) {exp_status_tag('A')}\nRandom Init | Single Model", fc="#EBF7FD", ec=pal["A"], lw=1.6)
        draw_box(31, 60, 26, 11, f"B: Mean Teacher (L+U) {exp_status_tag('B')}\nRandom Init | Teacher (EMA)", fc="#E6F0FA", ec=pal["B"], lw=1.8)
        draw_box(31, 46, 26, 11, f"C: SimCLR + Few-Shot {exp_status_tag('C')}\nPretrain (L+U) -> Finetune (L)", fc="#FFF6E5", ec=pal["C"], lw=1.6)
        draw_box(31, 32, 26, 11, f"D: SimCLR + Mean Teacher {exp_status_tag('D')}\nShared C Encoder -> MT (L+U)", fc="#FDECE3", ec=pal["D"], lw=1.6)
        draw_box(31, 18, 26, 11, f"E: Full Sup Ref (100% L) {exp_status_tag('E')}\nReference Only (Not Upper Bound)", fc="#F0F0F0", ec=pal["E"], lw=1.5)

        # Column 3: Stage 2 Adaptation & Evaluation Protocols
        draw_box(64, 70, 33, 14, f"B-continued Control {exp_status_tag('B-continued')}\nInit: B best_model.pth SHA256\nReset SGD | Vegas L+U (+4k iters)\nProtocol 1 (Compute Control)", fc="#E6F6F1", ec=pal["B-continued"], lw=1.8)
        draw_box(64, 49, 33, 16, f"F: NC UDA {exp_status_tag('F')}\nInit: Same B best_model.pth SHA256\nReset SGD | Vegas L + NC Raleigh U\nVegas Val Selection (Protocol 2)", fc="#F9EAF2", ec=pal["F"], lw=1.8)
        draw_box(64, 18, 33, 24, "Final Held-Out Evaluation\nFull-Image Sliding Window (512, stride 256)\nPrimary: Pooled Building IoU = TP/(TP+FP+FN)\nProtocol 1 (A–E, B-cont) vs Protocol 2 (F)\nPaired Deltas: B-A, C-A, D-B, D-C, F-B, F-B-cont\nCharlotte NEVER used for model selection", fc="#F7F9F9", ec="#222222", lw=1.5)

        # Arrows
        arrow(25, 76, 31, 79, "#0072B2")
        arrow(25, 74, 31, 65.5, "#0072B2")
        arrow(25, 72, 31, 51.5, "#E69F00")
        arrow(25, 70, 31, 37.5, "#D55E00")
        arrow(25, 68, 31, 23.5, "#7F7F7F")

        # Shared SimCLR link C -> D
        arrow(44, 46, 44, 43, "#B86B00", style="<->")
        # B -> B-continued & F
        arrow(57, 67, 64, 77, "#009E73")
        arrow(57, 63, 64, 58, "#CC79A7")
        # NC Raleigh -> F
        arrow(25, 51, 64, 54, "#CC79A7")
        # Evaluations -> Final Eval
        arrow(80.5, 70, 80.5, 42, "#009E73")
        arrow(80.5, 49, 80.5, 42, "#CC79A7")
        arrow(57, 23.5, 64, 28, "#444444")

        ax.text(
            50,
            5.0,
            "Note: Building footprints are roof proxy labels (not solar panels). Durham target-validation (Protocol 2b), if used, is reported separately.",
            ha="center",
            va="center",
            fontsize=plt.rcParams["font.size"] * 0.78,
            style="italic",
            color="#444444",
        )
        return fig

    caption = (
        f"Experimental design and protocol diagram. "
        f"{'Planned design only; no formal runs have been verified yet.' if not canonical else f'Verified formal experiments present: {verified_exps}.'} "
        "Protocol 1 (direct cross-domain transfer: A, B, B-continued, C, D, E) and Protocol 2 (NC Raleigh UDA: F) "
        "both select checkpoints on SpaceNet Vegas val and are evaluated on held-out NC Charlotte. "
        "Experiment E (100% Vegas labeled) is a fully supervised reference, not a guaranteed upper bound."
    )
    meta = {
        "title": "Experimental Design and Protocol Architecture",
        "category": "design",
        "split": "Vegas (train/val/test) & NC (Raleigh/Durham/Charlotte)",
        "protocol": "Protocol 1 & Protocol 2",
        "n_description": f"verified_formal_runs={len(canonical)}",
        "uncertainty_definition": "Not applicable (schematic diagram)",
        "missing_evidence": "All experiments are unverified planned design" if not canonical else (
            f"Missing experiments: {[e for e in core.EXPERIMENTS_ORDER if e not in verified_exps]}"
            if not all_verified
            else "None"
        ),
        "caption": caption,
    }
    return True, None, ["experiment", "display_name", "verified_eligible_seeds", "expected_seeds", "status"], csv_rows, render, meta


# ---------------------------------------------------------------------------
# Figure 2: Data Split Counts from Manifests
# ---------------------------------------------------------------------------


def _build_fig_02(
    data_audit: dict[str, Any],
    config: dict[str, Any],
) -> tuple[bool, str | None, list[str], list[dict[str, Any]], Any, dict[str, Any]]:
    v = data_audit.get("vegas") or {}
    nc = data_audit.get("nc") or {}
    semi = data_audit.get("semi_splits") or {}
    if not v.get("exists") and not nc.get("exists"):
        return (
            False,
            "no_dataset_manifests_configured_or_found",
            [],
            [],
            None,
            {
                "title": "Dataset Geographic Splits and Semi-Supervised L/U Partitions",
                "category": "data",
                "split": "Vegas & NC",
                "protocol": "Data Manifest Audit",
                "n_description": "0 datasets",
                "uncertainty_definition": "Exact manifest counts",
                "missing_evidence": "vegas_root and nc_root are missing or unconfigured",
            },
        )

    csv_rows: list[dict[str, Any]] = []
    split_specs = [
        ("SpaceNet Vegas", v, "train", "Vegas Train"),
        ("SpaceNet Vegas", v, "val", "Vegas Val"),
        ("SpaceNet Vegas", v, "test", "Vegas Test"),
        ("North Carolina", nc, "train", "NC Raleigh (Train U)"),
        ("North Carolina", nc, "val", "NC Durham (Val)"),
        ("North Carolina", nc, "test", "NC Charlotte (Held-Out)"),
    ]
    for ds_label, ds_obj, sp_key, disp in split_specs:
        if not ds_obj.get("exists"):
            continue
        img_cnt = int((ds_obj.get("on_disk_image_counts") or {}).get(sp_key, 0))
        mm_cnt = int((ds_obj.get("on_disk_mmseg_mask_counts") or {}).get(sp_key, 0))
        blk_cnt = (ds_obj.get("unique_block_counts") or {}).get(sp_key)
        comp = (ds_obj.get("mmseg_mask_completeness") or {}).get(sp_key, "unknown")
        csv_rows.append(
            {
                "panel": "geographic_splits",
                "dataset": ds_label,
                "split": sp_key,
                "label": disp,
                "image_count": img_cnt,
                "mmseg_mask_count": mm_cnt,
                "unique_blocks": blk_cnt if blk_cnt is not None else "",
                "mask_completeness": comp,
                "labeled_count": "",
                "unlabeled_count": "",
            }
        )

    seeds_dict = semi.get("seeds") or {}
    for skey in sorted(seeds_dict.keys(), key=lambda x: int(x) if str(x).isdigit() else 999):
        sinfo = seeds_dict[skey]
        csv_rows.append(
            {
                "panel": "vegas_semi_splits",
                "dataset": "SpaceNet Vegas",
                "split": f"seed_{skey}",
                "label": f"Seed {skey}",
                "image_count": int(sinfo.get("total_train_count", 0)),
                "mmseg_mask_count": "",
                "unique_blocks": "",
                "mask_completeness": "valid" if sinfo.get("valid") else "invalid",
                "labeled_count": int(sinfo.get("labeled_count", 0)),
                "unlabeled_count": int(sinfo.get("unlabeled_count", 0)),
            }
        )

    geo_rows = [r for r in csv_rows if r["panel"] == "geographic_splits"]
    lu_rows = [r for r in csv_rows if r["panel"] == "vegas_semi_splits"]

    def render(variant: str) -> plt.Figure:
        ncols = 2 if lu_rows else 1
        figsize = (12.0, 5.2) if ncols == 2 else (7.5, 4.8)
        fig, axes = plt.subplots(1, ncols, figsize=figsize, gridspec_kw={"width_ratios": [1.5, 1.0]} if ncols == 2 else None)
        if ncols == 1:
            axes = [axes]

        ax0 = axes[0]
        x = np.arange(len(geo_rows))
        img_vals = [r["image_count"] for r in geo_rows]
        mm_vals = [r["mmseg_mask_count"] for r in geo_rows]
        w = 0.36
        b1 = ax0.bar(x - w / 2, img_vals, width=w, color="#0072B2", label="RGB Images (PNG)")
        b2 = ax0.bar(x + w / 2, mm_vals, width=w, color="#009E73", label="Converted 0/1 Masks")
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax0.text(bar.get_x() + bar.get_width() / 2, h + max(img_vals + [1]) * 0.02, f"{int(h)}", ha="center", va="bottom", fontsize=plt.rcParams["font.size"] * 0.8)
        ax0.set_xticks(x)
        ax0.set_xticklabels([r["label"] for r in geo_rows], rotation=20, ha="right")
        ax0.set_ylabel("Image / Mask Chip Count")
        ax0.set_title("Manifest-Verified Geographic Splits")
        ax0.set_ylim(0, max(img_vals + mm_vals + [1]) * 1.22)
        ax0.legend(frameon=False, loc="upper right")
        ax0.grid(axis="y", alpha=0.25, linestyle="--")

        if ncols == 2:
            ax1 = axes[1]
            sx = np.arange(len(lu_rows))
            l_vals = [r["labeled_count"] for r in lu_rows]
            u_vals = [r["unlabeled_count"] for r in lu_rows]
            ax1.bar(sx, l_vals, color="#E69F00", label="Labeled L (20%)")
            ax1.bar(sx, u_vals, bottom=l_vals, color="#56B4E9", label="Unlabeled U (80%)")
            for i, (lv, uv) in enumerate(zip(l_vals, u_vals)):
                ax1.text(i, lv / 2, f"L={lv}", ha="center", va="center", color="white", fontweight="bold", fontsize=plt.rcParams["font.size"] * 0.85)
                ax1.text(i, lv + uv / 2, f"U={uv}", ha="center", va="center", color="#111111", fontweight="bold", fontsize=plt.rcParams["font.size"] * 0.85)
            ax1.set_xticks(sx)
            ax1.set_xticklabels([r["label"] for r in lu_rows])
            ax1.set_ylabel("Vegas Train Image Count")
            ax1.set_title("Fixed Per-Seed Vegas L / U Split")
            ax1.set_ylim(0, max([lv + uv for lv, uv in zip(l_vals, u_vals)] + [1]) * 1.2)
            ax1.legend(frameon=False, loc="upper right")
            ax1.grid(axis="y", alpha=0.25, linestyle="--")

        fig.suptitle("Dataset Split Counts and Mask Availability (Audited from Manifests)", fontweight="bold")
        fig.tight_layout()
        return fig

    missing_parts = []
    if not v.get("exists"):
        missing_parts.append("vegas_root missing")
    if not nc.get("exists"):
        missing_parts.append("nc_root missing")
    if not semi.get("exists"):
        missing_parts.append("semi_splits.json missing")
    caption = (
        "Dataset image and converted 0/1 mask counts verified from on-disk directories and split.csv manifests. "
        f"SpaceNet Vegas spatial buffer verification={v.get('spatial_buffer_verified', False)}; "
        f"NC spatial buffer verification={nc.get('spatial_buffer_verified', False)} "
        "(block disjointness does not establish physical distance buffers). "
        f"Missing data items: {', '.join(missing_parts) if missing_parts else 'None'}."
    )
    meta = {
        "title": "Dataset Geographic Splits and Semi-Supervised L/U Partitions",
        "category": "data",
        "split": "Vegas (train/val/test) & NC (Raleigh/Durham/Charlotte)",
        "protocol": "Manifest Audit",
        "n_description": f"geo_splits={len(geo_rows)}, semi_seeds={len(lu_rows)}",
        "uncertainty_definition": "Exact deterministic counts from manifests and disk",
        "missing_evidence": ", ".join(missing_parts) if missing_parts else "None",
        "caption": caption,
    }
    fieldnames = [
        "panel", "dataset", "split", "label", "image_count", "mmseg_mask_count",
        "unique_blocks", "mask_completeness", "labeled_count", "unlabeled_count",
    ]
    return True, None, fieldnames, csv_rows, render, meta


# ---------------------------------------------------------------------------
# Shared Helpers for Cohort Performance Bar + Seed Scatter Plots
# ---------------------------------------------------------------------------


def _plot_cohort_bars(
    ax: plt.Axes,
    summary_rows: list[dict[str, Any]],
    seed_rows: list[dict[str, Any]],
    cohort: str,
    metric: str,
    palette: dict[str, str],
    pct_scale: bool,
    title: str,
    protocol_filter: str | None = None,
    hatch_by_protocol: bool = False,
) -> list[dict[str, Any]]:
    scale = 100.0 if pct_scale else 1.0
    filtered = [
        r
        for r in summary_rows
        if r.get("cohort") == cohort
        and r.get("metric") == metric
        and (protocol_filter is None or r.get("protocol") == protocol_filter)
    ]
    filtered.sort(
        key=lambda r: (
            core.EXPERIMENTS_ORDER.index(str(r.get("experiment")))
            if str(r.get("experiment")) in core.EXPERIMENTS_ORDER
            else 999,
            str(r.get("protocol") or ""),
        )
    )
    if not filtered:
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            f"No verified results available for\n{core.COHORT_LABELS.get(cohort, cohort)}",
            ha="center",
            va="center",
            transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#F7F7F7", edgecolor="#BBBBBB"),
        )
        ax.set_title(title)
        return []

    x = np.arange(len(filtered))
    labels: list[str] = []
    plotted_records: list[dict[str, Any]] = []

    for idx, r in enumerate(filtered):
        exp = str(r.get("experiment"))
        proto = str(r.get("protocol") or "")
        mean_v = _to_float(r.get("mean"))
        sd_v = _to_float(r.get("sd_sample_ddof1"))
        n_val = _to_int(r.get("n")) or 0
        if mean_v is None:
            continue

        color = palette.get(exp, "#666666")
        hatch = "//" if (hatch_by_protocol and proto != core.PROTOCOL_1) else (".." if exp == "E" else None)
        bar = ax.bar(
            idx,
            mean_v * scale,
            width=0.62,
            color=color,
            alpha=0.88,
            edgecolor="#222222",
            linewidth=1.0,
            hatch=hatch,
            zorder=2,
        )
        if sd_v is not None and n_val >= 2:
            ax.errorbar(
                idx,
                mean_v * scale,
                yerr=sd_v * scale,
                fmt="none",
                ecolor="#111111",
                elinewidth=1.4,
                capsize=4,
                zorder=4,
            )

        # Overlay individual seeds
        s_vals = []
        for sr in seed_rows:
            if (
                sr.get("experiment") == exp
                and sr.get("cohort") == cohort
                and sr.get("metric") == metric
                and str(sr.get("protocol") or "") == proto
            ):
                sv = _to_float(sr.get("value"))
                if sv is not None:
                    s_vals.append(sv * scale)
        if s_vals:
            offsets = np.linspace(-0.14, 0.14, len(s_vals)) if len(s_vals) > 1 else [0.0]
            ax.scatter(
                [idx + off for off in offsets],
                s_vals,
                color="#111111",
                facecolor="white",
                s=28,
                linewidth=1.3,
                zorder=5,
            )

        top_y = (mean_v + (sd_v if (sd_v is not None and n_val >= 2) else 0.0)) * scale
        if s_vals:
            top_y = max(top_y, max(s_vals))
        n_tag = f"{mean_v * scale:.1f}\n(n={n_val})"
        ax.text(
            idx,
            top_y + (2.0 if pct_scale else 0.02),
            n_tag,
            ha="center",
            va="bottom",
            fontsize=plt.rcParams["font.size"] * 0.78,
        )

        short = SHORT_LABELS.get(exp, exp)
        if hatch_by_protocol:
            ptag = "P1" if proto == core.PROTOCOL_1 else ("P2b" if proto == core.PROTOCOL_2_DURHAM else "P2")
            short = f"{short}\n[{ptag}]"
        labels.append(short)
        plotted_records.append(r)

    ax.set_xticks(x[: len(labels)])
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112.0 if pct_scale else 1.12)
    ax.set_ylabel("Pooled Building IoU (%)" if pct_scale else "Pooled Building IoU")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25, linestyle="--", zorder=1)
    return plotted_records


# ---------------------------------------------------------------------------
# Figure 3: Vegas Validation and Vegas Test (Strictly Separated Panels)
# ---------------------------------------------------------------------------


def _build_fig_03(
    summary_rows: list[dict[str, Any]],
    seed_rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> tuple[bool, str | None, list[str], list[dict[str, Any]], Any, dict[str, Any]]:
    val_rows = [r for r in summary_rows if r.get("cohort") == "vegas_val" and r.get("metric") in ("building_iou", "building_dice")]
    test_rows = [r for r in summary_rows if r.get("cohort") == "vegas_test" and r.get("metric") in ("building_iou", "building_dice")]
    if not val_rows and not test_rows:
        return (
            False,
            "no_eligible_vegas_val_or_test_results",
            [],
            [],
            None,
            {
                "title": "SpaceNet Vegas Validation and Held-Out Test Performance",
                "category": "performance",
                "split": "vegas_val / vegas_test",
                "protocol": "Protocol 1 & Protocol 2 (Vegas Selection)",
                "n_description": "n=0",
                "uncertainty_definition": "Mean +/- sample SD (ddof=1) across seeds",
                "missing_evidence": "No verified Vegas val or Vegas test results found",
            },
        )

    pct = bool((config.get("plotting") or {}).get("percentage_scale", True))
    pal = _palette(config)
    csv_rows = val_rows + test_rows

    def render(variant: str) -> plt.Figure:
        figsize = (12.5, 5.2) if variant == "poster" else (11.5, 4.8)
        fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
        _plot_cohort_bars(
            axes[0],
            summary_rows,
            seed_rows,
            cohort="vegas_val",
            metric="building_iou",
            palette=pal,
            pct_scale=pct,
            title="Panel A: SpaceNet Vegas Val (Model Selection Split)",
        )
        _plot_cohort_bars(
            axes[1],
            summary_rows,
            seed_rows,
            cohort="vegas_test",
            metric="building_iou",
            palette=pal,
            pct_scale=pct,
            title="Panel B: SpaceNet Vegas Held-Out Test",
        )
        axes[1].set_ylabel("")
        fig.suptitle(
            "SpaceNet Vegas Segmentation Performance (Validation Separated from Held-Out Test)",
            fontweight="bold",
        )
        fig.text(
            0.5,
            0.01,
            "Error bars show sample SD (ddof=1) across random seeds when n >= 2; open circles show individual seeds. E is a 100% Vegas reference, not an upper bound.",
            ha="center",
            fontsize=plt.rcParams["font.size"] * 0.8,
            style="italic",
        )
        fig.tight_layout(rect=[0, 0.05, 1, 0.94])
        return fig

    val_exps = sorted({str(r["experiment"]) for r in val_rows})
    test_exps = sorted({str(r["experiment"]) for r in test_rows})
    missing_desc = []
    if not test_rows:
        missing_desc.append("Vegas held-out test metrics unavailable for all experiments")
    missing_val = [e for e in core.EXPERIMENTS_ORDER if e not in val_exps]
    if missing_val:
        missing_desc.append(f"Vegas val missing for: {missing_val}")

    caption = (
        "Pooled building IoU (%) on SpaceNet Vegas validation (Panel A, used for checkpoint selection) "
        "and held-out SpaceNet Vegas test (Panel B, kept strictly separate). "
        "Bars show across-seed mean with sample SD (ddof=1) error bars when n >= 2 (omitted when n = 1) "
        "and individual seed values overlaid. Experiment E (100% Vegas labeled) is shown as a dotted reference, "
        "not an upper bound. "
        + (f"Missing evidence: {'; '.join(missing_desc)}." if missing_desc else "")
    )
    fieldnames = [
        "experiment", "protocol", "cohort", "metric", "n", "expected_n",
        "mean", "sd_sample_ddof1", "min", "max", "available_seeds", "missing_seeds",
    ]
    meta = {
        "title": "SpaceNet Vegas Validation and Held-Out Test Performance",
        "category": "performance",
        "split": "vegas_val (Panel A) & vegas_test (Panel B)",
        "protocol": "Vegas Val Selection vs Held-Out Test",
        "n_description": f"val_exps={val_exps}, test_exps={test_exps}",
        "uncertainty_definition": "Sample SD (ddof=1) across random training seeds when n >= 2; omitted for n = 1",
        "missing_evidence": "; ".join(missing_desc) if missing_desc else "None",
        "caption": caption,
    }
    return True, None, fieldnames, csv_rows, render, meta


# ---------------------------------------------------------------------------
# Figure 4: NC Charlotte Held-Out Results (Protocol 1 vs Protocol 2)
# ---------------------------------------------------------------------------


def _build_fig_04(
    summary_rows: list[dict[str, Any]],
    seed_rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> tuple[bool, str | None, list[str], list[dict[str, Any]], Any, dict[str, Any]]:
    nc_rows = [
        r
        for r in summary_rows
        if r.get("cohort") in ("nc_charlotte", "nc_durham")
        and r.get("metric") in ("building_iou", "building_dice", "building_precision", "building_recall")
    ]
    char_iou_rows = [r for r in nc_rows if r.get("cohort") == "nc_charlotte" and r.get("metric") == "building_iou"]
    if not char_iou_rows:
        return (
            False,
            "no_eligible_nc_charlotte_metrics",
            [],
            [],
            None,
            {
                "title": "NC Charlotte Held-Out Cross-Domain & Adaptation Performance",
                "category": "performance",
                "split": "nc_charlotte (test)",
                "protocol": "Protocol 1 & Protocol 2",
                "n_description": "n=0",
                "uncertainty_definition": "Mean +/- sample SD (ddof=1) across seeds",
                "missing_evidence": "No quantitative NC Charlotte metrics available (either unexecuted or no reference masks)",
            },
        )

    pct = bool((config.get("plotting") or {}).get("percentage_scale", True))
    pal = _palette(config)
    durham_rows = [r for r in nc_rows if r.get("cohort") == "nc_durham" and r.get("metric") == "building_iou"]
    p2b_char_rows = [r for r in char_iou_rows if r.get("protocol") == core.PROTOCOL_2_DURHAM]

    def render(variant: str) -> plt.Figure:
        has_p2b = bool(durham_rows or p2b_char_rows)
        ncols = 3 if has_p2b else 2
        figsize = (14.5, 5.4) if ncols == 3 else (12.2, 5.2)
        fig, axes = plt.subplots(1, ncols, figsize=figsize)

        # Panel A: Primary metric Building IoU on Charlotte (Protocol 1 + Protocol 2 only)
        p1_p2_rows = [r for r in summary_rows if r.get("protocol") != core.PROTOCOL_2_DURHAM]
        _plot_cohort_bars(
            axes[0],
            p1_p2_rows,
            seed_rows,
            cohort="nc_charlotte",
            metric="building_iou",
            palette=pal,
            pct_scale=pct,
            title="Panel A: NC Charlotte Building IoU (%)\n[P1: Direct Transfer | P2: Raleigh UDA]",
            hatch_by_protocol=True,
        )

        # Panel B: Building Dice/F1 on Charlotte (P1 + P2)
        _plot_cohort_bars(
            axes[1],
            p1_p2_rows,
            seed_rows,
            cohort="nc_charlotte",
            metric="building_dice",
            palette=pal,
            pct_scale=pct,
            title="Panel B: NC Charlotte Building Dice/F1 (%)\n[P1: Direct Transfer | P2: Raleigh UDA]",
            hatch_by_protocol=True,
        )
        axes[1].set_ylabel("Pooled Building Dice / F1 (%)" if pct else "Pooled Building Dice / F1")

        if has_p2b:
            _plot_cohort_bars(
                axes[2],
                summary_rows,
                seed_rows,
                cohort="nc_charlotte" if p2b_char_rows else "nc_durham",
                metric="building_iou",
                palette=pal,
                pct_scale=pct,
                title="Panel C: Target-Validation Protocol (Durham)",
                protocol_filter=core.PROTOCOL_2_DURHAM if p2b_char_rows else None,
                hatch_by_protocol=True,
            )

        fig.suptitle(
            "North Carolina Charlotte Held-Out Evaluation: Direct Transfer (Protocol 1) vs Domain Adaptation (Protocol 2)",
            fontweight="bold",
        )
        fig.text(
            0.5,
            0.01,
            "Solid bars: Protocol 1 (no NC data). Hatched bars: Protocol 2 (NC Raleigh unlabeled adaptation, Vegas val selection). Dotted bar E: 100% Vegas reference.",
            ha="center",
            fontsize=plt.rcParams["font.size"] * 0.8,
            style="italic",
        )
        fig.tight_layout(rect=[0, 0.05, 1, 0.93])
        return fig

    present_exps = sorted({str(r["experiment"]) for r in char_iou_rows})
    missing_exps = [e for e in core.EXPERIMENTS_ORDER if e not in present_exps]
    caption = (
        "Held-out North Carolina Charlotte pooled building IoU (%) and Dice/F1 (%) comparing direct cross-domain transfer "
        "(Protocol 1: A, B, B-continued, C, D, E; solid) with NC Raleigh unsupervised domain adaptation "
        "(Protocol 2: F, hatched; Vegas val checkpoint selection). Bars show across-seed means, error bars show "
        "sample SD (ddof=1) when n >= 2, and open circles show individual seeds. "
        f"Experiments absent from Charlotte quantitative results: {missing_exps if missing_exps else 'None'}."
    )
    fieldnames = [
        "experiment", "protocol", "cohort", "metric", "n", "expected_n",
        "mean", "sd_sample_ddof1", "min", "max", "available_seeds", "missing_seeds",
    ]
    meta = {
        "title": "NC Charlotte Held-Out Cross-Domain and Adaptation Performance",
        "category": "performance",
        "split": "nc_charlotte (held-out test)",
        "protocol": "Protocol 1 vs Protocol 2 (separated from Protocol 2b if present)",
        "n_description": f"charlotte_experiments={present_exps}",
        "uncertainty_definition": "Sample SD (ddof=1) across seeds when n >= 2; omitted for n = 1",
        "missing_evidence": f"Missing experiments on Charlotte: {missing_exps}" if missing_exps else "None",
        "caption": caption,
    }
    return True, None, fieldnames, nc_rows, render, meta


# ---------------------------------------------------------------------------
# Figure 5: Paired Effects (Percentage Points) for Eligible Pairs
# ---------------------------------------------------------------------------


def _build_fig_05(
    paired_rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> tuple[bool, str | None, list[str], list[dict[str, Any]], Any, dict[str, Any]]:
    eligible_summaries = [
        r
        for r in paired_rows
        if r.get("row_type") == "summary"
        and r.get("metric") == "building_iou"
        and r.get("eligibility") == "eligible"
        and (_to_int(r.get("n_pairs")) or 0) >= 1
    ]
    if not eligible_summaries:
        return (
            False,
            "no_eligible_paired_comparisons",
            [],
            [],
            None,
            {
                "title": "Paired Effects Across Eligible Model Comparisons",
                "category": "paired_effect",
                "split": "vegas_val / nc_charlotte / vegas_test",
                "protocol": "Paired Seed-Matched Comparisons",
                "n_description": "n_pairs=0",
                "uncertainty_definition": "Sample SD (ddof=1) of paired deltas across seeds",
                "missing_evidence": "No eligible paired comparisons found",
            },
        )

    pct = bool((config.get("plotting") or {}).get("percentage_scale", True))
    scale = 100.0 if pct else 1.0
    comp_order = [
        "B_minus_A",
        "C_minus_A",
        "D_minus_B",
        "D_minus_C",
        "F_minus_B",
        "F_minus_B_continued",
        "B_continued_minus_B",
    ]
    comp_labels = {
        "B_minus_A": "B - A\n(Unlabeled Vegas)",
        "C_minus_A": "C - A\n(SimCLR Init)",
        "D_minus_B": "D - B\n(SimCLR on MT)",
        "D_minus_C": "D - C\n(MT on SimCLR)",
        "F_minus_B": "F - B*\n(+Extra Iters)",
        "F_minus_B_continued": "F - B-cont.\n(Controlled UDA)",
        "B_continued_minus_B": "B-cont. - B*\n(+Extra Iters)",
    }

    cohorts_present = []
    for c in ("vegas_val", "nc_charlotte", "vegas_test"):
        if any(r.get("cohort") == c for r in eligible_summaries):
            cohorts_present.append(c)

    csv_rows = [
        r
        for r in paired_rows
        if r.get("metric") == "building_iou"
        and r.get("eligibility") == "eligible"
        and r.get("cohort") in cohorts_present
    ]

    def render(variant: str) -> plt.Figure:
        ncols = len(cohorts_present)
        figsize = (6.3 * ncols, 5.2) if variant == "poster" else (5.8 * ncols, 4.8)
        fig, axes = plt.subplots(1, ncols, figsize=figsize, sharey=True)
        if ncols == 1:
            axes = [axes]

        all_vals: list[float] = []
        for ax, coh in zip(axes, cohorts_present):
            sub = [r for r in eligible_summaries if r.get("cohort") == coh]
            sub.sort(key=lambda r: comp_order.index(str(r.get("comparison"))) if str(r.get("comparison")) in comp_order else 999)
            y_pos = np.arange(len(sub))
            ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.1, zorder=1)

            for idx, r in enumerate(sub):
                cname = str(r.get("comparison"))
                mean_d = _to_float(r.get("mean_delta"))
                sd_d = _to_float(r.get("sd_sample_delta_ddof1"))
                n_pairs = _to_int(r.get("n_pairs")) or 0
                comp_ctrl = _to_bool(r.get("compute_controlled"))
                if mean_d is None:
                    continue
                md = mean_d * scale
                all_vals.append(md)

                color = "#009E73" if comp_ctrl else "#CC79A7"
                hatch = None if comp_ctrl else "//"
                ax.barh(
                    idx,
                    md,
                    height=0.58,
                    color=color,
                    alpha=0.82,
                    edgecolor="#222222",
                    hatch=hatch,
                    zorder=2,
                )
                if sd_d is not None and n_pairs >= 2:
                    sdd = sd_d * scale
                    all_vals.extend([md - sdd, md + sdd])
                    ax.errorbar(
                        md,
                        idx,
                        xerr=sdd,
                        fmt="none",
                        ecolor="#111111",
                        elinewidth=1.4,
                        capsize=4,
                        zorder=4,
                    )

                per_seed_pts = [
                    _to_float(pr.get("delta")) * scale
                    for pr in paired_rows
                    if pr.get("row_type") == "per_seed"
                    and pr.get("comparison") == cname
                    and pr.get("cohort") == coh
                    and pr.get("metric") == "building_iou"
                    and pr.get("eligibility") == "eligible"
                    and _to_float(pr.get("delta")) is not None
                ]
                if per_seed_pts:
                    all_vals.extend(per_seed_pts)
                    offs = np.linspace(-0.14, 0.14, len(per_seed_pts)) if len(per_seed_pts) > 1 else [0.0]
                    ax.scatter(
                        per_seed_pts,
                        [idx + o for o in offs],
                        color="#111111",
                        facecolor="white",
                        s=28,
                        linewidth=1.3,
                        zorder=5,
                    )
                txt_x = md + (sdd if (sd_d is not None and n_pairs >= 2 and md >= 0) else 0.0)
                if md < 0:
                    txt_x = md - (sdd if (sd_d is not None and n_pairs >= 2) else 0.0)
                ha = "left" if md >= 0 else "right"
                pad = 0.8 if pct else 0.008
                ax.text(
                    txt_x + (pad if md >= 0 else -pad),
                    idx,
                    f"{md:+.1f} (n={n_pairs})",
                    ha=ha,
                    va="center",
                    fontsize=plt.rcParams["font.size"] * 0.8,
                )

            ax.set_yticks(y_pos)
            ax.set_yticklabels([comp_labels.get(str(r.get("comparison")), str(r.get("comparison"))) for r in sub])
            ax.invert_yaxis()
            ax.set_xlabel("Paired Building IoU Delta (percentage points)" if pct else "Paired Building IoU Delta")
            ax.set_title(core.COHORT_LABELS.get(coh, coh))
            ax.grid(axis="x", alpha=0.25, linestyle="--", zorder=0)

        if all_vals:
            lim = max(abs(min(all_vals)), abs(max(all_vals)), 5.0 if pct else 0.05) * 1.35
            for ax in axes:
                ax.set_xlim(-lim, lim)

        fig.suptitle("Paired Seed-Matched Building IoU Effects (Eligible Pairs Only)", fontweight="bold")
        fig.text(
            0.5,
            0.01,
            "Solid green: compute-controlled pairs. Hatched magenta (*): includes extra training iterations beyond B. Do not infer statistical significance from <= 3 seeds.",
            ha="center",
            fontsize=plt.rcParams["font.size"] * 0.8,
            style="italic",
        )
        fig.tight_layout(rect=[0, 0.05, 1, 0.93])
        return fig

    pair_summary_txt = ", ".join(
        f"{r['comparison']}@{r['cohort']}(n={r['n_pairs']})" for r in eligible_summaries
    )
    caption = (
        "Paired seed-matched building IoU differences (percentage points) computed exclusively over eligible pairs "
        "sharing random seed, split/evaluation manifest, and inference settings. "
        "Solid green bars indicate compute-controlled comparisons; hatched bars (*) include additional training "
        "iterations beyond B (only F - B-continued isolates NC domain adaptation under matched compute). "
        "Error bars show sample SD (ddof=1) of paired deltas when n_pairs >= 2. "
        f"Eligible pair cohorts plotted: {pair_summary_txt}."
    )
    fieldnames = [
        "row_type", "comparison", "lhs_experiment", "rhs_experiment", "cohort",
        "metric", "seed", "eligibility", "compute_controlled", "lhs_value",
        "rhs_value", "delta", "n_pairs", "mean_delta", "sd_sample_delta_ddof1",
        "paired_seeds", "excluded_or_unmatched_seeds",
    ]
    meta = {
        "title": "Paired Building IoU Effects for Eligible Comparisons",
        "category": "paired_effect",
        "split": ", ".join(cohorts_present),
        "protocol": "Seed-Matched Paired Differences",
        "n_description": pair_summary_txt,
        "uncertainty_definition": "Sample SD (ddof=1) of paired seed differences when n_pairs >= 2",
        "missing_evidence": "Ineligible or missing pairs are omitted from bars and logged in comparability_audit.csv",
        "caption": caption,
    }
    return True, None, fieldnames, csv_rows, render, meta


# ---------------------------------------------------------------------------
# Figure 6: B / B-continued / F Comparison with Fairness Audit
# ---------------------------------------------------------------------------


def _build_fig_06(
    inv: dict[str, Any],
    summary_rows: list[dict[str, Any]],
    seed_rows: list[dict[str, Any]],
    comparability_rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> tuple[bool, str | None, list[str], list[dict[str, Any]], Any, dict[str, Any]]:
    trio_exps = {"B", "B-continued", "F"}
    trio_sums = [
        r
        for r in summary_rows
        if r.get("experiment") in trio_exps
        and r.get("cohort") in ("vegas_val", "nc_charlotte")
        and r.get("metric") == "building_iou"
    ]
    if not trio_sums:
        return (
            False,
            "no_eligible_B_Bcontinued_or_F_results",
            [],
            [],
            None,
            {
                "title": "B / B-continued / F Comparison and Fairness Audit",
                "category": "fairness",
                "split": "vegas_val & nc_charlotte",
                "protocol": "Protocol 1 (B, B-continued) vs Protocol 2 (F)",
                "n_description": "n=0",
                "uncertainty_definition": "Sample SD (ddof=1) across seeds",
                "missing_evidence": "No eligible B, B-continued, or F results available",
            },
        )

    pct = bool((config.get("plotting") or {}).get("percentage_scale", True))
    scale = 100.0 if pct else 1.0
    pal = _palette(config)
    expected_seeds = [int(s) for s in ((config.get("collection") or {}).get("expected_seeds") or [42, 43, 44])]
    lineage = (inv.get("lineage_audit") or {}).get("adaptation_B_Bcontinued_F") or {}
    canonical = inv.get("canonical_runs") or []
    by_es = {(r.get("experiment"), int(r["seed"])): r for r in canonical if r.get("seed") is not None}

    audit_rows: list[dict[str, Any]] = []
    for seed in expected_seeds:
        lin = lineage.get(str(seed)) or {}
        b_run = by_es.get(("B", seed))
        bc_run = by_es.get(("B-continued", seed))
        f_run = by_es.get(("F", seed))
        comp_f_bc = next(
            (
                c
                for c in comparability_rows
                if c.get("comparison") == "F_minus_B_continued"
                and _to_int(c.get("seed")) == seed
                and c.get("cohort") == "nc_charlotte"
            ),
            None,
        )
        b_status = lin.get("status") or "incomplete_trio"
        same_b = b_status in ("matched_all_three", "matched_bc_f_init_b_ckpt_hash_unknown")
        opt_ok = all(
            (r.get("optimizer_check") or {}).get("verified") is True
            for r in (b_run, bc_run, f_run)
            if r is not None
        ) if (b_run or bc_run or f_run) else False
        elig = comp_f_bc.get("eligibility") if comp_f_bc else "unknown"
        audit_rows.append(
            {
                "seed": seed,
                "b_present": b_run is not None,
                "b_continued_present": bc_run is not None,
                "f_present": f_run is not None,
                "lineage_status": b_status,
                "same_source_b_sha256": same_b,
                "sgd_protocol_verified": opt_ok,
                "f_minus_bc_charlotte_eligibility": elig,
                "reasons": comp_f_bc.get("reasons", "") if comp_f_bc else "",
            }
        )

    csv_rows: list[dict[str, Any]] = []
    for r in trio_sums:
        csv_rows.append(
            {
                "record_type": "cohort_metric",
                "experiment": r["experiment"],
                "protocol": r["protocol"],
                "cohort": r["cohort"],
                "seed": "SUMMARY",
                "n": r["n"],
                "mean": r["mean"],
                "sd_sample_ddof1": r["sd_sample_ddof1"],
                "lineage_status": "",
                "f_minus_bc_charlotte_eligibility": "",
            }
        )
    for ar in audit_rows:
        csv_rows.append(
            {
                "record_type": "fairness_audit",
                "experiment": "B/B-continued/F",
                "protocol": "Protocol 1 vs Protocol 2",
                "cohort": "nc_charlotte",
                "seed": ar["seed"],
                "n": "",
                "mean": "",
                "sd_sample_ddof1": "",
                "lineage_status": ar["lineage_status"],
                "f_minus_bc_charlotte_eligibility": ar["f_minus_bc_charlotte_eligibility"],
            }
        )

    def render(variant: str) -> plt.Figure:
        figsize = (13.2, 5.4) if variant == "poster" else (12.2, 5.0)
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1.25, 1.0]})

        cohorts_plot = ["vegas_val", "nc_charlotte"]
        exps_plot = ["B", "B-continued", "F"]
        x = np.arange(len(cohorts_plot))
        w = 0.24
        offsets = {"B": -w, "B-continued": 0.0, "F": w}

        for exp in exps_plot:
            means = []
            sds = []
            ns = []
            for coh in cohorts_plot:
                match = [r for r in trio_sums if r.get("experiment") == exp and r.get("cohort") == coh]
                if match:
                    means.append((_to_float(match[0].get("mean")) or 0.0) * scale)
                    sdv = _to_float(match[0].get("sd_sample_ddof1"))
                    sds.append(sdv * scale if (sdv is not None and (_to_int(match[0].get("n")) or 0) >= 2) else 0.0)
                    ns.append(_to_int(match[0].get("n")) or 0)
                else:
                    means.append(None)
                    sds.append(0.0)
                    ns.append(0)

            for ci, coh in enumerate(cohorts_plot):
                if means[ci] is None:
                    ax0.text(
                        ci + offsets[exp],
                        3.0 if pct else 0.03,
                        f"{exp}\nN/A",
                        ha="center",
                        va="bottom",
                        fontsize=plt.rcParams["font.size"] * 0.72,
                        color="#666666",
                    )
                    continue
                hatch = "//" if exp == "F" else None
                ax0.bar(
                    ci + offsets[exp],
                    means[ci],
                    width=w * 0.9,
                    color=pal[exp],
                    edgecolor="#222222",
                    hatch=hatch,
                    label=exp if ci == 0 else None,
                    zorder=2,
                )
                if ns[ci] >= 2 and sds[ci] > 0:
                    ax0.errorbar(
                        ci + offsets[exp],
                        means[ci],
                        yerr=sds[ci],
                        fmt="none",
                        ecolor="#111111",
                        capsize=3.5,
                        zorder=4,
                    )
                s_pts = [
                    _to_float(sr.get("value")) * scale
                    for sr in seed_rows
                    if sr.get("experiment") == exp and sr.get("cohort") == coh and sr.get("metric") == "building_iou"
                    and _to_float(sr.get("value")) is not None
                ]
                if s_pts:
                    ax0.scatter(
                        [ci + offsets[exp]] * len(s_pts),
                        s_pts,
                        color="#111111",
                        facecolor="white",
                        s=24,
                        zorder=5,
                    )
                top_y = max([means[ci] + sds[ci]] + s_pts)
                ax0.text(
                    ci + offsets[exp],
                    top_y + (1.8 if pct else 0.018),
                    f"{means[ci]:.1f}\n(n={ns[ci]})",
                    ha="center",
                    va="bottom",
                    fontsize=plt.rcParams["font.size"] * 0.75,
                )

        # Ensure legend includes all present experiments
        handles = [
            mpatches.Patch(facecolor=pal[e], edgecolor="#222222", hatch="//" if e == "F" else None, label=f"{e} ({'P2 UDA' if e == 'F' else 'P1'})")
            for e in exps_plot
            if any(r.get("experiment") == e for r in trio_sums)
        ]
        if handles:
            ax0.legend(handles=handles, frameon=False, loc="upper right")
        ax0.set_xticks(x)
        ax0.set_xticklabels(["SpaceNet Vegas Val\n(Selection Split)", "NC Charlotte\n(Held-Out Test)"])
        ax0.set_ylim(0, 112.0 if pct else 1.12)
        ax0.set_ylabel("Pooled Building IoU (%)" if pct else "Pooled Building IoU")
        ax0.set_title("Panel A: B vs B-continued vs F Performance")
        ax0.grid(axis="y", alpha=0.25, linestyle="--", zorder=0)

        # Panel B: Fairness & Lineage Audit Matrix
        ax1.axis("off")
        ax1.set_title("Panel B: Compute & Lineage Fairness Audit")
        col_labels = ["Seed", "B / B-cont / F", "Same B SHA256", "SGD Match", "F vs B-cont\nEligible"]
        table_data = []
        cell_colors = []
        for ar in audit_rows:
            pres = f"{'Y' if ar['b_present'] else '-'}/{'Y' if ar['b_continued_present'] else '-'}/{'Y' if ar['f_present'] else '-'}"
            same_b_str = "PASS" if ar["same_source_b_sha256"] else "NO"
            sgd_str = "PASS" if ar["sgd_protocol_verified"] else "NO"
            el_str = str(ar["f_minus_bc_charlotte_eligibility"]).upper()
            table_data.append([str(ar["seed"]), pres, same_b_str, sgd_str, el_str])
            row_cols = [
                "#F5F5F5",
                "#E6F5EE" if (ar["b_present"] and ar["b_continued_present"] and ar["f_present"]) else "#FFF3CD",
                "#E6F5EE" if ar["same_source_b_sha256"] else "#FDE8E8",
                "#E6F5EE" if ar["sgd_protocol_verified"] else "#FDE8E8",
                "#E6F5EE" if el_str == "ELIGIBLE" else ("#FFF3CD" if el_str == "UNKNOWN" else "#FDE8E8"),
            ]
            cell_colors.append(row_cols)

        tbl = ax1.table(
            cellText=table_data,
            colLabels=col_labels,
            cellColours=cell_colors,
            colColours=["#EAECEE"] * len(col_labels),
            loc="center",
            cellLoc="center",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(plt.rcParams["font.size"] * 0.82)
        tbl.scale(1.05, 1.8)
        ax1.text(
            0.5,
            0.08,
            "Only an eligible F - B-continued pair sharing source B SHA256,\nreset SGD, extra budget, and manifest supports a compute-controlled UDA claim.",
            ha="center",
            va="center",
            transform=ax1.transAxes,
            fontsize=plt.rcParams["font.size"] * 0.78,
            style="italic",
        )

        fig.suptitle("Domain Adaptation (F) vs Baseline (B) and Compute-Matched Control (B-continued)", fontweight="bold")
        fig.tight_layout(rect=[0, 0.02, 1, 0.93])
        return fig

    caption = (
        "Comparison of Experiment B (Protocol 1), compute-matched continuation control B-continued (Protocol 1), "
        "and NC Raleigh domain adaptation F (Protocol 2) alongside per-seed lineage and fairness auditing. "
        "F - B includes additional training iterations; only eligible F - B-continued pairs initialized from the "
        "identical Experiment B checkpoint SHA256 with matched reset SGD and budgets isolate target-domain adaptation."
    )
    fieldnames = [
        "record_type", "experiment", "protocol", "cohort", "seed", "n",
        "mean", "sd_sample_ddof1", "lineage_status", "f_minus_bc_charlotte_eligibility",
    ]
    meta = {
        "title": "B / B-continued / F Comparison with Fairness Audit",
        "category": "fairness",
        "split": "vegas_val & nc_charlotte",
        "protocol": "Protocol 1 (B, B-continued) vs Protocol 2 (F)",
        "n_description": f"expected_seeds={expected_seeds}",
        "uncertainty_definition": "Sample SD (ddof=1) across seeds when n >= 2; omitted for n = 1",
        "missing_evidence": "Missing runs/audits marked N/A or INELIGIBLE in Panel B",
        "caption": caption,
    }
    return True, None, fieldnames, csv_rows, render, meta


# ---------------------------------------------------------------------------
# Figure 7: Training Loss and Vegas Validation Curves (Actual Iteration Axes)
# ---------------------------------------------------------------------------


def _build_fig_07(
    inv: dict[str, Any],
    config: dict[str, Any],
) -> tuple[bool, str | None, list[str], list[dict[str, Any]], Any, dict[str, Any]]:
    canonical = inv.get("canonical_runs") or []
    seg_runs = [r for r in canonical if isinstance((r.get("history") or {}).get("rows"), list) and r["history"]["rows"]]
    pretrain_runs = [
        r
        for r in canonical
        if isinstance((r.get("pretrain_history") or {}).get("rows"), list) and r["pretrain_history"]["rows"]
    ]
    if not seg_runs and not pretrain_runs:
        return (
            False,
            "no_verified_training_histories",
            [],
            [],
            None,
            {
                "title": "Training Loss and Vegas Validation Curves",
                "category": "training_curve",
                "split": "vegas_train (loss) & vegas_val (IoU)",
                "protocol": "Training Dynamics",
                "n_description": "0 runs",
                "uncertainty_definition": "Individual seed trajectories",
                "missing_evidence": "No history.jsonl or pretrain_history.jsonl logged for eligible runs",
            },
        )

    pct = bool((config.get("plotting") or {}).get("percentage_scale", True))
    scale = 100.0 if pct else 1.0
    pal = _palette(config)

    csv_rows: list[dict[str, Any]] = []
    for r in seg_runs:
        exp = str(r.get("experiment"))
        seed = r.get("seed")
        for row in r["history"]["rows"]:
            it = _to_int(row.get("iter"))
            if it is None:
                continue
            csv_rows.append(
                {
                    "stage": "segmentation",
                    "experiment": exp,
                    "seed": seed,
                    "iter": it,
                    "loss": _to_float(row.get("loss")),
                    "loss_sup": _to_float(row.get("loss_sup")),
                    "loss_unsup": _to_float(row.get("loss_unsup")),
                    "vegas_val_teacher_iou": _to_float(row.get("vegas_val_teacher_iou")),
                    "vegas_val_student_iou": _to_float(row.get("vegas_val_student_iou")),
                }
            )
    for r in pretrain_runs:
        exp = str(r.get("experiment"))
        seed = r.get("seed")
        for row in r["pretrain_history"]["rows"]:
            it = _to_int(row.get("iter"))
            if it is None:
                continue
            csv_rows.append(
                {
                    "stage": "simclr_pretrain",
                    "experiment": exp,
                    "seed": seed,
                    "iter": it,
                    "loss": _to_float(row.get("loss")),
                    "loss_sup": "",
                    "loss_unsup": "",
                    "vegas_val_teacher_iou": "",
                    "vegas_val_student_iou": "",
                }
            )

    def render(variant: str) -> plt.Figure:
        has_pt = bool(pretrain_runs)
        ncols = 3 if has_pt else 2
        figsize = (5.4 * ncols, 4.8)
        fig, axes = plt.subplots(1, ncols, figsize=figsize)
        if ncols == 1:
            axes = [axes]

        ax_loss, ax_val = axes[0], axes[1]
        seen_exp_loss: set[str] = set()
        seen_exp_val: set[str] = set()

        for r in seg_runs:
            exp = str(r.get("experiment"))
            color = pal.get(exp, "#444444")
            rows = sorted(
                [x for x in r["history"]["rows"] if _to_int(x.get("iter")) is not None],
                key=lambda x: int(x["iter"]),
            )
            iters = [int(x["iter"]) for x in rows]
            losses = [_to_float(x.get("loss")) for x in rows]
            valid_l = [(it, lv) for it, lv in zip(iters, losses) if lv is not None]
            if valid_l:
                ax_loss.plot(
                    [p[0] for p in valid_l],
                    [p[1] for p in valid_l],
                    color=color,
                    linewidth=1.5,
                    alpha=0.85,
                    label=exp if exp not in seen_exp_loss else None,
                )
                seen_exp_loss.add(exp)

            t_ious = [_to_float(x.get("vegas_val_teacher_iou")) for x in rows]
            s_ious = [_to_float(x.get("vegas_val_student_iou")) for x in rows]
            is_mt = exp in ("B", "B-continued", "D", "F")

            valid_t = [(it, v * scale) for it, v in zip(iters, t_ious) if v is not None]
            if valid_t:
                lbl = f"{exp} ({'Teacher' if is_mt else 'Single'})" if exp not in seen_exp_val else None
                ax_val.plot(
                    [p[0] for p in valid_t],
                    [p[1] for p in valid_t],
                    color=color,
                    linestyle="-",
                    linewidth=1.7,
                    label=lbl,
                )
                seen_exp_val.add(exp)

            valid_s = [(it, v * scale) for it, v in zip(iters, s_ious) if v is not None]
            if valid_s and is_mt:
                lbl_s = f"{exp} (Student)" if f"{exp}_stu" not in seen_exp_val else None
                ax_val.plot(
                    [p[0] for p in valid_s],
                    [p[1] for p in valid_s],
                    color=color,
                    linestyle="--",
                    linewidth=1.2,
                    alpha=0.75,
                    label=lbl_s,
                )
                seen_exp_val.add(f"{exp}_stu")

        ax_loss.set_xlabel("Segmentation Training Iteration")
        ax_loss.set_ylabel("Total Segmentation Loss")
        ax_loss.set_title("Panel A: Segmentation Training Loss")
        ax_loss.grid(alpha=0.25, linestyle="--")
        if seen_exp_loss:
            ax_loss.legend(frameon=False, loc="upper right", ncol=2)

        ax_val.set_xlabel("Segmentation Training Iteration")
        ax_val.set_ylabel("Vegas Val Building IoU (%)" if pct else "Vegas Val Building IoU")
        ax_val.set_title("Panel B: Vegas Val IoU (Teacher Solid / Student Dashed)")
        ax_val.set_ylim(0, 105.0 if pct else 1.05)
        ax_val.grid(alpha=0.25, linestyle="--")
        if seen_exp_val:
            ax_val.legend(frameon=False, loc="lower right", fontsize=plt.rcParams["font.size"] * 0.72)

        if has_pt:
            ax_pt = axes[2]
            seen_pt: set[str] = set()
            for r in pretrain_runs:
                rows = sorted(
                    [x for x in r["pretrain_history"]["rows"] if _to_int(x.get("iter")) is not None],
                    key=lambda x: int(x["iter"]),
                )
                pts = [(int(x["iter"]), _to_float(x.get("loss"))) for x in rows]
                pts = [(i, l) for i, l in pts if l is not None]
                if pts:
                    lbl = f"C Pretrain (seed {r.get('seed')})" if f"s{r.get('seed')}" not in seen_pt else None
                    ax_pt.plot([p[0] for p in pts], [p[1] for p in pts], color=pal["C"], linewidth=1.6, label=lbl)
                    seen_pt.add(f"s{r.get('seed')}")
            ax_pt.set_xlabel("SimCLR Pretraining Iteration")
            ax_pt.set_ylabel("NT-Xent Contrastive Loss")
            ax_pt.set_title("Panel C: Experiment C SimCLR Pretrain Loss\n(Separate from Segmentation Loss)")
            ax_pt.grid(alpha=0.25, linestyle="--")
            if seen_pt:
                ax_pt.legend(frameon=False, loc="upper right")

        fig.suptitle("Training Optimization and Vegas Validation Dynamics (Actual Iteration Axes)", fontweight="bold")
        fig.tight_layout(rect=[0, 0.02, 1, 0.93])
        return fig

    exps_logged = sorted({str(r.get("experiment")) for r in seg_runs})
    caption = (
        "Segmentation training loss (Panel A) and SpaceNet Vegas validation Building IoU trajectories (Panel B) "
        "plotted against actual iteration numbers, distinguishing EMA Teacher (solid) and Student (dashed) branches "
        "for Mean Teacher experiments (B, B-continued, D, F). "
        + ("Panel C shows Experiment C SimCLR NT-Xent pretraining loss separately from segmentation loss. " if pretrain_runs else "")
        + f"Eligible experiments with logged histories: {exps_logged}."
    )
    fieldnames = [
        "stage", "experiment", "seed", "iter", "loss", "loss_sup",
        "loss_unsup", "vegas_val_teacher_iou", "vegas_val_student_iou",
    ]
    meta = {
        "title": "Training Loss and Vegas Validation Curves",
        "category": "training_curve",
        "split": "vegas_train (loss) & vegas_val (IoU)",
        "protocol": "Training Optimization Dynamics",
        "n_description": f"seg_runs={len(seg_runs)}, pretrain_runs={len(pretrain_runs)}",
        "uncertainty_definition": "Individual per-seed trajectories logged at validation intervals",
        "missing_evidence": "Missing experiments lack eligible history.jsonl logs",
        "caption": caption,
    }
    return True, None, fieldnames, csv_rows, render, meta


# ---------------------------------------------------------------------------
# Figure 8: Pseudo-Label Coverage and Building Fraction
# ---------------------------------------------------------------------------


def _build_fig_08(
    inv: dict[str, Any],
    config: dict[str, Any],
) -> tuple[bool, str | None, list[str], list[dict[str, Any]], Any, dict[str, Any]]:
    canonical = inv.get("canonical_runs") or []
    csv_rows: list[dict[str, Any]] = []
    for r in canonical:
        exp = str(r.get("experiment"))
        seed = r.get("seed")
        rows = (r.get("history") or {}).get("rows") or []
        for row in rows:
            it = _to_int(row.get("iter"))
            vpr = _to_float(row.get("valid_pseudo_ratio"))
            bpr = _to_float(row.get("building_pseudo_ratio"))
            if it is not None and (vpr is not None or bpr is not None):
                csv_rows.append(
                    {
                        "experiment": exp,
                        "seed": seed,
                        "iter": it,
                        "valid_pseudo_ratio": vpr,
                        "building_pseudo_ratio": bpr,
                        "lambda_u": _to_float(row.get("lambda_u")),
                    }
                )

    if not csv_rows:
        return (
            False,
            "no_pseudo_label_diagnostics_logged",
            [],
            [],
            None,
            {
                "title": "Mean Teacher Pseudo-Label Coverage and Building Fraction",
                "category": "pseudo_label",
                "split": "unlabeled_train_branch",
                "protocol": "Mean Teacher Consistency Monitoring",
                "n_description": "0 runs",
                "uncertainty_definition": "Per-seed logged mini-batch ratios at validation intervals",
                "missing_evidence": "No valid_pseudo_ratio or building_pseudo_ratio logs present",
            },
        )

    pct = bool((config.get("plotting") or {}).get("percentage_scale", True))
    scale = 100.0 if pct else 1.0
    pal = _palette(config)

    def render(variant: str) -> plt.Figure:
        figsize = (12.2, 4.9) if variant == "poster" else (11.2, 4.6)
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=figsize)

        grouped: dict[tuple[str, Any], list[dict[str, Any]]] = {}
        for row in csv_rows:
            grouped.setdefault((str(row["experiment"]), row["seed"]), []).append(row)

        seen_0: set[str] = set()
        seen_1: set[str] = set()
        for (exp, _seed), entries in sorted(grouped.items()):
            entries = sorted(entries, key=lambda e: int(e["iter"]))
            color = pal.get(exp, "#444444")
            vp = [(e["iter"], e["valid_pseudo_ratio"] * scale) for e in entries if e["valid_pseudo_ratio"] is not None]
            bp = [(e["iter"], e["building_pseudo_ratio"] * scale) for e in entries if e["building_pseudo_ratio"] is not None]
            if vp:
                ax0.plot([p[0] for p in vp], [p[1] for p in vp], color=color, linewidth=1.6, label=exp if exp not in seen_0 else None)
                seen_0.add(exp)
            if bp:
                ax1.plot([p[0] for p in bp], [p[1] for p in bp], color=color, linewidth=1.6, label=exp if exp not in seen_1 else None)
                seen_1.add(exp)

        ax0.set_xlabel("Iteration")
        ax0.set_ylabel("Valid Pseudo-Label Pixels (%)" if pct else "Valid Pseudo-Label Fraction")
        ax0.set_title("Panel A: High-Confidence Non-Padding Coverage")
        ax0.set_ylim(0, 105.0 if pct else 1.05)
        ax0.grid(alpha=0.25, linestyle="--")
        if seen_0:
            ax0.legend(frameon=False, loc="lower right")

        ax1.set_xlabel("Iteration")
        ax1.set_ylabel("Building Pixels in Valid Pseudo-Labels (%)" if pct else "Building Fraction in Valid Pseudo-Labels")
        ax1.set_title("Panel B: Pseudo-Label Building Fraction (Collapse Check)")
        ax1.set_ylim(0, 105.0 if pct else 1.05)
        ax1.grid(alpha=0.25, linestyle="--")
        if seen_1:
            ax1.legend(frameon=False, loc="upper right")

        fig.suptitle("Mean Teacher Unlabeled Pseudo-Label Coverage and Building Fraction", fontweight="bold")
        fig.tight_layout(rect=[0, 0.02, 1, 0.93])
        return fig

    exps = sorted({r["experiment"] for r in csv_rows})
    caption = (
        "Mean Teacher pseudo-label diagnostics logged at validation intervals: high-confidence non-padding pixel "
        "coverage (Panel A) and building pixel fraction among valid pseudo-labels (Panel B, monitoring against "
        f"all-background collapse). Logged experiments: {exps}."
    )
    fieldnames = ["experiment", "seed", "iter", "valid_pseudo_ratio", "building_pseudo_ratio", "lambda_u"]
    meta = {
        "title": "Mean Teacher Pseudo-Label Coverage and Building Fraction",
        "category": "pseudo_label",
        "split": "Vegas U (B, B-continued, D) / NC Raleigh U (F)",
        "protocol": "Mean Teacher Monitoring",
        "n_description": f"experiments={exps}",
        "uncertainty_definition": "Per-seed trajectories at logged validation steps",
        "missing_evidence": "Steps between validation intervals are not logged to history.jsonl",
        "caption": caption,
    }
    return True, None, fieldnames, csv_rows, render, meta


# ---------------------------------------------------------------------------
# Figure 9: Per-Chip IoU Distributions and Pooled Pixel Error Counts
# ---------------------------------------------------------------------------


def _build_fig_09(
    per_chip_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> tuple[bool, str | None, list[str], list[dict[str, Any]], Any, dict[str, Any]]:
    if not per_chip_rows:
        return (
            False,
            "no_per_chip_metrics_available",
            [],
            [],
            None,
            {
                "title": "Per-Chip Building IoU Distributions and Pixel Error Counts",
                "category": "per_chip",
                "split": "nc_charlotte",
                "protocol": "Per-Chip Diagnostic vs Pooled Metrics",
                "n_description": "0 chips",
                "uncertainty_definition": "IQR across chips (never substituted for pooled IoU)",
                "missing_evidence": "per_chip_metrics.csv not produced (no per_chip records in collected runs)",
            },
        )

    pct = bool((config.get("plotting") or {}).get("percentage_scale", True))
    scale = 100.0 if pct else 1.0
    pal = _palette(config)

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in per_chip_rows:
        exp = str(row.get("experiment") or "")
        coh = str(row.get("cohort") or "")
        iou = _to_float(row.get("building_iou"))
        if exp and coh and iou is not None:
            grouped.setdefault((exp, coh), []).append(row)

    if not grouped:
        return False, "no_valid_per_chip_ious", [], [], None, {
            "title": "Per-Chip Building IoU Distributions",
            "category": "per_chip",
            "split": "nc_charlotte",
            "protocol": "Per-Chip Diagnostic",
            "n_description": "0 chips",
            "uncertainty_definition": "IQR across chips",
            "missing_evidence": "Per-chip rows lack valid building_iou values",
        }

    sorted_keys = sorted(
        grouped.keys(),
        key=lambda k: (
            core.EXPERIMENTS_ORDER.index(k[0]) if k[0] in core.EXPERIMENTS_ORDER else 999,
            k[1],
        ),
    )
    csv_rows = list(per_chip_rows)

    def render(variant: str) -> plt.Figure:
        figsize = (12.8, 5.3) if variant == "poster" else (11.8, 4.9)
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=figsize)

        positions = np.arange(len(sorted_keys))
        box_data = []
        tick_labels = []
        pooled_ious = []
        tp_rates = []
        fp_rates = []
        fn_rates = []

        for exp, coh in sorted_keys:
            rows = grouped[(exp, coh)]
            vals = [_to_float(r["building_iou"]) * scale for r in rows if _to_float(r.get("building_iou")) is not None]
            box_data.append(vals)
            tick_labels.append(f"{exp}\n({coh})")

            tp_sum = sum(_to_int(r.get("tp")) or 0 for r in rows)
            fp_sum = sum(_to_int(r.get("fp")) or 0 for r in rows)
            fn_sum = sum(_to_int(r.get("fn")) or 0 for r in rows)
            denom = tp_sum + fp_sum + fn_sum
            if denom > 0:
                pooled_ious.append((tp_sum / denom) * scale)
                tp_rates.append((tp_sum / denom) * 100.0)
                fp_rates.append((fp_sum / denom) * 100.0)
                fn_rates.append((fn_sum / denom) * 100.0)
            else:
                pooled_ious.append(None)
                tp_rates.append(0.0)
                fp_rates.append(0.0)
                fn_rates.append(0.0)

        bp = ax0.boxplot(box_data, positions=positions, widths=0.5, patch_artist=True, showfliers=False)
        for patch, (exp, _coh) in zip(bp["boxes"], sorted_keys):
            patch.set_facecolor(pal.get(exp, "#888888"))
            patch.set_alpha(0.65)
            patch.set_edgecolor("#222222")
        for med in bp["medians"]:
            med.set_color("#111111")
            med.set_linewidth(1.6)

        rng = np.random.default_rng(42)
        for pos, vals in zip(positions, box_data):
            if vals:
                jitter = rng.uniform(-0.12, 0.12, size=len(vals))
                ax0.scatter(pos + jitter, vals, color="#222222", alpha=0.55, s=16, zorder=4)

        for pos, piou in zip(positions, pooled_ious):
            if piou is not None:
                ax0.scatter([pos], [piou], marker="D", s=55, color="#D55E00", edgecolor="white", linewidth=0.9, zorder=6,
                            label="Pooled TP/(TP+FP+FN)" if pos == 0 else None)

        ax0.set_xticks(positions)
        ax0.set_xticklabels(tick_labels)
        ax0.set_ylim(-2.0 if pct else -0.02, 108.0 if pct else 1.08)
        ax0.set_ylabel("Per-Chip Building IoU (%)" if pct else "Per-Chip Building IoU")
        ax0.set_title("Panel A: Per-Chip IoU Distribution vs Pooled IoU (Diamond)")
        ax0.grid(axis="y", alpha=0.25, linestyle="--")
        ax0.legend(frameon=False, loc="lower right")

        # Panel B: Breakdown of union pixels (TP + FP + FN)
        ax1.bar(positions, tp_rates, width=0.56, color="#009E73", label="TP (Correct Building)")
        ax1.bar(positions, fp_rates, width=0.56, bottom=tp_rates, color="#E69F00", label="FP (False Alarm)")
        ax1.bar(
            positions,
            fn_rates,
            width=0.56,
            bottom=[t + f for t, f in zip(tp_rates, fp_rates)],
            color="#D55E00",
            label="FN (Missed Building)",
        )
        ax1.set_xticks(positions)
        ax1.set_xticklabels(tick_labels)
        ax1.set_ylim(0, 112.0)
        ax1.set_ylabel("Share of Foreground Union Pixels (TP+FP+FN) %")
        ax1.set_title("Panel B: Pooled Pixel Error Composition")
        ax1.legend(frameon=False, loc="upper right", fontsize=plt.rcParams["font.size"] * 0.78)
        ax1.grid(axis="y", alpha=0.25, linestyle="--")

        fig.suptitle("Per-Chip Building IoU Variability and Pooled Pixel Error Composition", fontweight="bold")
        fig.tight_layout(rect=[0, 0.02, 1, 0.93])
        return fig

    caption = (
        "Per-chip building IoU boxplots with individual chip observations (Panel A; orange diamonds mark primary "
        "pooled building IoU = TP/(TP+FP+FN), which is never replaced by macro per-chip mean IoU) and pooled "
        "foreground union pixel composition into TP, FP, and FN (Panel B). "
        "Note per exp_F_nc_uda.py: per-chip IoU assigns 1.0 when tp+fp+fn==0, whereas pooled evaluation assigns 0.0."
    )
    fieldnames = list(per_chip_rows[0].keys())
    meta = {
        "title": "Per-Chip Building IoU Distributions and Pooled Error Composition",
        "category": "per_chip",
        "split": ", ".join(sorted({str(r.get("cohort")) for r in per_chip_rows})),
        "protocol": "Per-Chip Breakdown",
        "n_description": f"total_chip_rows={len(per_chip_rows)}",
        "uncertainty_definition": "Boxplots show per-chip IQR across image chips (not across seeds)",
        "missing_evidence": "Only experiments with logged per_chip records are shown",
        "caption": caption,
    }
    return True, None, fieldnames, csv_rows, render, meta


# ---------------------------------------------------------------------------
# Figure 10: Optional Measured Runtime Summary (Never Estimated)
# ---------------------------------------------------------------------------


def _build_fig_10(
    inv: dict[str, Any],
    config: dict[str, Any],
) -> tuple[bool, str | None, list[str], list[dict[str, Any]], Any, dict[str, Any]]:
    canonical = inv.get("canonical_runs") or []
    pal = _palette(config)
    csv_rows: list[dict[str, Any]] = []
    for r in canonical:
        rt = _to_float(r.get("runtime_wall_clock_sec"))
        step_secs = [
            _to_float(row.get("step_wall_sec"))
            for row in ((r.get("history") or {}).get("rows") or [])
            if _to_float(row.get("step_wall_sec")) is not None
        ]
        if rt is not None or step_secs:
            csv_rows.append(
                {
                    "experiment": str(r.get("experiment")),
                    "seed": r.get("seed"),
                    "total_wall_clock_sec": rt if rt is not None else "",
                    "mean_logged_step_wall_sec": (sum(step_secs) / len(step_secs)) if step_secs else "",
                    "logged_step_count": len(step_secs),
                }
            )

    if not csv_rows:
        return (
            False,
            "no_measured_runtime_logs_available",
            [],
            [],
            None,
            {
                "title": "Measured Training Runtime Summary",
                "category": "runtime",
                "split": "training_runs",
                "protocol": "Measured Logs Only (No Estimation)",
                "n_description": "0 runs",
                "uncertainty_definition": "Measured wall-clock seconds",
                "missing_evidence": "No measured runtime logs found; equal wall-clock time is never inferred from equal iterations",
            },
        )

    def render(variant: str) -> plt.Figure:
        figsize = (9.5, 4.6) if variant == "poster" else (8.8, 4.3)
        fig, ax = plt.subplots(figsize=figsize)
        labels = [f"{r['experiment']}\n(seed {r['seed']})" for r in csv_rows]
        vals = [
            (_to_float(r["total_wall_clock_sec"]) / 60.0)
            if _to_float(r["total_wall_clock_sec"]) is not None
            else (_to_float(r["mean_logged_step_wall_sec"]) or 0.0)
            for r in csv_rows
        ]
        use_min = any(_to_float(r["total_wall_clock_sec"]) is not None for r in csv_rows)
        colors = [pal.get(r["experiment"], "#666666") for r in csv_rows]
        x = np.arange(len(csv_rows))
        bars = ax.bar(x, vals, color=colors, edgecolor="#222222", width=0.55)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + max(vals + [1]) * 0.02, f"{h:.1f}", ha="center", va="bottom", fontsize=plt.rcParams["font.size"] * 0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Measured Total Wall-Clock Time (min)" if use_min else "Mean Logged Step Time (sec)")
        ax.set_title("Measured Wall-Clock Training Time (Logged Runs Only)")
        ax.set_ylim(0, max(vals + [1]) * 1.2)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        fig.tight_layout()
        return fig

    caption = (
        "Measured training wall-clock runtime strictly from runs with logged timing metadata. "
        "Runs without measured timing logs are omitted; wall-clock time is never estimated from iteration counts."
    )
    fieldnames = ["experiment", "seed", "total_wall_clock_sec", "mean_logged_step_wall_sec", "logged_step_count"]
    meta = {
        "title": "Measured Training Runtime Summary",
        "category": "runtime",
        "split": "training_runs",
        "protocol": "Measured Logs Only",
        "n_description": f"logged_runs={len(csv_rows)}",
        "uncertainty_definition": "Direct per-run wall-clock measurements",
        "missing_evidence": "Experiments without runtime_wall_clock_sec / step_wall_sec logs are excluded",
        "caption": caption,
    }
    return True, None, fieldnames, csv_rows, render, meta


# ---------------------------------------------------------------------------
# Figures 11 & 12: Qualitative NC Panels (Verified Assets Only, Fixed IDs)
# ---------------------------------------------------------------------------


def _discover_run_nc_visual_assets(run: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Locate verified pre-rendered 5-panel PNGs or saved raw prediction arrays in a run directory."""
    run_dir = Path(str(run.get("run_dir") or ""))
    if not run_dir.is_dir():
        return {}
    assets: dict[str, dict[str, Any]] = {}
    candidate_dirs = [
        run_dir / "final_evaluation" / "nc_charlotte_visualizations",
        run_dir / "nc_charlotte_visualizations",
        run_dir / "nc_visualizations",
    ]
    for vdir in candidate_dirs:
        if not vdir.is_dir():
            continue
        for p in sorted(vdir.glob("*.png")):
            m = re.match(r"^\d{3}_(.+)\.png$", p.name)
            chip_stem = m.group(1) if m else p.stem
            if chip_stem not in assets:
                assets[chip_stem] = {"type": "five_panel_png", "path": p}
    return assets


def _discover_posthoc_case_assets(run: dict[str, Any]) -> list[dict[str, Any]]:
    run_dir = Path(str(run.get("run_dir") or ""))
    if not run_dir.is_dir():
        return []
    found: list[dict[str, Any]] = []
    for cdir in (run_dir / "final_evaluation" / "nc_charlotte_cases", run_dir / "nc_charlotte_cases"):
        if not cdir.is_dir():
            continue
        for p in sorted(cdir.glob("*.png")):
            m = re.match(r"^(failure|typical)_(\d+)_iou([0-9.]+)_(.+)\.png$", p.name)
            if m:
                found.append(
                    {
                        "experiment": str(run.get("experiment")),
                        "seed": run.get("seed"),
                        "case_type": m.group(1),
                        "rank": int(m.group(2)),
                        "chip_iou": float(m.group(3)),
                        "chip": m.group(4),
                        "path": p,
                    }
                )
    return found


def _build_fig_11_qualitative(
    inv: dict[str, Any],
    data_audit: dict[str, Any],
    config: dict[str, Any],
) -> tuple[bool, str | None, list[str], list[dict[str, Any]], Any, dict[str, Any]]:
    canonical = inv.get("canonical_runs") or []
    assets_by_exp_chip: dict[str, dict[str, dict[str, Any]]] = {}
    exp_seed_used: dict[str, int] = {}

    # Prefer the lowest seed per experiment deterministically
    for r in sorted(canonical, key=lambda x: (core.EXPERIMENTS_ORDER.index(str(x.get("experiment"))) if str(x.get("experiment")) in core.EXPERIMENTS_ORDER else 999, int(x.get("seed") or 999))):
        exp = str(r.get("experiment") or "")
        if not exp or exp in assets_by_exp_chip:
            continue
        found = _discover_run_nc_visual_assets(r)
        if found:
            assets_by_exp_chip[exp] = found
            exp_seed_used[exp] = int(r.get("seed") or 0)

    if not assets_by_exp_chip:
        return (
            False,
            "no_verified_qualitative_nc_assets_found",
            [],
            [],
            None,
            {
                "title": "Qualitative NC Charlotte Prediction Comparison Panels",
                "category": "qualitative",
                "split": "nc_charlotte",
                "protocol": "Fixed-Sample Qualitative Comparison",
                "n_description": "0 samples",
                "uncertainty_definition": "Qualitative visual inspection (not population metrics)",
                "missing_evidence": "No verified NC visualization assets or probability maps found in collected runs",
            },
        )

    # Deterministic fixed sample IDs: explicit config list if provided, else sorted filenames before scoring
    fi_cfg = config.get("frozen_inference") or {}
    explicit_ids = [Path(str(x)).stem for x in (fi_cfg.get("fixed_qualitative_sample_ids") or [])]
    max_samples = int(fi_cfg.get("num_vis_samples", 5))
    all_chips = sorted({c for amap in assets_by_exp_chip.values() for c in amap.keys()})
    if explicit_ids:
        selected_chips = [c for c in explicit_ids if c in all_chips][:max_samples]
    else:
        selected_chips = all_chips[: min(3, max_samples)]

    if not selected_chips:
        return False, "no_matching_fixed_sample_ids", [], [], None, {
            "title": "Qualitative NC Charlotte Prediction Comparison Panels",
            "category": "qualitative",
            "split": "nc_charlotte",
            "protocol": "Fixed-Sample Qualitative Comparison",
            "n_description": "0 samples",
            "uncertainty_definition": "Qualitative inspection",
            "missing_evidence": "Configured fixed_qualitative_sample_ids not found in verified assets",
        }

    exps_ordered = [e for e in core.EXPERIMENTS_ORDER if e in assets_by_exp_chip]
    nc_test_comp = ((data_audit.get("nc") or {}).get("mmseg_mask_completeness") or {}).get("test")
    has_ref_masks = nc_test_comp == "complete"

    csv_rows: list[dict[str, Any]] = []
    for chip in selected_chips:
        for exp in exps_ordered:
            entry = assets_by_exp_chip[exp].get(chip)
            csv_rows.append(
                {
                    "chip": chip,
                    "experiment": exp,
                    "seed": exp_seed_used.get(exp),
                    "asset_present": entry is not None,
                    "asset_type": entry["type"] if entry else "missing",
                    "asset_path": str(entry["path"]) if entry else "",
                    "selection_rule": str(fi_cfg.get("qualitative_selection_rule") or "deterministic_sorted_filename_first_n_before_scoring"),
                    "reference_masks_available": has_ref_masks,
                }
            )

    try:
        from PIL import Image
    except ImportError:
        return False, "pillow_unavailable_to_compose_qualitative_assets", [], [], None, {
            "title": "Qualitative NC Charlotte Prediction Comparison Panels",
            "category": "qualitative",
            "split": "nc_charlotte",
            "protocol": "Fixed-Sample Qualitative Comparison",
            "n_description": "0 composed",
            "uncertainty_definition": "Qualitative inspection",
            "missing_evidence": "Pillow unavailable to read verified PNG assets",
        }

    def render(variant: str) -> plt.Figure:
        nrows = len(selected_chips) * len(exps_ordered)
        fig, axes = plt.subplots(nrows, 1, figsize=(13.5, max(3.0, 2.35 * nrows)))
        if nrows == 1:
            axes = [axes]

        r_idx = 0
        for chip in selected_chips:
            for exp in exps_ordered:
                ax = axes[r_idx]
                r_idx += 1
                entry = assets_by_exp_chip[exp].get(chip)
                if entry is not None and entry["path"].is_file():
                    with Image.open(entry["path"]) as im:
                        arr = np.asarray(im.convert("RGB"))
                    ax.imshow(arr)
                    ax.set_ylabel(f"{exp}\n(s{exp_seed_used[exp]})\n{chip}", rotation=0, labelpad=48, va="center", fontsize=plt.rcParams["font.size"] * 0.78)
                    ax.set_xticks([])
                    ax.set_yticks([])
                else:
                    ax.text(0.5, 0.5, f"{exp} | {chip}: Verified visual asset missing", ha="center", va="center")
                    ax.set_xticks([])
                    ax.set_yticks([])

        gt_note = "Reference masks present" if has_ref_masks else "No reference masks: qualitative output only"
        fig.suptitle(
            f"Fixed-Sample NC Charlotte Qualitative Comparison ({gt_note})\n"
            "[Image | Reference | Prediction | Contour/Overlay | Building Probability 0-1]",
            fontweight="bold",
        )
        fig.tight_layout(rect=[0.06, 0.02, 1, 0.94])
        return fig

    caption = (
        "Qualitative NC Charlotte comparison reusing verified full-resolution 5-panel assets "
        "(Image, Reference footprint if present, Binary Prediction, Overlay, Building Probability [0-1]) "
        f"for deterministically selected sample IDs {selected_chips} across models {exps_ordered}. "
        f"Selection rule: {fi_cfg.get('qualitative_selection_rule', 'deterministic_sorted_filename_first_n_before_scoring')}. "
        + ("Reference masks are unavailable on disk; this panel provides qualitative visualization only." if not has_ref_masks else "")
    )
    fieldnames = [
        "chip", "experiment", "seed", "asset_present", "asset_type",
        "asset_path", "selection_rule", "reference_masks_available",
    ]
    meta = {
        "title": "Qualitative NC Charlotte Prediction Comparison Panels",
        "category": "qualitative",
        "split": "nc_charlotte",
        "protocol": "Deterministic Fixed-Sample Qualitative Inspection",
        "n_description": f"chips={len(selected_chips)}, models={len(exps_ordered)}",
        "uncertainty_definition": "Qualitative visual examples; never substitute for population-level metrics",
        "missing_evidence": "Models without verified visualization assets are marked missing rather than fabricated",
        "caption": caption,
    }
    return True, None, fieldnames, csv_rows, render, meta


def _build_fig_12_posthoc_cases(
    inv: dict[str, Any],
    config: dict[str, Any],
) -> tuple[bool, str | None, list[str], list[dict[str, Any]], Any, dict[str, Any]]:
    canonical = inv.get("canonical_runs") or []
    all_cases: list[dict[str, Any]] = []
    for r in canonical:
        all_cases.extend(_discover_posthoc_case_assets(r))
    failure_cases = [c for c in all_cases if c["case_type"] == "failure"][:4]
    if not failure_cases:
        return (
            False,
            "no_posthoc_failure_case_assets_found",
            [],
            [],
            None,
            {
                "title": "Post-Hoc NC Charlotte Failure Case Examples",
                "category": "qualitative",
                "split": "nc_charlotte",
                "protocol": "Post-Hoc Error Analysis (Non-Representative)",
                "n_description": "0 cases",
                "uncertainty_definition": "Post-hoc lowest per-chip IoU failure examples",
                "missing_evidence": "No verified nc_charlotte_cases/failure_*.png assets logged",
            },
        )

    try:
        from PIL import Image
    except ImportError:
        return False, "pillow_unavailable_for_failure_cases", [], [], None, {
            "title": "Post-Hoc NC Charlotte Failure Case Examples",
            "category": "qualitative",
            "split": "nc_charlotte",
            "protocol": "Post-Hoc Error Analysis",
            "n_description": "0 composed",
            "uncertainty_definition": "Post-hoc lowest IoU chips",
            "missing_evidence": "Pillow unavailable",
        }

    csv_rows = [
        {
            "experiment": c["experiment"],
            "seed": c["seed"],
            "case_type": c["case_type"],
            "rank": c["rank"],
            "chip": c["chip"],
            "chip_iou": c["chip_iou"],
            "asset_path": str(c["path"]),
            "selection_rule": "post_hoc_lowest_per_chip_iou_among_chips_with_buildings",
        }
        for c in failure_cases
    ]

    def render(variant: str) -> plt.Figure:
        nrows = len(failure_cases)
        fig, axes = plt.subplots(nrows, 1, figsize=(13.5, max(3.0, 2.5 * nrows)))
        if nrows == 1:
            axes = [axes]
        for ax, c in zip(axes, failure_cases):
            with Image.open(c["path"]) as im:
                arr = np.asarray(im.convert("RGB"))
            ax.imshow(arr)
            ax.set_ylabel(
                f"FAILURE\n{c['experiment']} (s{c['seed']})\n{c['chip']}\nIoU={c['chip_iou']:.3f}",
                rotation=0,
                labelpad=52,
                va="center",
                fontsize=plt.rcParams["font.size"] * 0.78,
                color="#A61C1C",
                fontweight="bold",
            )
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(
            "POST-HOC FAILURE EXAMPLES (Lowest Per-Chip IoU — Not Representative of Population Performance)",
            fontweight="bold",
            color="#A61C1C",
        )
        fig.tight_layout(rect=[0.06, 0.02, 1, 0.93])
        return fig

    caption = (
        "Post-hoc failure case examples from NC Charlotte evaluation selected by lowest per-chip building IoU "
        "among chips containing ground-truth or predicted buildings (exp_F_nc_uda.py selection rule). "
        "These failure cases diagnose small-building misses, road/parking false positives, or boundary shifts "
        "and must never substitute for population-level pooled metrics."
    )
    fieldnames = ["experiment", "seed", "case_type", "rank", "chip", "chip_iou", "asset_path", "selection_rule"]
    meta = {
        "title": "Post-Hoc NC Charlotte Failure Case Examples",
        "category": "qualitative",
        "split": "nc_charlotte",
        "protocol": "Post-Hoc Error Analysis (Non-Representative)",
        "n_description": f"failure_examples={len(failure_cases)}",
        "uncertainty_definition": "Post-hoc extreme cases; not population uncertainty",
        "missing_evidence": "Only runs with saved nc_charlotte_cases assets appear",
        "caption": caption,
    }
    return True, None, fieldnames, csv_rows, render, meta


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def _write_captions_md(path: Path, entries: list[dict[str, Any]]) -> None:
    lines: list[str] = [
        "# Figure Captions and Provenance Summary",
        "",
        f"Generated UTC: `{core.utc_now_iso()}`",
        "",
        "## Generated Figures",
        "",
    ]
    generated = [e for e in entries if e["status"] == "generated"]
    omitted = [e for e in entries if e["status"] != "generated"]

    if not generated:
        lines.append("_No figures were generated._")
        lines.append("")
    for e in generated:
        lines.append(f"### {e['figure_id']} — {e['title']}")
        lines.append("")
        lines.append(f"- **Category:** {e['category']} | **Poster Subset:** `{e['in_poster_subset']}`")
        lines.append(f"- **Split / Cohort:** {e['split']}")
        lines.append(f"- **Protocol:** {e['protocol']}")
        lines.append(f"- **Sample Size (`n`):** {e['n_description']}")
        lines.append(f"- **Uncertainty Definition:** {e['uncertainty_definition']}")
        lines.append(f"- **Missing Evidence:** {e['missing_evidence']}")
        lines.append(f"- **Source CSV:** `{e['source_csv']}` ({e['source_csv_rows']} rows)")
        rep_paths = ", ".join(f"`{f['path']}`" for f in e.get("report_files", []))
        lines.append(f"- **Report Files:** {rep_paths}")
        if e.get("poster_files"):
            pos_paths = ", ".join(f"`{f['path']}`" for f in e["poster_files"])
            lines.append(f"- **Poster Files:** {pos_paths}")
        lines.append("")
        lines.append(f"**Caption:** {e['caption']}")
        lines.append("")

    lines.append("## Omitted Figures (Insufficient or Missing Evidence)")
    lines.append("")
    if not omitted:
        lines.append("_No figures were omitted._")
    else:
        for e in omitted:
            lines.append(
                f"- **`{e['figure_id']}`** ({e['title']}): omitted (`{e['omitted_reason']}`). "
                f"Missing evidence: {e['missing_evidence']}."
            )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def run_plotting(
    config: dict[str, Any],
    input_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    overwrite: bool | None = None,
    write_outputs: bool = True,
    formats: list[str] | None = None,
    png_dpi: int | None = None,
    source_inventory: dict[str, Any] | None = None,
    data_audit: dict[str, Any] | None = None,
    summary_statistics_rows: list[dict[str, Any]] | None = None,
    paired_deltas_rows: list[dict[str, Any]] | None = None,
    comparability_audit_rows: list[dict[str, Any]] | None = None,
    per_chip_rows: list[dict[str, Any]] | None = None,
    metrics_per_seed_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate report and poster figures, source CSVs, figure_manifest.json, and captions.md."""
    cfg = deepcopy(config)
    out_path = core.resolve_optional_path(output_dir if output_dir is not None else cfg.get("output_dir"))
    if out_path is None:
        out_path = Path("./analysis_outputs").resolve()
    in_path = core.resolve_optional_path(input_dir)
    ow = bool(cfg.get("overwrite_output", False) if overwrite is None else overwrite)

    if write_outputs:
        out_path = core.guard_output_dir(out_path, cfg, overwrite=ow, stage="plots")
        if ow:
            _clean_managed_subdirs(out_path, cfg)

    loaded = _load_inputs(
        cfg,
        in_path,
        out_path,
        source_inventory,
        data_audit,
        summary_statistics_rows,
        paired_deltas_rows,
        comparability_audit_rows,
        per_chip_rows,
        metrics_per_seed_rows,
    )
    inv = loaded["source_inventory"]
    da = loaded["data_audit"]
    sum_rows = loaded["summary_rows"]
    pd_rows = loaded["paired_rows"]
    ca_rows = loaded["comparability_rows"]
    pc_rows = loaded["per_chip_rows"]
    mps_rows = loaded["metrics_per_seed_rows"]

    plot_cfg = cfg.get("plotting", {})
    fmt_list = list(formats if formats is not None else (plot_cfg.get("formats") or ["pdf", "svg", "png"]))
    dpi_val = int(png_dpi if png_dpi is not None else plot_cfg.get("png_dpi", 300))
    poster_subset = set(plot_cfg.get("poster_figure_subset") or [])

    builders: dict[str, Any] = {
        "fig_01_experimental_design": lambda: _build_fig_01(inv, da, cfg),
        "fig_02_data_splits": lambda: _build_fig_02(da, cfg),
        "fig_03_vegas_val_and_test": lambda: _build_fig_03(sum_rows, mps_rows, cfg),
        "fig_04_nc_charlotte": lambda: _build_fig_04(sum_rows, mps_rows, cfg),
        "fig_05_paired_deltas": lambda: _build_fig_05(pd_rows, cfg),
        "fig_06_b_bcontinued_f_fairness": lambda: _build_fig_06(inv, sum_rows, mps_rows, ca_rows, cfg),
        "fig_07_training_curves": lambda: _build_fig_07(inv, cfg),
        "fig_08_pseudo_label_diagnostics": lambda: _build_fig_08(inv, cfg),
        "fig_09_per_chip_distributions": lambda: _build_fig_09(pc_rows, sum_rows, cfg),
        "fig_10_runtime_summary": lambda: _build_fig_10(inv, cfg),
        "fig_11_qualitative_nc_panels": lambda: _build_fig_11_qualitative(inv, da, cfg),
        "fig_12_posthoc_failure_cases": lambda: _build_fig_12_posthoc_cases(inv, cfg),
    }

    manifest_entries: list[dict[str, Any]] = []
    sources_dir = out_path / "figure_sources"

    for fig_id in FIGURE_ORDER:
        eligible, omitted_reason, fieldnames, csv_rows, render_fn, meta = builders[fig_id]()
        in_poster = fig_id in poster_subset
        if not eligible or render_fn is None:
            manifest_entries.append(
                {
                    "figure_id": fig_id,
                    "title": meta.get("title", fig_id),
                    "category": meta.get("category", "unknown"),
                    "status": "omitted",
                    "omitted_reason": omitted_reason or "insufficient_evidence",
                    "in_poster_subset": in_poster,
                    "split": meta.get("split"),
                    "protocol": meta.get("protocol"),
                    "n_description": meta.get("n_description"),
                    "uncertainty_definition": meta.get("uncertainty_definition"),
                    "missing_evidence": meta.get("missing_evidence"),
                    "source_csv": None,
                    "source_csv_sha256": None,
                    "source_csv_rows": 0,
                    "report_files": [],
                    "poster_files": [],
                    "caption": meta.get("caption") or f"Omitted due to {omitted_reason}.",
                }
            )
            continue

        src_rel = f"figure_sources/{fig_id}.csv"
        src_sha = None
        rep_files: list[dict[str, Any]] = []
        pos_files: list[dict[str, Any]] = []
        if write_outputs:
            src_path = sources_dir / f"{fig_id}.csv"
            core.write_csv(src_path, fieldnames, csv_rows)
            src_sha = core.sha256_file(src_path)
            rep_files, pos_files = _save_figure_variants(
                fig_id=fig_id,
                render_fn=render_fn,
                out_dir=out_path,
                config=cfg,
                formats=fmt_list,
                png_dpi=dpi_val,
                poster_subset=poster_subset,
            )

        manifest_entries.append(
            {
                "figure_id": fig_id,
                "title": meta["title"],
                "category": meta["category"],
                "status": "generated",
                "omitted_reason": None,
                "in_poster_subset": in_poster,
                "split": meta["split"],
                "protocol": meta["protocol"],
                "n_description": meta["n_description"],
                "uncertainty_definition": meta["uncertainty_definition"],
                "missing_evidence": meta["missing_evidence"],
                "source_csv": src_rel,
                "source_csv_sha256": src_sha,
                "source_csv_rows": len(csv_rows),
                "report_files": rep_files,
                "poster_files": pos_files,
                "caption": meta["caption"],
            }
        )

    manifest: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at_utc": core.utc_now_iso(),
        "output_dir": str(out_path),
        "formats": fmt_list,
        "png_dpi": dpi_val,
        "generated_count": sum(1 for e in manifest_entries if e["status"] == "generated"),
        "omitted_count": sum(1 for e in manifest_entries if e["status"] == "omitted"),
        "figures": manifest_entries,
        "disclosures": deepcopy(core.MANDATORY_DISCLOSURES),
    }

    written_files: list[str] = []
    if write_outputs:
        mf_path = out_path / "figure_manifest.json"
        cap_path = out_path / "captions.md"
        core.write_json(mf_path, manifest)
        _write_captions_md(cap_path, manifest_entries)
        written_files.extend([str(mf_path), str(cap_path)])
        for e in manifest_entries:
            if e["source_csv"]:
                written_files.append(str(out_path / e["source_csv"]))
            for rf in e.get("report_files", []):
                written_files.append(str(out_path / rf["path"]))
            for pf in e.get("poster_files", []):
                written_files.append(str(out_path / pf["path"]))

    return {
        "output_dir": str(out_path),
        "figure_manifest": manifest,
        "written_files": written_files,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Generate headless report/poster figures (PDF/SVG/300-dpi PNG), source CSVs, "
            "figure_manifest.json, and captions.md."
        )
    )
    p.add_argument(
        "--config",
        default=None,
        help="Path to analysis_config.json (defaults to built-in template configuration)",
    )
    p.add_argument(
        "--input-dir",
        default=None,
        help="Directory containing collected/statistical outputs (defaults to --output-dir)",
    )
    p.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for report_figures/, poster_figures/, figure_manifest.json, and captions.md",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly allow replacing existing figure outputs in output_dir",
    )
    p.add_argument(
        "--formats",
        nargs="+",
        default=None,
        help="Override output figure formats (e.g., pdf svg png)",
    )
    p.add_argument(
        "--dpi",
        type=int,
        default=None,
        help="Override PNG DPI (default: 300)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = core.load_analysis_config(args.config)
    res = run_plotting(
        cfg,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        overwrite=True if args.overwrite else None,
        write_outputs=True,
        formats=args.formats,
        png_dpi=args.dpi,
    )
    mf = res["figure_manifest"]
    print(
        f"[make_figures] generated={mf['generated_count']} | omitted={mf['omitted_count']} | "
        f"output_dir={res['output_dir']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
