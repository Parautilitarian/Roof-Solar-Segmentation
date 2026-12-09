import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import textwrap
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from analysis_core import (
    CANONICAL_EXPERIMENTS,
    METRIC_KEYS,
    V2_TRAINING_SPEC,
    build_mandatory_disclosures,
    ensure_output_dir,
    is_finite_number,
    load_config,
    sha256_file,
)


FIGURE_ROOT_ARTIFACTS: tuple[str, ...] = (
    "figure_manifest.json",
    "captions.md",
    "report_figures",
    "poster_figures",
)

METRIC_DISPLAY_NAMES: dict[str, str] = {
    "building_iou": "Building IoU",
    "building_dice": "Building Dice",
    "building_f1": "Building F1",
    "building_precision": "Precision",
    "building_recall": "Recall",
    "miou": "mIoU",
}

COMPARISON_LABELS: dict[str, str] = {
    "B_minus_A": "B − A\n(Vegas U + MT)",
    "C_minus_A": "C − A\n(SimCLR pretrain)",
    "D_minus_B": "D − B\n(SimCLR + MT vs MT)",
    "D_minus_C": "D − C\n(MT after SimCLR)",
    "F_minus_B": "F − B\n(UDA + extra iters)",
    "F_minus_B-continued": "F − B-continued\n(Compute-controlled UDA)",
    "B-continued_minus_B": "B-cont − B\n(Extra Vegas iters)",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_json_optional(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_csv_optional(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _parse_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if s == "" or s.lower() in {"none", "null", "nan"}:
        return None
    try:
        f = float(s)
    except ValueError:
        return None
    return f if is_finite_number(f) else None


def _parse_int(val: Any) -> int | None:
    if val is None:
        return None
    s = str(val).strip()
    if s == "" or s.lower() in {"none", "null"}:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def _parse_bool(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in {"true", "1", "yes"}:
        return True
    if s in {"false", "0", "no"}:
        return False
    return None


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            out_row = {}
            for k in fieldnames:
                v = row.get(k)
                if v is None:
                    out_row[k] = ""
                elif isinstance(v, bool):
                    out_row[k] = "true" if v else "false"
                else:
                    out_row[k] = v
            writer.writerow(out_row)


def _prepare_figures_output_dir(
    output_dir: str | Path,
    input_dir: Path | None,
    overwrite: bool,
) -> Path:
    out = Path(output_dir)
    if out.exists():
        if not out.is_dir():
            raise NotADirectoryError(f"Output path exists and is not a directory: {out}")
        existing_targets: list[str] = []
        for name in FIGURE_ROOT_ARTIFACTS:
            p = out / name
            if p.is_file():
                existing_targets.append(name)
            elif p.is_dir() and any(p.iterdir()):
                existing_targets.append(name)
        if existing_targets and not overwrite:
            raise FileExistsError(
                f"Existing figure artifact(s) in {out}: {existing_targets}. "
                "Specify a new --output_dir or pass --overwrite_analysis explicitly."
            )
        same_as_input = input_dir is not None and out.resolve() == input_dir.resolve()
        if not same_as_input and list(out.iterdir()) and not overwrite:
            return ensure_output_dir(out, overwrite=False)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report_figures").mkdir(parents=True, exist_ok=True)
    (out / "report_figures" / "data").mkdir(parents=True, exist_ok=True)
    (out / "poster_figures").mkdir(parents=True, exist_ok=True)
    return out


def _apply_rc_style(cfg: Mapping[str, Any], is_poster: bool = False) -> None:
    plot_cfg = cfg["plotting"]
    font_family = plot_cfg.get("font_family", "DejaVu Sans")
    base_size = int(
        plot_cfg.get("poster_font_size", 14)
        if is_poster
        else plot_cfg.get("report_font_size", 10)
    )
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [font_family, "DejaVu Sans", "Arial"],
            "font.size": base_size,
            "axes.titlesize": base_size + 2,
            "axes.titleweight": "bold",
            "axes.labelsize": base_size + 1,
            "xtick.labelsize": max(7, base_size - 1),
            "ytick.labelsize": max(7, base_size - 1),
            "legend.fontsize": max(7, base_size - 1),
            "figure.titlesize": base_size + 3,
            "figure.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.15,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _save_figure_variants(
    fig: plt.Figure,
    out_dir: Path,
    fig_id: str,
    cfg: Mapping[str, Any],
    is_poster_variant: bool = False,
) -> list[dict[str, Any]]:
    # Reflow headings at the final physical size, before exporting all formats.
    if fig_id not in {"fig01_experimental_design", "fig11_qualitative_nc_panels"}:
        if is_poster_variant:
            fig.set_size_inches(fig.get_figwidth() * 1.35, fig.get_figheight() * 1.25)
        for ax in fig.axes:
            title = ax.get_title()
            if title:
                ax.set_title("\n".join(textwrap.fill(line, width=43, break_long_words=False)
                                       for line in title.splitlines()), pad=14)
        fig.tight_layout(pad=2.0, w_pad=3.5, h_pad=2.5)
    plot_cfg = cfg["plotting"]
    formats = [str(fmt).lower() for fmt in plot_cfg.get("formats", ["pdf", "svg", "png"])]
    dpi = int(plot_cfg.get("png_dpi", 300))
    target_dir = (out_dir / "poster_figures") if is_poster_variant else (out_dir / "report_figures")
    target_dir.mkdir(parents=True, exist_ok=True)
    saved: list[dict[str, Any]] = []
    for fmt in formats:
        dest = target_dir / f"{fig_id}.{fmt}"
        save_kwargs: dict[str, Any] = {"bbox_inches": "tight", "pad_inches": 0.15}
        if fmt == "png":
            save_kwargs["dpi"] = dpi
        fig.savefig(dest, **save_kwargs)
        saved.append(
            {
                "format": fmt,
                "path": str(dest.resolve()),
                "relative_path": f"{target_dir.name}/{dest.name}",
                "sha256": sha256_file(dest),
                "dpi": dpi if fmt == "png" else None,
            }
        )
    return saved


def _render_with_report_and_poster(
    build_fn,
    fig_id: str,
    out_dir: Path,
    cfg: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    poster_subset = set(cfg["plotting"].get("poster_figures_subset") or [])
    report_files: list[dict[str, Any]] = []
    poster_files: list[dict[str, Any]] = []

    _apply_rc_style(cfg, is_poster=False)
    fig_rep = build_fn(is_poster=False)
    try:
        report_files = _save_figure_variants(
            fig_rep, out_dir=out_dir, fig_id=fig_id, cfg=cfg, is_poster_variant=False
        )
    finally:
        plt.close(fig_rep)

    if fig_id in poster_subset:
        _apply_rc_style(cfg, is_poster=True)
        fig_post = build_fn(is_poster=True)
        try:
            poster_files = _save_figure_variants(
                fig_post, out_dir=out_dir, fig_id=fig_id, cfg=cfg, is_poster_variant=True
            )
        finally:
            plt.close(fig_post)

    return report_files, poster_files


def _make_skipped_entry(
    fig_id: str,
    title: str,
    reason: str,
    in_poster_subset: bool,
    source_data_inputs: Sequence[str],
    missing_evidence: Sequence[str],
) -> dict[str, Any]:
    return {
        "figure_id": fig_id,
        "title": title,
        "status": "skipped",
        "skip_reason": reason,
        "in_poster_subset": in_poster_subset,
        "report_files": [],
        "poster_files": [],
        "source_csv": None,
        "source_data_inputs": list(source_data_inputs),
        "n_by_group": {},
        "missing_evidence": list(missing_evidence),
        "caption": f"Omitted ({fig_id}): {reason}",
    }


def _make_generated_entry(
    fig_id: str,
    title: str,
    in_poster_subset: bool,
    report_files: list[dict[str, Any]],
    poster_files: list[dict[str, Any]],
    source_csv_path: Path,
    source_data_inputs: Sequence[str],
    n_by_group: Mapping[str, Any],
    missing_evidence: Sequence[str],
    caption: str,
    notes: Sequence[str] = (),
) -> dict[str, Any]:
    return {
        "figure_id": fig_id,
        "title": title,
        "status": "generated",
        "skip_reason": None,
        "in_poster_subset": in_poster_subset,
        "report_files": report_files,
        "poster_files": poster_files,
        "source_csv": {
            "path": str(source_csv_path.resolve()),
            "relative_path": f"report_figures/data/{source_csv_path.name}",
            "sha256": sha256_file(source_csv_path),
        },
        "source_data_inputs": list(source_data_inputs),
        "n_by_group": dict(n_by_group),
        "missing_evidence": list(missing_evidence),
        "caption": caption,
        "notes": list(notes),
    }


# ---------------------------------------------------------------------------
# Figure (a): Experimental design & protocol verification diagram
# ---------------------------------------------------------------------------
def _build_fig01_experimental_design(
    source_inventory: Mapping[str, Any] | None,
    cfg: Mapping[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    fig_id = "fig01_experimental_design"
    poster_subset = set(cfg["plotting"].get("poster_figures_subset") or [])
    in_poster = fig_id in poster_subset
    expected_seeds = cfg["seeds"]["expected_seeds"]
    palette = cfg["plotting"]["palette"]

    avail = (source_inventory or {}).get("availability_matrix") or {}
    total_verified = 0
    total_expected = len(CANONICAL_EXPERIMENTS) * len(expected_seeds)
    csv_rows: list[dict[str, Any]] = []
    n_by_group: dict[str, int] = {}

    for exp in CANONICAL_EXPERIMENTS:
        spec = cfg["experiment_mappings"][exp]
        verified_seeds: list[int] = []
        missing_seeds: list[int] = []
        diag_seeds: list[int] = []
        for s in expected_seeds:
            st = ((avail.get(exp) or {}).get(str(s)) or {}).get("status", "missing")
            if st == "verified_formal":
                verified_seeds.append(s)
            elif st == "excluded_or_diagnostic_only":
                diag_seeds.append(s)
            else:
                missing_seeds.append(s)
        total_verified += len(verified_seeds)
        n_by_group[exp] = len(verified_seeds)
        csv_rows.append(
            {
                "experiment": exp,
                "protocol": spec["expected_protocol"],
                "architecture": spec["expected_architecture"],
                "selected_branch": spec["expected_selected_branch"],
                "model_selection_split": spec["model_selection_split"],
                "uses_nc_training_images": spec["uses_nc_training_images"],
                "is_reference_only": spec["is_reference_only"],
                "verified_formal_n": len(verified_seeds),
                "expected_n": len(expected_seeds),
                "verified_seeds": ";".join(str(x) for x in verified_seeds),
                "diagnostic_or_excluded_seeds": ";".join(str(x) for x in diag_seeds),
                "missing_seeds": ";".join(str(x) for x in missing_seeds),
            }
        )

    src_csv = out_dir / "report_figures" / "data" / f"{fig_id}_source.csv"
    _write_csv(
        src_csv,
        [
            "experiment",
            "protocol",
            "architecture",
            "selected_branch",
            "model_selection_split",
            "uses_nc_training_images",
            "is_reference_only",
            "verified_formal_n",
            "expected_n",
            "verified_seeds",
            "diagnostic_or_excluded_seeds",
            "missing_seeds",
        ],
        csv_rows,
    )

    if total_verified == 0:
        design_state = "PLANNED DESIGN (0 formal runs verified)"
    elif total_verified < total_expected:
        design_state = (
            f"PARTIAL VERIFICATION ({total_verified}/{total_expected} formal runs verified; "
            "unverified branches remain planned)"
        )
    else:
        design_state = f"VERIFIED EXPERIMENTAL PIPELINE ({total_verified}/{total_expected} formal runs verified)"

    def _draw_box(
        ax,
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        facecolor: str,
        edgecolor: str = "#333333",
        fontsize: float = 8.5,
        linestyle: str = "-",
        text_color: str = "#111111",
    ) -> None:
        patch = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=1.4,
            linestyle=linestyle,
        )
        ax.add_patch(patch)
        label = ax.text(
            x + w / 2.0,
            y + h / 2.0,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            color=text_color,
            linespacing=1.22,
        )
        # Fit text to the actual box interior, including narrow data-pool boxes.
        ax.figure.canvas.draw()
        renderer = ax.figure.canvas.get_renderer()
        p0 = ax.transData.transform((x, y))
        p1 = ax.transData.transform((x + w, y + h))
        max_width, max_height = (p1 - p0) * [0.94, 0.90]
        while label.get_fontsize() > 6:
            bounds = label.get_window_extent(renderer)
            if bounds.width <= max_width and bounds.height <= max_height:
                break
            label.set_fontsize(label.get_fontsize() - 0.2)

    def _draw_arrow(ax, x1: float, y1: float, x2: float, y2: float, style: str = "-") -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "->",
                "color": "#444444",
                "lw": 1.3,
                "linestyle": style,
                "shrinkA": 2,
                "shrinkB": 2,
            },
        )

    def build(is_poster: bool = False) -> plt.Figure:
        size = tuple(cfg["plotting"]["figure_sizes_inches"].get("report_wide", [10.5, 5.5]))
        fig_w = size[0] * (1.05 if not is_poster else 1.15)
        fig_h = size[1] * (1.22 if not is_poster else 1.25)
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.axis("off")
        ax.grid(False)

        fs = 9.5 if is_poster else 8.2
        fs_sm = 8.5 if is_poster else 7.4

        # Status banner
        banner_color = "#FFF4E5" if total_verified < total_expected else "#EAF7EE"
        banner_edge = "#D55E00" if total_verified < total_expected else "#009E73"
        _draw_box(
            ax,
            0.02,
            0.915,
            0.96,
            0.065,
            f"Roof-Proxy Segmentation & NC Cross-Domain Protocol\n{design_state}",
            facecolor=banner_color,
            edgecolor=banner_edge,
            fontsize=fs + 1.2,
        )

        # Left column: Data pools
        _draw_box(
            ax,
            0.02,
            0.57,
            0.18,
            0.29,
            "SpaceNet Vegas\n(Train Split)\nFixed per-seed L/U:\n• L: 20% labeled (0/1)\n• U: 80% unlabeled\n• 100% L for Ref E",
            facecolor="#EEF4FA",
            edgecolor="#0072B2",
            fontsize=fs_sm,
        )
        _draw_box(
            ax,
            0.02,
            0.16,
            0.18,
            0.28,
            "North Carolina (NC)\n• Raleigh (train): U only\n  for F (no NC masks)\n• Durham (val): separate\n  target-val protocol only\n• Charlotte (test): held-out",
            facecolor="#FDF0F6",
            edgecolor="#CC79A7",
            fontsize=fs_sm,
        )

        # Middle-left: Pretraining / Source models
        def _status_tag(exp_name: str) -> str:
            nv = n_by_group.get(exp_name, 0)
            return f"[{nv}/{len(expected_seeds)} verified]" if total_verified > 0 else "[planned]"

        _draw_box(
            ax,
            0.25,
            0.76,
            0.18,
            0.11,
            f"A: Few-Shot Sup.\n20% Vegas L (SGD)\n{_status_tag('A')}",
            facecolor="#EBF4FA",
            edgecolor=palette.get("A", "#0072B2"),
            fontsize=fs_sm,
        )
        _draw_box(
            ax,
            0.25,
            0.60,
            0.18,
            0.12,
            f"B: Vegas Mean Teacher\n20% L + 80% U (Teacher)\n{_status_tag('B')}",
            facecolor="#FFF6E5",
            edgecolor=palette.get("B", "#E69F00"),
            fontsize=fs_sm,
        )
        _draw_box(
            ax,
            0.25,
            0.44,
            0.18,
            0.12,
            "SimCLR Pretrain (Vegas)\nL+U images only (SGD)\nShared encoder for C & D",
            facecolor="#F0F8FC",
            edgecolor=palette.get("C", "#56B4E9"),
            linestyle="--",
            fontsize=fs_sm,
        )
        _draw_box(
            ax,
            0.25,
            0.28,
            0.18,
            0.11,
            f"E: Full Sup. Reference\n100% Vegas train (not\nupper bound) {_status_tag('E')}",
            facecolor="#F2F2F2",
            edgecolor=palette.get("E", "#7F7F7F"),
            fontsize=fs_sm,
        )

        # Middle-right: SimCLR downstream & Continuation / Adaptation
        _draw_box(
            ax,
            0.48,
            0.69,
            0.20,
            0.12,
            f"B-continued (Control)\nInit = B best ckpt\nVegas L+U (+budget)\n{_status_tag('B-continued')}",
            facecolor="#FDEEE7",
            edgecolor=palette.get("B-continued", "#D55E00"),
            fontsize=fs_sm,
        )
        _draw_box(
            ax,
            0.48,
            0.50,
            0.20,
            0.11,
            f"C: SimCLR + Few-Shot\nVegas L fine-tune\n{_status_tag('C')}",
            facecolor="#EDF7FC",
            edgecolor=palette.get("C", "#56B4E9"),
            fontsize=fs_sm,
        )
        _draw_box(
            ax,
            0.48,
            0.35,
            0.20,
            0.11,
            f"D: SimCLR + Mean Teacher\nVegas L+U (Teacher)\n{_status_tag('D')}",
            facecolor="#E9F7F2",
            edgecolor=palette.get("D", "#009E73"),
            fontsize=fs_sm,
        )
        _draw_box(
            ax,
            0.48,
            0.16,
            0.20,
            0.13,
            f"F: NC UDA (Mean Teacher)\nInit = same B best ckpt\nVegas L + Raleigh U (SGD)\n{_status_tag('F')}",
            facecolor="#FAEDF4",
            edgecolor=palette.get("F", "#CC79A7"),
            fontsize=fs_sm,
        )

        # Right column: Selection and Held-out evaluation
        _draw_box(
            ax,
            0.73,
            0.62,
            0.25,
            0.22,
            "Model Selection Gate\n• Vegas val (Building IoU)\n  selects A, B, B-cont, C, D, E, F\n• Durham val = separate\n  target-val protocol only\n• Charlotte NEVER selects",
            facecolor="#FFFCEB",
            edgecolor="#B58900",
            fontsize=fs_sm,
        )
        _draw_box(
            ax,
            0.73,
            0.36,
            0.25,
            0.20,
            "Protocol 1: Direct Transfer\n(A, B, B-cont, C, D, E)\nHeld-out NC Charlotte test\n+ optional Vegas test\nFull-image tiled eval (0.5)",
            facecolor="#EEF4FA",
            edgecolor="#0072B2",
            fontsize=fs_sm,
        )
        _draw_box(
            ax,
            0.73,
            0.15,
            0.25,
            0.16,
            "Protocol 2: UDA Evaluation\n(F on NC Charlotte test)\nF − B-cont isolates UDA\nF − B includes extra iters",
            facecolor="#FAEDF4",
            edgecolor="#CC79A7",
            fontsize=fs_sm,
        )

        # Footer disclosure box
        _draw_box(
            ax,
            0.02,
            0.02,
            0.96,
            0.09,
            "Architecture: MMSeg 1.2.2 UNet + FCNHead (+0.4 auxiliary head)\n"
            + (
                "Controls (v2): SGD (lr={lr}, momentum={mom}, weight decay={wd}); linear warmup {wu} steps, polynomial decay p=0.9\n".format(
                    lr=cfg["expected_protocol_v2"]["optimizer"].get("lr"),
                    mom=cfg["expected_protocol_v2"]["optimizer"].get("momentum"),
                    wd=cfg["expected_protocol_v2"]["optimizer"].get("weight_decay"),
                    wu=cfg["expected_protocol_v2"]["scheduler"].get("warmup_iters"),
                )
                if (source_inventory or {}).get("publication_training_spec") == V2_TRAINING_SPEC
                else "Controls: SGD (lr=0.001, momentum=0, weight decay=1e-4); polynomial decay p=0.9\n"
            )
            + "Footprint proxy labels; roof area / solar capacity not validated. Stretch and spatial-buffer limitations apply.",
            facecolor="#F8F9FA",
            edgecolor="#888888",
            fontsize=fs_sm - 0.3,
        )

        # Arrows
        _draw_arrow(ax, 0.20, 0.78, 0.25, 0.81)
        _draw_arrow(ax, 0.20, 0.70, 0.25, 0.66)
        _draw_arrow(ax, 0.20, 0.62, 0.25, 0.50)
        _draw_arrow(ax, 0.20, 0.59, 0.25, 0.34)
        _draw_arrow(ax, 0.43, 0.68, 0.48, 0.75)
        _draw_arrow(ax, 0.43, 0.63, 0.48, 0.24)
        _draw_arrow(ax, 0.20, 0.26, 0.48, 0.21, style="--")
        _draw_arrow(ax, 0.43, 0.52, 0.48, 0.55)
        _draw_arrow(ax, 0.43, 0.47, 0.48, 0.40)
        _draw_arrow(ax, 0.68, 0.75, 0.73, 0.75)
        _draw_arrow(ax, 0.68, 0.55, 0.73, 0.70)
        _draw_arrow(ax, 0.68, 0.40, 0.73, 0.67)
        _draw_arrow(ax, 0.68, 0.23, 0.73, 0.65, style="--")
        _draw_arrow(ax, 0.855, 0.62, 0.855, 0.56)
        _draw_arrow(ax, 0.96, 0.62, 0.96, 0.31, style="--")

        return fig

    report_files, poster_files = _render_with_report_and_poster(
        build, fig_id=fig_id, out_dir=out_dir, cfg=cfg
    )
    missing_ev = []
    if total_verified == 0:
        missing_ev.append("No verified formal runs found; figure depicts planned experimental design.")
    elif total_verified < total_expected:
        missing_ev.append(
            f"Only {total_verified}/{total_expected} expected experiment-seed formal runs are verified."
        )

    caption = (
        f"**Figure 1 ({'Planned Experimental Design' if total_verified == 0 else 'Experimental Design & Verification Status'}).** "
        f"Overview of experimental groups A–F and B-continued across SpaceNet Vegas (20% L / 80% U fixed per-seed splits; "
        f"100% train for reference group E) and North Carolina (Raleigh unlabeled adaptation for Protocol 2, Durham target-validation "
        f"if run separately, and Charlotte held-out final test). Primary model selection uses SpaceNet Vegas validation building IoU; "
        f"NC Charlotte is never used for selection. Verified formal runs: {total_verified}/{total_expected} across expected seeds "
        f"{expected_seeds}."
    )
    return _make_generated_entry(
        fig_id=fig_id,
        title="Experimental Design and Protocol Overview",
        in_poster_subset=in_poster,
        report_files=report_files,
        poster_files=poster_files,
        source_csv_path=src_csv,
        source_data_inputs=["source_inventory.json"],
        n_by_group=n_by_group,
        missing_evidence=missing_ev,
        caption=caption,
    )


# ---------------------------------------------------------------------------
# Figure (b): Data split counts from manifests
# ---------------------------------------------------------------------------
def _build_fig02_data_splits(
    data_audit: Mapping[str, Any] | None,
    cfg: Mapping[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    fig_id = "fig02_data_splits"
    poster_subset = set(cfg["plotting"].get("poster_figures_subset") or [])
    in_poster = fig_id in poster_subset
    title = "Dataset Split Counts and Semi-Supervised L/U Partition"

    if not data_audit:
        return _make_skipped_entry(
            fig_id, title, "data_audit.json unavailable", in_poster, [], ["data_audit.json"]
        )

    vegas = data_audit.get("spacenet_vegas") or {}
    nc = data_audit.get("nc") or {}
    semi = data_audit.get("semi_splits") or {}
    expected_seeds = cfg["seeds"]["expected_seeds"]

    vegas_available = bool(vegas.get("available"))
    nc_available = bool(nc.get("available"))
    semi_available = bool(semi.get("available"))
    if not (vegas_available or nc_available or semi_available):
        return _make_skipped_entry(
            fig_id,
            title,
            "Neither SpaceNet Vegas nor North Carolina dataset manifests were found locally.",
            in_poster,
            ["data_audit.json"],
            ["spacenet_vegas split.csv/images", "nc split.csv/images", "semi_splits.json"],
        )

    # Collect counts from manifests (fallback to on_disk_counts only if manifest missing, flagged clearly)
    def _split_count(ds_audit: Mapping[str, Any], split: str) -> tuple[int, str]:
        mc = (ds_audit.get("manifest_counts_by_split") or {}).get(split)
        if mc is not None:
            return int(mc), "split.csv"
        od = ((ds_audit.get("on_disk_counts") or {}).get(split) or {}).get("images")
        if od is not None and ds_audit.get("available"):
            return int(od), "on_disk_images_fallback"
        return 0, "missing"

    csv_rows: list[dict[str, Any]] = []
    missing_evidence: list[str] = []

    vegas_counts: dict[str, int] = {}
    for sp in ("train", "val", "test"):
        cnt, src = _split_count(vegas, sp)
        vegas_counts[sp] = cnt
        mask_st = ((vegas.get("mask_audit") or {}).get(sp) or {}).get("status", "absent")
        csv_rows.append(
            {
                "dataset": "SpaceNet Vegas",
                "split": sp,
                "city": "Las Vegas",
                "partition": "all",
                "count": cnt,
                "count_source": src,
                "mask_status": mask_st,
                "split_csv_valid": vegas.get("split_csv_valid"),
            }
        )
        if src == "missing":
            missing_evidence.append(f"SpaceNet Vegas {sp} missing locally")

    nc_city_map = {"train": "Raleigh (U for F)", "val": "Durham (Target Val)", "test": "Charlotte (Held-Out)"}
    nc_counts: dict[str, int] = {}
    for sp in ("train", "val", "test"):
        cnt, src = _split_count(nc, sp)
        nc_counts[sp] = cnt
        mask_st = ((nc.get("mask_audit") or {}).get(sp) or {}).get("status", "absent")
        csv_rows.append(
            {
                "dataset": "North Carolina",
                "split": sp,
                "city": nc_city_map[sp],
                "partition": "all",
                "count": cnt,
                "count_source": src,
                "mask_status": mask_st,
                "split_csv_valid": nc.get("split_csv_valid"),
            }
        )
        if src == "missing":
            missing_evidence.append(f"NC {sp} missing locally")

    # L/U partition counts per expected seed
    semi_seed_counts: dict[int, tuple[int | None, int | None]] = {}
    seeds_dict = semi.get("seeds") or {}
    for s in expected_seeds:
        s_info = seeds_dict.get(str(s)) or {}
        lc = s_info.get("labeled_count") if s_info.get("present") else None
        uc = s_info.get("unlabeled_count") if s_info.get("present") else None
        semi_seed_counts[s] = (lc, uc)
        csv_rows.append(
            {
                "dataset": "SpaceNet Vegas L/U",
                "split": f"train_seed_{s}",
                "city": "Las Vegas",
                "partition": "labeled/unlabeled",
                "count": (lc or 0) + (uc or 0) if (lc is not None and uc is not None) else "",
                "count_source": "semi_splits.json" if s_info.get("present") else "missing",
                "mask_status": f"L={lc}, U={uc}" if lc is not None else "missing",
                "split_csv_valid": s_info.get("disjoint"),
            }
        )
        if not s_info.get("present"):
            missing_evidence.append(f"semi_splits.json seed {s} missing")

    src_csv = out_dir / "report_figures" / "data" / f"{fig_id}_source.csv"
    _write_csv(
        src_csv,
        ["dataset", "split", "city", "partition", "count", "count_source", "mask_status", "split_csv_valid"],
        csv_rows,
    )

    split_pal = cfg["plotting"]["split_palette"]

    def build(is_poster: bool = False) -> plt.Figure:
        size = tuple(cfg["plotting"]["figure_sizes_inches"].get("report_wide", [10.5, 5.5]))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(size[0], size[1] * 0.85))

        # Left panel: Vegas & NC geographic split counts
        categories = [
            "Vegas\ntrain",
            "Vegas\nval",
            "Vegas\ntest",
            "NC\nRaleigh\n(train)",
            "NC\nDurham\n(val)",
            "NC\nCharlotte\n(test)",
        ]
        vals = [
            vegas_counts["train"],
            vegas_counts["val"],
            vegas_counts["test"],
            nc_counts["train"],
            nc_counts["val"],
            nc_counts["test"],
        ]
        srcs = [
            _split_count(vegas, "train")[1],
            _split_count(vegas, "val")[1],
            _split_count(vegas, "test")[1],
            _split_count(nc, "train")[1],
            _split_count(nc, "val")[1],
            _split_count(nc, "test")[1],
        ]
        bar_colors = [
            split_pal.get("train", "#0072B2"),
            split_pal.get("val", "#56B4E9"),
            split_pal.get("test", "#CC79A7"),
            split_pal.get("train", "#0072B2"),
            split_pal.get("val", "#56B4E9"),
            split_pal.get("test", "#CC79A7"),
        ]

        x = np.arange(len(categories))
        max_v = max(vals) if any(vals) else 10
        for idx, (xv, val, src, col) in enumerate(zip(x, vals, srcs, bar_colors)):
            if src == "missing":
                ax1.text(xv, max_v * 0.05, "Missing", ha="center", va="bottom", fontsize=8, color="#888888", rotation=90)
            else:
                ax1.bar(xv, val, color=col, width=0.62, edgecolor="#222222", linewidth=0.8)
                ax1.text(xv, val + max_v * 0.02, str(val), ha="center", va="bottom", fontweight="bold")

        ax1.axvline(2.5, color="#666666", linestyle=":", linewidth=1.1)
        ax1.set_xticks(x)
        ax1.set_xticklabels(categories)
        ax1.set_ylabel("Number of Image Chips")
        ax1.set_title("Geographic Split Counts (from split.csv)")
        ax1.set_ylim(0, max_v * 1.18 if max_v > 0 else 10)

        # Right panel: Vegas train L/U Partition per Seed
        seed_x = np.arange(len(expected_seeds))
        l_vals: list[int] = []
        u_vals: list[int] = []
        has_any_lu = False
        for idx, s in enumerate(expected_seeds):
            lc, uc = semi_seed_counts[s]
            if lc is not None and uc is not None:
                l_vals.append(lc)
                u_vals.append(uc)
                has_any_lu = True
            else:
                l_vals.append(0)
                u_vals.append(0)

        if has_any_lu:
            max_lu = max((lv + uv) for lv, uv in zip(l_vals, u_vals))
            for idx, s in enumerate(expected_seeds):
                lc, uc = semi_seed_counts[s]
                if lc is None or uc is None:
                    ax2.text(
                        idx,
                        max(1.0, max_lu) * 0.1,
                        "Missing",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        color="#888888",
                    )
                else:
                    ax2.bar(
                        idx,
                        lc,
                        color=split_pal.get("labeled", "#009E73"),
                        width=0.52,
                        edgecolor="#222222",
                        linewidth=0.8,
                        label="Labeled (L)" if idx == 0 else None,
                    )
                    ax2.bar(
                        idx,
                        uc,
                        bottom=lc,
                        color=split_pal.get("unlabeled", "#E69F00"),
                        width=0.52,
                        edgecolor="#222222",
                        linewidth=0.8,
                        label="Unlabeled (U)" if idx == 0 else None,
                    )
                    ax2.text(idx, lc / 2.0, f"L={lc}", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
                    ax2.text(idx, lc + uc / 2.0, f"U={uc}", ha="center", va="center", color="#111111", fontweight="bold", fontsize=8.5)
            ax2.set_ylim(0, max(1.0, max_lu) * 1.18)
            ax2.legend(loc="upper right", frameon=True)
        else:
            ax2.text(
                0.5,
                0.5,
                "semi_splits.json not available locally\n(L/U partition counts unverified)",
                ha="center",
                va="center",
                transform=ax2.transAxes,
                color="#666666",
            )
            ax2.set_ylim(0, 1)

        ax2.set_xticks(seed_x)
        ax2.set_xticklabels([f"Seed {s}" for s in expected_seeds])
        ax2.set_ylabel("Number of Vegas Train Chips")
        ax2.set_title("Vegas Train L/U Split (semi_splits.json)")

        fig.suptitle(
            "Dataset Geographic Splits and Fixed Semi-Supervised Partitions",
            fontsize=(13 if is_poster else 11),
            fontweight="bold",
        )
        fig.tight_layout()
        return fig

    report_files, poster_files = _render_with_report_and_poster(
        build, fig_id=fig_id, out_dir=out_dir, cfg=cfg
    )
    n_by_group = {
        "vegas_train": vegas_counts["train"],
        "vegas_val": vegas_counts["val"],
        "vegas_test": vegas_counts["test"],
        "nc_raleigh_train": nc_counts["train"],
        "nc_durham_val": nc_counts["val"],
        "nc_charlotte_test": nc_counts["test"],
    }
    caption = (
        f"**Figure 2 ({title}).** Image chip counts verified from local `split.csv` geographic manifests and "
        f"`semi_splits.json` across seeds {expected_seeds}. Left: SpaceNet Vegas (train={vegas_counts['train']}, "
        f"val={vegas_counts['val']}, test={vegas_counts['test']}) and North Carolina (Raleigh train={nc_counts['train']}, "
        f"Durham val={nc_counts['val']}, Charlotte test={nc_counts['test']}). Right: per-seed fixed 20% L / 80% U "
        f"partition of SpaceNet Vegas train. Note: block-ID disjointness in `split.csv` does not establish physical "
        f"spatial separation buffers; percentile-stretch parameters were estimated on all downloaded Vegas imagery."
    )
    return _make_generated_entry(
        fig_id=fig_id,
        title=title,
        in_poster_subset=in_poster,
        report_files=report_files,
        poster_files=poster_files,
        source_csv_path=src_csv,
        source_data_inputs=["data_audit.json"],
        n_by_group=n_by_group,
        missing_evidence=missing_evidence,
        caption=caption,
    )


# ---------------------------------------------------------------------------
# Shared bar-chart helper for cohort performance figures (c) & (d)
# ---------------------------------------------------------------------------
def _filter_summary_rows(
    summary_rows: Sequence[Mapping[str, str]],
    cohort: str,
    metric: str = "building_iou",
) -> list[dict[str, Any]]:
    matched: list[dict[str, Any]] = []
    for r in summary_rows:
        if r.get("dataset_cohort") != cohort or r.get("metric") != metric:
            continue
        n_val = _parse_int(r.get("n")) or 0
        mean_val = _parse_float(r.get("mean"))
        sd_val = _parse_float(r.get("sd"))
        if n_val <= 0 or mean_val is None:
            continue
        matched.append(
            {
                "experiment": r.get("experiment", ""),
                "protocol": r.get("protocol", ""),
                "dataset_cohort": cohort,
                "metric": metric,
                "n": n_val,
                "mean": mean_val,
                "sd": sd_val,
                "min": _parse_float(r.get("min")),
                "max": _parse_float(r.get("max")),
                "available_seeds": r.get("available_seeds", ""),
                "missing_seeds": r.get("missing_seeds", ""),
                "is_reference_only": _parse_bool(r.get("is_reference_only")) or False,
                "cohort_compatible": _parse_bool(r.get("cohort_compatible")),
                "model_selection_source": r.get("model_selection_source", ""),
            }
        )
    matched.sort(
        key=lambda x: (
            CANONICAL_EXPERIMENTS.index(x["experiment"])
            if x["experiment"] in CANONICAL_EXPERIMENTS
            else 999,
            x["protocol"],
        )
    )
    return matched


def _plot_cohort_panel(
    ax,
    cohort_rows: Sequence[Mapping[str, Any]],
    per_seed_rows: Sequence[Mapping[str, str]],
    cohort_name: str,
    metric: str,
    palette: Mapping[str, str],
    panel_title: str,
    show_protocol_badge: bool = False,
) -> None:
    if not cohort_rows:
        ax.text(
            0.5,
            0.5,
            f"No verified formal results for {cohort_name}",
            ha="center",
            va="center",
            transform=ax.transAxes,
            color="#666666",
        )
        ax.set_title(panel_title)
        ax.set_ylim(0, 100)
        return

    x = np.arange(len(cohort_rows))
    means_pct = [r["mean"] * 100.0 for r in cohort_rows]
    sds_pct = [r["sd"] * 100.0 if r["sd"] is not None else 0.0 for r in cohort_rows]
    colors = [palette.get(r["experiment"], "#4C72B0") for r in cohort_rows]

    x_labels: list[str] = []
    for r in cohort_rows:
        exp = r["experiment"]
        lbl = f"{exp}\n(n={r['n']})"
        if r.get("is_reference_only"):
            lbl = f"{exp} [Ref]\n(n={r['n']})"
        if show_protocol_badge:
            proto = str(r.get("protocol", ""))
            if "Protocol 2-TargetVal" in proto:
                lbl += "\n[Target-Val]"
            elif "Protocol 2" in proto:
                lbl += "\n[Proto 2]"
            elif "Protocol 1" in proto:
                lbl += "\n[Proto 1]"
        x_labels.append(lbl)

    bars = ax.bar(
        x,
        means_pct,
        width=0.58,
        color=colors,
        edgecolor="#222222",
        linewidth=0.9,
        alpha=0.9,
        zorder=2,
    )

    # Error bars ONLY when n >= 2 (sample SD ddof=1 is defined)
    for xi, r, m_pct, sd_pct in zip(x, cohort_rows, means_pct, sds_pct):
        if r["n"] >= 2 and r["sd"] is not None:
            ax.errorbar(
                xi,
                m_pct,
                yerr=sd_pct,
                fmt="none",
                ecolor="#111111",
                elinewidth=1.4,
                capsize=4,
                zorder=4,
            )

    # Overlay individual seed points
    for xi, r in zip(x, cohort_rows):
        seed_pts = []
        for ps in per_seed_rows:
            if (
                ps.get("experiment") == r["experiment"]
                and ps.get("protocol") == r["protocol"]
                and ps.get("dataset_cohort") == cohort_name
                and ps.get("metric") == metric
                and _parse_bool(ps.get("metric_valid")) is True
            ):
                v = _parse_float(ps.get("reported_value"))
                if v is not None:
                    seed_pts.append(v * 100.0)
        if seed_pts:
            offsets = np.linspace(-0.12, 0.12, len(seed_pts)) if len(seed_pts) > 1 else [0.0]
            ax.scatter(
                [xi + off for off in offsets],
                seed_pts,
                color="#111111",
                facecolor="white",
                edgecolor="#111111",
                s=28,
                linewidth=1.1,
                zorder=5,
            )

    # Value labels above bars/errorbars
    top_candidates = [m + (sd if r["n"] >= 2 and r["sd"] is not None else 0.0) for r, m, sd in zip(cohort_rows, means_pct, sds_pct)]
    y_max = min(108.0, max(top_candidates) * 1.18 + 6.0) if top_candidates else 100.0
    y_max = max(y_max, 25.0)
    for xi, r, m_pct, sd_pct in zip(x, cohort_rows, means_pct, sds_pct):
        top = m_pct + (sd_pct if r["n"] >= 2 and r["sd"] is not None else 0.0)
        if r["n"] >= 2 and r["sd"] is not None:
            txt = f"{m_pct:.1f}±{sd_pct:.1f}%"
        else:
            txt = f"{m_pct:.1f}%\n(SD: n/a)"
        ax.text(xi, top + y_max * 0.02, txt, ha="center", va="bottom", fontsize=7.8)

    # Hatch reference group E gently to distinguish reference vs upper bound
    for bar, r in zip(bars, cohort_rows):
        if r.get("is_reference_only"):
            bar.set_hatch("//")

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel(f"{METRIC_DISPLAY_NAMES.get(metric, metric)} (%)")
    ax.set_ylim(0, 100)
    ax.set_title(panel_title)


# ---------------------------------------------------------------------------
# Figure (c): Vegas val and available Vegas test in separate panels
# ---------------------------------------------------------------------------
def _build_fig03_vegas_val_and_test(
    summary_rows: Sequence[Mapping[str, str]],
    per_seed_rows: Sequence[Mapping[str, str]],
    cfg: Mapping[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    fig_id = "fig03_vegas_val_and_test"
    poster_subset = set(cfg["plotting"].get("poster_figures_subset") or [])
    in_poster = fig_id in poster_subset
    title = "SpaceNet Vegas Validation and Test Building IoU"
    metric = cfg["statistics"].get("primary_metric", "building_iou")

    val_rows = _filter_summary_rows(summary_rows, "vegas_val", metric=metric)
    test_rows = _filter_summary_rows(summary_rows, "vegas_test", metric=metric)

    if not val_rows and not test_rows:
        return _make_skipped_entry(
            fig_id,
            title,
            "No verified formal Vegas validation or Vegas test metrics available.",
            in_poster,
            ["summary_statistics.csv", "metrics_per_seed.csv"],
            ["vegas_val formal results", "vegas_test formal results"],
        )

    combined = list(val_rows) + list(test_rows)
    src_csv = out_dir / "report_figures" / "data" / f"{fig_id}_source.csv"
    _write_csv(
        src_csv,
        [
            "dataset_cohort",
            "experiment",
            "protocol",
            "metric",
            "n",
            "mean",
            "sd",
            "min",
            "max",
            "available_seeds",
            "missing_seeds",
            "is_reference_only",
        ],
        combined,
    )

    palette = cfg["plotting"]["palette"]

    def build(is_poster: bool = False) -> plt.Figure:
        size = tuple(cfg["plotting"]["figure_sizes_inches"].get("report_wide", [10.5, 5.5]))
        if test_rows:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=size, sharey=False)
            _plot_cohort_panel(
                ax1,
                val_rows,
                per_seed_rows,
                "vegas_val",
                metric,
                palette,
                "SpaceNet Vegas Validation (Model Selection Split)",
            )
            _plot_cohort_panel(
                ax2,
                test_rows,
                per_seed_rows,
                "vegas_test",
                metric,
                palette,
                "SpaceNet Vegas Held-Out Test (Optional Regression)",
            )
        else:
            fig, ax1 = plt.subplots(1, 1, figsize=tuple(cfg["plotting"]["figure_sizes_inches"].get("report_standard", [8.0, 5.0])))
            _plot_cohort_panel(
                ax1,
                val_rows,
                per_seed_rows,
                "vegas_val",
                metric,
                palette,
                "SpaceNet Vegas Validation (Model Selection Split; Vegas Test Not Logged)",
            )
        fig.suptitle(
            "SpaceNet Vegas Pooled Building IoU (SD Shown Only for Multiple Seeds)",
            fontsize=(13 if is_poster else 11),
            fontweight="bold",
        )
        fig.tight_layout()
        return fig

    report_files, poster_files = _render_with_report_and_poster(
        build, fig_id=fig_id, out_dir=out_dir, cfg=cfg
    )
    n_by_group = {f"{r['dataset_cohort']}:{r['experiment']}": r["n"] for r in combined}
    missing_ev = []
    if not test_rows:
        missing_ev.append("SpaceNet Vegas test evaluation was not run/logged for any verified formal run.")
    for r in combined:
        if r["missing_seeds"]:
            missing_ev.append(f"{r['dataset_cohort']} {r['experiment']} missing seeds: {r['missing_seeds']}")

    caption = (
        f"**Figure 3 ({title}).** Pooled building IoU (%) = TP/(TP+FP+FN) on SpaceNet Vegas validation "
        f"(left; used strictly for checkpoint selection) and held-out Vegas test ({'right' if test_rows else 'omitted: not logged'}). "
        f"Bars show across-seed mean; error bars show sample SD (ddof=1, omitted when n=1); open circles show individual seeds. "
        f"Group E (hatched) is a 100%-labeled reference, not an upper bound. Group sample sizes: {n_by_group}."
    )
    return _make_generated_entry(
        fig_id=fig_id,
        title=title,
        in_poster_subset=in_poster,
        report_files=report_files,
        poster_files=poster_files,
        source_csv_path=src_csv,
        source_data_inputs=["summary_statistics.csv", "metrics_per_seed.csv"],
        n_by_group=n_by_group,
        missing_evidence=missing_ev,
        caption=caption,
    )


# ---------------------------------------------------------------------------
# Figure (d): NC Charlotte direct-transfer vs adaptation results
# ---------------------------------------------------------------------------
def _build_fig04_nc_charlotte_results(
    summary_rows: Sequence[Mapping[str, str]],
    per_seed_rows: Sequence[Mapping[str, str]],
    cfg: Mapping[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    fig_id = "fig04_nc_charlotte_results"
    poster_subset = set(cfg["plotting"].get("poster_figures_subset") or [])
    in_poster = fig_id in poster_subset
    title = "NC Charlotte Held-Out Building IoU: Direct Transfer (Protocol 1) vs Domain Adaptation (Protocol 2)"
    metric = cfg["statistics"].get("primary_metric", "building_iou")

    nc_rows = _filter_summary_rows(summary_rows, "nc_charlotte", metric=metric)
    if not nc_rows:
        return _make_skipped_entry(
            fig_id,
            title,
            "No verified formal NC Charlotte held-out metrics available.",
            in_poster,
            ["summary_statistics.csv", "metrics_per_seed.csv"],
            ["nc_charlotte formal results"],
        )

    proto1_rows = [r for r in nc_rows if "Protocol 1" in str(r.get("protocol", ""))]
    proto2_rows = [r for r in nc_rows if "Protocol 2" in str(r.get("protocol", "")) and "TargetVal" not in str(r.get("protocol", ""))]
    targetval_rows = [r for r in nc_rows if "TargetVal" in str(r.get("protocol", ""))]

    src_csv = out_dir / "report_figures" / "data" / f"{fig_id}_source.csv"
    _write_csv(
        src_csv,
        [
            "dataset_cohort",
            "experiment",
            "protocol",
            "model_selection_source",
            "metric",
            "n",
            "mean",
            "sd",
            "min",
            "max",
            "available_seeds",
            "missing_seeds",
            "is_reference_only",
        ],
        nc_rows,
    )

    palette = cfg["plotting"]["palette"]

    def build(is_poster: bool = False) -> plt.Figure:
        has_tval = len(targetval_rows) > 0
        ncols = 3 if has_tval else (2 if (proto1_rows and proto2_rows) else 1)
        base_size = cfg["plotting"]["figure_sizes_inches"].get(
            "poster_compact" if is_poster else "report_wide", [10.5, 5.5]
        )
        fig_w = max(base_size[0], 4.8 * ncols)
        fig, axes = plt.subplots(1, ncols, figsize=(fig_w, base_size[1]), squeeze=False)
        ax_list = list(axes[0])

        idx = 0
        if proto1_rows or not proto2_rows:
            _plot_cohort_panel(
                ax_list[idx],
                proto1_rows,
                per_seed_rows,
                "nc_charlotte",
                metric,
                palette,
                "Protocol 1: Direct Cross-Domain Transfer\n(No NC Images/Labels in Training or Selection)",
                show_protocol_badge=False,
            )
            idx += 1
        if proto2_rows:
            _plot_cohort_panel(
                ax_list[idx],
                proto2_rows,
                per_seed_rows,
                "nc_charlotte",
                metric,
                palette,
                "Protocol 2: NC Raleigh Unsupervised Adaptation\n(Vegas Val Selection; No NC Labels)",
                show_protocol_badge=False,
            )
            idx += 1
        if has_tval:
            _plot_cohort_panel(
                ax_list[idx],
                targetval_rows,
                per_seed_rows,
                "nc_charlotte",
                metric,
                palette,
                "Separate Protocol: Durham Target-Val Selection\n(Uses NC Durham Validation Labels)",
                show_protocol_badge=False,
            )

        fig.suptitle(
            "Held-Out NC Charlotte Pooled Building IoU (SD Shown Only for Multiple Seeds)",
            fontsize=(13 if is_poster else 11),
            fontweight="bold",
        )
        fig.tight_layout()
        return fig

    report_files, poster_files = _render_with_report_and_poster(
        build, fig_id=fig_id, out_dir=out_dir, cfg=cfg
    )
    n_by_group = {f"{r['protocol']}|{r['experiment']}": r["n"] for r in nc_rows}
    missing_ev = []
    present_exps = {r["experiment"] for r in nc_rows}
    for exp in CANONICAL_EXPERIMENTS:
        if exp not in present_exps:
            missing_ev.append(f"Experiment {exp} has no verified formal NC Charlotte results.")
    for r in nc_rows:
        if r["missing_seeds"]:
            missing_ev.append(f"NC Charlotte {r['experiment']} missing seeds: {r['missing_seeds']}")

    caption = (
        f"**Figure 4 ({title}).** Pooled building IoU (%) on the held-out NC Charlotte test set, separated strictly by "
        f"evaluation protocol: Protocol 1 direct transfer (A, B, B-continued, C, D, and 100%-Vegas reference E, using no NC data) "
        f"and Protocol 2 unsupervised domain adaptation (F, using unlabeled NC Raleigh images and Vegas val selection). "
        f"Bars show mean across available seeds; error bars show sample SD (ddof=1, omitted if n=1); dots show individual seeds. "
        f"Results from three seeds characterize variability and do not establish statistical significance. "
        f"Group counts: {n_by_group}."
    )
    return _make_generated_entry(
        fig_id=fig_id,
        title=title,
        in_poster_subset=in_poster,
        report_files=report_files,
        poster_files=poster_files,
        source_csv_path=src_csv,
        source_data_inputs=["summary_statistics.csv", "metrics_per_seed.csv"],
        n_by_group=n_by_group,
        missing_evidence=missing_ev,
        caption=caption,
    )


# ---------------------------------------------------------------------------
# Figure (e): Paired effects for eligible pairs only (percentage points)
# ---------------------------------------------------------------------------
def _build_fig05_paired_effects(
    paired_rows: Sequence[Mapping[str, str]],
    cfg: Mapping[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    fig_id = "fig05_paired_effects"
    poster_subset = set(cfg["plotting"].get("poster_figures_subset") or [])
    in_poster = fig_id in poster_subset
    title = "Eligible Paired Differences in Building IoU (Percentage Points)"
    metric = cfg["statistics"].get("primary_metric", "building_iou")

    summary_rows = [
        r
        for r in paired_rows
        if r.get("row_type") == "summary"
        and r.get("metric") == metric
        and r.get("pair_status") == "eligible_summary"
        and (_parse_int(r.get("n_pairs")) or 0) > 0
        and _parse_float(r.get("mean_delta")) is not None
    ]

    if not summary_rows:
        return _make_skipped_entry(
            fig_id,
            title,
            "No eligible paired comparisons passed comparability and completeness checks.",
            in_poster,
            ["paired_deltas.csv"],
            ["eligible paired comparisons across shared seeds/manifests/inference"],
        )

    cohorts_present = sorted(
        {r["dataset_cohort"] for r in summary_rows},
        key=lambda c: (0 if c == "nc_charlotte" else 1 if c == "vegas_val" else 2, c),
    )

    comp_order = [c["comparison_id"] for c in cfg["collection_and_audit"].get("paired_comparisons", [])]
    src_rows: list[dict[str, Any]] = []
    for r in summary_rows:
        src_rows.append(
            {
                "comparison_id": r["comparison_id"],
                "dataset_cohort": r["dataset_cohort"],
                "metric": metric,
                "n_pairs": _parse_int(r.get("n_pairs")),
                "mean_delta": _parse_float(r.get("mean_delta")),
                "sd_delta": _parse_float(r.get("sd_delta")),
                "mean_delta_pp": (_parse_float(r.get("mean_delta")) or 0.0) * 100.0,
                "sd_delta_pp": (
                    (_parse_float(r.get("sd_delta")) * 100.0)
                    if _parse_float(r.get("sd_delta")) is not None
                    else None
                ),
                "paired_seeds": r.get("paired_seeds", ""),
                "excluded_or_unmatched_seeds": r.get("excluded_or_unmatched_seeds", ""),
                "claim_scope": r.get("claim_scope", ""),
            }
        )
    src_rows.sort(
        key=lambda r: (
            cohorts_present.index(r["dataset_cohort"]),
            comp_order.index(r["comparison_id"]) if r["comparison_id"] in comp_order else 999,
        )
    )

    src_csv = out_dir / "report_figures" / "data" / f"{fig_id}_source.csv"
    _write_csv(
        src_csv,
        [
            "comparison_id",
            "dataset_cohort",
            "metric",
            "n_pairs",
            "mean_delta",
            "sd_delta",
            "mean_delta_pp",
            "sd_delta_pp",
            "paired_seeds",
            "excluded_or_unmatched_seeds",
            "claim_scope",
        ],
        src_rows,
    )

    per_seed_eligible = [
        r
        for r in paired_rows
        if r.get("row_type") == "per_seed"
        and r.get("metric") == metric
        and r.get("pair_status") == "eligible"
    ]

    def build(is_poster: bool = False) -> plt.Figure:
        ncols = len(cohorts_present)
        base_size = cfg["plotting"]["figure_sizes_inches"].get(
            "poster_compact" if is_poster else "report_wide", [10.5, 5.5]
        )
        fig, axes = plt.subplots(
            1, ncols, figsize=(max(base_size[0], 6.2 * ncols), max(base_size[1], 7.0)), squeeze=False
        )
        for idx, cohort in enumerate(cohorts_present):
            ax = axes[0][idx]
            c_rows = [r for r in src_rows if r["dataset_cohort"] == cohort]
            y_pos = np.arange(len(c_rows))
            means_pp = [r["mean_delta_pp"] for r in c_rows]
            sds_pp = [r["sd_delta_pp"] if r["sd_delta_pp"] is not None else 0.0 for r in c_rows]
            bar_cols = ["#009E73" if m >= 0 else "#D55E00" for m in means_pp]

            ax.axvline(0.0, color="#222222", linewidth=1.2, linestyle="-", zorder=1)
            ax.barh(
                y_pos,
                means_pp,
                height=0.55,
                color=bar_cols,
                edgecolor="#222222",
                linewidth=0.8,
                alpha=0.85,
                zorder=2,
            )

            for yi, r, m_pp, sd_pp in zip(y_pos, c_rows, means_pp, sds_pp):
                if (r["n_pairs"] or 0) >= 2 and r["sd_delta_pp"] is not None:
                    ax.errorbar(
                        m_pp,
                        yi,
                        xerr=sd_pp,
                        fmt="none",
                        ecolor="#111111",
                        elinewidth=1.3,
                        capsize=3.5,
                        zorder=4,
                    )

                pts = [
                    _parse_float(p.get("delta_percentage_points"))
                    for p in per_seed_eligible
                    if p.get("comparison_id") == r["comparison_id"] and p.get("dataset_cohort") == cohort
                ]
                pts_clean = [pt for pt in pts if pt is not None]
                if pts_clean:
                    y_offs = np.linspace(-0.12, 0.12, len(pts_clean)) if len(pts_clean) > 1 else [0.0]
                    ax.scatter(
                        pts_clean,
                        [yi + off for off in y_offs],
                        facecolor="white",
                        edgecolor="#111111",
                        s=26,
                        linewidth=1.1,
                        zorder=5,
                    )

            all_x = list(means_pp)
            for p in per_seed_eligible:
                if p.get("dataset_cohort") == cohort:
                    v = _parse_float(p.get("delta_percentage_points"))
                    if v is not None:
                        all_x.append(v)
            for r, m_pp, sd_pp in zip(c_rows, means_pp, sds_pp):
                if (r["n_pairs"] or 0) >= 2 and r["sd_delta_pp"] is not None:
                    all_x.extend([m_pp - sd_pp, m_pp + sd_pp])
            span = max(abs(min(all_x, default=-1.0)), abs(max(all_x, default=1.0)), 2.0)
            ax.set_xlim(-span * 1.9, span * 1.9)

            for yi, r, m_pp, sd_pp in zip(y_pos, c_rows, means_pp, sds_pp):
                anchor = m_pp + (sd_pp if m_pp >= 0 else -sd_pp)
                ha = "left" if m_pp >= 0 else "right"
                pad = span * 0.04 if m_pp >= 0 else -span * 0.04
                txt = (
                    f"{m_pp:+.2f}±{sd_pp:.2f} pp (n={r['n_pairs']})"
                    if (r["n_pairs"] or 0) >= 2 and r["sd_delta_pp"] is not None
                    else f"{m_pp:+.2f} pp"
                )
                ax.text(anchor + pad, yi, txt, ha=ha, va="center", fontsize=7.8)

            ax.set_yticks(y_pos)
            ax.set_yticklabels([COMPARISON_LABELS.get(r["comparison_id"], r["comparison_id"]) for r in c_rows])
            ax.invert_yaxis()
            ax.set_xlabel("Building IoU difference (pp)")
            ax.set_title(f"Cohort: {cohort}")

        fig.suptitle(
            "Eligible Paired Effects (Percentage Points; SD Only for Multiple Seeds)",
            fontsize=(13 if is_poster else 11),
            fontweight="bold",
        )
        fig.tight_layout()
        return fig

    report_files, poster_files = _render_with_report_and_poster(
        build, fig_id=fig_id, out_dir=out_dir, cfg=cfg
    )
    n_by_group = {f"{r['dataset_cohort']}:{r['comparison_id']}": r["n_pairs"] for r in src_rows}
    missing_ev = []
    for r in src_rows:
        if r["excluded_or_unmatched_seeds"]:
            missing_ev.append(
                f"{r['dataset_cohort']} {r['comparison_id']} excluded/unmatched seeds: {r['excluded_or_unmatched_seeds']}"
            )
    caption = (
        f"**Figure 5 ({title}).** Paired building IoU differences (percentage points, pp) computed strictly over "
        f"eligible pairs sharing seed, dataset cohort, held-out manifest, inference settings, and comparison-specific "
        f"lineage (shared SimCLR encoder for D−C; shared source B checkpoint for F−B, B-continued−B, and F−B-continued). "
        f"Note: F−B includes additional training iterations, whereas only F−B-continued isolates NC Raleigh domain "
        f"adaptation under matched continuation compute. Pair counts: {n_by_group}."
    )
    return _make_generated_entry(
        fig_id=fig_id,
        title=title,
        in_poster_subset=in_poster,
        report_files=report_files,
        poster_files=poster_files,
        source_csv_path=src_csv,
        source_data_inputs=["paired_deltas.csv"],
        n_by_group=n_by_group,
        missing_evidence=missing_ev,
        caption=caption,
    )


# ---------------------------------------------------------------------------
# Figure (f): B / B-continued / F comparison with fairness audit
# ---------------------------------------------------------------------------
def _build_fig06_three_way_fairness(
    summary_rows: Sequence[Mapping[str, str]],
    per_seed_rows: Sequence[Mapping[str, str]],
    comparability_rows: Sequence[Mapping[str, str]],
    cfg: Mapping[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    fig_id = "fig06_three_way_fairness"
    poster_subset = set(cfg["plotting"].get("poster_figures_subset") or [])
    in_poster = fig_id in poster_subset
    title = "Three-Way Comparison (B vs B-continued vs F) and Compute/Lineage Fairness Audit"
    metric = cfg["statistics"].get("primary_metric", "building_iou")

    three_groups = ("B", "B-continued", "F")
    nc_rows = [
        r
        for r in _filter_summary_rows(summary_rows, "nc_charlotte", metric=metric)
        if r["experiment"] in three_groups
    ]
    comp_three = [
        r
        for r in comparability_rows
        if r.get("comparison_id") in {"F_minus_B", "F_minus_B-continued", "B-continued_minus_B"}
        and r.get("dataset_cohort") == "nc_charlotte"
    ]

    if not nc_rows:
        return _make_skipped_entry(
            fig_id,
            title,
            "No verified formal NC Charlotte results exist for B, B-continued, or F.",
            in_poster,
            ["summary_statistics.csv", "comparability_audit.csv"],
            ["formal NC Charlotte metrics for B / B-continued / F"],
        )

    src_rows: list[dict[str, Any]] = []
    for r in nc_rows:
        src_rows.append(
            {
                "row_kind": "group_summary",
                "name": r["experiment"],
                "protocol": r["protocol"],
                "n": r["n"],
                "mean": r["mean"],
                "sd": r["sd"],
                "available_seeds": r["available_seeds"],
                "missing_seeds": r["missing_seeds"],
                "status": "verified",
                "reasons": "",
            }
        )
    for c in comp_three:
        src_rows.append(
            {
                "row_kind": "pair_audit",
                "name": f"{c['comparison_id']} (seed {c['seed']})",
                "protocol": f"{c['lhs_protocol']} vs {c['rhs_protocol']}",
                "n": 1 if c.get("eligibility_status") == "eligible" else 0,
                "mean": "",
                "sd": "",
                "available_seeds": c["seed"] if c.get("eligibility_status") == "eligible" else "",
                "missing_seeds": c["seed"] if c.get("eligibility_status") != "eligible" else "",
                "status": c.get("eligibility_status"),
                "reasons": c.get("reasons", ""),
            }
        )

    src_csv = out_dir / "report_figures" / "data" / f"{fig_id}_source.csv"
    _write_csv(
        src_csv,
        [
            "row_kind",
            "name",
            "protocol",
            "n",
            "mean",
            "sd",
            "available_seeds",
            "missing_seeds",
            "status",
            "reasons",
        ],
        src_rows,
    )

    palette = cfg["plotting"]["palette"]

    def build(is_poster: bool = False) -> plt.Figure:
        base_size = cfg["plotting"]["figure_sizes_inches"].get(
            "poster_compact" if is_poster else "report_wide", [10.5, 5.5]
        )
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(max(base_size[0], 10.2), base_size[1]), gridspec_kw={"width_ratios": [1.1, 1.25]}
        )

        _plot_cohort_panel(
            ax1,
            nc_rows,
            per_seed_rows,
            "nc_charlotte",
            metric,
            palette,
            "NC Charlotte Building IoU\n(B & B-cont: Proto 1; F: Proto 2)",
            show_protocol_badge=True,
        )

        # Right panel: Fairness audit matrix across seeds & comparisons
        ax2.axis("off")
        ax2.grid(False)
        seeds_sorted = sorted(
            {int(r["seed"]) for r in comp_three if _parse_int(r.get("seed")) is not None}
            | set(cfg["seeds"]["expected_seeds"])
        )
        comps = ["F_minus_B", "B-continued_minus_B", "F_minus_B-continued"]
        col_labels = [f"Seed {s}" for s in seeds_sorted]
        row_labels = ["F vs B\n(shared B ckpt)", "B-cont vs B\n(shared B ckpt)", "F vs B-cont\n(compute-ctrl)"]

        cell_text: list[list[str]] = []
        cell_colors: list[list[str]] = []
        status_palette = {
            "eligible": "#D5F5E3",
            "ineligible": "#FADBD8",
            "unknown": "#FCF3CF",
            "missing": "#EAECEE",
        }

        for comp_id in comps:
            row_t: list[str] = []
            row_c: list[str] = []
            for s in seeds_sorted:
                match = [
                    r for r in comp_three if r.get("comparison_id") == comp_id and _parse_int(r.get("seed")) == s
                ]
                if not match:
                    row_t.append("missing")
                    row_c.append(status_palette["missing"])
                else:
                    rec = match[0]
                    st = str(rec.get("eligibility_status") or "unknown")
                    b_match = rec.get("shared_source_b_checkpoint")
                    split_m = rec.get("split_sha256_match")
                    reason_str = str(rec.get("reasons") or "")
                    short_r = reason_str.split(";")[0][:24] if reason_str else "verified match"
                    if st == "eligible":
                        txt = f"ELIGIBLE\nB-ckpt:{b_match}\nsplit:{split_m}"
                    else:
                        txt = f"{st.upper()}\n{short_r}"
                    row_t.append(txt)
                    row_c.append(status_palette.get(st, status_palette["unknown"]))
            cell_text.append(row_t)
            cell_colors.append(row_c)

        table = ax2.table(
            cellText=cell_text,
            rowLabels=row_labels,
            colLabels=col_labels,
            cellColours=cell_colors,
            loc="center",
            bbox=[0.30, 0.18, 0.70, 0.60],
            cellLoc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.5 if not is_poster else 8.5)
        for (row, col), cell in table.get_celld().items():
            cell.PAD = 0.08
        ax2.set_title("Lineage and Training-Budget Audit\n(Manifest, Checkpoint, Schedule)")

        fig.suptitle(
            "Three-Way Adaptation Control (B vs B-continued vs F) with Fairness Audit",
            fontsize=(13 if is_poster else 11),
            fontweight="bold",
        )
        fig.tight_layout()
        return fig

    report_files, poster_files = _render_with_report_and_poster(
        build, fig_id=fig_id, out_dir=out_dir, cfg=cfg
    )
    n_by_group = {r["experiment"]: r["n"] for r in nc_rows}
    missing_ev = []
    for g in three_groups:
        if g not in n_by_group:
            missing_ev.append(f"{g} has no verified formal NC Charlotte results.")
    for c in comp_three:
        if c.get("eligibility_status") != "eligible":
            missing_ev.append(f"{c['comparison_id']} seed {c['seed']}: {c.get('eligibility_status')} ({c.get('reasons')})")

    caption = (
        f"**Figure 6 ({title}).** Left: NC Charlotte pooled building IoU (%) for B (Protocol 1), "
        f"B-continued (Protocol 1 compute-matched control), and F (Protocol 2 NC Raleigh UDA), all selected via "
        f"Vegas val. Right: per-seed fairness audit checking shared source B checkpoint SHA256, split SHA256, "
        f"and matched continuation SGD/Mean-Teacher schedules. Equal iterations do not imply equal wall-clock runtime. "
        f"Counts: {n_by_group}."
    )
    return _make_generated_entry(
        fig_id=fig_id,
        title=title,
        in_poster_subset=in_poster,
        report_files=report_files,
        poster_files=poster_files,
        source_csv_path=src_csv,
        source_data_inputs=["summary_statistics.csv", "metrics_per_seed.csv", "comparability_audit.csv"],
        n_by_group=n_by_group,
        missing_evidence=missing_ev,
        caption=caption,
    )


# ---------------------------------------------------------------------------
# Figure (g): Loss & validation curves (Student/Teacher; C pretrain separate)
# ---------------------------------------------------------------------------
def _build_fig07_training_curves(
    runs_doc: Mapping[str, Any] | None,
    cfg: Mapping[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    fig_id = "fig07_training_curves"
    poster_subset = set(cfg["plotting"].get("poster_figures_subset") or [])
    in_poster = fig_id in poster_subset
    title = "Training Loss and Vegas Validation Curves (Student vs Teacher; SimCLR Pretraining Separate)"

    runs = [
        r for r in ((runs_doc or {}).get("runs") or []) if r.get("publication_included")
    ]
    seg_curve_rows: list[dict[str, Any]] = []
    pre_curve_rows: list[dict[str, Any]] = []

    for r in runs:
        exp = str(r.get("experiment"))
        seed = r.get("seed")
        for h in r.get("history") or []:
            it = h.get("iter")
            if it is None:
                continue
            vv_t = (h.get("vegas_val") or {}).get("building_iou")
            vv_s = (h.get("vegas_val_student") or {}).get("building_iou")
            seg_curve_rows.append(
                {
                    "stage": "segmentation",
                    "experiment": exp,
                    "seed": seed,
                    "iter": it,
                    "loss": h.get("loss"),
                    "loss_sup": h.get("loss_sup"),
                    "loss_unsup": h.get("loss_unsup"),
                    "vegas_val_primary_or_teacher_iou": vv_t,
                    "vegas_val_student_iou": vv_s,
                    "selected_branch": r.get("selected_branch"),
                }
            )
        for ph in r.get("pretrain_history") or []:
            it = ph.get("iter")
            if it is None:
                continue
            pre_curve_rows.append(
                {
                    "stage": "simclr_pretrain",
                    "experiment": exp,
                    "seed": seed,
                    "iter": it,
                    "loss": ph.get("loss"),
                    "loss_sup": "",
                    "loss_unsup": "",
                    "vegas_val_primary_or_teacher_iou": "",
                    "vegas_val_student_iou": "",
                    "selected_branch": "encoder_only",
                }
            )

    if not seg_curve_rows and not pre_curve_rows:
        return _make_skipped_entry(
            fig_id,
            title,
            "No publication-included training or pretraining history curves available.",
            in_poster,
            ["normalized_runs.json"],
            ["history.jsonl / pretrain_history.jsonl from verified formal runs"],
        )

    all_curve_rows = seg_curve_rows + pre_curve_rows
    src_csv = out_dir / "report_figures" / "data" / f"{fig_id}_source.csv"
    _write_csv(
        src_csv,
        [
            "stage",
            "experiment",
            "seed",
            "iter",
            "loss",
            "loss_sup",
            "loss_unsup",
            "vegas_val_primary_or_teacher_iou",
            "vegas_val_student_iou",
            "selected_branch",
        ],
        all_curve_rows,
    )

    palette = cfg["plotting"]["palette"]

    def build(is_poster: bool = False) -> plt.Figure:
        has_pre = len(pre_curve_rows) > 0
        ncols = 3 if has_pre else 2
        base_size = cfg["plotting"]["figure_sizes_inches"].get("report_wide", [10.5, 5.5])
        fig, axes = plt.subplots(
            1, ncols, figsize=(max(base_size[0], 4.8 * ncols), base_size[1]), squeeze=False
        )
        ax_loss = axes[0][0]
        ax_val = axes[0][1]

        # Plot segmentation loss & validation curves per experiment/seed
        exp_seeds = sorted(
            {(r["experiment"], r["seed"]) for r in seg_curve_rows},
            key=lambda x: (
                CANONICAL_EXPERIMENTS.index(x[0]) if x[0] in CANONICAL_EXPERIMENTS else 999,
                x[1] if isinstance(x[1], int) else 999,
            ),
        )
        labeled_exps_loss: set[str] = set()
        labeled_exps_val: set[str] = set()

        for exp, seed in exp_seeds:
            col = palette.get(exp, "#333333")
            pts = sorted(
                [r for r in seg_curve_rows if r["experiment"] == exp and r["seed"] == seed],
                key=lambda x: x["iter"],
            )
            xs_l = [p["iter"] for p in pts if is_finite_number(p.get("loss"))]
            ys_l = [float(p["loss"]) for p in pts if is_finite_number(p.get("loss"))]
            if xs_l:
                lbl = f"{exp}" if exp not in labeled_exps_loss else None
                labeled_exps_loss.add(exp)
                ax_loss.plot(xs_l, ys_l, color=col, alpha=0.82, linewidth=1.6, label=lbl)

            xs_vt = [p["iter"] for p in pts if is_finite_number(p.get("vegas_val_primary_or_teacher_iou"))]
            ys_vt = [
                float(p["vegas_val_primary_or_teacher_iou"]) * 100.0
                for p in pts
                if is_finite_number(p.get("vegas_val_primary_or_teacher_iou"))
            ]
            if xs_vt:
                branch_tag = "Teacher" if pts[0]["selected_branch"] == "teacher" else "Model"
                lbl = f"{exp} ({branch_tag})" if exp not in labeled_exps_val else None
                labeled_exps_val.add(exp)
                ax_val.plot(xs_vt, ys_vt, color=col, linewidth=1.8, linestyle="-", marker="o", markersize=3, label=lbl)

            xs_vs = [p["iter"] for p in pts if is_finite_number(p.get("vegas_val_student_iou"))]
            ys_vs = [
                float(p["vegas_val_student_iou"]) * 100.0
                for p in pts
                if is_finite_number(p.get("vegas_val_student_iou"))
            ]
            if xs_vs:
                s_lbl = f"{exp} (Student)" if f"{exp}_student" not in labeled_exps_val else None
                labeled_exps_val.add(f"{exp}_student")
                ax_val.plot(xs_vs, ys_vs, color=col, linewidth=1.1, linestyle="--", alpha=0.65, label=s_lbl)

        ax_loss.set_xlabel("Segmentation Iteration")
        ax_loss.set_ylabel("Total Training Loss")
        ax_loss.set_title("Segmentation Training Loss (by Iteration)")
        if labeled_exps_loss:
            ax_loss.legend(loc="best", frameon=True, ncol=2)

        ax_val.set_xlabel("Segmentation Iteration")
        ax_val.set_ylabel("Vegas Val Building IoU (%)")
        ax_val.set_title("Vegas Validation IoU (Solid: Teacher/Single; Dashed: Student)")
        if labeled_exps_val:
            ax_val.legend(loc="best", frameon=True, fontsize=7.5)

        if has_pre:
            ax_pre = axes[0][2]
            pre_groups = sorted({(r["experiment"], r["seed"]) for r in pre_curve_rows})
            seen_pre: set[str] = set()
            for exp, seed in pre_groups:
                pts = sorted(
                    [r for r in pre_curve_rows if r["experiment"] == exp and r["seed"] == seed],
                    key=lambda x: x["iter"],
                )
                xs = [p["iter"] for p in pts if is_finite_number(p.get("loss"))]
                ys = [float(p["loss"]) for p in pts if is_finite_number(p.get("loss"))]
                if xs:
                    lbl = f"{exp} SimCLR" if exp not in seen_pre else None
                    seen_pre.add(exp)
                    ax_pre.plot(xs, ys, color=palette.get(exp, "#56B4E9"), linewidth=1.7, label=lbl)
            ax_pre.set_xlabel("SimCLR Pretrain Iteration")
            ax_pre.set_ylabel("NT-Xent Contrastive Loss")
            ax_pre.set_title("SimCLR Pretraining Loss (Separate Stage)")
            if seen_pre:
                ax_pre.legend(loc="best", frameon=True)

        fig.suptitle(
            "Training Dynamics and Vegas Validation Curves Across Actual Iteration Axes",
            fontsize=(13 if is_poster else 11),
            fontweight="bold",
        )
        fig.tight_layout()
        return fig

    report_files, poster_files = _render_with_report_and_poster(
        build, fig_id=fig_id, out_dir=out_dir, cfg=cfg
    )
    n_by_group: dict[str, int] = {}
    for exp in CANONICAL_EXPERIMENTS:
        seeds_for_exp = {r["seed"] for r in seg_curve_rows if r["experiment"] == exp}
        if seeds_for_exp:
            n_by_group[exp] = len(seeds_for_exp)
    caption = (
        f"**Figure 7 ({title}).** Left: logged segmentation total training loss vs actual iteration. "
        f"Center: SpaceNet Vegas validation building IoU (%) for the selected branch (solid: Teacher for B/B-continued/D/F "
        f"or single model for A/C/E; dashed: Student branch in Mean Teacher runs). "
        f"{'Right: Experiment C SimCLR NT-Xent pretraining loss shown on its own separate pretraining iteration axis. ' if pre_curve_rows else ''}"
        f"Groups with logged curves: {n_by_group}."
    )
    return _make_generated_entry(
        fig_id=fig_id,
        title=title,
        in_poster_subset=in_poster,
        report_files=report_files,
        poster_files=poster_files,
        source_csv_path=src_csv,
        source_data_inputs=["normalized_runs.json"],
        n_by_group=n_by_group,
        missing_evidence=[] if pre_curve_rows else ["SimCLR pretraining history not logged."],
        caption=caption,
    )


# ---------------------------------------------------------------------------
# Figure (h): Pseudo-label coverage & building fraction if logged
# ---------------------------------------------------------------------------
def _build_fig08_pseudo_label_dynamics(
    runs_doc: Mapping[str, Any] | None,
    cfg: Mapping[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    fig_id = "fig08_pseudo_label_dynamics"
    poster_subset = set(cfg["plotting"].get("poster_figures_subset") or [])
    in_poster = fig_id in poster_subset
    title = "Mean Teacher Pseudo-Label Coverage and Building Pixel Fraction"

    runs = [
        r for r in ((runs_doc or {}).get("runs") or []) if r.get("publication_included")
    ]
    rows: list[dict[str, Any]] = []
    for r in runs:
        exp = str(r.get("experiment"))
        seed = r.get("seed")
        for h in r.get("history") or []:
            it = h.get("iter")
            vp = h.get("valid_pseudo_ratio")
            bp = h.get("building_pseudo_ratio")
            if it is not None and (is_finite_number(vp) or is_finite_number(bp)):
                rows.append(
                    {
                        "experiment": exp,
                        "seed": seed,
                        "iter": it,
                        "valid_pseudo_ratio": vp,
                        "building_pseudo_ratio": bp,
                        "valid_pseudo_pct": float(vp) * 100.0 if is_finite_number(vp) else None,
                        "building_pseudo_pct": float(bp) * 100.0 if is_finite_number(bp) else None,
                        "lambda_u": h.get("lambda_u"),
                    }
                )

    if not rows:
        return _make_skipped_entry(
            fig_id,
            title,
            "No pseudo-label coverage or building fraction logs found in verified formal Mean Teacher runs.",
            in_poster,
            ["normalized_runs.json"],
            ["valid_pseudo_ratio / building_pseudo_ratio in history.jsonl"],
        )

    src_csv = out_dir / "report_figures" / "data" / f"{fig_id}_source.csv"
    _write_csv(
        src_csv,
        [
            "experiment",
            "seed",
            "iter",
            "valid_pseudo_ratio",
            "building_pseudo_ratio",
            "valid_pseudo_pct",
            "building_pseudo_pct",
            "lambda_u",
        ],
        rows,
    )

    palette = cfg["plotting"]["palette"]

    def build(is_poster: bool = False) -> plt.Figure:
        size = tuple(cfg["plotting"]["figure_sizes_inches"].get("report_wide", [10.5, 5.5]))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=size)
        groups = sorted(
            {(r["experiment"], r["seed"]) for r in rows},
            key=lambda x: (
                CANONICAL_EXPERIMENTS.index(x[0]) if x[0] in CANONICAL_EXPERIMENTS else 999,
                x[1] if isinstance(x[1], int) else 999,
            ),
        )
        seen1: set[str] = set()
        seen2: set[str] = set()
        for exp, seed in groups:
            col = palette.get(exp, "#333333")
            pts = sorted(
                [r for r in rows if r["experiment"] == exp and r["seed"] == seed],
                key=lambda x: x["iter"],
            )
            xs1 = [p["iter"] for p in pts if is_finite_number(p.get("valid_pseudo_pct"))]
            ys1 = [float(p["valid_pseudo_pct"]) for p in pts if is_finite_number(p.get("valid_pseudo_pct"))]
            if xs1:
                lbl1 = exp if exp not in seen1 else None
                seen1.add(exp)
                ax1.plot(xs1, ys1, color=col, linewidth=1.6, marker="o", markersize=2.5, label=lbl1)

            xs2 = [p["iter"] for p in pts if is_finite_number(p.get("building_pseudo_pct"))]
            ys2 = [float(p["building_pseudo_pct"]) for p in pts if is_finite_number(p.get("building_pseudo_pct"))]
            if xs2:
                lbl2 = exp if exp not in seen2 else None
                seen2.add(exp)
                ax2.plot(xs2, ys2, color=col, linewidth=1.6, marker="s", markersize=2.5, label=lbl2)

        ax1.set_xlabel("Training Iteration")
        ax1.set_ylabel("Valid High-Confidence Pseudo-Label Pixels (%)")
        ax1.set_ylim(0, 102)
        ax1.set_title("Valid Non-Padded Pseudo-Label Coverage")
        if seen1:
            ax1.legend(loc="best", frameon=True)

        ax2.set_xlabel("Training Iteration")
        ax2.set_ylabel("Building Class Among Valid Pseudo-Labels (%)")
        ax2.set_ylim(0, 102)
        ax2.set_title("Building Fraction Within Valid Pseudo-Labels")
        if seen2:
            ax2.legend(loc="best", frameon=True)

        fig.suptitle(
            "Mean Teacher Pseudo-Label Coverage and Foreground Class Balance",
            fontsize=(13 if is_poster else 11),
            fontweight="bold",
        )
        fig.tight_layout()
        return fig

    report_files, poster_files = _render_with_report_and_poster(
        build, fig_id=fig_id, out_dir=out_dir, cfg=cfg
    )
    n_by_group = {
        exp: len({r["seed"] for r in rows if r["experiment"] == exp})
        for exp in sorted({r["experiment"] for r in rows})
    }
    caption = (
        f"**Figure 8 ({title}).** Left: percentage of unlabeled pixels passing both the Teacher confidence threshold "
        f"and the non-padding `valid_mask` filter (`valid_pseudo_ratio`). Right: percentage of valid pseudo-label "
        f"pixels assigned to the building class (`building_pseudo_ratio`), monitored to guard against background-only "
        f"collapse. Note: confidence and pseudo-label fraction do not measure prediction accuracy. Counts: {n_by_group}."
    )
    return _make_generated_entry(
        fig_id=fig_id,
        title=title,
        in_poster_subset=in_poster,
        report_files=report_files,
        poster_files=poster_files,
        source_csv_path=src_csv,
        source_data_inputs=["normalized_runs.json"],
        n_by_group=n_by_group,
        missing_evidence=[],
        caption=caption,
    )


# ---------------------------------------------------------------------------
# Figure (i): Per-chip IoU distributions and error counts if available
# ---------------------------------------------------------------------------
def _build_fig09_per_chip_distributions(
    per_chip_rows: Sequence[Mapping[str, str]],
    cfg: Mapping[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    fig_id = "fig09_per_chip_distributions"
    poster_subset = set(cfg["plotting"].get("poster_figures_subset") or [])
    in_poster = fig_id in poster_subset
    title = "Per-Chip Building IoU Distributions and Pixel Error Breakdown (NC Charlotte)"

    if not per_chip_rows:
        return _make_skipped_entry(
            fig_id,
            title,
            "per_chip_metrics.csv is absent (no per-chip TP/FP/FN/TN counts logged).",
            in_poster,
            [],
            ["per_chip_metrics.csv from formal evaluation outputs"],
        )

    valid_rows: list[dict[str, Any]] = []
    for r in per_chip_rows:
        iou_val = _parse_float(r.get("recomputed_building_iou_zero_denom"))
        if iou_val is None:
            iou_val = _parse_float(r.get("reported_building_iou"))
        tp = _parse_int(r.get("tp"))
        fp = _parse_int(r.get("fp"))
        fn = _parse_int(r.get("fn"))
        tn = _parse_int(r.get("tn"))
        if iou_val is None or tp is None or fp is None or fn is None or tn is None:
            continue
        valid_rows.append(
            {
                "experiment": r.get("experiment", ""),
                "seed": _parse_int(r.get("seed")),
                "protocol": r.get("protocol", ""),
                "dataset_cohort": r.get("dataset_cohort", ""),
                "chip": r.get("chip") or r.get("name") or "",
                "block_id": r.get("block_id", ""),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "building_iou": iou_val,
                "building_iou_pct": iou_val * 100.0,
            }
        )

    if not valid_rows:
        return _make_skipped_entry(
            fig_id,
            title,
            "per_chip_metrics.csv contained no valid complete per-chip rows.",
            in_poster,
            ["per_chip_metrics.csv"],
            ["valid per-chip TP/FP/FN/TN counts"],
        )

    src_csv = out_dir / "report_figures" / "data" / f"{fig_id}_source.csv"
    _write_csv(
        src_csv,
        [
            "experiment",
            "seed",
            "protocol",
            "dataset_cohort",
            "chip",
            "block_id",
            "tp",
            "fp",
            "fn",
            "tn",
            "building_iou",
            "building_iou_pct",
        ],
        valid_rows,
    )

    exps = sorted(
        {r["experiment"] for r in valid_rows},
        key=lambda e: CANONICAL_EXPERIMENTS.index(e) if e in CANONICAL_EXPERIMENTS else 999,
    )
    palette = cfg["plotting"]["palette"]

    def build(is_poster: bool = False) -> plt.Figure:
        size = tuple(cfg["plotting"]["figure_sizes_inches"].get("report_wide", [10.5, 5.5]))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=size)

        data_by_exp: list[list[float]] = []
        pooled_by_exp: list[float] = []
        x_labels: list[str] = []

        for exp in exps:
            sub = [r for r in valid_rows if r["experiment"] == exp]
            vals = [r["building_iou_pct"] for r in sub]
            data_by_exp.append(vals)
            tot_tp = sum(r["tp"] for r in sub)
            tot_fp = sum(r["fp"] for r in sub)
            tot_fn = sum(r["fn"] for r in sub)
            denom = tot_tp + tot_fp + tot_fn
            pooled = (100.0 * tot_tp / denom) if denom > 0 else 0.0
            pooled_by_exp.append(pooled)
            n_seeds = len({r["seed"] for r in sub if r["seed"] is not None})
            x_labels.append(f"{exp}\n(chips={len(sub)}, seeds={n_seeds})")

        positions = np.arange(1, len(exps) + 1)
        bp = ax1.boxplot(
            data_by_exp,
            positions=positions,
            widths=0.52,
            patch_artist=True,
            showfliers=True,
            medianprops={"color": "#111111", "linewidth": 1.6},
        )
        for patch, exp in zip(bp["boxes"], exps):
            patch.set_facecolor(palette.get(exp, "#4C72B0"))
            patch.set_alpha(0.75)

        ax1.scatter(
            positions,
            pooled_by_exp,
            marker="D",
            color="#D55E00",
            edgecolor="#111111",
            s=42,
            zorder=5,
            label="Pooled IoU = sum(TP)/sum(TP+FP+FN)",
        )
        ax1.set_xticks(positions)
        ax1.set_xticklabels(x_labels)
        ax1.set_ylabel("Per-Chip Building IoU (%)")
        ax1.set_ylim(-2, 105)
        ax1.set_title("Per-Chip IoU Distribution vs Pooled IoU")
        ax1.legend(loc="lower right", frameon=True, fontsize=7.5)

        # Right panel: Aggregated pixel outcome proportions (TP, FP, FN) excluding TN
        x2 = np.arange(len(exps))
        tp_shares, fp_shares, fn_shares = [], [], []
        for exp in exps:
            sub = [r for r in valid_rows if r["experiment"] == exp]
            tot_tp = sum(r["tp"] for r in sub)
            tot_fp = sum(r["fp"] for r in sub)
            tot_fn = sum(r["fn"] for r in sub)
            union = max(1, tot_tp + tot_fp + tot_fn)
            tp_shares.append(100.0 * tot_tp / union)
            fp_shares.append(100.0 * tot_fp / union)
            fn_shares.append(100.0 * tot_fn / union)

        ax2.bar(x2, tp_shares, width=0.56, color="#009E73", edgecolor="#222222", label="True Positive (TP)")
        ax2.bar(x2, fp_shares, width=0.56, bottom=tp_shares, color="#E69F00", edgecolor="#222222", label="False Positive (FP)")
        bottom_fn = [t + f for t, f in zip(tp_shares, fp_shares)]
        ax2.bar(x2, fn_shares, width=0.56, bottom=bottom_fn, color="#D55E00", edgecolor="#222222", label="False Negative (FN)")
        ax2.set_xticks(x2)
        ax2.set_xticklabels(exps)
        ax2.set_ylabel("Share of Building Union Pixels (TP+FP+FN) (%)")
        ax2.set_ylim(0, 105)
        ax2.set_title("Pooled Building Union Pixel Composition")
        ax2.legend(loc="upper right", frameon=True, fontsize=7.5)

        fig.suptitle(
            "Per-Chip Building IoU Variability and Pixel Error Breakdown",
            fontsize=(13 if is_poster else 11),
            fontweight="bold",
        )
        fig.tight_layout()
        return fig

    report_files, poster_files = _render_with_report_and_poster(
        build, fig_id=fig_id, out_dir=out_dir, cfg=cfg
    )
    n_by_group = {exp: len([r for r in valid_rows if r["experiment"] == exp]) for exp in exps}
    caption = (
        f"**Figure 9 ({title}).** Left: boxplots of chip-level building IoU (%) using zero-denominator=0.0 policy, "
        f"overlaid with diamond markers showing the pooled building IoU = TP/(TP+FP+FN) (the primary metric; "
        f"average per-chip IoU differs from pooled IoU). Right: stacked composition of building-union pixels "
        f"(TP, FP, FN) aggregated across chips. Chip-seed observation counts: {n_by_group}."
    )
    return _make_generated_entry(
        fig_id=fig_id,
        title=title,
        in_poster_subset=in_poster,
        report_files=report_files,
        poster_files=poster_files,
        source_csv_path=src_csv,
        source_data_inputs=["per_chip_metrics.csv"],
        n_by_group=n_by_group,
        missing_evidence=[],
        caption=caption,
    )


# ---------------------------------------------------------------------------
# Optional Figure (j): Measured wall-clock runtime (strictly when logged)
# ---------------------------------------------------------------------------
def _build_fig10_measured_runtime(
    runs_doc: Mapping[str, Any] | None,
    cfg: Mapping[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    fig_id = "fig10_measured_runtime"
    poster_subset = set(cfg["plotting"].get("poster_figures_subset") or [])
    in_poster = fig_id in poster_subset
    title = "Measured Training Wall-Clock Runtime (Logged Runs Only)"

    runs = [
        r for r in ((runs_doc or {}).get("runs") or []) if r.get("publication_included")
    ]
    rows: list[dict[str, Any]] = []
    for r in runs:
        cb = r.get("compute_budget") or {}
        wall = cb.get("total_training_wall_clock_sec")
        if not is_finite_number(wall):
            wall = cb.get("history_elapsed_wall_sec")
        if not is_finite_number(wall):
            continue
        rows.append(
            {
                "experiment": r.get("experiment"),
                "seed": r.get("seed"),
                "wall_clock_sec": float(wall),
                "wall_clock_min": float(wall) / 60.0,
                "max_iters": r.get("max_iters"),
                "source": (
                    "total_training_wall_clock_sec"
                    if is_finite_number(cb.get("total_training_wall_clock_sec"))
                    else "history_elapsed_wall_sec"
                ),
            }
        )

    if not rows:
        return _make_skipped_entry(
            fig_id,
            title,
            "No measured wall-clock runtime logs present in verified formal runs (unlogged runtimes are never estimated from iteration counts).",
            in_poster,
            ["normalized_runs.json"],
            ["total_training_wall_clock_sec or history_elapsed_wall_sec"],
        )

    src_csv = out_dir / "report_figures" / "data" / f"{fig_id}_source.csv"
    _write_csv(
        src_csv,
        ["experiment", "seed", "wall_clock_sec", "wall_clock_min", "max_iters", "source"],
        rows,
    )
    palette = cfg["plotting"]["palette"]

    def build(is_poster: bool = False) -> plt.Figure:
        size = tuple(cfg["plotting"]["figure_sizes_inches"].get("report_standard", [8.0, 5.0]))
        fig, ax = plt.subplots(1, 1, figsize=size)
        exps = sorted(
            {str(r["experiment"]) for r in rows},
            key=lambda e: CANONICAL_EXPERIMENTS.index(e) if e in CANONICAL_EXPERIMENTS else 999,
        )
        x = np.arange(len(exps))
        means = [float(np.mean([r["wall_clock_min"] for r in rows if r["experiment"] == e])) for e in exps]
        cols = [palette.get(e, "#4C72B0") for e in exps]
        ax.bar(x, means, width=0.55, color=cols, edgecolor="#222222")
        for xi, e in zip(x, exps):
            pts = [r["wall_clock_min"] for r in rows if r["experiment"] == e]
            ax.scatter([xi] * len(pts), pts, facecolor="white", edgecolor="#111111", s=30, zorder=5)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{e}\n(n={sum(1 for r in rows if r['experiment'] == e)})" for e in exps])
        ax.set_ylabel("Measured Training Wall-Clock Time (minutes)")
        ax.set_title("Measured Training Wall-Clock Time (Unlogged Groups Omitted)")
        fig.tight_layout()
        return fig

    report_files, poster_files = _render_with_report_and_poster(
        build, fig_id=fig_id, out_dir=out_dir, cfg=cfg
    )
    n_by_group = {e: sum(1 for r in rows if r["experiment"] == e) for e in sorted({str(r["experiment"]) for r in rows})}
    caption = (
        f"**Figure 10 ({title}).** Measured wall-clock training duration (minutes) strictly for verified formal runs "
        f"that logged wall-clock timestamps. Groups without wall-clock logs are omitted rather than estimated from "
        f"iteration counts. Counts: {n_by_group}."
    )
    return _make_generated_entry(
        fig_id=fig_id,
        title=title,
        in_poster_subset=in_poster,
        report_files=report_files,
        poster_files=poster_files,
        source_csv_path=src_csv,
        source_data_inputs=["normalized_runs.json"],
        n_by_group=n_by_group,
        missing_evidence=["Experiments without measured wall-clock logs are omitted."],
        caption=caption,
    )


# ---------------------------------------------------------------------------
# Qualitative panels (reusing verified full-res assets; never fabricating probs)
# ---------------------------------------------------------------------------
def _extract_chip_id_from_vis_filename(filename: str) -> tuple[str, str]:
    """Parse sample tag and chip ID from '<idx>_<chip>.png' or 'failure_<rank>_iou<val>_<chip>.png'."""
    stem = Path(filename).stem
    m_case = re.match(r"^(typical|failure)_(\d+)_iou([0-9.]+)_(.+)$", stem)
    if m_case:
        return m_case.group(1), m_case.group(4)
    m_idx = re.match(r"^(\d+)_(.+)$", stem)
    if m_idx:
        return "representative", m_idx.group(2)
    return "representative", stem


def _build_fig11_qualitative_panels(
    runs_doc: Mapping[str, Any] | None,
    data_audit: Mapping[str, Any] | None,
    cfg: Mapping[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    fig_id = "fig11_qualitative_nc_panels"
    poster_subset = set(cfg["plotting"].get("poster_figures_subset") or [])
    in_poster = fig_id in poster_subset
    title = "Qualitative NC Charlotte Comparison Panels (Fixed Representative IDs & Post-Hoc Failure Cases)"

    runs = [
        r for r in ((runs_doc or {}).get("runs") or []) if r.get("publication_included")
    ]
    rep_meta = (data_audit or {}).get("representative_nc_charlotte_samples") or {}
    expected_rep_ids: list[str] = list(rep_meta.get("selected_ids") or [])
    selection_rule = rep_meta.get(
        "selection_rule",
        cfg["qualitative"].get("selection_rule", "deterministic_sorted_chip_filename_before_metric_inspection"),
    )

    nc_mask_status = (((data_audit or {}).get("nc") or {}).get("mask_audit") or {}).get("test", {}).get("status", "unknown")
    no_gt = nc_mask_status in {"no_masks_on_disk", "absent"}

    # Gather existing verified 5-panel visualization PNGs from runs
    # Expected panels inside each pre-rendered PNG: Image | Reference | Prediction | Overlay | Building probability
    rep_assets: list[dict[str, Any]] = []
    case_assets: list[dict[str, Any]] = []
    for r in runs:
        exp = str(r.get("experiment"))
        seed = r.get("seed")
        vis = r.get("visualizations") or {}
        for subdir, paths in vis.items():
            for p_str in paths:
                p = Path(p_str)
                if not p.is_file():
                    continue
                kind, chip_stem = _extract_chip_id_from_vis_filename(p.name)
                entry = {
                    "experiment": exp,
                    "seed": seed,
                    "run_id": r.get("run_id"),
                    "subdir": subdir,
                    "chip_id": chip_stem,
                    "kind": kind,
                    "path": str(p.resolve()),
                    "sha256": sha256_file(p),
                }
                if kind in {"typical", "failure"} or "cases" in subdir:
                    case_assets.append(entry)
                else:
                    rep_assets.append(entry)

    if not rep_assets and not case_assets:
        return _make_skipped_entry(
            fig_id,
            title,
            (
                "No existing full-resolution qualitative visualization assets (nc_visualizations / "
                "nc_charlotte_visualizations / nc_charlotte_cases) found. Qualitative probability maps "
                "cannot be fabricated from binary masks; run `evaluate` CLI with checkpoints to generate "
                "verified 5-panel assets."
            ),
            in_poster,
            ["normalized_runs.json", "data_audit.json"],
            ["5-panel qualitative visualization PNGs from evaluated models"],
        )

    # Filter representative assets to deterministic fixed sample IDs when configured/known
    if expected_rep_ids:
        matched_rep = [a for a in rep_assets if a["chip_id"] in expected_rep_ids]
        selected_rep_assets = matched_rep if matched_rep else rep_assets
    else:
        available_stems = sorted({a["chip_id"] for a in rep_assets})
        num_rep = int(cfg["qualitative"].get("num_representative_samples", 5))
        expected_rep_ids = available_stems[:num_rep]
        selected_rep_assets = [a for a in rep_assets if a["chip_id"] in expected_rep_ids]

    all_assets = selected_rep_assets + case_assets
    src_csv = out_dir / "report_figures" / "data" / f"{fig_id}_source.csv"
    _write_csv(
        src_csv,
        ["experiment", "seed", "run_id", "subdir", "chip_id", "kind", "path", "sha256"],
        all_assets,
    )

    # Select up to 4 representative rows + up to 2 post-hoc failure rows for composite display
    # Prioritize matching chip_id across different experiments so the same fixed IDs appear across models.
    display_rows: list[tuple[str, dict[str, Any]]] = []
    rep_chip_order = expected_rep_ids or sorted({a["chip_id"] for a in selected_rep_assets})
    if rep_chip_order:
        # Pick the first deterministic representative ID and show all experiments for that fixed ID,
        # plus additional fixed representative IDs if only one model is present.
        for cid in rep_chip_order[:3]:
            for a in sorted(
                [x for x in selected_rep_assets if x["chip_id"] == cid],
                key=lambda x: (
                    CANONICAL_EXPERIMENTS.index(x["experiment"])
                    if x["experiment"] in CANONICAL_EXPERIMENTS
                    else 999,
                    x["seed"] or 0,
                ),
            ):
                if len(display_rows) < 6:
                    display_rows.append(
                        (f"Rep ID: {cid} | Exp {a['experiment']} (seed {a['seed']})", a)
                    )

    failure_only = [a for a in case_assets if a["kind"] == "failure"]
    for a in failure_only[:2]:
        display_rows.append(
            (f"POST-HOC FAILURE: {a['chip_id']} | Exp {a['experiment']} (seed {a['seed']})", a)
        )

    if not display_rows:
        display_rows = [(f"{a['kind'].upper()}: {a['chip_id']} | Exp {a['experiment']}", a) for a in all_assets[:5]]

    def build(is_poster: bool = False) -> plt.Figure:
        nrows = len(display_rows)
        fig, axes = plt.subplots(nrows, 1, figsize=(13.5, 2.55 * nrows), squeeze=False)
        for idx, (row_title, asset) in enumerate(display_rows):
            ax = axes[idx][0]
            img = mpimg.imread(asset["path"])
            ax.imshow(img)
            ax.set_title(row_title, fontsize=(10 if is_poster else 9), fontweight="bold", loc="left")
            ax.axis("off")
            ax.grid(False)

        # Add fixed 0-1 viridis colorbar reference for the 5th column (Building probability map)
        sm = plt.cm.ScalarMappable(
            cmap=cfg["plotting"].get("probability_cmap", "viridis"),
            norm=matplotlib.colors.Normalize(vmin=0.0, vmax=1.0),
        )
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), orientation="horizontal", fraction=0.025, pad=0.03)
        cbar.set_label("Building Probability Map Color Scale (0.0 – 1.0)")

        gt_note = " | Qualitative Only (No Reference Masks)" if no_gt else ""
        fig.suptitle(
            f"Qualitative NC Charlotte Panels (Image | Reference | Prediction | Overlay | Probability 0–1){gt_note}",
            fontsize=(13 if is_poster else 11),
            fontweight="bold",
        )
        return fig

    report_files, poster_files = _render_with_report_and_poster(
        build, fig_id=fig_id, out_dir=out_dir, cfg=cfg
    )
    n_by_group = {
        exp: len([a for a in all_assets if a["experiment"] == exp])
        for exp in sorted({a["experiment"] for a in all_assets})
    }
    caption = (
        f"**Figure 11 ({title}).** Reused full-resolution 5-panel qualitative visualizations "
        f"(Original Image, Reference Footprint {'[unavailable: qualitative only]' if no_gt else ''}, "
        f"Binary Prediction at 0.5 threshold, Red Boundary/Prediction Overlay, and Building Probability Map on fixed 0–1 viridis scale). "
        f"Representative IDs were selected deterministically prior to inspecting metrics (`{selection_rule}`: {expected_rep_ids}). "
        f"Any post-hoc failure examples (ranked by lowest active-chip IoU) are explicitly labeled and do not replace "
        f"population-level pooled metrics. Building-instance counts are not inferred from pixel counts. Asset counts: {n_by_group}."
    )
    return _make_generated_entry(
        fig_id=fig_id,
        title=title,
        in_poster_subset=in_poster,
        report_files=report_files,
        poster_files=poster_files,
        source_csv_path=src_csv,
        source_data_inputs=["normalized_runs.json", "data_audit.json"],
        n_by_group=n_by_group,
        missing_evidence=(
            ["NC reference masks absent; qualitative inspection only."] if no_gt else []
        ),
        caption=caption,
    )


# ---------------------------------------------------------------------------
# Top-level figure generation & manifest/captions writers
# ---------------------------------------------------------------------------
def generate_figures(
    cfg: Mapping[str, Any],
    input_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Generate all permitted report/poster figures, source CSVs, captions.md, and figure_manifest.json."""
    src_dir = Path(input_dir) if input_dir is not None else Path(cfg["paths"]["output_dir"])
    out_dir = _prepare_figures_output_dir(
        cfg["paths"]["output_dir"],
        input_dir=src_dir,
        overwrite=bool(cfg["paths"].get("overwrite_analysis", False)),
    )

    source_inventory = _read_json_optional(src_dir / "source_inventory.json")
    data_audit = _read_json_optional(src_dir / "data_audit.json")
    runs_doc = _read_json_optional(src_dir / "normalized_runs.json")
    summary_rows = _read_csv_optional(src_dir / "summary_statistics.csv")
    per_seed_rows = _read_csv_optional(src_dir / "metrics_per_seed.csv")
    comparability_rows = _read_csv_optional(src_dir / "comparability_audit.csv")
    paired_rows = _read_csv_optional(src_dir / "paired_deltas.csv")
    per_chip_rows = _read_csv_optional(src_dir / "per_chip_metrics.csv")

    entries: list[dict[str, Any]] = [
        _build_fig01_experimental_design(source_inventory, cfg, out_dir),
        _build_fig02_data_splits(data_audit, cfg, out_dir),
        _build_fig03_vegas_val_and_test(summary_rows, per_seed_rows, cfg, out_dir),
        _build_fig04_nc_charlotte_results(summary_rows, per_seed_rows, cfg, out_dir),
        _build_fig05_paired_effects(paired_rows, cfg, out_dir),
        _build_fig06_three_way_fairness(summary_rows, per_seed_rows, comparability_rows, cfg, out_dir),
        _build_fig07_training_curves(runs_doc, cfg, out_dir),
        _build_fig08_pseudo_label_dynamics(runs_doc, cfg, out_dir),
        _build_fig09_per_chip_distributions(per_chip_rows, cfg, out_dir),
        _build_fig10_measured_runtime(runs_doc, cfg, out_dir),
        _build_fig11_qualitative_panels(runs_doc, data_audit, cfg, out_dir),
    ]

    generated = [e for e in entries if e["status"] == "generated"]
    skipped = [e for e in entries if e["status"] == "skipped"]

    manifest: dict[str, Any] = {
        "schema_version": cfg["schema_version"],
        "generated_at_utc": _utc_now_iso(),
        "input_dir": str(src_dir.resolve()) if src_dir.exists() else str(src_dir),
        "output_dir": str(out_dir.resolve()),
        "formats": cfg["plotting"].get("formats", ["pdf", "svg", "png"]),
        "png_dpi": int(cfg["plotting"].get("png_dpi", 300)),
        "generated_count": len(generated),
        "skipped_count": len(skipped),
        "poster_figures_subset": cfg["plotting"].get("poster_figures_subset", []),
        "disclosures": build_mandatory_disclosures(),
        "figures": entries,
    }
    (out_dir / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    caption_lines: list[str] = [
        "# Report and Poster Figure Captions & Provenance",
        "",
        f"Generated at (UTC): `{manifest['generated_at_utc']}`",
        f"Generated figures: {len(generated)} | Omitted due to missing evidence: {len(skipped)}",
        "",
        "## Mandatory Scientific Disclosures",
        "",
    ]
    for k, v in manifest["disclosures"].items():
        caption_lines.append(f"- **{k}**: {v}")
    caption_lines.append("")
    caption_lines.append("## Generated Figures")
    caption_lines.append("")
    for e in generated:
        caption_lines.append(f"### {e['figure_id']} — {e['title']}")
        caption_lines.append("")
        caption_lines.append(e["caption"])
        caption_lines.append("")
        caption_lines.append(f"- Poster subset: `{e['in_poster_subset']}`")
        if e.get("source_csv"):
            caption_lines.append(f"- Source CSV: `{e['source_csv']['relative_path']}` (sha256: `{e['source_csv']['sha256'][:12]}...`)")
        if e.get("missing_evidence"):
            caption_lines.append(f"- Missing evidence notes: {'; '.join(e['missing_evidence'])}")
        caption_lines.append("")

    if skipped:
        caption_lines.append("## Omitted Figures (No Fabricated Plots)")
        caption_lines.append("")
        for e in skipped:
            caption_lines.append(f"- **{e['figure_id']}** ({e['title']}): {e['skip_reason']}")
        caption_lines.append("")

    (out_dir / "captions.md").write_text("\n".join(caption_lines), encoding="utf-8")
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate headless report/poster figures, source CSVs, captions, and figure provenance."
    )
    p.add_argument("--config", default=None, help="Path to analysis_config JSON")
    p.add_argument(
        "--input_dir",
        default=None,
        help="Directory containing collected/statistical outputs (defaults to config output_dir)",
    )
    p.add_argument("--output_dir", default=None, help="Output directory for figure artifacts")
    p.add_argument(
        "--overwrite_analysis",
        action="store_true",
        help="Allow overwriting existing figure artifacts in output_dir",
    )
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    overrides: dict[str, Any] = {"paths": {}}
    if args.output_dir is not None:
        overrides["paths"]["output_dir"] = args.output_dir
    if args.overwrite_analysis:
        overrides["paths"]["overwrite_analysis"] = True

    cfg = load_config(args.config, overrides=overrides if overrides["paths"] else None)
    manifest = generate_figures(cfg=cfg, input_dir=args.input_dir)
    print(
        f"Generated {manifest['generated_count']} figure(s), "
        f"omitted {manifest['skipped_count']} due to missing evidence. "
        f"Manifest: {Path(manifest['output_dir']) / 'figure_manifest.json'}",
        flush=True,
    )
    return manifest


if __name__ == "__main__":
    main()
