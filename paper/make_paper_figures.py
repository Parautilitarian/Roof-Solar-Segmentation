"""Generate publication-quality figures for the NeurIPS 2026 report from formal_v3.2_final CSVs."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
P12_DIR = ROOT / "results" / "formal_v3.2_final" / "analysis"
P3_DIR = ROOT / "results" / "formal_v3.2_final" / "finetune_v3.1" / "analysis"
OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COLORS = {"CA": "#1f5a99", "CT": "#d96b27", "NY": "#2e8555"}


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def make_fig1():
    summary = read_csv(P12_DIR / "summary.csv")
    comps = read_csv(P12_DIR / "comparisons.csv")

    exps = ["A", "B", "C", "D", "E", "B_continued", "F"]
    exp_labels = ["A", "B", "C", "D", "E*", "B-cont.", "F"]
    lookup = {(r["experiment"], r["domain"]): r for r in summary if r["rule"] == "main"}

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(5.5, 2.35), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    # Panel (a): Held-out PV IoU across CA, CT, NY
    x = np.arange(len(exps))
    w = 0.25
    for idx, dom in enumerate(["CA", "CT", "NY"]):
        means, lo, hi = [], [], []
        for e in exps:
            r = lookup[(e, dom)]
            m = float(r["pv_iou_mean"])
            means.append(m)
            lo.append(max(0.0, m - float(r["pv_iou_mean_ci_low"])))
            hi.append(max(0.0, float(r["pv_iou_mean_ci_high"]) - m))
        ax1.bar(
            x + (idx - 1) * w, means, width=w, color=COLORS[dom], label=f"{dom} test",
            yerr=[lo, hi], capsize=1.8, error_kw={"elinewidth": 0.75, "ecolor": "#333333"},
            alpha=0.92, zorder=3
        )
    ax1.axvline(5.5, color="#666666", linestyle=":", linewidth=0.9)
    ax1.text(2.4, 0.442, "Protocol 1 (CA only)", ha="center", fontsize=6.9, color="#444444")
    ax1.text(6.0, 0.442, "P2", ha="center", fontsize=6.9, color="#444444")
    ax1.set_xticks(x)
    ax1.set_xticklabels(exp_labels)
    ax1.set_ylabel("Pooled PV IoU")
    ax1.set_ylim(0, 0.485)
    ax1.set_title("(a) Protocols 1 & 2: Held-out PV IoU", pad=16)
    ax1.legend(
        frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.00),
        handlelength=1.0, columnspacing=0.9, fontsize=7.2
    )

    # Panel (b): Paired differences with 95% bootstrap CIs
    pair_specs = [
        ("B[main] - A[main]", "B − A\n(MT on CA)"),
        ("C[main] - A[main]", "C − A\n(SimCLR)"),
        ("D[main] - B[main]", "D − B\n(SimCLR+MT)"),
        ("B_continued[main] - B[main]", "B-cont. − B\n(+4k CA)"),
        ("F[main] - B_continued[main]", "F − B-cont.\n(UDA)"),
    ]
    comp_lookup = {(r["comparison"], r["domain"]): r for r in comps}
    y = np.arange(len(pair_specs))[::-1]
    offsets = {"CA": 0.22, "CT": 0.0, "NY": -0.22}

    ax2.axvline(0.0, color="#222222", linewidth=0.9, linestyle="-", zorder=2)
    for idx, (key, _) in enumerate(pair_specs):
        yi = y[idx]
        for dom in ["CA", "CT", "NY"]:
            r = comp_lookup[(key, dom)]
            m = float(r["mean_diff"])
            ci_l = float(r["mean_diff_ci_low"])
            ci_h = float(r["mean_diff_ci_high"])
            excl_zero = (ci_l > 0.0) or (ci_h < 0.0)
            ax2.errorbar(
                m, yi + offsets[dom],
                xerr=[[max(0.0, m - ci_l)], [max(0.0, ci_h - m)]],
                fmt="o", markersize=3.6,
                color=COLORS[dom],
                markerfacecolor=COLORS[dom] if excl_zero else "white",
                markeredgewidth=1.0,
                elinewidth=0.95, capsize=1.8, zorder=4
            )
    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for _, lbl in pair_specs], fontsize=7.0)
    ax2.set_xlabel(r"Paired $\Delta$ PV IoU (95% bootstrap CI)")
    ax2.set_xlim(-0.215, 0.145)
    ax2.set_title("(b) Controlled Paired Differences", pad=16)

    fig.tight_layout(pad=0.6, w_pad=0.9)
    fig.savefig(OUT_DIR / "fig1_protocols12.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig1_protocols12.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_fig2():
    summary = read_csv(P3_DIR / "summary.csv")
    by_key = {}
    for r in summary:
        by_key[(r["stage"], r["source"], r["ft_domain"], r["label_budget"], r["test"])] = r

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(5.5, 2.38), gridspec_kw={"width_ratios": [1.32, 1.0]}
    )

    # Panel (a): Before vs after k=10 fine-tuning across all 8 starting points
    sources = ["scratch", "A", "B", "C", "D", "E", "B_continued", "F"]
    labels = ["Scr.", "A", "B", "C", "D", "E", "B-c.", "F"]
    x = np.arange(len(sources))
    w = 0.36

    ct_after, ct_lo, ct_hi, ct_before = [], [], [], []
    ny_after, ny_lo, ny_hi, ny_before = [], [], [], []
    for s in sources:
        rc = by_key[("after", s, "CT", "10", "CT")]
        mc = float(rc["pv_iou_mean"])
        ct_after.append(mc)
        ct_lo.append(max(0.0, mc - float(rc["pv_iou_mean_ci_low"])))
        ct_hi.append(max(0.0, float(rc["pv_iou_mean_ci_high"]) - mc))

        rn = by_key[("after", s, "NY", "10", "NY")]
        mn = float(rn["pv_iou_mean"])
        ny_after.append(mn)
        ny_lo.append(max(0.0, mn - float(rn["pv_iou_mean_ci_low"])))
        ny_hi.append(max(0.0, float(rn["pv_iou_mean_ci_high"]) - mn))

        if s != "scratch":
            ct_before.append(float(by_key[("before", s, "", "", "CT")]["pv_iou_mean"]))
            ny_before.append(float(by_key[("before", s, "", "", "NY")]["pv_iou_mean"]))
        else:
            ct_before.append(np.nan)
            ny_before.append(np.nan)

    ax1.bar(
        x - w / 2, ct_after, width=w, color=COLORS["CT"], alpha=0.88, label="CT after FT ($k=10$)",
        zorder=3
    )
    ax1.bar(
        x + w / 2, ny_after, width=w, color=COLORS["NY"], alpha=0.88, label="NY after FT ($k=10$)",
        zorder=3
    )
    # Overlay "before FT" baseline markers
    ax1.scatter(x[1:] - w / 2, ct_before[1:], marker="_", s=38, color="#222222", linewidths=1.4, zorder=5, label="Before FT ($k=0$)")
    ax1.scatter(x[1:] + w / 2, ny_before[1:], marker="_", s=38, color="#222222", linewidths=1.4, zorder=5)

    # Annotate scratch NY = 0.000
    ax1.text(0 + w / 2, 0.012, "0.0", ha="center", va="bottom", fontsize=6.6, color="#991111", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Target Test PV IoU")
    ax1.set_ylim(0, 0.39)
    ax1.set_title("(a) Protocol 3: $k=10$ Fine-Tuning by Init", pad=16)
    ax1.legend(
        frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.00),
        fontsize=6.5, handlelength=1.0, columnspacing=0.6
    )

    # Panel (b): Label-budget scaling curve (k = 0, 5, 10, 20)
    ks_b = [0, 5, 10, 20]
    ks_s = [5, 10, 20]

    b_ct = [float(by_key[("before", "B", "", "", "CT")]["pv_iou_mean"])] + [
        float(by_key[("after", "B", "CT", str(k), "CT")]["pv_iou_mean"]) for k in ks_s
    ]
    b_ny = [float(by_key[("before", "B", "", "", "NY")]["pv_iou_mean"])] + [
        float(by_key[("after", "B", "NY", str(k), "NY")]["pv_iou_mean"]) for k in ks_s
    ]
    s_ct = [float(by_key[("after", "scratch", "CT", str(k), "CT")]["pv_iou_mean"]) for k in ks_s]
    s_ny = [float(by_key[("after", "scratch", "NY", str(k), "NY")]["pv_iou_mean"]) for k in ks_s]

    f_ct = float(by_key[("before", "F", "", "", "CT")]["pv_iou_mean"])
    f_ny = float(by_key[("before", "F", "", "", "NY")]["pv_iou_mean"])

    ax2.plot(ks_b, b_ct, "-o", color=COLORS["CT"], markersize=4.2, linewidth=1.4, label="B + FT (CT)")
    ax2.plot(ks_s, s_ct, "--s", color=COLORS["CT"], markersize=3.8, linewidth=1.1, alpha=0.72, label="Scratch + FT (CT)")
    ax2.plot(ks_b, b_ny, "-o", color=COLORS["NY"], markersize=4.2, linewidth=1.4, label="B + FT (NY)")
    ax2.plot(ks_s, s_ny, "--s", color=COLORS["NY"], markersize=3.8, linewidth=1.1, alpha=0.72, label="Scratch + FT (NY)")
    ax2.axhline(f_ct, color=COLORS["CT"], linestyle=":", linewidth=0.95, alpha=0.8)
    ax2.axhline(f_ny, color=COLORS["NY"], linestyle=":", linewidth=0.95, alpha=0.8)
    ax2.text(20.4, f_ct + 0.005, "F (CT)", fontsize=6.4, color=COLORS["CT"], ha="right")
    ax2.text(20.4, f_ny + 0.005, "F (NY)", fontsize=6.4, color=COLORS["NY"], ha="right")

    ax2.set_xticks([0, 5, 10, 20])
    ax2.set_xlim(-1, 21.5)
    ax2.set_ylim(-0.02, 0.455)
    ax2.set_xlabel("Target Labeled Tiles ($k$)")
    ax2.set_title("(b) Label-Budget Scaling ($k \\in \\{0,5,10,20\\}$)", pad=16)
    ax2.legend(
        frameon=False, loc="upper left", ncol=2, fontsize=6.3,
        handlelength=1.2, columnspacing=0.6, labelspacing=0.25
    )

    fig.tight_layout(pad=0.6, w_pad=0.85)
    fig.savefig(OUT_DIR / "fig2_protocol3.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig2_protocol3.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    print("Saved figures to", OUT_DIR)
