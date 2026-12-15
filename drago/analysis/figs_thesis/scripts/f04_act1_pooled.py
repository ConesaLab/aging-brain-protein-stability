#!/usr/bin/env python3
"""fig10: Act 1 pooled 41-sample model, per-tissue age effects (old - young) as a forest plot.

Reads pooled_model_41samples.tsv (Garnatxa p11_pooled_model.py, 2026-09-23 audit version; CR2 SEs by harvest
group, Bell-McCaffrey df). Computes nothing new: plots beta and the CR2 95% CI per tissue, plus the equal-weight
mean of tissues, for three fits (length_matched, unmatched_n50, unmatched_raw) and three measures.

Checks that stop the script: the recorded headline (length-matched non-productive, mean of tissues,
-0.10 pp [-0.48, +0.28]) and the recorded within-tissue r(age, N50).

Usage: f04_act1_pooled.py --pooled <tsv> [--out <dir>] [--no_checks]   (--no_checks only for the synthetic test)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# style = f02_figs_missing.py
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False,
                     "axes.titlelocation": "left"})

TISSUES = ["cortex", "hippo", "gastro", "heart", "alej_brain"]
TLAB = {"cortex": "Cortex", "hippo": "Hippocampus", "gastro": "Gastrocnemius", "heart": "Heart",
        "alej_brain": "i2SysBio brain"}
R_REC = {"cortex": -0.94, "hippo": 0.42, "gastro": 0.44, "heart": -0.93, "alej_brain": -0.26}  # recorded values, 2026-09-23
MEASURES = [("retained_intron_rate", "Retained intron"), ("ptc_rate", "PTC"),
            ("nonproductive_rate", "Non-productive")]
# fit, label, marker, filled, colour; length_matched first = least model-dependent (read length removed per read)
FITS = [("length_matched", "Length-matched", "o", True, INK),
        ("unmatched_n50", "Unmatched + N50 covariate", "D", False, INK2),
        ("unmatched_raw", "Unmatched, no adjustment", "s", False, MUTED)]


def sg(x, d=2):
    return f"{x:+.{d}f}".replace("-", "−")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pooled", required=True)
    ap.add_argument("--out", default=str(Path.home() / "analysis/figs_thesis/figs_2026-12-14"))  # 2026-12-14: "=" in labels (v2 = f04_act1_pooled.v2_2026-12-14.py)
    ap.add_argument("--no_checks", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    d = pd.read_csv(a.pooled, sep="\t")
    need = {"fit", "measure", "term", "beta", "ci_lo", "ci_hi", "p", "df", "r_age_n50", "n", "clusters"}
    assert need <= set(d.columns), f"missing columns {need - set(d.columns)}"

    # units: rates may be fractions or percent; pick the scale that reproduces the recorded headline
    h = d[(d.fit == "length_matched") & (d.measure == "nonproductive_rate") & (d.term == "age_old:mean_of_tissues")]
    assert len(h) == 1, "headline row missing"
    h = h.iloc[0]
    scale = 100.0 if abs(h.ci_hi - h.ci_lo) < 0.05 else 1.0
    if not a.no_checks:
        got = np.round([h.beta * scale, h.ci_lo * scale, h.ci_hi * scale], 2)
        assert np.allclose(got, [-0.10, -0.48, 0.28], atol=0.011), f"headline {got} != recorded -0.10 [-0.48, +0.28]"
        assert int(h.n) == 41 and int(h.clusters) == 17, (h.n, h.clusters)
        for t, r in R_REC.items():
            rr = d.loc[(d.term == f"age_old:{t}") & d.r_age_n50.notna(), "r_age_n50"].iloc[0]
            assert abs(rr - r) < 0.006, f"r(age,N50) {t} {rr:.3f} != recorded {r}"
    for c in ["beta", "ci_lo", "ci_hi"]:
        d[c] = d[c] * scale

    rows = TISSUES + ["mean_of_tissues"]
    ypos = {t: -i for i, t in enumerate(TISSUES)}
    ypos["mean_of_tissues"] = -len(TISSUES) - 0.6
    off = {f[0]: o for f, o in zip(FITS, [0.22, 0.0, -0.22])}
    rmap = d[d.term.str.startswith("age_old:") & d.r_age_n50.notna()].drop_duplicates("term") \
        .set_index("term").r_age_n50

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.3), sharey=True)
    lines = ["fit\tmeasure\tterm\tbeta_pp\tci_lo_pp\tci_hi_pp\tp_CR2\tdf"]
    for ax, (m, mlab) in zip(axes, MEASURES):
        ax.axvline(0, color=AXIS, lw=0.9, zorder=1)
        ax.axhspan(ypos["mean_of_tissues"] - 0.45, ypos["mean_of_tissues"] + 0.45, color=GRID, alpha=0.45, lw=0)
        for fit, flab, mk, filled, col in FITS:
            s = d[(d.fit == fit) & (d.measure == m)]
            for t in rows:
                r = s[s.term == f"age_old:{t}"]
                assert len(r) == 1, (fit, m, t)
                r = r.iloc[0]
                y = ypos[t] + off[fit]
                ax.plot([r.ci_lo, r.ci_hi], [y, y], color=col, lw=1.3, zorder=2, solid_capstyle="butt")
                ax.plot(r.beta, y, mk, ms=5.2, mec=col, mfc=col if filled else SURF, mew=1.2, zorder=3)
                lines.append(f"{fit}\t{m}\t{t}\t{r.beta:+.3f}\t{r.ci_lo:+.3f}\t{r.ci_hi:+.3f}\t{r.p:.3f}\t{r.df:.1f}")
            het = d[(d.fit == fit) & (d.measure == m) & (d.term == "age_x_tissue_heterogeneity")]
            if len(het):
                lines.append(f"{fit}\t{m}\theterogeneity\t\t\t\t{het.iloc[0].p:.3f}\t{het.iloc[0].df:.1f}")
        lm = d[(d.fit == "length_matched") & (d.measure == m) & (d.term == "age_old:mean_of_tissues")].iloc[0]
        ax.set_title(mlab, pad=16)
        ax.text(0.0, 1.01, f"length-matched mean = {sg(lm.beta)} pp [{sg(lm.ci_lo)}, {sg(lm.ci_hi)}]",
                transform=ax.transAxes, va="bottom", ha="left", fontsize=7.5, color=INK2)
        ax.set_xlabel("Age effect, old − young (pp)")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    ticks = []
    for t in rows:
        if t == "mean_of_tissues":
            ticks.append("Mean of tissues")
        else:
            r = rmap.get(f"age_old:{t}", np.nan)
            ticks.append(f"{TLAB[t]}\nr(age, N50) = {sg(r)}")
    axes[0].set_yticks([ypos[t] for t in rows])
    axes[0].set_yticklabels(ticks, fontsize=8)
    for lab, t in zip(axes[0].get_yticklabels(), rows):
        if t != "mean_of_tissues" and abs(rmap.get(f"age_old:{t}", 0)) > 0.8:
            lab.set_color(MUTED)
    axes[0].set_ylim(ypos["mean_of_tissues"] - 0.7, 0.6)

    handles = [Line2D([], [], color=c, marker=mk, mfc=c if f else SURF, mec=c, lw=1.3, ms=5.2, label=l)
               for _, l, mk, f, c in FITS]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), fontsize=8)
    fig.text(0.01, -0.12,
             "Pooled model over 41 samples (ENCODE4 cortex, hippocampus, gastrocnemius, heart, 8 each; i2SysBio Iso-Seq brain, 9): "
             "one age term per tissue, CR2 cluster-robust 95% CI by harvest group (17 clusters).\n"
             "Grey tissue labels: age and read-length N50 nearly collinear (|r| > 0.8; SMRT runs done in age blocks), "
             "so the N50-adjusted estimate there is model-dependent. Cortex, gastrocnemius and heart\n"
             "very likely come from the same animals, so the tissues are not independent replicates.",
             fontsize=7.2, color=INK2, va="top")
    fig.subplots_adjust(wspace=0.08, top=0.84, bottom=0.17)
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"fig10_act1_pooled_age.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    (out / "fig10_act1_pooled_age.txt").write_text(
        f"source {a.pooled}\nscale to pp x{scale:g}\n" + "\n".join(lines) + "\n")
    print(f"wrote {out}/fig10_act1_pooled_age.png/.pdf/.txt (scale x{scale:g})")


if __name__ == "__main__":
    main()
