#!/usr/bin/env python3
"""Figures: Act 3 classifier performance, per-sample burden, age contrasts. Reads outputs only.
v2 (audit 2026-11-17; v1 = f01_figs_ana.v1_2026-11-11.py, figs_ana_2026-11-11/):
  fig1 brain CV = SINGLE model (per-repeat mean, out_fix/b1_single_model_by_category.tsv), not the 5-repeat ensemble;
  fig2 adds animal-level permutation p; fig3 = estimates with animal-level exact permutation p
  (out_fix/b4_age_animal_level.tsv; Alejandro stratified by sequencing pool), no structure-level CIs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

B = Path.home() / "analysis/act3_model"
OUT = B / "figs_ana_2026-12-14"  # 2026-12-14: "=" in all stat labels (v3 = f01_figs_ana.v3_2026-12-14.py); 2026-11-30: dataset shown as "i2SysBio"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE = "#2a78d6", "#eb6834"          # reference categorical slots 1-2
GRAY, INK, INK2, MUTED, GRID, AXIS, SURF = "#898781", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False})


def pm2(x):  # signed, 2 decimals, typographic minus (2026-12-14)
    return f"{x:+.2f}".replace("-", "\u2212")


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------- Fig 1: performance brain CV vs Alejandro hold-out + reliability
sm = pd.read_csv(B / "out_fix/b1_single_model_by_category.tsv", sep="\t").set_index(["model", "level"])
sm["prior"] = sm.pos / sm.n
me = pd.read_csv(B / "out_ale/ale_ext_eval/metrics.tsv", sep="\t").set_index(["model", "subset"])
ci = pd.read_csv(B / "out_ale/ale_ext_eval/bootstrap_ci.tsv", sep="\t", index_col=0)
rel = pd.read_csv(B / "out_ale/ale_ext_eval/reliability.tsv", sep="\t")

rows = ["All", "IPM", "NPE", "NPC"]
fig, (ax, axr) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw=dict(width_ratios=[1.45, 1], wspace=0.5))
y0 = np.arange(len(rows))[::-1]
for k, r in enumerate(rows):
    yy = y0[k]
    if r == "All":
        bm, bl, bh = sm.loc[("m4_hgb", "all"), ["auprc", "lo", "hi"]]
        b2 = sm.loc[("m2_two_feature", "all"), "auprc"]; bp = sm.loc[("m4_hgb", "all"), "prior"]
        em = me.loc[("m4_hgb_frozen", "all_weighted"), "auprc"]; el, eh = ci.loc["w_auprc_hgb", ["lo", "hi"]]
        e2 = me.loc[("m2_two_feature", "all_weighted"), "auprc"]; ep = me.loc[("m4_hgb_frozen", "all_weighted"), "prior"]
    else:
        bm, bl, bh = sm.loc[("m4_hgb", r), ["auprc", "lo", "hi"]]
        b2 = sm.loc[("m2_two_feature", r), "auprc"]; bp = sm.loc[("m4_hgb", r), "prior"]
        em = me.loc[("m4_hgb_frozen", r), "auprc"]; el, eh = ci.loc[f"{r}_auprc_hgb", ["lo", "hi"]]
        e2 = me.loc[("m2_two_feature", r), "auprc"]; ep = me.loc[("m4_hgb_frozen", r), "prior"]
    for dy, m, lo, hi, base, prior, mk in [(0.16, bm, bl, bh, b2, bp, "o"), (-0.16, em, el, eh, e2, ep, "D")]:
        ax.plot([lo, hi], [yy + dy] * 2, color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(m, yy + dy, mk, ms=8, color=BLUE, mec=SURF, mew=1.5, zorder=3)
        ax.plot(base, yy + dy, mk, ms=7, color=SURF, mec=GRAY, mew=1.5, zorder=3)
        ax.plot(prior, yy + dy, "|", ms=10, mew=2, color=MUTED, zorder=3)
    ax.text(1.02, yy, f"{em:.2f}", va="center", ha="left", color=INK, fontsize=8)
ax.set_yticks(y0, ["All*", "IPM", "NPE", "NPC"])
ax.set_xlim(0, 1); ax.set_xlabel("AUPRC (precision–recall)")
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_title("A  Classifier transfers to the i2SysBio cohort", pad=16)
ax.text(1.02, 1.0, "Hold-out AUPRC", transform=matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes), va="bottom", ha="left", fontsize=7, color=MUTED)  # 2026-12-14: header of the value column (= blue diamonds)
from matplotlib.lines import Line2D  # noqa: E402
hd = [Line2D([], [], marker="o", ls="", color=BLUE, ms=7, label="Brain CV (one model, mean of 5 repeats)"),
      Line2D([], [], marker="D", ls="", color=BLUE, ms=7, label="Frozen model, i2SysBio hold-out"),
      Line2D([], [], marker="o", ls="", mfc=SURF, mec=GRAY, ms=7, label="Two-feature baseline"),
      Line2D([], [], marker="|", ls="", color=MUTED, ms=10, mew=2, label="Prevalence (chance)")]
ax.legend(handles=hd, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=8)
ax.text(0, -0.52, "* brain: all rows; i2SysBio: reweighted to the 62,238-row pool", transform=ax.transAxes,
        fontsize=7, color=MUTED)

lim = 1.0
axr.plot([0, lim], [0, lim], color=AXIS, lw=1, ls="--", zorder=1)
s = 25 + 3 * np.sqrt(rel.n)
axr.scatter(rel.mean_p, rel.observed, s=s, color=BLUE, edgecolor=SURF, lw=1.5, zorder=3)
for _, r in rel[rel.mean_p >= 0.05].iterrows():
    axr.annotate(f"n = {int(r.n)}", (r.mean_p, r.observed), xytext=(5, -9), textcoords="offset points", fontsize=7, color=MUTED)
axr.set_xlim(-0.02, lim); axr.set_ylim(-0.02, lim)
axr.set_xlabel("Predicted P(destabilised)"); axr.set_ylabel("Observed rate (AF3)")
axr.grid(color=GRID, lw=0.6); axr.set_axisbelow(True)
b = me.loc[("m4_hgb_frozen", "all_weighted")]
axr.set_title("B  Calibration, i2SysBio hold-out", pad=16)
axr.text(0.42, 0.01, f"n = {int(rel.n.iloc[0]) + int(rel.n.iloc[1]):,} with P < 0.05\n(bottom left)", fontsize=7, color=MUTED, va="bottom")
axr.text(0.02, 0.96, f"mean predicted {100 * b.mean_p:.1f}%\nobserved {100 * b.prior:.1f}%", transform=axr.transAxes,
         va="top", fontsize=8, color=INK)
save(fig, "fig1_classifier_transfer")

# ---------------- Fig 2: per-sample burden
bb = pd.read_csv(B / "out_abl/v1_esm/burden_check.tsv", sep="\t", index_col=0)
ag = pd.read_csv(B / "out_fix/b4_age_animal_level.tsv", sep="\t")
P_ANIMAL = {"Cortex (ENCODE)": ag[(ag.dataset == "brain cortex") & ag.measure.str.startswith("brain AF3")].perm_p.iloc[0],
            "Hippocampus (ENCODE)": ag[(ag.dataset == "brain hippo") & ag.measure.str.startswith("brain AF3")].perm_p.iloc[0],
            "i2SysBio (Iso-Seq)": ag[ag.measure == "Alejandro predicted (frozen model, pre-specified primary), "
                                                 "stratified by pool"].perm_p.iloc[0]}
ps = pd.read_csv(B / "out_ale/ale_app_burden/per_sample.tsv", sep="\t", index_col=0)
fig, axs = plt.subplots(1, 3, figsize=(8.4, 3.3), sharey=True)
rng = np.random.default_rng(3)
panels = [("Cortex (ENCODE)", bb[bb.tissue == "cortex"].assign(v=lambda t: 100 * t.burden_af3), "AF3 labels"),
          ("Hippocampus (ENCODE)", bb[bb.tissue == "hippo"].assign(v=lambda t: 100 * t.burden_af3), "AF3 labels"),
          ("i2SysBio (Iso-Seq)", ps.assign(age=ps.age_group, v=100 * ps["primary: all paired novel"]), "model predictions")]
for ax, (title, t, src) in zip(axs, panels):
    for x, age, col in [(0, "young", BLUE), (1, "old", ORANGE)]:
        g = t[t.age == age]
        jit = np.linspace(-0.16, 0.16, len(g)) if len(g) > 1 else np.zeros(1)
        if "pool" in g:
            for pool, mk in [("pool1", "o"), ("pool2", "s")]:
                h = g.pool == pool
                ax.scatter(x + jit[h], g.v[h], s=46, marker=mk, color=col, edgecolor=SURF, lw=1.5, zorder=3)
        else:
            ax.scatter(x + jit, g.v, s=46, color=col, edgecolor=SURF, lw=1.5, zorder=3)
        ax.plot([x - 0.28, x + 0.28], [g.v.mean()] * 2, color=INK, lw=2, solid_capstyle="round", zorder=2)
    d = t[t.age == "old"].v.mean() - t[t.age == "young"].v.mean()
    ax.set_title(title)
    if title.startswith("i2SysBio"):
        rs = ag[ag.measure == "Alejandro predicted (frozen model, pre-specified primary), stratified by pool"].iloc[0]
        txt = f"old − young = {pm2(d)} pp\n(pool-stratified = {pm2(rs.old_minus_young_pp)} pp, p = {rs.perm_p:.2f})\n({src})"
    else:
        txt = f"old − young = {pm2(d)} pp, p = {P_ANIMAL[title]:.2f}\n({src})"
    ax.text(0.5, 0.97, txt, transform=ax.transAxes, ha="center", va="top",
            fontsize=8, color=INK2)
    ax.set_xticks([0, 1], ["young", "old"]); ax.set_xlim(-0.6, 1.6)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
axs[0].set_ylabel("Destabilised share of\npaired novel reads (%)")
axs[0].set_ylim(5, 13)
axs[2].legend(handles=[Line2D([], [], marker="o", ls="", color=MUTED, ms=6, label="pool 1"),
                       Line2D([], [], marker="s", ls="", color=MUTED, ms=6, label="pool 2")],
              loc="lower right", fontsize=7)
save(fig, "fig2_burden_per_sample")

# ---------------- Fig 3: age contrasts, animal-level tests
def pick(ds, meas):
    r = ag[(ag.dataset == ds) & (ag.measure == meas)]
    assert len(r) == 1, (ds, meas)
    return r.iloc[0]


items = [("Cortex, AF3 labels (4 vs 4)", pick("brain cortex", "brain AF3 labels (destab10)"), True),
         ("Hippocampus, AF3 labels (4 vs 4)", pick("brain hippo", "brain AF3 labels (destab10)"), True),
         ("i2SysBio, predicted (4 vs 5)", pick("Alejandro", "Alejandro predicted (frozen model, pre-specified "
                                                "primary), stratified by pool"), True),
         ("   AF3 label where known", pick("Alejandro", "Alejandro, AF3 label where known (B5 sensitivity), "
                                               "stratified by pool"), False)]
for key, lab in [("S1: partner folded in brain", "   partner folded in brain"),
                 ("S2: Alejandro-only rows (hold-out population)", "   i2SysBio-only structures"),
                 ("NPE", "   NPE only"), ("IPM", "   IPM only"), ("NPC", "   NPC only")]:
    items.append((lab, pick("Alejandro", f"subset {key}, stratified by pool"), False))
fig, ax = plt.subplots(figsize=(6.6, 3.6))
yy = np.arange(len(items))[::-1]
for y, (lab, r, main) in zip(yy, items):
    c = INK if main else INK2
    ax.plot([0, r.old_minus_young_pp], [y, y], color=c, lw=1.2, alpha=0.5)
    ax.plot(r.old_minus_young_pp, y, "o", ms=8 if main else 6, color=c, mec=SURF, mew=1.5, zorder=3)
    ax.text(1.12, y, f"p = {r.perm_p:.2f}", va="center", fontsize=7.5, color=INK if r.perm_p < 0.05 else MUTED)
ax.axvline(0, color=AXIS, lw=1)
ax.set_yticks(yy, [i[0] for i in items])
ax.set_xlim(-1.4, 1.1)
ax.set_xlabel("Old − young destabilised share (percentage points)")
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.text(1.0, 1.02, "old higher →", transform=ax.transAxes, ha="right", fontsize=8, color=MUTED)
ax.text(0.0, 1.02, "← old lower", transform=ax.transAxes, ha="left", fontsize=8, color=MUTED)
ax.set_title("No age effect detectable at the animal level", pad=16)
fig.text(0.01, -0.06, "p = exact two-sided permutation of age labels over animals (brain 70 labelings per tissue; "
         "i2SysBio 60, stratified by sequencing pool).", fontsize=7, color=MUTED)
save(fig, "fig3_age_contrasts")
print("wrote", sorted(p.name for p in OUT.iterdir()))
