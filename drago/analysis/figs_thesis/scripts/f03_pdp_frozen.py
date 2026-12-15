#!/usr/bin/env python3
"""Partial dependence of the FROZEN Act 3 model (act3_model_v1_esm.joblib), fixed version of m11's pdp_top6.png.

Why: m11 drew PDPs with sklearn partial_dependence on an all-row refit. For p_lost_plddt (NaN for the 1,291 pairs that
lose no partner residue) the percentile grid came out empty, so the most important feature showed a blank panel.

Here, per feature: grid = 30 points between the 2nd and 98th percentile of the NON-missing values; for each grid value
the feature is set to that value in all 17,601 rows, and the mean CALIBRATED probability is taken
(isotonic.predict(model.predict_proba(X)[:, 1]), the frozen model's own usage). Features with missing values get an
extra point: everyone set to missing. Calibrated probability is used because the HGB was fitted with
class_weight='balanced', so its raw probabilities are inflated. Display only; nothing is refitted.
"""
import hashlib
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

H = Path.home()
B = H / "analysis/act3_model"
OUT = H / "analysis/figs_thesis/figs_2026-12-14"  # 2026-12-14: "=" in labels (v1 = f03_pdp_frozen.v1_2026-12-14.py)
FROZEN = B / "frozen/act3_model_v1_esm.joblib"
MD5 = "7df5442bdad9ffe68b4c745985eced45"

GRAY, INK, INK2, MUTED, GRID, AXIS, SURF = "#898781", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE = "#2a78d6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False,
                     "axes.titlelocation": "left"})
NAMES = {"p_lost_plddt": ("Partner pLDDT of the residues lost", "missing =\nnothing lost"),
         "novel_aa": ("Novel residues (aa)", None),
         "p_kept_plddt": ("Partner pLDDT of the residues kept", "missing"),
         "p_ptm": ("Partner pTM", "missing"),
         "esm_pc02": ("ESM-2 embedding, principal component 2", "missing"),
         "p_mean_plddt": ("Partner mean pLDDT", "missing"),
         "ident_aligned": ("Identical aligned residues", "missing"),
         "log_aa_len": ("log10 length (aa)", "missing")}

h = hashlib.md5(FROZEN.read_bytes()).hexdigest()
assert h == MD5, h
bundle = joblib.load(FROZEN)
model, iso, feats = bundle["model"], bundle["isotonic"], bundle["features"]

d = pd.read_csv(B / "out/dataset.tsv.gz", sep="\t", index_col="struct_id", low_memory=False)
e = pd.read_csv(B / "out_esm/esm_features.tsv.gz", sep="\t", index_col="struct_id", low_memory=False)
assert e.index.equals(d.index)
d = d.join(e)
X = d[feats].to_numpy(float)
y = d["destab10"].astype(str).isin(["True", "1", "1.0"]).to_numpy()
assert len(X) == 17_601 and y.sum() == 2_441, (len(X), y.sum())


def predict(Xm):
    return iso.predict(model.predict_proba(Xm)[:, 1])


base = predict(X)
LOG = [f"frozen model md5 {h}; rows {len(X):,}; positives {y.sum():,}; in-sample mean P {base.mean():.4f} vs prevalence {y.mean():.4f}"]

imp = pd.read_csv(B / "out_abl/v1_esm/importance_features.tsv", sep="\t")
top = imp[imp.model == "m4_hgb"].sort_values("mean", ascending=False).feature.head(6).tolist()
assert top[0] == "p_lost_plddt", top
LOG.append(f"top 6 (permutation importance, v1_esm CV): {top}")

fig, axs = plt.subplots(2, 3, figsize=(10.6, 6.4), sharey=True)
ymax = 0
res = {}
for f in top:
    j = feats.index(f)
    col = X[:, j]
    ok = ~np.isnan(col)
    grid = np.unique(np.percentile(col[ok], np.linspace(2, 98, 30)))
    pd_vals = []
    for v in grid:
        Xm = X.copy()
        Xm[:, j] = v
        pd_vals.append(predict(Xm).mean())
    miss = None
    if (~ok).any():
        Xm = X.copy()
        Xm[:, j] = np.nan
        miss = predict(Xm).mean()
    res[f] = (grid, np.array(pd_vals), miss, int((~ok).sum()), col[ok])
    ymax = max(ymax, max(pd_vals), miss or 0)
    LOG.append(f"{f}: grid {grid[0]:.3g}..{grid[-1]:.3g}; mean P {min(pd_vals):.3f}..{max(pd_vals):.3f}"
               + (f"; all missing {miss:.3f} (n missing {(~ok).sum():,})" if miss is not None else "; no missing values"))

for k, (ax, f) in enumerate(zip(axs.flat, top)):
    grid, pv, miss, nmiss, vals = res[f]
    ax.axhline(y.mean(), color=AXIS, lw=1, ls="--", zorder=1)
    ax.plot(grid, pv, color=BLUE, lw=2, zorder=3, solid_capstyle="round")
    # rug: deciles of the observed (non-missing) values
    dec = np.percentile(vals, np.arange(10, 100, 10))
    for q in dec:
        ax.plot([q, q], [0, ymax * 0.035], color=INK2, lw=1, zorder=2)
    if miss is not None and nmiss >= 50:  # a handful of missing rows is not worth a point
        span = grid[-1] - grid[0]
        xm = grid[0] - 0.12 * span
        ax.plot(xm, miss, "o", ms=7, color=SURF, mec=BLUE, mew=2, zorder=4)
        lab = NAMES.get(f, (f, "missing"))[1] or "missing"
        ax.annotate(f"{lab}\n(n = {nmiss:,})", (xm, miss), xytext=(6, -26), textcoords="offset points", fontsize=7,
                    color=INK2)
        ax.set_xlim(grid[0] - 0.2 * span, grid[-1] + 0.04 * span)
    ax.set_xlabel(NAMES.get(f, (f,))[0])
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title(f"{'ABCDEF'[k]}  {f}")
    if k % 3 == 0:
        ax.set_ylabel("Mean predicted P(destabilised)")
ax0 = axs.flat[0]
ax0.set_ylim(0, ymax * 1.12)
ax0.text(0.98, y.mean() / (ymax * 1.12) + 0.02, f"prevalence = {y.mean():.3f}", transform=ax0.transAxes, ha="right",
         fontsize=7, color=MUTED)
fig.suptitle("Frozen classifier: partial dependence of the six most important features "
             "(calibrated probability; ticks = deciles of the data)", x=0.01, ha="left", fontsize=10, fontweight="bold",
             color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(OUT / "fig9_classifier_pdp.png", dpi=200, bbox_inches="tight")
fig.savefig(OUT / "fig9_classifier_pdp.pdf", bbox_inches="tight")
LOG.append("wrote fig9_classifier_pdp.png/.pdf")
(OUT / "f03_log.txt").write_text("\n".join(LOG) + "\n")
print("\n".join(LOG))
