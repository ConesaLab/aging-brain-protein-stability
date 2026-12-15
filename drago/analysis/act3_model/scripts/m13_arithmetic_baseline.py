#!/usr/bin/env python3
"""m13 (2026-11-09): arithmetic baseline for the Act 3 label. Diagnostic, not a model candidate.
The label is dpLDDT = mean pLDDT(novel) - mean pLDDT(partner). If kept residues keep the partner's pLDDT and every new
residue gets a constant c, then
    pred_novel = ((aa_len - novel_aa) * p_kept_plddt + novel_aa * c) / aa_len,   pred_d = pred_novel - p_mean_plddt.
pred_d uses only features m11 already gives the models (no fitting, no novel AF3 output). If ranking by -pred_d gets
close to m4_hgb, the classifier mostly reproduces the label arithmetic. c is a fixed grid (T3b: novel-only residues
median 41-45), reported in full, not tuned. Same rows as m11 (out/dataset.tsv.gz), same oof file for comparison."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m_model_config import BASE, LABEL

ap = argparse.ArgumentParser()
ap.add_argument("--outdir", default=str(BASE / "out"))
ap.add_argument("--grid", default="30,35,40,43,45,50,55,60")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--seed", type=int, default=20261109)
a = ap.parse_args()
out = Path(a.outdir)
L = []


def say(*x):
    s = " ".join(str(v) for v in x); L.append(s); print(s, flush=True)


d = pd.read_csv(out / "dataset.tsv.gz", sep="\t", index_col="struct_id")
o = pd.read_csv(out / "oof_predictions.tsv", sep="\t", index_col="struct_id")
assert o.index.equals(d.index)
y = d[LABEL].to_numpy(int)
assert ((d.d_plddt <= -10).astype(int).to_numpy() == y).all()
aa_len = np.round(10 ** d.log_aa_len.to_numpy())
nov = d.novel_aa.to_numpy(float)
assert (nov <= aa_len + 0.5).all()
kept_n = aa_len - nov
pk = d.p_kept_plddt.fillna(d.p_mean_plddt).to_numpy(float)   # 0.02% rows keep nothing
pm = d.p_mean_plddt.to_numpy(float)
say(f"m13 arithmetic baseline: rows {len(d):,}, positives {y.sum():,} ({y.mean():.4f}); p_kept_plddt NaN filled "
    f"{int(d.p_kept_plddt.isna().sum())}")

grp = d.group.to_numpy()
ug, gi = np.unique(grp, return_inverse=True)
rng = np.random.default_rng(a.seed)
# group -> row index lists once (fast bootstrap)
idx_by_g = pd.Series(np.arange(len(d))).groupby(gi).apply(np.array).to_list()
B = [np.concatenate([idx_by_g[g] for g in rng.choice(len(ug), len(ug))]) for _ in range(a.boot)]


def metr(score, yy=y):
    return roc_auc_score(yy, score), average_precision_score(yy, score)


def ci(score):
    v = np.array([metr(score[b], y[b]) for b in B])
    return np.percentile(v, [2.5, 97.5], axis=0)


rows = []
for c in [float(x) for x in a.grid.split(",")]:
    pred_d = (kept_n * pk + nov * c) / aa_len - pm
    au, ap_ = metr(-pred_d)
    rows.append(dict(score=f"arith_c{c:g}", auroc=au, auprc=ap_,
                     spearman_d=spearmanr(pred_d, d.d_plddt).correlation,
                     pred_pos_rate=(pred_d <= -10).mean()))
ref = {"m2_two_feature": "p_m2_two_feature", "m3_logistic": "p_m3_logistic", "m4_hgb": "p_m4_hgb"}
for k, col in ref.items():
    if col in o:
        au, ap_ = metr(o[col].to_numpy(float))
        rows.append(dict(score=k, auroc=au, auprc=ap_, spearman_d=np.nan, pred_pos_rate=np.nan))
R = pd.DataFrame(rows).set_index("score")
best = R.filter(like="arith", axis=0).auprc.idxmax()
c_best = float(best.split("_c")[1])
pred_best = (kept_n * pk + nov * c_best) / aa_len - pm
lo, hi = ci(-pred_best)
R["auprc_lo"] = np.nan; R["auprc_hi"] = np.nan; R["auroc_lo"] = np.nan; R["auroc_hi"] = np.nan
R.loc[best, ["auroc_lo", "auprc_lo"]] = lo; R.loc[best, ["auroc_hi", "auprc_hi"]] = hi
if "p_m4_hgb" in o:
    l4, h4 = ci(o.p_m4_hgb.to_numpy(float))
    R.loc["m4_hgb", ["auroc_lo", "auprc_lo"]] = l4; R.loc["m4_hgb", ["auroc_hi", "auprc_hi"]] = h4
    dd = np.array([average_precision_score(y[b], o.p_m4_hgb.to_numpy()[b]) - average_precision_score(y[b], -pred_best[b])
                   for b in B])
say("\nall rows (arith = no fitting; grid reported in full; CI by homology-group bootstrap for the best c and m4_hgb):")
say(R.round(4).to_string())
if "p_m4_hgb" in o:
    say(f"\nm4_hgb - {best} AUPRC: {np.mean(dd):+.4f} [{np.percentile(dd, 2.5):+.4f}, {np.percentile(dd, 97.5):+.4f}]")

pc = []
for cat, ix in d.groupby("category").indices.items():
    r = dict(category=cat, n=len(ix), pos=int(y[ix].sum()))
    r["arith_auroc"], r["arith_auprc"] = metr(-pred_best[ix], y[ix])
    if "p_m4_hgb" in o:
        r["hgb_auroc"], r["hgb_auprc"] = metr(o.p_m4_hgb.to_numpy()[ix], y[ix])
    pc.append(r)
say(f"\nper category ({best}):")
say(pd.DataFrame(pc).set_index("category").round(4).to_string())

# where does the model add over the arithmetic? residual of the label after the arithmetic, vs novel-only share
res = d.d_plddt.to_numpy() - pred_best
share = nov / aa_len
bins = pd.cut(share, [-0.001, 0, 0.1, 0.3, 0.6, 1.0])
t = pd.DataFrame(dict(bin=bins, res=res, y=y, s_ar=-pred_best,
                      s_hgb=o.p_m4_hgb.to_numpy() if "p_m4_hgb" in o else np.nan))


def per_bin(g):
    out_ = dict(n=len(g), pos=int(g.y.sum()), resid_median=g.res.median(), resid_iqr=g.res.quantile(.75) - g.res.quantile(.25))
    if 0 < g.y.sum() < len(g):
        out_["arith_auprc"] = average_precision_score(g.y, g.s_ar)
        out_["hgb_auprc"] = average_precision_score(g.y, g.s_hgb)
    return pd.Series(out_)


say(f"\nby novel-only share of the novel protein (residual = dpLDDT - {best} prediction):")
say(t.groupby("bin", observed=True).apply(per_bin).round(4).to_string())
R.to_csv(out / "arith_baseline.tsv", sep="\t")
pd.DataFrame(dict(struct_id=d.index, pred_d=pred_best, resid=res)).to_csv(out / "arith_pred.tsv.gz", sep="\t", index=False)
(out / "summary_m13.txt").write_text("\n".join(L) + "\n")
