#!/usr/bin/env python3
"""m15: ESM ablation verdict (proposal ~/docs/act3_esm_ablation_proposal_2026-11-09.md, approved 2026-11-10).

Reads m11 outputs of the three feature sets (out_abl/{v1,v1_esm,core_esm}) and
  1. regression: the v1 rerun must reproduce the frozen v1 out-of-fold predictions (out/oof_predictions.tsv) exactly;
  2. paired homology-group bootstrap (same resampled groups for both models) of AUPRC / AUROC differences, overall,
     per category and for rows with a windowed (> 1,022 aa) novel or partner sequence;
  3. the pre-specified rule: adopt ESM only if v1_esm (chosen model) beats v1 (chosen model) by >= 0.01 AUPRC with
     the 95% bootstrap CI of the difference above 0. Otherwise freeze v1.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m_model_config import BASE, LABEL

ap = argparse.ArgumentParser()
ap.add_argument("--abl", default=str(BASE / "out_abl"))
ap.add_argument("--frozen", default=str(BASE / "out"))
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=20261110)
ap.add_argument("--min_gain", type=float, default=0.01)
a = ap.parse_args()
abl = Path(a.abl)
L = []


def say(*x):
    s = " ".join(str(v) for v in x); L.append(s); print(s, flush=True)


SETS = ["v1", "v1_esm", "core_esm"]
oof = {k: pd.read_csv(abl / k / "oof_predictions.tsv", sep="\t", index_col="struct_id") for k in SETS}
met = {k: pd.read_csv(abl / k / "metrics.tsv", sep="\t", index_col="model") for k in SETS}
d = pd.read_csv(abl.parent / "out/dataset.tsv.gz", sep="\t", index_col="struct_id", low_memory=False)
for k in SETS:
    if not oof[k].index.equals(d.index):
        sys.exit(f"{k}: row order differs from the v1 dataset")

# 1. regression vs frozen v1
fz = pd.read_csv(Path(a.frozen) / "oof_predictions.tsv", sep="\t", index_col="struct_id")
pc = [c for c in fz.columns if c.startswith("p_") and c != "p_chosen"]
dmax = max(float(np.abs(fz.loc[d.index, c].to_numpy() - oof["v1"][c].to_numpy()).max()) for c in pc)
say(f"m15 ESM ablation. Regression: v1 rerun vs frozen v1 out-of-fold predictions, max |diff| over {len(pc)} models "
    f"= {dmax:.3g}")
if dmax > 1e-9:
    sys.exit("REGRESSION FAILED: the v1 rerun does not reproduce frozen v1; ablation not interpretable")
say("regression PASSED (v1 reproduced exactly)")

y = d[LABEL].to_numpy(int)
g = pd.factorize(d["group"])[0]
cat = d["category"].to_numpy()
longw = (((10 ** d["log_aa_len"]).round() > 1022) | ((10 ** d["log_partner_len"]).round() > 1022)).to_numpy()
chosen = {k: oof[k]["chosen_model"].iloc[0] for k in SETS}
say("chosen model (one-SE rule inside each run): " + ", ".join(f"{k} {v}" for k, v in chosen.items()))
for k in SETS:
    m = met[k].loc[chosen[k]]
    say(f"  {k:9s} {chosen[k]}: AUPRC {m.auprc:.4f} [{m.auprc_lo:.4f}, {m.auprc_hi:.4f}]  AUROC {m.auroc:.4f}  "
        f"Brier {m.brier:.4f}")

P = {("v1", "chosen"): oof["v1"]["p_chosen"], ("v1_esm", "chosen"): oof["v1_esm"]["p_chosen"],
     ("core_esm", "chosen"): oof["core_esm"]["p_chosen"]}
for k in SETS:
    for nm in ("m3_logistic", "m4_hgb"):
        P[(k, nm)] = oof[k][f"p_{nm}"]
P = {k: v.to_numpy() for k, v in P.items()}
COMP = [("v1_esm", "v1", "chosen"), ("v1_esm", "v1", "m4_hgb"), ("v1_esm", "v1", "m3_logistic"),
        ("core_esm", "v1", "chosen"), ("core_esm", "v1", "m4_hgb")]
STRATA = {"all": np.ones(len(y), bool), "IPM": cat == "IPM", "NPE": cat == "NPE", "NPC": cat == "NPC",
          "windowed_gt1022": longw, "not_windowed": ~longw}

rng = np.random.default_rng(a.seed)
ug = np.unique(g)
rows_of = [np.flatnonzero(g == gg) for gg in ug]
acc = {(c, s, m): [] for c in COMP for s in STRATA for m in ("auprc", "auroc")}
for b in range(a.boot):
    idx = np.concatenate([rows_of[i] for i in rng.integers(0, len(ug), len(ug))])
    for s, mask in STRATA.items():
        sel = idx[mask[idx]]
        if y[sel].min() == y[sel].max():
            continue
        for c in COMP:
            new, base, nm = c
            acc[(c, s, "auprc")].append(average_precision_score(y[sel], P[(new, nm)][sel]) -
                                        average_precision_score(y[sel], P[(base, nm)][sel]))
            acc[(c, s, "auroc")].append(roc_auc_score(y[sel], P[(new, nm)][sel]) - roc_auc_score(y[sel], P[(base, nm)][sel]))
res = []
for c in COMP:
    new, base, nm = c
    for s, mask in STRATA.items():
        r = dict(comparison=f"{new} - {base}", model=nm, stratum=s, n=int(mask.sum()), pos=int(y[mask].sum()))
        for m, f in (("auprc", average_precision_score), ("auroc", roc_auc_score)):
            v = np.array(acc[(c, s, m)])
            r[f"{m}_base"] = f(y[mask], P[(base, nm)][mask]); r[f"{m}_new"] = f(y[mask], P[(new, nm)][mask])
            r[f"d_{m}"] = r[f"{m}_new"] - r[f"{m}_base"]
            r[f"d_{m}_lo"], r[f"d_{m}_hi"] = np.percentile(v, 2.5), np.percentile(v, 97.5)
        res.append(r)
res = pd.DataFrame(res)
res.to_csv(abl / "esm_compare.tsv", sep="\t", index=False)
say(f"\npaired homology-group bootstrap ({a.boot} resamples of {len(ug):,} groups; same resample for both models):")
say(res[["comparison", "model", "stratum", "n", "pos", "auprc_base", "auprc_new", "d_auprc", "d_auprc_lo", "d_auprc_hi",
         "d_auroc", "d_auroc_lo", "d_auroc_hi"]].round(4).to_string(index=False))

# ESM group inside v1_esm
ab = pd.read_csv(abl / "v1_esm" / "ablation.tsv", sep="\t")
ig = pd.read_csv(abl / "v1_esm" / "importance_groups.tsv", sep="\t")
say("\nv1_esm drop-group ablation (AUPRC drop when the group is removed, per-fold params fixed):")
say(ab.pivot(index="dropped_group", columns="model", values="d_auprc").round(4).to_string())
say("\nv1_esm permutation importance by group (AP drop):")
say(ig.pivot(index="group", columns="model", values="mean").round(4).to_string())

# 3. decision
r = res[(res.comparison == "v1_esm - v1") & (res.model == "chosen") & (res.stratum == "all")].iloc[0]
adopt = r.d_auprc >= a.min_gain and r.d_auprc_lo > 0
say(f"\nDECISION RULE (pre-specified): adopt ESM iff dAUPRC(v1_esm - v1, chosen) >= {a.min_gain} and CI low > 0.")
say(f"  dAUPRC = {r.d_auprc:+.4f} [{r.d_auprc_lo:+.4f}, {r.d_auprc_hi:+.4f}] -> "
    + ("ADOPT ESM (v1_esm becomes the model to freeze)" if adopt else "DO NOT ADOPT: freeze v1, report ESM as a negative ablation"))
c = res[(res.comparison == "core_esm - v1") & (res.model == "chosen") & (res.stratum == "all")].iloc[0]
say(f"  core_esm (category + size + ESM, no relation / partner AF3) vs v1: AUPRC {c.auprc_new:.4f} vs {c.auprc_base:.4f} "
    f"(d {c.d_auprc:+.4f} [{c.d_auprc_lo:+.4f}, {c.d_auprc_hi:+.4f}]); reported either way")
(abl / "summary_m15.txt").write_text("\n".join(L) + "\n")
