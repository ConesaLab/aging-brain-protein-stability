#!/usr/bin/env python3
"""m23: numbers corrected by the audit of 2026-11-17 (~/docs/audit_2026-11-17.txt, items B1, B4, B5).

B1  Single-model CV performance. m11 headline metrics average the out-of-fold predictions of 5 repeats (= a 5-model
    ensemble). The frozen model is one model, so its CV reference is the per-repeat metric (mean over repeats).
    Also per repeat: the ESM gain (v1 vs v1_esm, identical splits), the gap to the m13 arithmetic baseline, and the
    m12 burden gate.
B4  Age contrasts tested at the ANIMAL level: exact permutation of the age labels over samples (brain 70 labelings per
    tissue; Alejandro 126 unstratified and 60 stratified by sequencing pool = the primary Alejandro test from now on).
    Homology-group bootstrap CIs (m12/m19) are structure-level uncertainty only.
B5  Alejandro burden with the AF3 label used where it is known (ale_app rows that are brain T3 training rows; the
    frozen model's P is in-sample there). Sensitivity next to the pre-specified primary.
Reads only existing outputs + out_fix/v1_esm (m11 rerun with per-repeat outputs, job of 2026-11-17). No refit.
"""
import gzip
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

B = Path("/lustre/home/i2sysbio/iheslenji/analysis/act3_model")
H = Path("/lustre/home/i2sysbio/iheslenji")
OUT = B / "out_fix"
L = []


def say(*x):
    s = " ".join(str(v) for v in x); L.append(s); print(s, flush=True)


def lin_ccc(a, b):
    return 2 * np.cov(a, b, bias=True)[0, 1] / (a.var() + b.var() + (a.mean() - b.mean()) ** 2)


def perm_p(values, is_old, strata=None):
    """Exact two-sided permutation p for mean(old) - mean(young); strata: mean of within-stratum differences."""
    values, is_old = np.asarray(values, float), np.asarray(is_old, bool)
    strata = np.zeros(len(values), int) if strata is None else pd.factorize(np.asarray(strata))[0]

    def stat(lab):
        ds = [values[(strata == s) & lab].mean() - values[(strata == s) & ~lab].mean() for s in np.unique(strata)]
        return float(np.mean(ds))

    per = []
    for s in np.unique(strata):
        ix = np.flatnonzero(strata == s)
        per.append([set(c) for c in itertools.combinations(ix, int(is_old[ix].sum()))])
    null = []
    for combo in itertools.product(*per):
        sel = set().union(*combo)
        null.append(stat(np.array([i in sel for i in range(len(values))])))
    obs = stat(is_old)
    null = np.array(null)
    return obs, float(np.mean(np.abs(null) >= abs(obs) - 1e-12)), len(null)


say("m23 audit fixes (2026-11-17): B1 single-model CV, B4 animal-level age tests, B5 Alejandro known labels")

# ------------------------------------------------------------------ B1
say("\n=== B1. CV performance of ONE model (per-repeat metrics, mean ± SD over 5 repeats) vs the repeat-mean "
    "ensemble that m11 reported ===")
runs = {"v1 (out/)": B / "out", "v1 (out_abl/v1)": B / "out_abl/v1", "v1_esm (FROZEN model's feature set)":
        B / "out_abl/v1_esm", "core_esm": B / "out_abl/core_esm", "W3 secondary (out_w3)": B / "out_w3",
        "W3 secondary incl. single-seq (out_w3_ss)": B / "out_w3_ss"}
rows = []
for name, d in runs.items():
    rep = pd.read_csv(d / "metrics_repeats.tsv", sep="\t")
    ens = pd.read_csv(d / "metrics.tsv", sep="\t", index_col="model")
    for m in ("m2_two_feature", "m3_logistic", "m4_hgb"):
        r = rep[rep.model == m]
        rows.append(dict(run=name, model=m, auprc_single=r.auprc.mean(), auprc_sd=r.auprc.std(),
                         auprc_min=r.auprc.min(), auprc_max=r.auprc.max(), auroc_single=r.auroc.mean(),
                         auprc_ensemble=ens.loc[m, "auprc"], auroc_ensemble=ens.loc[m, "auroc"]))
t = pd.DataFrame(rows)
t.to_csv(OUT / "b1_single_vs_ensemble.tsv", sep="\t", index=False)
say(t.round(4).to_string(index=False))

fx = B / "out_fix/v1_esm"
rc = pd.read_csv(fx / "metrics_repeats_by_category.tsv", sep="\t")
agg = rc.groupby(["model", "level"]).agg(auprc=("auprc", "mean"), sd=("auprc", "std"), lo=("auprc_lo", "mean"),
                                         hi=("auprc_hi", "mean"), auroc=("auroc", "mean"), n=("n", "first"),
                                         pos=("pos", "first")).reset_index()
agg.to_csv(OUT / "b1_single_model_by_category.tsv", sep="\t", index=False)
say("\nv1_esm single model by category (out_fix/v1_esm; CI = mean over repeats of group-bootstrap percentiles):")
say(agg[agg.model.isin(["m2_two_feature", "m3_logistic", "m4_hgb"])].round(4).to_string(index=False))

# regression: out_fix/v1_esm must reproduce out_abl/v1_esm for the primary label
a_old = pd.read_csv(B / "out_abl/v1_esm/metrics_repeats.tsv", sep="\t")
a_new = pd.read_csv(fx / "metrics_repeats.tsv", sep="\t")
mx = np.abs(a_old[["auroc", "auprc", "brier"]].to_numpy() - a_new[["auroc", "auprc", "brier"]].to_numpy()).max()
say(f"\nregression: out_fix/v1_esm vs out_abl/v1_esm per-repeat metrics (destab10) max |diff| {mx:.2e}")
assert mx < 1e-9, "rerun does not reproduce the frozen CV run"

say("\nESM gain per repeat (v1 vs v1_esm, same splits; m4_hgb AUPRC):")
v1r = pd.read_csv(B / "out_abl/v1/metrics_repeats.tsv", sep="\t").query("model == 'm4_hgb'").set_index("repeat")
v2r = a_old.query("model == 'm4_hgb'").set_index("repeat")
dd = v2r.auprc - v1r.auprc
say("  per repeat " + " ".join(f"{x:+.4f}" for x in dd) + f" | mean {dd.mean():+.4f} SD {dd.std():.4f} "
    f"min {dd.min():+.4f} (pre-set rule >= 0.01: mean {'MET' if dd.mean() >= 0.01 else 'NOT met'}; "
    f"{(dd >= 0.01).sum()}/5 repeats >= 0.01, {(dd > 0).sum()}/5 > 0)")

say("\nm4_hgb vs m13 arithmetic baseline (c = 30, no fitting), per repeat, v1_esm single model:")
ds = pd.read_csv(B / "out/dataset.tsv.gz", sep="\t", usecols=["struct_id", "destab10", "group", "category"]).set_index("struct_id")
ar = pd.read_csv(B / "out/arith_pred.tsv.gz", sep="\t").set_index("struct_id").reindex(ds.index)
y = ds.destab10.to_numpy(int)
ap_ar = average_precision_score(y, -ar.pred_d.to_numpy())
obr = pd.read_csv(fx / "oof_by_repeat.tsv.gz", sep="\t")
gaps = []
for r, grp in obr.groupby("repeat"):
    p = grp.set_index("struct_id").reindex(ds.index).p_m4_hgb.to_numpy()
    gaps.append(average_precision_score(y, p) - ap_ar)
say(f"  arithmetic AUPRC {ap_ar:.4f}; HGB - arith per repeat " + " ".join(f"{x:+.4f}" for x in gaps)
    + f" | mean {np.mean(gaps):+.4f}")

say("\nm12 burden gate per repeat (single model; per-sample share of paired novel reads predicted destabilised):")
C = pd.read_csv(B / "out_abl/v1_esm/counts_by_sample.tsv.gz", sep="\t", index_col=0).reindex(ds.index)
Cm = C.to_numpy(float)
meta = pd.DataFrame([dict(col=c, tissue=c.split("_")[1], age=c.split("_")[2]) for c in C.columns]).set_index("col")
b_af3 = (Cm * y[:, None]).sum(0) / Cm.sum(0)
gate = []
for r, grp in obr.groupby("repeat"):
    p = grp.set_index("struct_id").reindex(ds.index).p_m4_hgb.to_numpy()
    bp = (Cm * p[:, None]).sum(0) / Cm.sum(0)
    row = dict(repeat=r, ccc=lin_ccc(bp, b_af3), r=np.corrcoef(bp, b_af3)[0, 1], bias_pp=100 * (bp - b_af3).mean())
    for tis in ("cortex", "hippo"):
        o = meta[(meta.tissue == tis) & (meta.age == "old")].index
        yg = meta[(meta.tissue == tis) & (meta.age == "young")].index
        s = pd.Series(bp, index=C.columns)
        row[f"{tis}_old_minus_young_pp"] = 100 * (s[o].mean() - s[yg].mean())
    gate.append(row)
gate = pd.DataFrame(gate)
gate.to_csv(OUT / "b1_burden_gate_per_repeat.tsv", sep="\t", index=False)
say(gate.round(4).to_string(index=False))
say(f"  CCC per repeat min {gate.ccc.min():.3f} (gate 0.8: {'PASSED in every repeat' if (gate.ccc >= 0.8).all() else 'FAILED in some repeat'})")

# ------------------------------------------------------------------ B4
say("\n=== B4. Age contrasts at the animal level (exact permutation of age labels over samples) ===")
age_rows = []
bc = pd.read_csv(B / "out_abl/v1_esm/burden_check.tsv", sep="\t", index_col=0)
for tis in ("cortex", "hippo"):
    x = bc[bc.tissue == tis]
    for col, lab in (("burden_af3", "brain AF3 labels (destab10)"), ("burden_pred", "brain predicted (CV ensemble)")):
        obs, p, nperm = perm_p(x[col], x.age == "old")
        age_rows.append(dict(dataset=f"brain {tis}", measure=lab, old_minus_young_pp=100 * obs, perm_p=p,
                             n_labelings=nperm, design="4 old vs 4 young"))
w3 = pd.read_csv(B / "out_w3/burden_check.tsv", sep="\t", index_col=0)
for tis in ("cortex", "hippo"):
    x = w3[w3.tissue == tis]
    obs, p, nperm = perm_p(x["burden_af3"], x.age == "old")
    age_rows.append(dict(dataset=f"brain {tis}", measure="W3 not-well-folded share (AF3)", old_minus_young_pp=100 * obs,
                         perm_p=p, n_labelings=nperm, design="4 old vs 4 young"))

ale = pd.read_csv(B / "out_ale/ale_app_burden/per_sample.tsv", sep="\t")
col = "primary: all paired novel"
# B5 known-label burden
el = pd.read_csv(H / "alejandro_protein/eligible_set.tsv", sep="\t", usecols=["struct_id", "brain_struct_id"])
el["struct_id"] = "ALE_" + el.struct_id
t3 = pd.read_csv(H / "analysis/t3_paired_w12/out/pairs.tsv", sep="\t", usecols=["struct_id", "destab10", "single_seq"])
lab = t3[~t3.single_seq].set_index("struct_id").destab10.astype(float)
pr = pd.read_csv(B / "out_ale/ale_app_burden/predictions.tsv.gz", sep="\t").set_index("struct_id")
cnt = pd.read_csv(B / "out_ale/ale_app_burden/counts_by_sample.tsv.gz", sep="\t", index_col=0).reindex(pr.index)
bmap = el.set_index("struct_id").brain_struct_id.reindex(pr.index)
known = bmap.isin(lab.index).to_numpy()
p_known = pr.p.to_numpy().copy()
p_known[known] = lab.reindex(bmap[known]).to_numpy()
Ca = cnt.to_numpy(float)
say(f"\nB5: ale_app rows that are brain T3 training rows: {known.sum():,} of {len(pr):,} "
    f"({Ca[known].sum() / Ca.sum():.3f} of reads); their frozen-model P is in-sample, AF3 label used instead below")
b_prim = (Ca * pr.p.to_numpy()[:, None]).sum(0) / Ca.sum(0)
b_known = (Ca * p_known[:, None]).sum(0) / Ca.sum(0)
ps = pd.DataFrame(dict(sample=cnt.columns, primary=b_prim, known_labels=b_known))
chk = np.abs(ps.set_index("sample").primary - ale.set_index("sample_id")[col].reindex(ps["sample"]).to_numpy()).max()
say(f"  check: recomputed primary burden vs m19 per_sample.tsv max |diff| {chk:.2e}")
assert chk < 1e-5
ps["age"] = np.where(ps["sample"].str.contains("_old_"), "old", "young")
ps["pool"] = ale.set_index("sample_id").pool.reindex(ps["sample"]).to_numpy()
ps.to_csv(OUT / "b5_alejandro_per_sample.tsv", sep="\t", index=False)
for meas, lab_txt in (("primary", "Alejandro predicted (frozen model, pre-specified primary)"),
                      ("known_labels", "Alejandro, AF3 label where known (B5 sensitivity)")):
    obs, p, nperm = perm_p(ps[meas], ps.age == "old")
    age_rows.append(dict(dataset="Alejandro", measure=lab_txt + ", unstratified", old_minus_young_pp=100 * obs,
                         perm_p=p, n_labelings=nperm, design="4 old vs 5 young"))
    obs, p, nperm = perm_p(ps[meas], ps.age == "old", ps.pool)
    age_rows.append(dict(dataset="Alejandro", measure=lab_txt + ", stratified by pool", old_minus_young_pp=100 * obs,
                         perm_p=p, n_labelings=nperm, design="pool1 2v3, pool2 2v2"))
for c in ale.columns:
    if c in ("sample_id", "age_group", "pool", "reads_paired_novel", col):
        continue
    for strat in (False, True):
        obs, p, nperm = perm_p(ale[c], ale.age_group == "old", ale.pool if strat else None)
        age_rows.append(dict(dataset="Alejandro", measure=f"subset {c}, " + ("stratified by pool" if strat else "unstratified"),
                             old_minus_young_pp=100 * obs, perm_p=p, n_labelings=nperm,
                             design="pool1 2v3, pool2 2v2" if strat else "4 old vs 5 young"))
say(f"  mean burden: primary {100 * b_prim.mean():.2f}%, known labels {100 * b_known.mean():.2f}%")
ag = pd.DataFrame(age_rows)
ag.to_csv(OUT / "b4_age_animal_level.tsv", sep="\t", index=False)
say("\nAge contrasts, animal-level exact permutation p (two-sided):")
say(ag.round(4).to_string(index=False))
say("Note: the homology-group bootstrap CIs in summary_m12/m19 and the 2026-11-11 fig3 are structure-level uncertainty "
    "and must not be read as tests of age. Alejandro primary test from now on: stratified by pool.")

(OUT / "summary_audit_fixes.txt").write_text("\n".join(L) + "\n")
