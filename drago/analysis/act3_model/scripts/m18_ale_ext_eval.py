#!/usr/bin/env python3
"""m18: ONE-TIME evaluation of the frozen Act 3 model on the Alejandro external hold-out (ale_ext).
Spec written into ~/docs/act3_classifier_design_2026-10-15.md before the labels were read (2026-11-11).

--dry_run : synthetic labels (Bernoulli of the frozen model's P); ale_ext_pairs.tsv is NOT opened. Output out_ale/ale_ext_dryrun.
real run  : reads ~/af3/results/ale_ext_pairs.tsv once; refuses to run again if out_ale/ale_ext_eval/OPENED exists.
"""
import argparse
import datetime
import hashlib
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m_model_config import ALL_FEATURES, BASE, FEATURE_SET, LABEL, TWO_FEATURE, check_columns  # noqa: E402
import m11_cv  # noqa: E402

assert FEATURE_SET == "v1_esm"
HOME = Path.home()
MODEL_MD5 = "7df5442bdad9ffe68b4c745985eced45"
SEED = 20261111
NBOOT = 2000
C_ARITH = 30.0                     # m13 best c (grid edge), fixed
MODELS = ["m4_hgb_frozen", "m2_two_feature", "m1_frac_kept", "arith_c30", "m0_prior"]
ap = argparse.ArgumentParser()
ap.add_argument("--dry_run", action="store_true")
a = ap.parse_args()
OUT = BASE / "out_ale" / ("ale_ext_dryrun" if a.dry_run else "ale_ext_eval")
OUT.mkdir(parents=True, exist_ok=True)
if not a.dry_run and (OUT / "OPENED").exists():
    sys.exit(f"hold-out already evaluated ({(OUT / 'OPENED').read_text().strip()}); m18 runs once")
L = []


def say(*x):
    s = " ".join(str(v) for v in x); L.append(s); print(s, flush=True)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------- frozen model
mp = BASE / "frozen/act3_model_v1_esm.joblib"
if md5(mp) != MODEL_MD5:
    sys.exit("frozen model MD5 differs")
b = joblib.load(mp)
assert b["features"] == ALL_FEATURES and b["versions"]["sklearn"] == sklearn.__version__, "feature list / sklearn differ"
check_columns(ALL_FEATURES)

X = pd.read_csv(BASE / "out_ale/ale_ext/X.tsv.gz", sep="\t", index_col="struct_id", low_memory=False)
assert len(X) == 1500
X["stratum"] = X.len_bin.astype(str) + "|" + X.read_bin.astype(str)

# ---------------- baselines: fitted on brain training rows only
brain = pd.read_csv(BASE / "out/dataset.tsv.gz", sep="\t", index_col="struct_id", low_memory=False)
yb, gb = brain[LABEL].to_numpy(int), pd.factorize(brain["group"])[0]
base_fit = {}
for nm, cols in [("m2_two_feature", TWO_FEATURE), ("m1_frac_kept", ["frac_kept"])]:
    mdl, iso, _ = m11_cv.fit_calibrated("logit", [dict(C=1.0)], brain[cols].to_numpy(float), yb, gb, SEED)
    base_fit[nm] = (mdl, iso, cols)
prior_brain = float(yb.mean())


def predict_all(D):
    P = {"m4_hgb_frozen": b["isotonic"].predict(b["model"].predict_proba(D[ALL_FEATURES].to_numpy(float))[:, 1])}
    for nm, (mdl, iso, cols) in base_fit.items():
        P[nm] = iso.predict(m11_cv.score(mdl, D[cols].to_numpy(float)))
    aa = np.round(10 ** D.log_aa_len.to_numpy())
    nov = D.novel_aa.to_numpy(float)
    pk = D.p_kept_plddt.fillna(D.p_mean_plddt).to_numpy(float)
    P["arith_c30"] = -(((aa - nov) * pk + nov * C_ARITH) / aa - D.p_mean_plddt.to_numpy(float))   # score, not a P
    P["m0_prior"] = np.full(len(D), prior_brain)
    return P


P_all = predict_all(X)

# ---------------- labels
if a.dry_run:
    rng0 = np.random.default_rng(1)
    X["label"] = rng0.binomial(1, P_all["m4_hgb_frozen"])
    X["single_seq"] = 0
    say("DRY RUN: synthetic labels ~ Bernoulli(frozen P); ale_ext_pairs.tsv not opened")
else:
    (OUT / "OPENED").write_text(f"opened {datetime.datetime.now().isoformat(timespec='seconds')}\n")
    pr = pd.read_csv(HOME / "af3/results/ale_ext_pairs.tsv", sep="\t").set_index("struct_id")
    assert set(pr.index) == set(X.index), "hold-out rows != feature rows"
    pr = pr.loc[X.index]
    if (pr.partner_id.values != X.partner_id.values).any():
        sys.exit("partner_id differs between ale_ext_pairs and the feature matrix")
    if (pr.stratum.values != X.stratum.values).any():
        sys.exit("stratum differs")
    dp = (pr.partner_mean_plddt - X.p_mean_plddt).abs().max()
    say(f"partner pLDDT in ale_ext_pairs vs feature matrix: max |diff| {dp:.2e}")
    assert dp < 1e-3
    X["label"] = (pr.d_plddt <= -10).astype(int)
    X["d_plddt"] = pr.d_plddt
    X["single_seq"] = pr.single_seq.astype(int)
    X["brain_match_fold"] = pr.brain_match_fold.astype(str).isin(["True", "1"]).astype(int)

keep = X.single_seq.to_numpy() == 0
say(f"m18 [{'dry run' if a.dry_run else 'REAL'}]: rows {len(X):,}; single-sequence excluded {int((~keep).sum())}; "
    f"evaluated {int(keep.sum()):,}")
E = X[keep].copy()
P = {k: v[keep] for k, v in P_all.items()}
y = E.label.to_numpy(int)

# ---------------- weights to the d07 draw population
ALE = HOME / "alejandro_protein/alejandro_protein_2026-10-15/af_set_cds"
el = pd.read_csv(HOME / "alejandro_protein/eligible_set.tsv", sep="\t", dtype={"ref_struct_id": str})
st = pd.read_csv(ALE / "structures.tsv", sep="\t", usecols=["struct_id", "len_bin", "read_bin"]).set_index("struct_id")
el = el.join(st, on="struct_id")
fpm = set(el.struct_id[el.category_cds == "FPM"])
pool = el[el.category_cds.isin(["IPM", "NPE", "NPC"]) & el.ref_struct_id.notna() & ~el.brain_match_eligible
          & el.ref_struct_id.isin(fpm) & (el.aa_len <= 3072)].copy()
if len(pool) != 62238:
    sys.exit(f"pool {len(pool)} != 62,238 (d07)")
pool["cs"] = pool.category_cds + "|" + pool.len_bin.astype(str) + "|" + pool.read_bin.astype(str)
E["cs"] = E.category + "|" + E.stratum
Np, ne = pool.cs.value_counts(), E.cs.value_counts()
assert set(ne.index) <= set(Np.index)
w = (E.cs.map(Np) / E.cs.map(ne)).to_numpy(float)
say(f"weights: pool {len(pool):,} {pool.category_cds.value_counts().to_dict()}; strata {len(ne)}; "
    f"weighted prevalence {np.average(y, weights=w):.4f} vs unweighted {y.mean():.4f}")


def met(yy, pp, ww=None, is_prob=True):
    out = dict(n=len(yy), pos=int(yy.sum()), prior=float(np.average(yy, weights=ww)))
    if len(np.unique(yy)) < 2:
        return out
    out["auroc"] = roc_auc_score(yy, pp, sample_weight=ww)
    out["auprc"] = average_precision_score(yy, pp, sample_weight=ww)
    if is_prob:
        out["brier"] = brier_score_loss(yy, pp, sample_weight=ww)
        out["mean_p"] = float(np.average(pp, weights=ww))
        out["cal_in_large"] = out["mean_p"] - out["prior"]
        if ww is None:
            out["cal_intercept"], out["cal_slope"] = m11_cv.cal_slope(yy, pp)
    return out


rows = []
for nm in MODELS:
    ip = nm != "arith_c30"
    rows.append(dict(model=nm, subset="all_weighted", **met(y, P[nm], w, ip)))
    rows.append(dict(model=nm, subset="all_unweighted", **met(y, P[nm], None, ip)))
    for c in ("IPM", "NPE", "NPC"):
        s = (E.category == c).to_numpy()
        rows.append(dict(model=nm, subset=c, **met(y[s], P[nm][s], None, ip)))
M = pd.DataFrame(rows)

# ---------------- gene-cluster bootstrap
genes = E.gene_id.to_numpy()
ug, ginv = np.unique(genes, return_inverse=True)
members = [np.flatnonzero(ginv == k) for k in range(len(ug))]
rng = np.random.default_rng(SEED)
cats = E.category.to_numpy()
BS = {k: [] for k in ["w_auprc_hgb", "w_auroc_hgb", "w_calbias_hgb", "w_d_auprc_vs_m2", "w_d_auprc_vs_arith"]
      + [f"{c}_{m}" for c in ("IPM", "NPE", "NPC") for m in ("auprc_hgb", "auroc_hgb", "d_auprc_vs_m2")]}
for _ in range(NBOOT):
    idx = np.concatenate([members[k] for k in rng.integers(0, len(ug), len(ug))])
    yy, ww = y[idx], w[idx]
    if len(np.unique(yy)) < 2:
        continue
    ph, p2, pa = P["m4_hgb_frozen"][idx], P["m2_two_feature"][idx], P["arith_c30"][idx]
    ah = average_precision_score(yy, ph, sample_weight=ww)
    BS["w_auprc_hgb"].append(ah)
    BS["w_auroc_hgb"].append(roc_auc_score(yy, ph, sample_weight=ww))
    BS["w_calbias_hgb"].append(np.average(ph, weights=ww) - np.average(yy, weights=ww))
    BS["w_d_auprc_vs_m2"].append(ah - average_precision_score(yy, p2, sample_weight=ww))
    BS["w_d_auprc_vs_arith"].append(ah - average_precision_score(yy, pa, sample_weight=ww))
    for c in ("IPM", "NPE", "NPC"):
        s = cats[idx] == c
        if len(np.unique(yy[s])) < 2:
            continue
        a1 = average_precision_score(yy[s], ph[s])
        BS[f"{c}_auprc_hgb"].append(a1)
        BS[f"{c}_auroc_hgb"].append(roc_auc_score(yy[s], ph[s]))
        BS[f"{c}_d_auprc_vs_m2"].append(a1 - average_precision_score(yy[s], p2[s]))
CI = {k: (np.percentile(v, 2.5), np.percentile(v, 97.5), len(v)) for k, v in BS.items() if v}


def ci(k):
    lo, hi, n = CI.get(k, (np.nan, np.nan, 0))
    return f"[{lo:+.4f}, {hi:+.4f}]" if "d_" in k or "calbias" in k else f"[{lo:.4f}, {hi:.4f}]"


# ---------------- brain out-of-fold reference
oof = pd.read_csv(BASE / "out_abl/v1_esm/oof_predictions.tsv", sep="\t")
bref = {}
for c in ("all", "IPM", "NPE", "NPC"):
    o = oof if c == "all" else oof[oof.category == c]
    bref[c] = dict(prior=o.destab10.mean(), auroc=roc_auc_score(o.destab10, o.p_m4_hgb),
                   auprc=average_precision_score(o.destab10, o.p_m4_hgb),
                   auprc_m2=average_precision_score(o.destab10, o.p_m2_two_feature))

# ---------------- report
say(f"\nfrozen model md5 {MODEL_MD5} ok; sklearn {sklearn.__version__}; baselines fitted on {len(yb):,} brain rows")
say("\n1. Headline (frozen HGB; CI = gene-cluster bootstrap, {} reps)".format(NBOOT))
g = M.set_index(["model", "subset"])
r = g.loc[("m4_hgb_frozen", "all_weighted")]
say(f"   overall, reweighted to the Alejandro-only paired population: prevalence {r.prior:.4f}  AUROC {r.auroc:.4f} "
    f"{ci('w_auroc_hgb')}  AUPRC {r.auprc:.4f} {ci('w_auprc_hgb')}  Brier {r.brier:.4f}  mean P {r.mean_p:.4f} "
    f"(bias {r.cal_in_large:+.4f} {ci('w_calbias_hgb')})")
r = g.loc[("m4_hgb_frozen", "all_unweighted")]
say(f"   overall, unweighted (500 per category):  prevalence {r.prior:.4f}  AUROC {r.auroc:.4f}  AUPRC {r.auprc:.4f}  "
    f"mean P {r.mean_p:.4f}  cal slope {r.cal_slope:.3f}")
say(f"   brain OOF reference (all): prevalence {bref['all']['prior']:.4f}  AUROC {bref['all']['auroc']:.4f}  "
    f"AUPRC {bref['all']['auprc']:.4f}")
say("\n2. Per category (unweighted, n ≈ 500 each); brain OOF alongside")
for c in ("IPM", "NPE", "NPC"):
    r = g.loc[("m4_hgb_frozen", c)]
    br = bref[c]
    say(f"   {c}  n {r.n:4.0f} pos {r.pos:4.0f} ({r.prior:.3f})  AUROC {r.auroc:.4f} {ci(c + '_auroc_hgb')}  AUPRC {r.auprc:.4f} "
        f"{ci(c + '_auprc_hgb')}  mean P {r.mean_p:.4f}  cal slope {r.cal_slope:.2f} | brain prior {br['prior']:.3f} "
        f"AUROC {br['auroc']:.4f} AUPRC {br['auprc']:.4f}")
say("\n3. Against baselines (AUPRC; reweighted overall and per category)")
for nm in MODELS:
    say(f"   {nm:15s} " + "  ".join(
        f"{s} {g.loc[(nm, s)].get('auprc', np.nan):.4f}" for s in ("all_weighted", "all_unweighted", "IPM", "NPE", "NPC")))
say(f"   HGB − m2 bar (reweighted) {g.loc[('m4_hgb_frozen', 'all_weighted')].auprc - g.loc[('m2_two_feature', 'all_weighted')].auprc:+.4f} "
    f"{ci('w_d_auprc_vs_m2')};  HGB − arith c30 {g.loc[('m4_hgb_frozen', 'all_weighted')].auprc - g.loc[('arith_c30', 'all_weighted')].auprc:+.4f} "
    f"{ci('w_d_auprc_vs_arith')}")
for c in ("IPM", "NPE", "NPC"):
    say(f"   {c} HGB − m2 bar {g.loc[('m4_hgb_frozen', c)].auprc - g.loc[('m2_two_feature', c)].auprc:+.4f} {ci(c + '_d_auprc_vs_m2')}"
        f"   (brain OOF {bref[c]['auprc'] - bref[c]['auprc_m2']:+.4f})")

say("\n4. Pre-specified transfer checks")
lo = CI["w_d_auprc_vs_m2"][0]
bias = g.loc[("m4_hgb_frozen", "all_weighted")].cal_in_large
t1, t2 = lo > 0, abs(bias) <= 0.02
say(f"   T1 ranking  (reweighted AUPRC HGB − m2 bar, CI lower > 0): lower {lo:+.4f}  {'PASS' if t1 else 'FAIL'}")
say(f"   T2 calibration (reweighted |mean P − observed| ≤ 0.02): {bias:+.4f}  {'PASS' if t2 else 'FAIL'}")

say("\n5. Subgroups (frozen HGB, unweighted, descriptive)")
ph = P["m4_hgb_frozen"]
sub_cols = [("partner_source", E.partner_source.to_numpy()), ("read_bin", E.read_bin.astype(str).to_numpy())]
if "brain_match_fold" in E:
    sub_cols.append(("brain_match_fold", E.brain_match_fold.to_numpy()))
for nm, v in sub_cols:
    for lev in sorted(set(v), key=str):
        s = v == lev
        m = met(y[s], ph[s])
        say(f"   {nm}={lev}: n {m['n']:4d} pos {m['pos']:4d} ({m['prior']:.3f})  AUROC {m.get('auroc', np.nan):.4f}  "
            f"AUPRC {m.get('auprc', np.nan):.4f}  mean P {m.get('mean_p', np.nan):.4f}")

say("\n6. Reliability (reweighted; bins of frozen P)")
edges = [0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0001]
bins = np.digitize(ph, edges) - 1
rel = []
for k in range(len(edges) - 1):
    s = bins == k
    if s.any():
        rel.append(dict(bin=f"[{edges[k]:.2f},{min(edges[k + 1], 1):.2f})", n=int(s.sum()),
                        mean_p=np.average(ph[s], weights=w[s]), observed=np.average(y[s], weights=w[s])))
R = pd.DataFrame(rel)
say(R.round(4).to_string(index=False))

M.to_csv(OUT / "metrics.tsv", sep="\t", index=False, float_format="%.5f")
R.to_csv(OUT / "reliability.tsv", sep="\t", index=False, float_format="%.5f")
pd.DataFrame({k: [v[0], v[1], v[2]] for k, v in CI.items()}, index=["lo", "hi", "n_boot"]).T.to_csv(
    OUT / "bootstrap_ci.tsv", sep="\t", float_format="%.5f")
pred = E[["category", "gene_id", "partner_source", "stratum", "label"]].copy()
pred["weight"] = w
for nm in MODELS:
    pred["p_" + nm] = P[nm]
pred.to_csv(OUT / "predictions.tsv", sep="\t", float_format="%.6f")
(OUT / "summary_m18.txt").write_text("\n".join(L) + "\n")
say(f"\nwrote {OUT}")
