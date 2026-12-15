#!/usr/bin/env python3
"""m11: Act 3 model v1, nested homology-grouped CV (approved 2026-11-02; ~/docs/act3_model_v1_proposal_2026-11-02.md).

Phase 1 (primary label destab10): models
  m0_prior, m1_category, m1_frac_kept, m1_partner_plddt, m2_two_feature (the bar), m3_logistic (L2, C tuned),
  m4_hgb (HistGradientBoosting, 12-config grid)
in outer StratifiedGroupKFold(5) x R repeats over homology groups. Inside each outer training set an inner grouped
5-fold CV picks the hyperparameters (average precision) and gives out-of-fold scores for an isotonic calibration map;
the chosen config is refitted on the whole outer training set and calibrated with that map. Class weights balanced,
no resampling. Model choice: simplest model whose AUPRC (repeat-mean OOF) is within one group-bootstrap SE of the best.
Phase 2 (per-fold parameters from phase 1, no retuning): drop-group ablation (m3, m4), sensitivity labels (m2, m3,
m4), continuous dpLDDT regression, permutation importance (inside phase 1 jobs), partial dependence.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss, r2_score,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m_model_config import (ALL_FEATURES, BASE, CONT_TARGET, FEATURE_SET, GROUPS, LABEL, SENS_LABELS, TWO_FEATURE,
                            X_COLUMNS, check_columns)

ORDER = ["m0_prior", "m1_category", "m1_frac_kept", "m1_partner_plddt", "m2_two_feature", "m3_logistic", "m4_hgb"]
HGB_GRID = [dict(learning_rate=lr, max_leaf_nodes=nl, min_samples_leaf=ms)
            for lr in (0.03, 0.1) for nl in (15, 31, 63) for ms in (20, 80)]
SPECS = {
    "m0_prior": dict(kind="const", cols=[], grid=[{}]),
    "m1_category": dict(kind="logit", cols=GROUPS["category"], grid=[dict(C=1.0)]),
    "m1_frac_kept": dict(kind="logit", cols=["frac_kept"], grid=[dict(C=1.0)]),
    "m1_partner_plddt": dict(kind="logit", cols=["p_mean_plddt"], grid=[dict(C=1.0)]),
    "m2_two_feature": dict(kind="logit", cols=TWO_FEATURE, grid=[dict(C=1.0)]),
    "m3_logistic": dict(kind="logit", cols=ALL_FEATURES, grid=[dict(C=c) for c in (0.01, 0.1, 1.0, 10.0)]),
    "m4_hgb": dict(kind="hgb", cols=ALL_FEATURES, grid=HGB_GRID),
}
COL = {c: i for i, c in enumerate(X_COLUMNS)}


class Const:
    def fit(self, X, y):
        self.p = float(np.mean(y)); return self

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


def make(kind, params, reg=False):
    if kind == "const":
        return Const()
    if kind == "logit":
        if reg:
            return Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("lr", LinearRegression())])
        return Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler()),
                         ("lr", LogisticRegression(C=params["C"], class_weight="balanced", max_iter=5000))])
    if reg:
        return HistGradientBoostingRegressor(max_iter=300, early_stopping=False, random_state=0, l2_regularization=1.0,
                                             learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40)
    return HistGradientBoostingClassifier(class_weight="balanced", max_iter=300, early_stopping=False, random_state=0,
                                          l2_regularization=1.0, **params)


def score(m, X):
    return m.predict_proba(X)[:, 1]


def fit_calibrated(kind, grid, Xtr, ytr, gtr, seed, fixed=None):
    """Inner grouped CV: pick params by AP (unless fixed), isotonic on inner OOF scores, refit on all of Xtr."""
    inner = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(Xtr, ytr, gtr))
    best = None
    for params in ([fixed] if fixed is not None else grid):
        oof = np.empty(len(ytr))
        for tr, va in inner:
            oof[va] = score(make(kind, params).fit(Xtr[tr], ytr[tr]), Xtr[va])
        ap = average_precision_score(ytr, oof) if kind != "const" else 0.0
        if best is None or ap > best[0]:
            best = (ap, params, oof)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(best[2], ytr)
    model = make(kind, best[1]).fit(Xtr, ytr)
    return model, iso, best[1]


def perm_drop(model, Xte, yte, base_ap, colsets, rng, n_perm):
    out = {}
    for name, idx in colsets.items():
        v = []
        for _ in range(n_perm):
            Xp = Xte.copy()
            perm = rng.permutation(len(Xte))
            Xp[:, idx] = Xte[perm][:, idx]
            v.append(base_ap - average_precision_score(yte, score(model, Xp)))
        out[name] = float(np.mean(v))
    return out


def job_primary(name, r, k, X, y, g, tr, te, seed, do_importance):
    t0 = time.time()
    sp = SPECS[name]
    cols = [COL[c] for c in sp["cols"]]
    Xs = X[:, cols] if cols else np.zeros((len(X), 1))
    model, iso, params = fit_calibrated(sp["kind"], sp["grid"], Xs[tr], y[tr], g[tr], seed)
    s = score(model, Xs[te])
    res = dict(name=name, r=r, k=k, te=te, p=iso.predict(s), s=s, params=params, sec=time.time() - t0)
    if name == "m3_logistic":
        res["coef"] = model.named_steps["lr"].coef_[0][:len(cols)].tolist()
    if do_importance and name in ("m3_logistic", "m4_hgb"):
        rng = np.random.default_rng(seed)
        base = average_precision_score(y[te], s)
        gsets = {gname: [sp["cols"].index(c) for c in gcols] for gname, gcols in GROUPS.items()}
        res["imp_group"] = perm_drop(model, Xs[te], y[te], base, gsets, rng, 3)
        res["imp_feat"] = perm_drop(model, Xs[te], y[te], base, {c: [i] for i, c in enumerate(sp["cols"])}, rng, 2)
    return res


def job_refit(name, kind, cols_names, X, y, tr, te, params, tag):
    cols = [COL[c] for c in cols_names]
    m = make(kind, params).fit(X[tr][:, cols], y[tr])
    return dict(name=name, tag=tag, te=te, s=score(m, X[te][:, cols]))


def job_sens(name, lab, X, y, g, tr, te, seed, params, r, k):
    sp = SPECS[name]
    cols = [COL[c] for c in sp["cols"]]
    model, iso, _ = fit_calibrated(sp["kind"], sp["grid"], X[tr][:, cols], y[tr], g[tr], seed, fixed=params)
    return dict(name=name, lab=lab, r=r, te=te, p=iso.predict(score(model, X[te][:, cols])))


def job_reg(name, X, t, tr, te, r):
    cols = [COL[c] for c in (TWO_FEATURE if name == "reg_two_feature" else ALL_FEATURES)]
    kind = "logit" if name == "reg_two_feature" else "hgb"
    m = make(kind, None, reg=True).fit(X[tr][:, cols], t[tr])
    return dict(name=name, r=r, te=te, pred=m.predict(X[te][:, cols]))


def cal_slope(y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    if np.ptp(p) < 1e-9:
        return np.nan, np.nan
    import statsmodels.api as sm
    lp = np.log(p / (1 - p))
    try:
        fit = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
        return float(fit.params[0]), float(fit.params[1])
    except Exception:
        return np.nan, np.nan


def metrics(y, p, prior):
    if len(np.unique(y)) < 2:
        return dict(n=len(y), pos=int(y.sum()))
    ci, cs = cal_slope(y, p)
    return dict(n=len(y), pos=int(y.sum()), prior=float(y.mean()), auroc=roc_auc_score(y, p),
                auprc=average_precision_score(y, p), brier=brier_score_loss(y, p),
                bal_acc_05=balanced_accuracy_score(y, p >= 0.5), bal_acc_prior=balanced_accuracy_score(y, p >= prior),
                cal_in_large=float(p.mean() - y.mean()), cal_intercept=ci, cal_slope=cs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(BASE / "out/dataset.tsv.gz"))
    ap.add_argument("--outdir", default=str(BASE / "out"))
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--n_jobs", type=int, default=46)
    ap.add_argument("--seed", type=int, default=20261102)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--no_figures", action="store_true")
    ap.add_argument("--figures_only", action="store_true", help="redraw the 2 PNGs from saved outputs, no CV")
    ap.add_argument("--join", default="", help="extra feature table (struct_id index) joined onto --dataset (ESM)")
    a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    L = []

    def say(*x):
        s = " ".join(str(v) for v in x); L.append(s); print(s, flush=True)

    d = pd.read_csv(a.dataset, sep="\t", index_col="struct_id", low_memory=False)
    if a.join:
        e = pd.read_csv(a.join, sep="\t", index_col="struct_id", low_memory=False)
        if not e.index.equals(d.index) or set(e.columns) & set(d.columns):
            sys.exit("--join table must have the same rows (same order) and only new columns")
        d = d.join(e)
    check_columns(X_COLUMNS)
    X = d[X_COLUMNS].to_numpy(float)
    y = d[LABEL].to_numpy(int)
    g = pd.factorize(d["group"])[0]
    cat = d["category"].to_numpy()
    n = len(d)
    say(f"m11 Act 3 model v1 [feature set {FEATURE_SET}]: rows {n:,}, positives {y.sum():,} ({y.mean():.4f}), groups {len(np.unique(g)):,}, "
        f"features {len(ALL_FEATURES)} (X columns {len(X_COLUMNS)}), repeats {a.repeats}")
    if a.figures_only:  # 2026-12-14: redraw pr_reliability.png + pdp_top6.png from saved outputs; no CV, no table written
        oof = pd.read_csv(out / "oof_predictions.tsv", sep="\t", index_col="struct_id")
        assert oof.index.equals(d.index) and (oof[LABEL].to_numpy(int) == y).all(), "oof rows/labels differ from dataset"
        pm = {nm: oof[f"p_{nm}"].to_numpy(float) for nm in ORDER}
        chosen = oof["chosen_model"].iloc[0]
        assert np.array_equal(pm[chosen], oof["p_chosen"].to_numpy(float))
        cp = pd.read_csv(out / "params_chosen.tsv", sep="\t")
        ifeat = pd.read_csv(out / "importance_features.tsv", sep="\t")
        figures(out, y, pm, chosen, X, d, cp, ifeat, say)
        return
    splits = {}
    for r in range(a.repeats):
        sgk = StratifiedGroupKFold(5, shuffle=True, random_state=a.seed + r)
        for k, (tr, te) in enumerate(sgk.split(X, y, g)):
            assert not set(g[tr]) & set(g[te]), "group leak across outer folds"
            splits[(r, k)] = (tr, te)
    t0 = time.time()

    # ---------------- phase 1
    jobs = [delayed(job_primary)(nm, r, k, X, y, g, tr, te, a.seed * 100 + r * 10 + k, True)
            for nm in ORDER for (r, k), (tr, te) in splits.items()]
    res = Parallel(n_jobs=a.n_jobs, verbose=0)(jobs)
    say(f"phase 1: {len(res)} outer fits in {time.time() - t0:.0f} s")
    P = {nm: np.full((a.repeats, n), np.nan) for nm in ORDER}
    S = {nm: np.full((a.repeats, n), np.nan) for nm in ORDER}
    chosen_params = {}
    for x in res:
        P[x["name"]][x["r"], x["te"]] = x["p"]
        S[x["name"]][x["r"], x["te"]] = x["s"]
        chosen_params[(x["name"], x["r"], x["k"])] = x["params"]
    for nm in ORDER:
        assert not np.isnan(P[nm]).any(), f"{nm}: rows without an out-of-fold prediction"
    pm = {nm: P[nm].mean(0) for nm in ORDER}

    rep = []
    for nm in ORDER:
        for r in range(a.repeats):
            rep.append(dict(model=nm, repeat=r, **metrics(y, P[nm][r], y.mean())))
    rep = pd.DataFrame(rep)
    rep.to_csv(out / "metrics_repeats.tsv", sep="\t", index=False)

    # ---- audit 2026-11-17: single-model (per-repeat) view. The repeat-mean predictions above average 5 different
    # models (an ensemble); the frozen model is ONE model, so its CV reference is the per-repeat metric.
    obr = pd.concat([pd.DataFrame({"struct_id": d.index, "repeat": r, **{f"p_{nm}": P[nm][r] for nm in ORDER}})
                     for r in range(a.repeats)])
    obr.to_csv(out / "oof_by_repeat.tsv.gz", sep="\t", index=False, float_format="%.6g")
    rng_r = np.random.default_rng(a.seed + 7)
    ug_r = np.unique(g)
    rows_r = {gg: np.flatnonzero(g == gg) for gg in ug_r}
    boot_idx = [np.concatenate([rows_r[gg] for gg in rng_r.choice(ug_r, len(ug_r), replace=True)])
                for _ in range(a.boot)]
    rc = []
    for nm in ORDER:
        for r in range(a.repeats):
            for lev in ("all", "IPM", "NPE", "NPC"):
                ix = np.arange(n) if lev == "all" else np.flatnonzero(cat == lev)
                m = metrics(y[ix], P[nm][r][ix], y.mean())
                if nm in ("m2_two_feature", "m3_logistic", "m4_hgb"):
                    bv = []
                    for idx in boot_idx:
                        sel = idx if lev == "all" else idx[cat[idx] == lev]
                        if y[sel].min() != y[sel].max():
                            bv.append(average_precision_score(y[sel], P[nm][r][sel]))
                    m["auprc_lo"], m["auprc_hi"] = np.percentile(bv, 2.5), np.percentile(bv, 97.5)
                rc.append(dict(model=nm, repeat=r, level=lev, **m))
    rc = pd.DataFrame(rc)
    rc.to_csv(out / "metrics_repeats_by_category.tsv", sep="\t", index=False)
    agg = rc.groupby(["model", "level"]).agg(auroc=("auroc", "mean"), auprc=("auprc", "mean"),
                                             auprc_sd=("auprc", "std"), auprc_min=("auprc", "min"),
                                             auprc_max=("auprc", "max"), auprc_lo=("auprc_lo", "mean"),
                                             auprc_hi=("auprc_hi", "mean"), n=("n", "first"), pos=("pos", "first"))
    say("\nSINGLE-MODEL view (audit 2026-11-17): metrics per repeat, averaged over the repeats (= expected CV "
        "performance of ONE model such as the frozen one); CI = mean over repeats of the homology-group bootstrap "
        "2.5/97.5 percentiles:")
    say(agg.round(4).to_string())

    # group bootstrap on repeat-mean OOF predictions
    rng = np.random.default_rng(a.seed)
    ug = np.unique(g)
    rows_of = {gg: np.flatnonzero(g == gg) for gg in ug}
    B = {nm: {"auroc": [], "auprc": [], "brier": []} for nm in ORDER}
    Bcat = {(nm, c): {"auroc": [], "auprc": []} for nm in ("m2_two_feature", "m3_logistic", "m4_hgb")
            for c in ("IPM", "NPE", "NPC")}
    for b in range(a.boot):
        idx = np.concatenate([rows_of[gg] for gg in rng.choice(ug, len(ug), replace=True)])
        yb = y[idx]
        for nm in ORDER:
            B[nm]["auroc"].append(roc_auc_score(yb, pm[nm][idx]))
            B[nm]["auprc"].append(average_precision_score(yb, pm[nm][idx]))
            B[nm]["brier"].append(brier_score_loss(yb, pm[nm][idx]))
        for (nm, c), v in Bcat.items():
            sel = idx[cat[idx] == c]
            if y[sel].min() != y[sel].max():
                v["auroc"].append(roc_auc_score(y[sel], pm[nm][sel]))
                v["auprc"].append(average_precision_score(y[sel], pm[nm][sel]))
    mt = []
    for nm in ORDER:
        m = metrics(y, pm[nm], y.mean())
        for key in ("auroc", "auprc", "brier"):
            v = np.array(B[nm][key])
            m[f"{key}_lo"], m[f"{key}_hi"], m[f"{key}_se"] = np.percentile(v, 2.5), np.percentile(v, 97.5), v.std()
        m["auprc_rep_sd"] = rep[rep.model == nm].auprc.std()
        d2 = np.array(B[nm]["auprc"]) - np.array(B["m2_two_feature"]["auprc"])
        m["d_auprc_vs_m2"], m["d_auprc_vs_m2_lo"], m["d_auprc_vs_m2_hi"] = (
            m["auprc"] - average_precision_score(y, pm["m2_two_feature"]), np.percentile(d2, 2.5), np.percentile(d2, 97.5))
        mt.append(dict(model=nm, **m))
    mt = pd.DataFrame(mt).set_index("model")
    mt.to_csv(out / "metrics.tsv", sep="\t")
    best = mt.auprc.idxmax()
    thr = mt.loc[best, "auprc"] - mt.loc[best, "auprc_se"]
    chosen = next(nm for nm in ORDER if mt.loc[nm, "auprc"] >= thr)
    say(f"\nprior {y.mean():.4f}; best AUPRC {best} {mt.loc[best, 'auprc']:.4f} (SE {mt.loc[best, 'auprc_se']:.4f}); "
        f"one-SE threshold {thr:.4f} -> CHOSEN {chosen}")
    show = ["auroc", "auroc_lo", "auroc_hi", "auprc", "auprc_lo", "auprc_hi", "auprc_rep_sd", "d_auprc_vs_m2",
            "d_auprc_vs_m2_lo", "d_auprc_vs_m2_hi", "brier", "bal_acc_prior", "cal_in_large", "cal_slope"]
    say("\nout-of-fold metrics (repeat-mean predictions; 95% CI by homology-group bootstrap):")
    say(mt[show].round(4).to_string())

    # strata
    strat = []
    for nm in ORDER:
        for col in ("category", "len_bin", "read_bin"):
            for lev, ix in d.groupby(col).indices.items():
                m = metrics(y[ix], pm[nm][ix], y.mean())
                if (nm, lev) in Bcat:
                    for key in ("auroc", "auprc"):
                        v = np.array(Bcat[(nm, lev)][key])
                        m[f"{key}_lo"], m[f"{key}_hi"] = np.percentile(v, 2.5), np.percentile(v, 97.5)
                strat.append(dict(model=nm, stratum=col, level=lev, **m))
        keep = d["ipm_pairing_mismatch"].to_numpy() == 0
        strat.append(dict(model=nm, stratum="excl_ipm_pairing_mismatch", level="all",
                          **metrics(y[keep], pm[nm][keep], y.mean())))
    strat = pd.DataFrame(strat)
    strat.to_csv(out / "metrics_by_stratum.tsv", sep="\t", index=False)
    say("\nper category (AUROC / AUPRC [95% CI] / prior):")
    sc = strat[(strat.stratum == "category") & strat.model.isin(["m2_two_feature", "m3_logistic", "m4_hgb"])]
    say(sc[["model", "level", "n", "pos", "prior", "auroc", "auroc_lo", "auroc_hi", "auprc", "auprc_lo", "auprc_hi",
            "brier"]].round(4).to_string(index=False))
    say("\nexcluding the IPM pairing-mismatch rows (evaluation only):")
    say(strat[strat.stratum == "excl_ipm_pairing_mismatch"][["model", "n", "auroc", "auprc"]].round(4)
        .to_string(index=False))

    # params, coefficients, importance
    cp = pd.DataFrame([dict(model=nm, repeat=r, fold=k, params=json.dumps(p)) for (nm, r, k), p in chosen_params.items()])
    cp.to_csv(out / "params_chosen.tsv", sep="\t", index=False)
    for nm in ("m3_logistic", "m4_hgb"):
        say(f"{nm} chosen params: " + str(Counter(cp[cp.model == nm].params).most_common(4)))
    coefs = np.array([x["coef"] for x in res if x["name"] == "m3_logistic"])
    cf = pd.DataFrame(dict(feature=ALL_FEATURES, coef_mean=coefs.mean(0), coef_sd=coefs.std(0),
                           sign_consistency=np.abs(np.sign(coefs).mean(0)))).sort_values("coef_mean", key=np.abs,
                                                                                            ascending=False)
    cf.to_csv(out / "coefficients.tsv", sep="\t", index=False)
    say("\nm3 logistic, standardised coefficients (mean over 25 outer fits; top 15 by |coef|):")
    say(cf.head(15).round(3).to_string(index=False))
    imp_g, imp_f = [], []
    for x in res:
        if "imp_group" in x:
            imp_g += [dict(model=x["name"], group=k2, d_ap=v) for k2, v in x["imp_group"].items()]
            imp_f += [dict(model=x["name"], feature=k2, d_ap=v) for k2, v in x["imp_feat"].items()]
    ig = pd.DataFrame(imp_g).groupby(["model", "group"]).d_ap.agg(["mean", "std"]).reset_index()
    ifeat = pd.DataFrame(imp_f).groupby(["model", "feature"]).d_ap.agg(["mean", "std"]).reset_index()
    ig.to_csv(out / "importance_groups.tsv", sep="\t", index=False)
    ifeat.to_csv(out / "importance_features.tsv", sep="\t", index=False)
    say("\npermutation importance by feature group (AP drop, mean over outer folds):")
    say(ig.pivot(index="group", columns="model", values="mean").sort_values("m4_hgb", ascending=False).round(4)
        .to_string())

    # ---------------- phase 2: ablation (fixed per-fold params), sensitivity labels, regression
    t1 = time.time()
    jobs = []
    for nm in ("m3_logistic", "m4_hgb"):
        kind = SPECS[nm]["kind"]
        for (r, k), (tr, te) in splits.items():
            prm = chosen_params[(nm, r, k)]
            for gname, gcols in GROUPS.items():
                jobs.append(delayed(job_refit)(nm, kind, [c for c in ALL_FEATURES if c not in gcols], X, y, tr, te, prm,
                                               f"{gname}|{r}"))
    res2 = Parallel(n_jobs=a.n_jobs)(jobs)
    Sab = {}
    for x in res2:
        key = (x["name"], x["tag"].split("|")[0])
        Sab.setdefault(key, np.full((a.repeats, n), np.nan))[int(x["tag"].split("|")[1]), x["te"]] = x["s"]
    ab = []
    for (nm, gname), M in Sab.items():
        full = [average_precision_score(y, S[nm][r]) for r in range(a.repeats)]
        drop = [average_precision_score(y, M[r]) for r in range(a.repeats)]
        dd = np.array(full) - np.array(drop)
        ab.append(dict(model=nm, dropped_group=gname, auprc_full=np.mean(full), auprc_without=np.mean(drop),
                       d_auprc=dd.mean(), d_auprc_sd=dd.std(),
                       d_auroc=np.mean([roc_auc_score(y, S[nm][r]) - roc_auc_score(y, M[r]) for r in range(a.repeats)])))
    ab = pd.DataFrame(ab).sort_values(["model", "d_auprc"], ascending=[True, False])
    ab.to_csv(out / "ablation.tsv", sep="\t", index=False)
    say(f"\ndrop-group ablation (refit without the group; per-fold params fixed; AUPRC drop, mean ± sd over repeats; "
        f"{time.time() - t1:.0f} s):")
    say(ab.round(4).to_string(index=False))

    jobs = []
    for lab in SENS_LABELS:
        yl = d[lab].to_numpy(int)
        for nm in ("m2_two_feature", "m3_logistic", "m4_hgb"):
            for (r, k), (tr, te) in splits.items():
                jobs.append(delayed(job_sens)(nm, lab, X, yl, g, tr, te, a.seed * 100 + r * 10 + k,
                                              chosen_params[(nm, r, k)], r, k))
    res3 = Parallel(n_jobs=a.n_jobs)(jobs)
    Ps = {}
    for x in res3:
        Ps.setdefault((x["name"], x["lab"]), np.full((a.repeats, n), np.nan))[x["r"], x["te"]] = x["p"]
    sens = []
    for (nm, lab), M in Ps.items():
        yl = d[lab].to_numpy(int)
        sens.append(dict(label=lab, model=nm, **metrics(yl, M.mean(0), yl.mean()),
                         auprc_single=np.mean([average_precision_score(yl, M[r]) for r in range(a.repeats)]),
                         auroc_single=np.mean([roc_auc_score(yl, M[r]) for r in range(a.repeats)])))
    sens = pd.DataFrame(sens).sort_values(["label", "model"])
    sens.to_csv(out / "sensitivity_labels.tsv", sep="\t", index=False)
    say("\nsensitivity labels (same features and per-fold params as destab10, no retuning):")
    say(sens[["label", "model", "n", "pos", "prior", "auroc", "auprc", "auprc_single", "auroc_single", "brier"]].round(4).to_string(index=False))

    t = d[CONT_TARGET].to_numpy(float)
    jobs = [delayed(job_reg)(nm, X, t, tr, te, r) for nm in ("reg_two_feature", "reg_hgb")
            for (r, k), (tr, te) in splits.items()]
    Pr = {}
    for x in Parallel(n_jobs=a.n_jobs)(jobs):
        Pr.setdefault(x["name"], np.full((a.repeats, n), np.nan))[x["r"], x["te"]] = x["pred"]
    regm = []
    for nm, M in Pr.items():
        regm.append(dict(model=nm, r2=np.mean([r2_score(t, M[r]) for r in range(a.repeats)]),
                         spearman=np.mean([spearmanr(t, M[r]).statistic for r in range(a.repeats)]),
                         **{f"spearman_{c}": spearmanr(t[cat == c], M.mean(0)[cat == c]).statistic
                            for c in ("IPM", "NPE", "NPC")}))
    regm = pd.DataFrame(regm)
    regm.to_csv(out / "regression.tsv", sep="\t", index=False)
    say("\ncontinuous dpLDDT (out-of-fold, mean over repeats):")
    say(regm.round(4).to_string(index=False))

    # ---------------- predictions
    oof = pd.DataFrame({f"p_{nm}": pm[nm] for nm in ORDER}, index=d.index)
    oof.insert(0, "category", d["category"])
    oof.insert(1, LABEL, y)
    oof["p_chosen"] = pm[chosen]
    oof["chosen_model"] = chosen
    oof["pred_dplddt_hgb"] = Pr["reg_hgb"].mean(0)
    oof.to_csv(out / "oof_predictions.tsv", sep="\t")

    if not a.no_figures:
        figures(out, y, pm, chosen, X, d, cp, ifeat, say)
    say(f"\ntotal {time.time() - t0:.0f} s")
    (out / "summary_m11.txt").write_text("\n".join(L) + "\n")


def figures(out, y, pm, chosen, X, d, cp, ifeat, say):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.inspection import partial_dependence
    from sklearn.metrics import precision_recall_curve
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for nm in ["m1_frac_kept", "m1_partner_plddt", "m2_two_feature", "m3_logistic", "m4_hgb"]:
        pr, rc, _ = precision_recall_curve(y, pm[nm])
        ax[0].plot(rc, pr, label=f"{nm} (AP = {average_precision_score(y, pm[nm]):.3f})")
        q = pd.qcut(pm[nm], 10, duplicates="drop")
        cal = pd.DataFrame(dict(p=pm[nm], y=y, q=q)).groupby("q", observed=True).mean()
        ax[1].plot(cal.p, cal.y, "o-", label=nm)
    ax[0].axhline(y.mean(), color="grey", ls=":", label=f"prior = {y.mean():.3f}")
    ax[0].set(xlabel="recall", ylabel="precision", title="Out-of-fold precision-recall")
    ax[1].plot([0, 1], [0, 1], color="grey", ls=":")
    ax[1].set(xlabel="mean predicted P(destabilised)", ylabel="observed rate", title="Reliability (deciles)")
    ax[0].legend(fontsize=7); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "pr_reliability.png", dpi=150); plt.close(fig)
    # partial dependence: HGB refitted on all rows with the most frequent chosen params (display only, not frozen)
    prm = json.loads(Counter(cp[cp.model == "m4_hgb"].params).most_common(1)[0][0])
    mc = [COL[c] for c in ALL_FEATURES]
    m = make("hgb", prm).fit(X[:, mc], y)
    top = ifeat[ifeat.model == "m4_hgb"].sort_values("mean", ascending=False).feature.head(6).tolist()
    fig, axs = plt.subplots(2, 3, figsize=(12, 7))
    for axx, f in zip(axs.flat, top):
        pdp = partial_dependence(m, X[:, mc], [ALL_FEATURES.index(f)], kind="average", grid_resolution=30)
        axx.plot(pdp["grid_values"][0], pdp["average"][0])
        axx.set(xlabel=f, ylabel="partial dependence (HGB score)")
    fig.suptitle("m4_hgb partial dependence, top 6 features by permutation importance (all-row fit, display only)")
    fig.tight_layout(); fig.savefig(out / "pdp_top6.png", dpi=150); plt.close(fig)
    say(f"figures: pr_reliability.png, pdp_top6.png (PDP features {top})")


if __name__ == "__main__":
    main()
