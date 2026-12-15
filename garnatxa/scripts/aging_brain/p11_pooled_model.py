#!/usr/bin/env python3
"""
Pooled model across all 41 samples: per-tissue age effects with cluster-robust inference.

Rewritten 2026-09-23 (audit). The previous version fitted burden ~ age + tissue + study +
n50 by OLS with 41 independent rows. Three problems, each fixed here:

  1. Non-independence. ENCODE cortex, gastrocnemius and heart come from the same animals
     (shared collection dates), so OLS standard errors were too small. Standard errors are
     now cluster-robust by harvest group (p11a) with the CR2 small-sample correction and
     Bell-McCaffrey / Imbens-Kolesar Satterthwaite degrees of freedom per estimate
     (Bell & McCaffrey 2002; Imbens & Kolesar 2016). The df matter: an age effect in
     cortex, gastro or heart rests on only 4 harvest groups (2 young, 2 old), so its
     effective df is far below the 16 that a naive G-1 rule would give.
     For comparison every estimate is also given with HC2 (each sample its own cluster),
     which is what the model would claim if the 41 samples were independent animals.
  2. One age term for all tissues. The per-tissue age effects have opposite signs, so a
     single main effect averages them towards zero by construction. The model now has one
     age effect per tissue, reports their equal-weight mean, and tests whether they differ.
  3. Two N50 definitions under one slope. N50 is now primary aligned-length N50 for every
     sample (p11a), plus Alejandro's sequencing pool as a covariate.

Model, per measure:
    y = sum_t a_t [tissue=t] + sum_t b_t [tissue=t][old] + g * N50_kb + d [pool2]
with tissue in {cortex, hippo, gastro, heart, alej_brain}. b_t is the age effect in
tissue t. The N50 slope g is shared across tissues. Inside cortex and heart, age and N50
are nearly collinear (r ~ -0.93; the SMRT runs were done in age blocks), so b_t there is
identified only through the slope estimated where they are not (gastro, hippocampus,
Alejandro). The r_age_n50 column flags this; treat those b_t as model-dependent.

Three fits per measure:
    unmatched_n50     unmatched burden, with the N50 covariate (primary)
    unmatched_raw     unmatched burden, no N50 (what the data say before adjustment)
    length_matched    read-length-matched burden (p10/a10/b06), no N50: matching removes
                      read length at the read level, so it is the least model-dependent.
"""
import argparse
import sys

import numpy as np
import pandas as pd
from scipy import stats

BURDEN_COLS = ["retained_intron_rate", "ptc_rate", "nonproductive_rate"]
TISSUES = ["cortex", "hippo", "gastro", "heart", "alej_brain"]

UNMATCHED = {
    "encode4_brain": "/storage/gge/Igor/per_read/burden_per_sample.tsv",
    "encode4_apply": "/storage/gge/Igor/per_read_apply/burden_per_sample.tsv",
    "alejandro": "/storage/gge/Igor/per_read_alejandro/burden_per_sample.tsv",
}
MATCHED = {
    "encode4_brain": "/storage/gge/Igor/per_read/length_matched/burden_length_matched.tsv",
    "encode4_apply": "/storage/gge/Igor/per_read_apply/length_matched/burden_length_matched.tsv",
    "alejandro": "/storage/gge/Igor/per_read_alejandro/length_matched/burden_length_matched.tsv",
}


# ---------------------------------------------------------------------------
# Cluster-robust OLS (CR2)
# ---------------------------------------------------------------------------

def _inv_sqrt_psd(M):
    """Symmetric inverse square root; eigenvalues clipped away from 0."""
    w, V = np.linalg.eigh(M)
    w = np.clip(w, 1e-10, None)
    return (V / np.sqrt(w)) @ V.T


def ols_cr2(X, y, groups):
    """OLS coefficients with CR2 cluster-robust covariance and classic OLS covariance."""
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta

    meat = np.zeros((k, k))
    labels = np.unique(groups)
    for g in labels:
        idx = np.where(groups == g)[0]
        Xg, eg = X[idx], resid[idx]
        Hgg = Xg @ XtX_inv @ Xg.T
        Ag = _inv_sqrt_psd(np.eye(len(idx)) - Hgg)
        u = Xg.T @ (Ag @ eg)
        meat += np.outer(u, u)
    V_cr2 = XtX_inv @ meat @ XtX_inv

    dof = n - k
    V_ols = (resid @ resid / dof) * XtX_inv
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    return dict(beta=beta, V=V_cr2, V_ols=V_ols, G=len(labels), dof_ols=dof, r2=r2, n=n,
                X=X, XtX_inv=XtX_inv, groups=groups, labels=labels)


def bm_df(res, c):
    """Bell-McCaffrey Satterthwaite df for c'beta under CR2 (working model: iid errors).

    df = (sum lambda)^2 / sum lambda^2, lambda the eigenvalues of G'G, where column g of G
    is M[:, g] A_g X_g (X'X)^-1 c and M = I - H (Imbens & Kolesar 2016, eq. 11).
    """
    X, XtX_inv, groups = res["X"], res["XtX_inv"], res["groups"]
    n = X.shape[0]
    M = np.eye(n) - X @ XtX_inv @ X.T
    w = X @ XtX_inv @ c
    cols = []
    for g in res["labels"]:
        idx = np.where(groups == g)[0]
        Ag = _inv_sqrt_psd(M[np.ix_(idx, idx)])
        cols.append(M[:, idx] @ (Ag @ w[idx]))
    Gm = np.column_stack(cols)
    GtG = Gm.T @ Gm
    return float(np.trace(GtG) ** 2 / np.sum(GtG ** 2))


def contrast(res, c, res_hc=None):
    """c'beta with CR2 SE and Bell-McCaffrey df; HC2 and OLS versions for comparison."""
    est = float(c @ res["beta"])
    se = float(np.sqrt(c @ res["V"] @ c))
    df = bm_df(res, c)
    t = est / se if se > 0 else np.nan
    q = stats.t.ppf(0.975, df)
    out = dict(beta=est, se=se, df=df, t=t, p=2 * stats.t.sf(abs(t), df),
               ci_lo=est - q * se, ci_hi=est + q * se)
    se_ols = float(np.sqrt(c @ res["V_ols"] @ c))
    out["p_ols"] = 2 * stats.t.sf(abs(est / se_ols), res["dof_ols"])
    if res_hc is not None:
        se_hc = float(np.sqrt(c @ res_hc["V"] @ c))
        df_hc = bm_df(res_hc, c)
        out.update(se_hc2=se_hc, df_hc2=df_hc,
                   p_hc2=2 * stats.t.sf(abs(est / se_hc), df_hc))
    return out


def wald_equal(res, idx):
    """F test that the coefficients at idx are all equal (CR2 covariance).

    Approximation: denominator df = the smallest Bell-McCaffrey df among the pairwise
    differences tested, which is conservative.
    """
    q = len(idx) - 1
    R = np.zeros((q, len(res["beta"])))
    for j in range(q):
        R[j, idx[0]], R[j, idx[j + 1]] = 1, -1
    Rb = R @ res["beta"]
    W = float(Rb @ np.linalg.pinv(R @ res["V"] @ R.T) @ Rb)
    F = W / q
    df2 = min(bm_df(res, R[j]) for j in range(q))
    return F, q, df2, float(stats.f.sf(F, q, df2))


# ---------------------------------------------------------------------------
# Design
# ---------------------------------------------------------------------------

def load(paths, meta):
    frames = []
    for study, path in paths.items():
        d = pd.read_csv(path, sep="\t")
        keep = [c for c in ["sample_id"] + BURDEN_COLS if c in d.columns]
        frames.append(d[keep])
    df = pd.concat(frames, ignore_index=True).merge(meta, on="sample_id", how="inner")
    if len(df) != len(meta):
        sys.exit(f"joined {len(df)} of {len(meta)} samples — check burden tables")
    return df


def design(df, with_n50):
    cols, names = [], []
    for t in TISSUES:
        cols.append((df.tissue == t).astype(float).to_numpy())
        names.append(f"tissue_{t}")
    for t in TISSUES:
        cols.append(((df.tissue == t) & (df.age_group == "old")).astype(float).to_numpy())
        names.append(f"age_old:{t}")
    if with_n50:
        cols.append(df.n50_aln.to_numpy(float) / 1000 - df.n50_aln.mean() / 1000)
        names.append("n50_kb")
    cols.append((df["pool"].fillna("") == "pool2").astype(float).to_numpy())
    names.append("alej_pool2")
    return np.column_stack(cols), names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default="/storage/gge/Igor/per_read/sample_metadata.tsv")
    ap.add_argument("--out", default="/storage/gge/Igor/per_read/pooled_model_41samples.tsv")
    args = ap.parse_args()

    meta = pd.read_csv(args.metadata, sep="\t")
    groups_all = meta.set_index("sample_id").harvest_group

    print(f"{len(meta)} samples, {meta.harvest_group.nunique()} harvest groups (clusters)")
    print("\nidentifiability: correlation of age with N50 inside each tissue")
    diag = {}
    for t in TISSUES:
        g = meta[meta.tissue == t]
        r = float(np.corrcoef((g.age_group == "old").astype(float), g.n50_aln)[0, 1])
        diag[t] = r
        flag = "  <- age ~ N50 collinear; adjusted age effect is model-dependent" \
            if abs(r) > 0.8 else ""
        print(f"  {t:<11} r = {r:+.2f}{flag}")

    rows = []
    fits = [("unmatched_n50", UNMATCHED, True),
            ("unmatched_raw", UNMATCHED, False),
            ("length_matched", MATCHED, False)]
    for fit, paths, with_n50 in fits:
        df = load(paths, meta)
        X, names = design(df, with_n50)
        groups = df.sample_id.map(groups_all).to_numpy()
        age_idx = [names.index(f"age_old:{t}") for t in TISSUES]
        print(f"\n{'=' * 78}\n  {fit}   (n = {len(df)}, clusters = {len(set(groups))})\n{'=' * 78}")
        for measure in BURDEN_COLS:
            y = df[measure].to_numpy(float)
            res = ols_cr2(X, y, groups)
            res_hc = ols_cr2(X, y, df.sample_id.to_numpy())
            print(f"\n  {measure}   R² = {res['r2']:.3f}")
            print(f"  {'term':<24}{'beta':>9}{'CR2 SE':>9}{'df':>6}{'95% CI (CR2)':>24}"
                  f"{'p CR2':>8}{'p HC2':>8}{'p OLS':>9}")
            terms = [(f"age_old:{t}", age_idx[i]) for i, t in enumerate(TISSUES)]
            if with_n50:
                terms.append(("n50_kb", names.index("n50_kb")))
            terms.append(("alej_pool2", names.index("alej_pool2")))
            for term, j in terms:
                c = np.zeros(len(names)); c[j] = 1
                rows.append(_row(fit, measure, term, contrast(res, c, res_hc), res, diag))
            c = np.zeros(len(names)); c[age_idx] = 1 / len(age_idx)
            rows.append(_row(fit, measure, "age_old:mean_of_tissues",
                             contrast(res, c, res_hc), res, diag))
            for r in rows[-(len(terms) + 1):]:
                print(f"  {r['term']:<24}{r['beta']:>+9.4f}{r['se']:>9.4f}{r['df']:>6.1f}"
                      f"  [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]{r['p']:>8.3f}"
                      f"{r['p_hc2']:>8.3f}{r['p_ols']:>9.3g}")
            F, q, df2, p = wald_equal(res, age_idx)
            rows.append(dict(fit=fit, measure=measure, term="age_x_tissue_heterogeneity",
                             beta=np.nan, se=np.nan, df=df2, t=np.nan, p=p,
                             ci_lo=np.nan, ci_hi=np.nan, p_ols=np.nan,
                             se_hc2=np.nan, df_hc2=np.nan, p_hc2=np.nan,
                             F=F, df1=q, r2=res["r2"], n=res["n"], clusters=res["G"],
                             r_age_n50=np.nan))
            print(f"  age effects equal across tissues: F({q},{df2:.1f}) = {F:.2f}, p = {p:.3f}")

    out = pd.DataFrame(rows)
    out.to_csv(args.out, sep="\t", index=False)
    print(f"\n-> {args.out}")


def _row(fit, measure, term, c, res, diag):
    tissue = term.split(":", 1)[1] if term.startswith("age_old:") else None
    return dict(fit=fit, measure=measure, term=term, **c, F=np.nan, df1=np.nan,
                r2=res["r2"], n=res["n"], clusters=res["G"],
                r_age_n50=diag.get(tissue, np.nan))


if __name__ == "__main__":
    main()
