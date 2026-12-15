#!/usr/bin/env python3
"""
Per-sample non-productive burden against age, with read length carried as a covariate and
cross-tissue replication enforced.

The design commitment this implements: an age effect counts only if it replicates in BOTH
cortex and hippocampus with the same sign. That is not a robustness afterthought, it is the
one control that the known confound cannot fake. Read-length N50 differs by age in OPPOSITE
directions in the two tissues (u03: cortex old N50 lower, hippocampus old N50 higher), so a
read-length artefact must show up with opposite signs across tissues. A genuine biological
effect has no reason to flip. Anything that replicates in sign across both tissues therefore
cannot be produced by the confound that has already generated four spurious results.

The script reports, in order:
  1. the confound itself -- how far N50 separates the age groups within each tissue, and
     whether age and N50 are so collinear that no covariate can separate them;
  2. technical rates against age, because if the evaluable fraction or the indel rate is
     itself age-dependent, the denominator moves and every rate below inherits it;
  3. each biological measure per tissue, unadjusted and N50-adjusted;
  4. the replication verdict per measure.

n = 4 vs 4 per tissue. The smallest attainable two-sided Mann-Whitney p is 0.0286, so a
single tissue can never do better than borderline; the cross-tissue agreement is doing the
inferential work, not the p-values. They are reported because the direction and effect size
matter, not because 0.05 means anything at this n.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

MEASURES = [
    ("retained_intron_rate", "retained intron rate", "no CDS needed; most robust"),
    ("ptc_rate", "PTC rate", "evaluable subset; frame- and terminator-gated"),
    ("nonproductive_rate", "non-productive rate", "headline combined measure"),
]
TECHNICAL = [
    ("pct_evaluable", "evaluable fraction"),
    ("indel_frame_break_rate", "indel frame-break rate"),
    ("no_terminator_rate", "no-terminator rate"),
]


def ols_age_adjusted(df, measure):
    """Age coefficient from `measure ~ age + n50`, with a collinearity check.

    Returns (beta, p, collinearity_r). When |r| between the age dummy and N50 is close to 1
    the two columns span nearly the same direction and the age coefficient is not
    identifiable; the caller is expected to say so rather than print the number.
    """
    y = df[measure].to_numpy(float)
    age = (df["age_group"] == "old").astype(float).to_numpy()
    n50 = df["n50"].to_numpy(float)
    r = float(np.corrcoef(age, n50)[0, 1])

    X = np.column_stack([np.ones_like(age), age, (n50 - n50.mean()) / n50.std()])
    n, k = X.shape
    if n - k < 1:
        return np.nan, np.nan, r
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = n - k
    s2 = resid @ resid / dof
    try:
        cov = s2 * np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        return np.nan, np.nan, r
    se = np.sqrt(np.diag(cov))[1]
    if se == 0 or not np.isfinite(se):
        return beta[1], np.nan, r
    t = beta[1] / se
    return float(beta[1]), float(2 * stats.t.sf(abs(t), dof)), r


def compare(df, measure):
    """old vs young within one tissue."""
    o = df.loc[df.age_group == "old", measure].to_numpy(float)
    y = df.loc[df.age_group == "young", measure].to_numpy(float)
    if len(o) < 2 or len(y) < 2:
        return None
    u = stats.mannwhitneyu(o, y, alternative="two-sided")
    rho, prho = stats.spearmanr(df[measure].to_numpy(float), df["n50"].to_numpy(float))
    return dict(old=o.mean(), young=y.mean(), diff=o.mean() - y.mean(),
                p=float(u.pvalue), rho_n50=float(rho), p_n50=float(prho))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", required=True, help="dir of per-sample summary TSVs")
    ap.add_argument("--covariates", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.summaries, "*.summary.tsv")))
    if not files:
        sys.exit(f"no summaries in {args.summaries}")
    per = pd.concat([pd.read_csv(f, sep="\t") for f in files], ignore_index=True)
    cov = pd.read_csv(args.covariates, sep="\t")
    # Both tables carry n_reads: the covariates one is the QC read count, the summary one is
    # the count p04 actually processed. Keep them distinct -- the rates below need p04's.
    df = cov.merge(per, left_on="sample_id", right_on="sample", how="inner",
                   suffixes=("_qc", ""))
    if len(df) != len(cov):
        print(f"WARNING: {len(cov)} samples in covariates but {len(df)} joined", file=sys.stderr)

    # Technical rates, on the same per-read denominator as everything else.
    df["indel_frame_break_rate"] = df.n_indel_frame_break / df.n_reads
    df["no_terminator_rate"] = df.n_no_terminator / df.n_reads
    df.to_csv(args.out, sep="\t", index=False)

    print("=" * 78)
    print("PER-SAMPLE BURDEN".center(78))
    print("=" * 78)
    show = ["sample_id", "tissue", "age_group", "n50", "pct_evaluable",
            "retained_intron_rate", "ptc_rate", "nonproductive_rate"]
    print(df[show].to_string(index=False, float_format=lambda v: f"{v:.5f}"))

    # ---- 1. the confound -------------------------------------------------------------
    print("\n" + "=" * 78)
    print("1. THE CONFOUND: does N50 separate the age groups?")
    print("=" * 78)
    for tis, g in df.groupby("tissue"):
        o = g.loc[g.age_group == "old", "n50"]
        y = g.loc[g.age_group == "young", "n50"]
        overlap = not (o.max() < y.min() or y.max() < o.min())
        r = np.corrcoef((g.age_group == "old").astype(float), g.n50.astype(float))[0, 1]
        print(f"\n  {tis}:  old N50 {o.min():,}-{o.max():,}   young N50 {y.min():,}-{y.max():,}")
        print(f"    ranges overlap: {'YES' if overlap else 'NO'}    corr(age, N50) = {r:+.3f}")
        if not overlap:
            print("    -> age and read length are SEPARABLE here only by assumption, not by data.")
            print("       No covariate adjustment can attribute an effect to age in this tissue;")
            print("       it can only be inherited from the other tissue's replication.")

    # ---- 2. technical rates ----------------------------------------------------------
    print("\n" + "=" * 78)
    print("2. TECHNICAL RATES vs AGE (if these move, every rate below inherits it)")
    print("=" * 78)
    for col, label in TECHNICAL:
        print(f"\n  {label}")
        for tis, g in df.groupby("tissue"):
            c = compare(g, col)
            if c:
                print(f"    {tis:<8} old {c['old']:.4f}  young {c['young']:.4f}  "
                      f"diff {c['diff']:+.4f}  p={c['p']:.3f}   rho(N50)={c['rho_n50']:+.2f}")

    # ---- 3 & 4. biological measures and replication -----------------------------------
    print("\n" + "=" * 78)
    print("3. BIOLOGICAL MEASURES, PER TISSUE")
    print("=" * 78)
    verdicts = {}
    for col, label, note in MEASURES:
        print(f"\n  {label}  ({note})")
        res = {}
        for tis, g in df.groupby("tissue"):
            c = compare(g, col)
            if not c:
                continue
            beta, pb, r = ols_age_adjusted(g, col)
            res[tis] = c
            print(f"    {tis:<8} old {c['old']:.5f}  young {c['young']:.5f}  "
                  f"diff {c['diff']:+.5f}  p={c['p']:.3f}")
            print(f"    {'':<8} correlation with N50: rho={c['rho_n50']:+.2f} (p={c['p_n50']:.3f})")
            if abs(r) > 0.95:
                print(f"    {'':<8} N50-adjusted: NOT IDENTIFIABLE "
                      f"(age/N50 collinear, r={r:+.3f})")
            else:
                print(f"    {'':<8} N50-adjusted age effect: {beta:+.5f} (p={pb:.3f})")
        verdicts[col] = res

    print("\n" + "=" * 78)
    print("4. CROSS-TISSUE REPLICATION VERDICT")
    print("=" * 78)
    print("  A read-length artefact must reverse sign between tissues, because N50 differs")
    print("  by age in opposite directions in cortex and hippocampus. Consistent sign in")
    print("  both is therefore the test the confound cannot pass.\n")
    for col, label, _ in MEASURES:
        res = verdicts.get(col, {})
        if len(res) < 2:
            print(f"  {label:<24} INCONCLUSIVE (need both tissues)")
            continue
        signs = {t: np.sign(c["diff"]) for t, c in res.items()}
        ps = {t: c["p"] for t, c in res.items()}
        same = len(set(signs.values())) == 1 and 0 not in signs.values()
        both_sig = all(p < 0.05 for p in ps.values())
        if same and both_sig:
            v = "REPLICATED — same direction, both tissues significant"
        elif same:
            v = "DIRECTIONALLY CONSISTENT — same sign, not both significant"
        else:
            v = "NOT REPLICATED — sign reverses between tissues (confound signature)"
        detail = "  ".join(f"{t}:{'+' if signs[t]>0 else '-'}(p={ps[t]:.3f})" for t in sorted(res))
        print(f"  {label:<24} {v}\n  {'':<24} {detail}")

    print(f"\n  -> {args.out}")


if __name__ == "__main__":
    sys.exit(main())
