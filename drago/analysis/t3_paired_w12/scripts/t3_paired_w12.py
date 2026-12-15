#!/usr/bin/env python3
"""T3 on W1 + W2: paired-by-transcript structural comparison, novel vs its FPM partner.

Same pre-specified analysis as t3_paired_w1/scripts/t3_paired_w1.py (W1 results stay frozen there),
extended to the whole paired set. W1 holds one random novel per gene x category; W2 holds the rest
(all partners are in W1), so a gene x category can now hold several pairs, often sharing a partner.
The changes all follow from that: the unit of every test is the gene.
  pair       = novel structure (IPM / NPE / NPC, block 'paired') + its ref_struct_id FPM.
  deltas     = novel - partner for mean pLDDT, pTM, disorder_frac (pLDDT < 50).
  primary    = pairs where neither side is a single-sequence fold (msa_depth <= 1); flagged
               pairs enter a sensitivity run only.
  tests      = Wilcoxon signed-rank over genes on the gene-mean delta, per category and pooled,
               Holm over 3 categories x 3 metrics; median delta over pairs with a gene-cluster
               bootstrap 95% CI.
               Mixed model delta ~ 0 + category + log10 reads + log10 aa length + (1 | gene),
               covariates centred, so each category term = mean delta at average reads/length.
               Sensitivity model adds the partner's pLDDT (room to fall / regression to mean).
  labels     = destabilised dpLDDT <= -10 (primary), -5, -15, flip (partner >= 70, novel < 70),
               dpTM <= -0.1; the opposite tail (dpLDDT >= +10) is reported as the symmetric control.
               Rates over pairs (= the classifier's training prevalence) and gene-weighted.
  well-fold  = pLDDT >= 70 and pTM >= 0.5; lost / gained counts over pairs; test = sign test over
               genes (more pairs lost than gained vs the reverse), the cluster version of the W1
               exact McNemar.
  by wave    = W1 (random, one per gene x category) vs W2 (the extra pairs of multi-pair genes),
               a consistency check; W2 is not a random sample of pairs.
  descriptive strata: novel read bin, partner pLDDT bin, fraction of partner kept, NPE elements, wave,
               pairs per gene x category.
AF metrics are read relative to the partner only never as absolute evidence.
"""
import argparse
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HOME = "/lustre/home/i2sysbio/iheslenji"
CATS = ["IPM", "NPE", "NPC"]
METRICS = [("d_plddt", "mean_plddt"), ("d_ptm", "ptm"), ("d_disorder", "disorder_frac")]
SEED = 20261030
NBOOT = 2000

ap = argparse.ArgumentParser()
ap.add_argument("--results", nargs="+", default=[f"W1={HOME}/af3/results/w1_af3.tsv",
                                                 f"W2={HOME}/af3/results/w2/w1_af3.tsv"],
                help="WAVE=path of merged d06e tables; partners must be in one of them")
ap.add_argument("--features", default=f"{HOME}/analysis/act3_features/brain/features.tsv.gz")
ap.add_argument("--out", default=f"{HOME}/analysis/t3_paired_w12/out")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
rng = np.random.default_rng(SEED)
lines = []


def say(s=""):
    print(s)
    lines.append(s)


# ---------------------------------------------------------------- pairs
tabs = []
for spec in args.results:
    wave, path = spec.split("=", 1)
    t = pd.read_csv(path, sep="\t")
    t.insert(0, "wave", wave)
    tabs.append(t)
w = pd.concat(tabs, ignore_index=True)
assert not w.struct_id.duplicated().any(), "struct_id in more than one results table"
nov = w[(w.block == "paired") & (w.category != "FPM")].copy()
part = w.set_index("struct_id")
assert nov.ref_struct_id.isin(part.index).all(), "novel without a folded partner"
p = part.loc[nov.ref_struct_id]
assert (p.category.values == "FPM").all() and (p.gene_id.values == nov.gene_id.values).all()
assert not nov[nov.wave == "W1"].duplicated(["gene_id", "category"]).any(), "W1 should hold one pair per gene x category"

keep = ["mean_plddt", "ptm", "disorder_frac", "msa_depth", "n_templates", "aa_len", "n_reads", "well_folded"]
pairs = nov[["struct_id", "wave", "category", "gene_id", "gene_name", "ref_struct_id"] + keep].reset_index(drop=True)
for c in keep:
    pairs["p_" + c] = p[c].values
for d, m in METRICS:
    pairs[d] = pairs[m] - pairs["p_" + m]
pairs["single_seq"] = (pairs.msa_depth <= 1) | (pairs.p_msa_depth <= 1)
pairs["d_log10_msa"] = np.log10(pairs.msa_depth.clip(lower=1)) - np.log10(pairs.p_msa_depth.clip(lower=1))
pairs["len_ratio"] = pairs.aa_len / pairs.p_aa_len
pairs["pairs_in_gene_cat"] = pairs.groupby(["gene_id", "category"]).struct_id.transform("size")

f = pd.read_csv(args.features, sep="\t", usecols=["row_id", "partner_id", "protein_subtype", "frac_kept", "frac_samples"],
                dtype={"partner_id": str})
f = f.set_index("row_id").loc[pairs.struct_id]
assert (f.partner_id.values == pairs.ref_struct_id.values).all(), "features partner != AF3 partner"
pairs["protein_subtype"] = f.protein_subtype.values
pairs["frac_kept"] = f.frac_kept.values
pairs["frac_samples"] = f.frac_samples.values

pairs["destab10"] = pairs.d_plddt <= -10
pairs["destab5"] = pairs.d_plddt <= -5
pairs["destab15"] = pairs.d_plddt <= -15
pairs["flip"] = (pairs.p_mean_plddt >= 70) & (pairs.mean_plddt < 70)
pairs["destab_ptm"] = pairs.d_ptm.round(2) <= -0.10  # audit 2026-11-17: pTM has 2 dp, exact ties at -0.10 (v1: float compare)
pairs["improved10"] = pairs.d_plddt >= 10
pairs["wf"] = (pairs.mean_plddt >= 70) & (pairs.ptm >= 0.5)
pairs["p_wf"] = (pairs.p_mean_plddt >= 70) & (pairs.p_ptm >= 0.5)
pairs.to_csv(f"{args.out}/pairs.tsv", sep="\t", index=False, float_format="%.4f")

prim = pairs[~pairs.single_seq]
WAVES = list(pairs.wave.unique())

say("T3 on W1 + W2: novel structure vs its transcript's FPM partner (AF3, MMseqs2 MSA route)")
say("input " + ", ".join(args.results))
say(f"pairs {len(pairs):,} ({', '.join(f'{c} {(pairs.category == c).sum():,}' for c in CATS)}), "
    f"genes {pairs.gene_id.nunique():,}, FPM partners {pairs.ref_struct_id.nunique():,}")
say("by wave: " + "; ".join(f"{wv} " + ", ".join(f"{c} {((pairs.wave == wv) & (pairs.category == c)).sum():,}" for c in CATS)
                            for wv in WAVES))
say(f"single-sequence pairs (msa_depth <= 1 on either side) excluded from primary: {pairs.single_seq.sum()} "
    f"({', '.join(f'{c} {(pairs.single_seq & (pairs.category == c)).sum()}' for c in CATS)})")
say(f"primary set {len(prim):,}")
say("gene x category cells (primary): " + ", ".join(
    f"{c} {prim[prim.category == c].gene_id.nunique():,} genes, median {prim[prim.category == c].groupby('gene_id').size().median():.0f}"
    f" / max {prim[prim.category == c].groupby('gene_id').size().max()} pairs per gene" for c in CATS))
say("every test below is over genes (gene-mean delta) or gene-clustered; pair-level rates are descriptive")


# ---------------------------------------------------------------- per-category deltas
def boot_median(x, groups):
    """Gene-cluster bootstrap of the pair-level median: resample genes, take the median of the
    concatenated pairs. Done as a weighted median (weight = times the gene was drawn), which equals
    np.median of the concatenation exactly."""
    x = np.asarray(x, float)
    gidx = pd.factorize(np.asarray(groups))[0]
    order = np.argsort(x, kind="stable")
    xs, gs = x[order], gidx[order]
    ng = gidx.max() + 1
    draws = rng.multinomial(ng, np.full(ng, 1.0 / ng), size=NBOOT).astype(np.int32)   # NBOOT x genes
    cum = np.cumsum(draws[:, gs], axis=1)                                              # NBOOT x pairs
    n = cum[:, -1]
    k1, k2 = (n + 1) // 2, n // 2 + 1                    # 1-based order statistics of np.median
    i1 = (cum >= k1[:, None]).argmax(axis=1)
    i2 = (cum >= k2[:, None]).argmax(axis=1)
    meds = (xs[i1] + xs[i2]) / 2
    return np.percentile(meds, [2.5, 97.5])


def delta_table(df, tag):
    rows = []
    for d, m in METRICS:
        for c in CATS + ["all"]:
            s = df if c == "all" else df[df.category == c]
            x = s[d].values
            gm = s.groupby("gene_id")[d].mean().values
            ci = boot_median(x, s.gene_id.values)
            wil = stats.wilcoxon(gm, zero_method="wilcox") if np.any(gm != 0) else None
            rows.append(dict(set=tag, metric=d, category=c, n=len(x), n_genes=s.gene_id.nunique(),
                             novel_median=np.median(s[m]), partner_median=np.median(s["p_" + m]),
                             d_median=np.median(x), ci_lo=ci[0], ci_hi=ci[1], d_mean=np.mean(x),
                             gene_mean_median=np.median(gm), frac_neg=np.mean(x < 0),
                             wilcoxon_p=wil.pvalue if wil else np.nan))
    t = pd.DataFrame(rows)
    per = t.category != "all"
    t.loc[per, "p_holm"] = multipletests(t.loc[per, "wilcoxon_p"], method="holm")[1]
    return t


dt = pd.concat([delta_table(prim, "primary"), delta_table(pairs, "incl_single_seq")]
               + [delta_table(prim[prim.wave == wv], f"wave_{wv}") for wv in WAVES])
dt.to_csv(f"{args.out}/deltas.tsv", sep="\t", index=False, float_format="%.4g")

say()
say("1. paired deltas (novel - FPM partner), primary set; median over pairs [gene-cluster bootstrap 95% CI];")
say("   Wilcoxon signed-rank over genes on the gene-mean delta, Holm over 3 categories x 3 metrics")
fmt = {"d_plddt": "{:+.2f}", "d_ptm": "{:+.3f}", "d_disorder": "{:+.3f}"}
for d, _ in METRICS:
    say(f"  {d}")
    for _, r in dt[(dt.set == "primary") & (dt.metric == d)].iterrows():
        ff = fmt[d]
        holm = "" if r.category == "all" else f"  holm {r.p_holm:.2g}"
        say(f"    {r.category:4s} n {r.n:6,} ({r.n_genes:5,} genes)  novel {r.novel_median:7.3f}  partner {r.partner_median:7.3f}  "
            f"median d {ff.format(r.d_median)} [{ff.format(r.ci_lo)}, {ff.format(r.ci_hi)}]  "
            f"gene-mean median {ff.format(r.gene_mean_median)}  mean {ff.format(r.d_mean)}  "
            f"below 0 {100 * r.frac_neg:4.1f}%  p {r.wilcoxon_p:.2g}{holm}")
s2 = dt[(dt.set == "incl_single_seq") & (dt.metric == "d_plddt")]
say("  sensitivity, single-sequence pairs included (d_plddt median): "
    + ", ".join(f"{r.category} {r.d_median:+.2f}" for _, r in s2.iterrows()))
say("  by wave (d_plddt median [CI], n):")
for wv in WAVES:
    s3 = dt[(dt.set == f"wave_{wv}") & (dt.metric == "d_plddt")]
    say(f"    {wv}: " + ", ".join(f"{r.category} {r.d_median:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}] ({r.n:,})"
                                for _, r in s3.iterrows()))

# ---------------------------------------------------------------- labels
lab_cols = [("destab10", "dpLDDT <= -10 (primary label)"), ("destab5", "dpLDDT <= -5"),
            ("destab15", "dpLDDT <= -15"), ("flip", "flip (partner >= 70, novel < 70)"),
            ("destab_ptm", "dpTM <= -0.1"), ("improved10", "dpLDDT >= +10 (opposite tail)")]
lt = []
for c in CATS + ["all"]:
    s = prim if c == "all" else prim[prim.category == c]
    gw = s.groupby("gene_id")[[k for k, _ in lab_cols]].mean().mean()
    lt.append(dict(category=c, wave="all", n=len(s), n_genes=s.gene_id.nunique(), n_destab10=int(s.destab10.sum()),
                   **{k: s[k].mean() for k, _ in lab_cols}, **{k + "_gene_w": gw[k] for k, _ in lab_cols}))
    for wv in WAVES:
        sw = s[s.wave == wv]
        lt.append(dict(category=c, wave=wv, n=len(sw), n_genes=sw.gene_id.nunique(), n_destab10=int(sw.destab10.sum()),
                       **{k: sw[k].mean() for k, _ in lab_cols}))
lt = pd.DataFrame(lt)
lt.to_csv(f"{args.out}/labels.tsv", sep="\t", index=False, float_format="%.4f")
la = lt[lt.wave == "all"].set_index("category")
say()
say("2. label rates, primary set (% of pairs; in brackets gene-weighted = mean of gene-mean rates)")
say("   " + " " * 34 + "".join(f" {c:>12s}" for c in CATS + ["all"]))
for k, name in lab_cols:
    say(f"   {name:34s}" + "".join(f" {100 * la.loc[c, k]:5.1f} ({100 * la.loc[c, k + '_gene_w']:4.1f})" for c in CATS + ["all"]))
say("   n pairs" + " " * 27 + "".join(f" {int(la.loc[c, 'n']):12,}" for c in CATS + ["all"]))
say("   n positive (dpLDDT <= -10)" + " " * 8 + "".join(f" {int(la.loc[c, 'n_destab10']):12,}" for c in CATS + ["all"]))
for wv in WAVES:
    lw = lt[lt.wave == wv].set_index("category")
    say(f"   primary label by wave, {wv}: " + ", ".join(
        f"{c} {100 * lw.loc[c, 'destab10']:.1f}% (n {int(lw.loc[c, 'n']):,})" for c in CATS + ["all"]))

# ---------------------------------------------------------------- well-folded, gene sign test
say()
say("3. well-folded (pLDDT >= 70 and pTM >= 0.5), novel vs its partner, primary set;")
say("   lost / gained over pairs; sign test over genes (genes net-lost vs net-gained)")
wf_rows = []
for c in CATS + ["all"]:
    s = prim if c == "all" else prim[prim.category == c]
    lost = (s.p_wf & ~s.wf).astype(int)     # partner well-folded, novel not
    gain = (~s.p_wf & s.wf).astype(int)     # novel well-folded, partner not
    net = lost.groupby(s.gene_id).sum() - gain.groupby(s.gene_id).sum()
    gl, gg = int((net > 0).sum()), int((net < 0).sum())
    pv = stats.binomtest(gl, gl + gg, 0.5).pvalue if gl + gg else np.nan
    wf_rows.append(dict(category=c, n=len(s), novel_wf=s.wf.mean(), partner_wf=s.p_wf.mean(),
                        lost=int(lost.sum()), gained=int(gain.sum()), genes_net_lost=gl, genes_net_gained=gg, sign_p=pv))
    say(f"   {c:4s} n {len(s):6,}  novel {100 * s.wf.mean():5.1f}%  partner {100 * s.p_wf.mean():5.1f}%  "
        f"lost {int(lost.sum()):5,}  gained {int(gain.sum()):5,}  genes net lost {gl:5,} / gained {gg:5,}  p {pv:.2g}")
pd.DataFrame(wf_rows).to_csv(f"{args.out}/well_folded.tsv", sep="\t", index=False, float_format="%.4g")

# ---------------------------------------------------------------- mixed models
say()
say("4. mixed model, primary set: delta ~ 0 + category + log10 reads + log10 aa length + (1 | gene)")
say("   (covariates centred on the primary set; category term = mean delta at average reads / length;")
say("   pairs sharing a partner sit in the same gene, so the gene intercept also absorbs the partner)")
mm = prim.copy()
mm["lr"] = np.log10(mm.n_reads) - np.log10(mm.n_reads).mean()
mm["ll"] = np.log10(mm.aa_len) - np.log10(mm.aa_len).mean()
mm["pp"] = (mm.p_mean_plddt - mm.p_mean_plddt.mean()) / 10
mm_rows = []
for d, _ in METRICS:
    for tag, form in [("primary", f"{d} ~ 0 + C(category) + lr + ll"),
                      ("plus_partner_plddt", f"{d} ~ 0 + C(category) + lr + ll + pp")]:
        # lbfgs alone lands on a singular optimum on W1 (gene var 0, NaN CIs); bfgs, powell and
        # nm agree with each other and with OLS + gene-clustered SEs (checked 2026-10-28)
        fit = smf.mixedlm(form, mm, groups=mm["gene_id"]).fit(reml=True, method=["bfgs", "powell"], maxiter=5000)
        ci = fit.conf_int()
        assert fit.converged and np.isfinite(ci.loc[fit.fe_params.index].values).all(), f"mixed model failed: {d} {tag}"
        ols = smf.ols(form, mm).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(mm.gene_id)[0]})
        oci = ols.conf_int()
        for term in ols.params.index:
            mm_rows.append(dict(metric=d, model=tag + "_ols_cluster", term=term, coef=ols.params[term],
                                ci_lo=oci.loc[term, 0], ci_hi=oci.loc[term, 1], p=ols.pvalues[term],
                                gene_var=np.nan, resid_var=ols.scale, converged=True))
        for term in fit.fe_params.index:
            mm_rows.append(dict(metric=d, model=tag, term=term, coef=fit.fe_params[term],
                                ci_lo=ci.loc[term, 0], ci_hi=ci.loc[term, 1], p=fit.pvalues[term],
                                gene_var=float(fit.cov_re.iloc[0, 0]), resid_var=fit.scale,
                                converged=fit.converged))
        if tag == "primary" or d == "d_plddt":
            say(f"   {d} [{tag}]  gene var {float(fit.cov_re.iloc[0, 0]):.3g}  resid var {fit.scale:.3g}"
                f"  converged {fit.converged}")
            for term in fit.fe_params.index:
                name = term.replace("C(category)[", "").replace("]", "")
                name = {"lr": "log10 reads (per x10)", "ll": "log10 aa len (per x10)",
                        "pp": "partner pLDDT (per +10)"}.get(name, name)
                say(f"      {name:24s} {fit.fe_params[term]:+9.4f} [{ci.loc[term, 0]:+.4f}, {ci.loc[term, 1]:+.4f}]"
                    f"  p {fit.pvalues[term]:.2g}   OLS-cluster {ols.params[term]:+.4f}")
pd.DataFrame(mm_rows).to_csv(f"{args.out}/mixed_models.tsv", sep="\t", index=False, float_format="%.5g")

# ---------------------------------------------------------------- descriptive strata
say()
say("5. descriptive strata, primary set: median dpLDDT / % dpLDDT <= -10 (n pairs)")
prim = prim.copy()
prim["read_bin"] = pd.cut(prim.n_reads, [1, 2, 5, 20, np.inf], labels=["2", "3-5", "6-20", ">20"])
prim["partner_bin"] = pd.cut(prim.p_mean_plddt, [0, 50, 70, 90, 101], right=False,
                             labels=["<50", "50-70", "70-90", ">=90"])
prim["kept_bin"] = pd.cut(prim.frac_kept, [-0.01, 0.5, 0.8, 0.95, 1.0], labels=["<=0.5", "0.5-0.8", "0.8-0.95", ">0.95"])
prim["wave_bin"] = pd.Categorical(prim.wave, categories=WAVES)
prim["cell_bin"] = pd.cut(prim.pairs_in_gene_cat, [0, 1, 3, 10, np.inf], labels=["1", "2-3", "4-10", ">10"])
strata = []
for col, title in [("read_bin", "novel reads"), ("partner_bin", "partner pLDDT"), ("kept_bin", "fraction of partner kept"),
                   ("wave_bin", "wave"), ("cell_bin", "pairs in the gene x category")]:
    say(f"   by {title}")
    for c in CATS:
        cells = []
        for lev in prim[col].cat.categories:
            s = prim[(prim.category == c) & (prim[col] == lev)]
            if len(s):
                strata.append(dict(stratum=col, level=lev, category=c, n=len(s),
                                   d_median=s.d_plddt.median(), destab10=s.destab10.mean()))
                cells.append(f"{lev}: {s.d_plddt.median():+.1f} / {100 * s.destab10.mean():.0f}% ({len(s)})")
        say(f"     {c:4s} " + "  ".join(cells))
npe = prim[prim.category == "NPE"]
say("   NPE by novel element (from protein_subtype; not exclusive)")
for el in ["novel_nterm", "novel_splice", "novel_cterm", "mono-exon"]:
    s = npe[npe.protein_subtype.str.contains(el, regex=False)]
    strata.append(dict(stratum="npe_element", level=el, category="NPE", n=len(s),
                       d_median=s.d_plddt.median(), destab10=s.destab10.mean()))
    say(f"     {el:13s} n {len(s):6,}  median d {s.d_plddt.median():+.2f}  destab10 {100 * s.destab10.mean():.1f}%")
pd.DataFrame(strata).to_csv(f"{args.out}/strata.tsv", sep="\t", index=False, float_format="%.4g")

say()
say("6. checks")
say(f"   median novel / partner reads: " + ", ".join(
    f"{c} {prim[prim.category == c].n_reads.median():.0f} / {prim[prim.category == c].p_n_reads.median():.0f}" for c in CATS))
say(f"   median aa length ratio novel/partner: " + ", ".join(
    f"{c} {prim[prim.category == c].len_ratio.median():.2f}" for c in CATS))
say(f"   median d log10 MSA depth: " + ", ".join(
    f"{c} {prim[prim.category == c].d_log10_msa.median():+.3f}" for c in CATS))
say(f"   Spearman dpLDDT vs d log10 MSA depth: " + ", ".join(
    f"{c} {stats.spearmanr(prim[prim.category == c].d_plddt, prim[prim.category == c].d_log10_msa)[0]:+.2f}" for c in CATS))
say(f"   single-sequence novel folds: {', '.join(pairs[pairs.msa_depth <= 1].struct_id)}")

say()
say("caveats: AF metrics are confidence of the predicted fold, read relative to the partner only; high pLDDT")
say("does not show the protein exists in vivo, and low pLDDT can be real intrinsic disorder.")
say("W1 + W2 = every paired novel structure of the fold set; IPM is what survived the read-error drops")
say("(rule B + 5' fragments), not IPM at large. Genes with many novel structures weigh more in pair-level")
say("medians and label rates; tests are over genes. Novel structures have far fewer reads than their")
say("partners (see checks); reads enter the mixed model as a covariate. Whole-chain pLDDT favours")
say("truncations that shed disordered termini: see the region-matched T3b.")

with open(f"{args.out}/summary.txt", "w") as fh:
    fh.write("\n".join(lines) + "\n")

# ---------------------------------------------------------------- figures
colors = {"IPM": "#4C78A8", "NPE": "#E45756", "NPC": "#54A24B"}
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for c in CATS:
    x = prim[prim.category == c].d_plddt
    ax[0].hist(x, bins=np.arange(-80, 61, 2.5), histtype="step", density=True, color=colors[c], label=f"{c} (n={len(x):,})")
ax[0].axvline(0, color="grey", lw=0.8)
ax[0].axvline(-10, color="grey", lw=0.8, ls="--")
ax[0].set_xlabel("dpLDDT (novel - FPM partner)")
ax[0].set_ylabel("density")
ax[0].legend(frameon=False)
for c in CATS:
    s = prim[prim.category == c]
    ax[1].scatter(s.p_mean_plddt, s.mean_plddt, s=2, alpha=0.2, color=colors[c], label=c)
ax[1].plot([20, 100], [20, 100], color="grey", lw=0.8)
ax[1].set_xlabel("FPM partner pLDDT")
ax[1].set_ylabel("novel pLDDT")
ax[1].legend(frameon=False, markerscale=4)
st = pd.DataFrame(strata)
st = st[st.stratum == "partner_bin"]
for i, c in enumerate(CATS):
    s = st[st.category == c]
    ax[2].bar(np.arange(len(s)) + (i - 1) * 0.27, 100 * s.destab10, width=0.27, color=colors[c], label=c)
    ax[2].set_xticks(np.arange(len(s)))
    ax[2].set_xticklabels(s.level)
ax[2].set_xlabel("FPM partner pLDDT bin")
ax[2].set_ylabel("% dpLDDT <= -10")
ax[2].legend(frameon=False)
fig.tight_layout()
fig.savefig(f"{args.out}/t3_w12_dplddt.png", dpi=150)
fig.savefig(f"{args.out}/t3_w12_dplddt.pdf")
print("done")
