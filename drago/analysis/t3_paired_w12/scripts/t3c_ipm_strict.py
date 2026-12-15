#!/usr/bin/env python3
"""T3c (audit 2026-11-17, item B2): split IPM into strict N-terminal truncations and IPM that also carry a novel element.

p14 returns IPM whenever its N-terminal truncation test fires, also in branches where the C-terminus or the splice
chain is novel (p14_sqanti_protein.py: FSM/ISM 'both ends differ', NIC, NNC), and then writes subtype 'ntrunc'.
IPM_strict = category_cds IPM whose rep protein has pr_splice_cat in {full-splice_match, incomplete-splice_match}
             and pr_cterm_gene_diff == 0 (known splice chain, known C-terminus): a pure N-terminal truncation.
IPM_novel  = the other category_cds IPM (truncated AND novel splice or C-terminus).
Reports the T3 statistics (whole-chain dpLDDT, destab10, T3b d_kept / d_matched with the identity-run >= 5 rule) for
IPM_strict, IPM_novel, NPE, NPC and for NPE + IPM_novel; plus the classifier's single-model OOF AUPRC per group.
Input --cols: per-protein p14 columns exported from Garnatxa protein_categories.tsv (protein_id, pr_splice_cat,
pr_cterm_gene_diff, ...). Reads outputs only; no AF3 rerun, no model refit.
"""
import argparse

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score

H = "/lustre/home/i2sysbio/iheslenji"
ap = argparse.ArgumentParser()
ap.add_argument("--cols", required=True, help="protein_categories columns export (tsv/tsv.gz)")
ap.add_argument("--t3", default=f"{H}/analysis/t3_paired_w12/out_v2")
ap.add_argument("--region_tag", default="_run5")
ap.add_argument("--oof", default=f"{H}/analysis/act3_model/out_fix/v1_esm/oof_by_repeat.tsv.gz")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=20261117)
a = ap.parse_args()
L = []


def say(*x):
    s = " ".join(str(v) for v in x); L.append(s); print(s, flush=True)


st = pd.read_csv(f"{H}/af3/inputs/structures.tsv", sep="\t", usecols=["struct_id", "rep_protein", "category_cds"],
                 dtype=str).set_index("struct_id")
pc = pd.read_csv(a.cols, sep="\t", dtype=str, usecols=lambda c: c in ("protein_id", "pr_splice_cat",
                                                                       "pr_cterm_gene_diff", "pr_nterm_gene_diff",
                                                                       "protein_subtype", "category"))
pc = pc.drop_duplicates("protein_id").set_index("protein_id")
pairs = pd.read_csv(f"{a.t3}/pairs.tsv", sep="\t")
reg = pd.read_csv(f"{a.t3}/pairs_region{a.region_tag}.tsv", sep="\t").set_index("struct_id")
pairs = pairs[~pairs.single_seq].copy()
pairs["rep_protein"] = st.rep_protein.reindex(pairs.struct_id).to_numpy()
miss = ~pairs.rep_protein.isin(pc.index)
say(f"T3c IPM split. primary pairs {len(pairs):,}; rep protein missing from --cols: {int(miss.sum())}")
assert miss.sum() == 0, "every rep protein must be in the export"
m = pc.reindex(pairs.rep_protein)
pairs["pr_splice_cat"] = m.pr_splice_cat.to_numpy()
pairs["pr_cterm_gene_diff"] = m.pr_cterm_gene_diff.to_numpy()
ipm = pairs.category == "IPM"
strict = ipm & pairs.pr_splice_cat.isin(["full-splice_match", "incomplete-splice_match"]) \
    & (pd.to_numeric(pairs.pr_cterm_gene_diff, errors="coerce") == 0)
pairs["group3"] = np.where(~ipm, pairs.category, np.where(strict, "IPM_strict", "IPM_novel"))
say("IPM rep proteins by p14 splice category x C-term:")
say(pd.crosstab(pairs[ipm].pr_splice_cat, pd.to_numeric(pairs[ipm].pr_cterm_gene_diff, errors="coerce").eq(0)
                .map({True: "known C-term", False: "novel C-term"})).to_string())
say("IPM_novel vs subtype visible in pairs.tsv (protein_subtype != 'ntrunc' and not 'novel_nterm_known_splice_known_cterm'):")
vis = ~pairs.protein_subtype.isin(["ntrunc", "novel_nterm_known_splice_known_cterm"])
say(pd.crosstab(pairs[ipm].group3, vis[ipm].map({True: "subtype shows novelty", False: "subtype ntrunc-like"})).to_string())
for c in ("d_kept", "d_matched"):
    pairs[c] = reg[c].reindex(pairs.struct_id).to_numpy()
rng = np.random.default_rng(a.seed)
ROWS = []  # v2 2026-11-17: stats also written to ipm_split_stats.tsv (for fig6/fig7 two IPM rows); numbers unchanged


def describe(df, col):
    v = df[col].dropna()
    dd = df.loc[v.index]
    gm = dd.groupby("gene_id")[col].mean()
    genes = gm.index.to_numpy()
    by = {g: x[col].to_numpy() for g, x in dd.groupby("gene_id")}
    meds = [np.median(np.concatenate([by[g] for g in rng.choice(genes, len(genes), replace=True)]))
            for _ in range(a.boot)]
    p = stats.wilcoxon(gm).pvalue if len(gm) > 10 else np.nan
    ROWS.append(dict(metric=col, n=len(v), n_genes=len(gm), median=np.median(v), ci_lo=np.percentile(meds, 2.5),
                     ci_hi=np.percentile(meds, 97.5), gene_mean_median=gm.median(), wilcoxon_p=p))
    return (f"n {len(v):6,} ({len(gm):5,} genes) median {np.median(v):+6.2f} [{np.percentile(meds, 2.5):+.2f}, "
            f"{np.percentile(meds, 97.5):+.2f}] gene-mean median {gm.median():+.2f} p {p:.2g}")


groups = {"IPM (all, as reported)": pairs.category == "IPM", "IPM_strict": pairs.group3 == "IPM_strict",
          "IPM_novel": pairs.group3 == "IPM_novel", "NPE": pairs.category == "NPE", "NPC": pairs.category == "NPC",
          "NPE + IPM_novel": pairs.group3.isin(["NPE", "IPM_novel"])}
for col, lab in (("d_plddt", "whole-chain dpLDDT"), ("d_kept", f"T3b d_kept (identity runs >= 5)"),
                 ("d_matched", f"T3b d_matched (identity runs >= 5)")):
    say(f"\n{lab}  (median [gene-cluster bootstrap 95% CI], Wilcoxon on gene means)")
    for gname, sel in groups.items():
        say(f"  {gname:24s} {describe(pairs[sel], col)}")
        ROWS[-1]["group"] = gname
say("\ndestabilised (dpLDDT <= -10) and opposite tail (>= +10), % of pairs:")
for gname, sel in groups.items():
    x = pairs[sel]
    say(f"  {gname:24s} n {len(x):6,}  <= -10 {100 * (x.d_plddt <= -10).mean():5.1f}%   >= +10 {100 * (x.d_plddt >= 10).mean():5.1f}%")

for c in ("wf", "p_wf", "p_mean_plddt", "q_shared_plddt", "q_novel_plddt", "n_novel_res", "n_matched"):
    pairs[c] = reg[c].reindex(pairs.struct_id).to_numpy()
for gname, sel in groups.items():
    x = pairs[sel]
    ROWS.append(dict(group=gname, metric="destab10_pct", n=len(x), median=100 * (x.d_plddt <= -10).mean()))
    ROWS.append(dict(group=gname, metric="novel_wf_pct", n=len(x), median=100 * x.wf.astype(str).eq("True").mean()))
    ROWS.append(dict(group=gname, metric="partner_wf_pct", n=len(x), median=100 * x.p_wf.astype(str).eq("True").mean()))
pd.DataFrame(ROWS)[["group", "metric", "n", "n_genes", "median", "ci_lo", "ci_hi", "gene_mean_median", "wilcoxon_p"]] \
    .to_csv(f"{a.t3}/ipm_split_stats.tsv", sep="\t", index=False, float_format="%.6g")
o = pd.read_csv(a.oof, sep="\t")
say("\nclassifier (v1_esm, single model = mean over 5 repeats of OOF AUPRC) per group:")
for gname, sel in groups.items():
    ids = set(pairs[sel].struct_id)
    aps = []
    for r, gr in o.groupby("repeat"):
        gr = gr[gr.struct_id.isin(ids)].set_index("struct_id")
        yy = pairs.set_index("struct_id").destab10.reindex(gr.index).astype(int)
        aps.append(average_precision_score(yy, gr.p_m4_hgb))
    say(f"  {gname:24s} AUPRC {np.mean(aps):.3f} (SD {np.std(aps, ddof=1):.3f}), prevalence {pairs[sel].destab10.mean():.3f}")
pairs[["struct_id", "gene_id", "category", "group3", "pr_splice_cat", "pr_cterm_gene_diff", "protein_subtype",
       "d_plddt", "d_kept", "d_matched", "destab10", "wf", "p_wf", "p_mean_plddt", "q_shared_plddt",
       "q_novel_plddt", "n_novel_res", "n_matched"]].to_csv(f"{a.t3}/pairs_ipm_split.tsv", sep="\t", index=False,
                                                              float_format="%.4f")
open(f"{a.t3}/summary_ipm_split.txt", "w").write("\n".join(L) + "\n")
