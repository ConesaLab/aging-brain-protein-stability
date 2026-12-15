#!/usr/bin/env python3
"""T3b on W1 + W2: region-matched pLDDT sensitivity (the frozen whole-chain label is unchanged).

Same deltas as t3_paired_w1/scripts/t3b_region_matched.py (W1 results stay frozen there), on the
pairs.tsv of t3_paired_w12.py. From the m04 partner->novel global alignment
(act3_features/brain/aln_blocks.tsv.gz, half-open blocks t0-t1:q0-q1, partner = t, novel = q):
  d_kept    = novel whole-chain mean pLDDT - partner mean pLDDT over the partner residues the novel
              keeps (identical aligned positions).
  d_matched = mean over identical aligned residue pairs of (novel pLDDT - partner pLDDT); novel-only
              residues (new segments, frameshifted tails) are summarised separately.
A gene x category can hold several pairs (W2), so as in t3_paired_w12: median over pairs with a
gene-cluster bootstrap CI, Wilcoxon over genes on the gene-mean delta, Holm over 3 categories x the
2 new deltas; primary set excludes single-sequence pairs.
"""
import argparse
import gzip

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

HOME = "/lustre/home/i2sysbio/iheslenji"
CATS = ["IPM", "NPE", "NPC"]
NBOOT = 2000
ap = argparse.ArgumentParser()
ap.add_argument("--t3", default=f"{HOME}/analysis/t3_paired_w12/out", help="t3_paired_w12 output dir (read + write)")
ap.add_argument("--per_residue", nargs="+", default=[f"{HOME}/af3/results/w1_per_residue.tsv.gz",
                                                     f"{HOME}/af3/results/w2/w1_per_residue.tsv.gz"])
ap.add_argument("--min_run", type=int, default=1,
                help="count an aligned identical residue as matched only inside an identity run >= this length "
                     "(1 = v1 behaviour; 5 = audit 2026-11-17 fix for chance identities in misaligned m04 blocks)")
ap.add_argument("--tag", default="", help="suffix for output files, e.g. _run5")
args = ap.parse_args()
T3 = args.t3
TAG = args.tag


def runs_at_least(same, k):
    """Keep True positions only inside runs of consecutive True of length >= k."""
    if k <= 1:
        return same
    keep = np.zeros_like(same)
    i, n = 0, len(same)
    while i < n:
        if same[i]:
            j = i
            while j < n and same[j]:
                j += 1
            if j - i >= k:
                keep[i:j] = True
            i = j
        else:
            i += 1
    return keep
rng = np.random.default_rng(20261030)
lines = []


def say(s=""):
    print(s)
    lines.append(s)


pairs = pd.read_csv(f"{T3}/pairs.tsv", sep="\t")
need = set(pairs.struct_id) | set(pairs.ref_struct_id)

plddt = {}
for path in args.per_residue:
    with gzip.open(path, "rt") as fh:
        next(fh)
        for ln in fh:
            sid, v = ln.rstrip("\n").split("\t")
            if sid in need:
                assert sid not in plddt, "per-residue row in more than one file: " + sid
                plddt[sid] = np.array(v.split(","), float)
assert need <= plddt.keys(), "per-residue pLDDT missing"

seq, name = {}, None
for ln in open(f"{HOME}/analysis/act3_features/brain/seqs.fasta"):
    if ln.startswith(">"):
        name = ln[1:].split()[0]
        seq[name] = []
    else:
        seq[name].append(ln.strip())
seq = {k: "".join(v) for k, v in seq.items() if k in need}

blk = pd.read_csv(f"{HOME}/analysis/act3_features/brain/aln_blocks.tsv.gz", sep="\t", keep_default_na=False).set_index("row_id")
blk = blk.loc[pairs.struct_id]
assert (blk.partner_id.values == pairs.ref_struct_id.values).all()

rows = []
for sid, pid, b in zip(pairs.struct_id, pairs.ref_struct_id, blk.blocks):
    q, p = seq[sid], seq[pid]
    qv, pv = plddt[sid], plddt[pid]
    assert len(qv) == len(q) and len(pv) == len(p), f"length mismatch {sid}/{pid}"
    kp = np.zeros(len(p), bool)
    kq = np.zeros(len(q), bool)
    dm = []
    for part in filter(None, b.split(";")):
        (t0, t1), (q0, q1) = (tuple(map(int, x.split("-"))) for x in part.split(":"))
        same = np.frombuffer(p[t0:t1].encode(), "S1") == np.frombuffer(q[q0:q1].encode(), "S1")
        same = runs_at_least(same, args.min_run)
        kp[t0:t1] |= same
        kq[q0:q1] |= same
        dm.append((qv[q0:q1] - pv[t0:t1])[same])
    dm = np.concatenate(dm) if dm else np.array([])
    rows.append(dict(struct_id=sid, n_matched=int(kp.sum()),
                     p_kept_plddt=pv[kp].mean() if kp.any() else np.nan,
                     p_lost_plddt=pv[~kp].mean() if (~kp).any() else np.nan,
                     q_shared_plddt=qv[kq].mean() if kq.any() else np.nan,
                     q_novel_plddt=qv[~kq].mean() if (~kq).any() else np.nan,
                     n_novel_res=int((~kq).sum()),
                     d_matched=dm.mean() if len(dm) else np.nan))
r = pairs.merge(pd.DataFrame(rows), on="struct_id")
r["d_kept"] = r.mean_plddt - r.p_kept_plddt
r.to_csv(f"{T3}/pairs_region{TAG}.tsv", sep="\t", index=False, float_format="%.4f")
prim = r[~r.single_seq & r.n_matched.gt(0)]

say(f"T3b on W1 + W2: region-matched pLDDT sensitivity (frozen whole-chain label unchanged); identity-run minimum {args.min_run} aa")
say(f"pairs {len(r):,}; primary (not single-sequence, >= 1 identical aligned residue) {len(prim):,}; "
    f"no shared residue {int((r.n_matched == 0).sum())}")
say()
say("1. partner pLDDT split by what the novel keeps / loses (medians over pairs)")
for c in CATS:
    s = prim[prim.category == c]
    say(f"   {c}  partner whole {s.p_mean_plddt.median():5.1f}  kept {s.p_kept_plddt.median():5.1f}  "
        f"lost {s.p_lost_plddt.median():5.1f}   novel whole {s.mean_plddt.median():5.1f}  shared {s.q_shared_plddt.median():5.1f}  "
        f"novel-only {s.q_novel_plddt.median():5.1f} (pairs with novel-only residues {int((s.n_novel_res > 0).sum()):,})")


def boot_median(x, groups):
    """Gene-cluster bootstrap of the pair-level median (weighted-median form, see t3_paired_w12)."""
    gidx = pd.factorize(np.asarray(groups))[0]
    order = np.argsort(x, kind="stable")
    xs, gs = x[order], gidx[order]
    ng = gidx.max() + 1
    draws = rng.multinomial(ng, np.full(ng, 1.0 / ng), size=NBOOT).astype(np.int32)
    cum = np.cumsum(draws[:, gs], axis=1)
    n = cum[:, -1]
    i1 = (cum >= ((n + 1) // 2)[:, None]).argmax(axis=1)
    i2 = (cum >= (n // 2 + 1)[:, None]).argmax(axis=1)
    return np.percentile((xs[i1] + xs[i2]) / 2, [2.5, 97.5])


say()
say("2. deltas, primary set: median over pairs [gene-cluster bootstrap 95% CI], Wilcoxon over genes on the")
say("   gene-mean delta, Holm over 3 categories x 2 deltas")
out = []
for d in ["d_plddt", "d_kept", "d_matched"]:
    for c in CATS:
        s = prim[(prim.category == c) & prim[d].notna()]
        x = s[d].values
        gm = s.groupby("gene_id")[d].mean().values
        ci = boot_median(x, s.gene_id.values)
        out.append(dict(delta=d, category=c, n=len(x), n_genes=len(gm), med=np.median(x), ci_lo=ci[0], ci_hi=ci[1],
                        avg=x.mean(), gene_mean_median=np.median(gm), le_m10=np.mean(x <= -10), ge_p10=np.mean(x >= 10),
                        p=stats.wilcoxon(gm).pvalue))
out = pd.DataFrame(out)
new = out.delta != "d_plddt"
out.loc[new, "p_holm"] = multipletests(out.loc[new, "p"], method="holm")[1]
out.to_csv(f"{T3}/deltas_region{TAG}.tsv", sep="\t", index=False, float_format="%.4g")
label = {"d_plddt": "whole chain (T3)", "d_kept": "vs partner kept region", "d_matched": "matched residues"}
for d in ["d_plddt", "d_kept", "d_matched"]:
    say(f"   {label[d]}")
    for _, o in out[out.delta == d].iterrows():
        holm = f"  holm {o.p_holm:.2g}" if d != "d_plddt" else ""
        say(f"     {o.category}  n {o.n:6,} ({o.n_genes:5,} genes)  median {o.med:+6.2f} [{o.ci_lo:+.2f}, {o.ci_hi:+.2f}]  "
            f"gene-mean median {o.gene_mean_median:+6.2f}  mean {o.avg:+6.2f}  "
            f"<= -10 {100 * o.le_m10:4.1f}%  >= +10 {100 * o.ge_p10:4.1f}%  p {o.p:.2g}{holm}")

say()
say("3. agreement with the frozen label (dpLDDT <= -10) per category")
for c in CATS:
    s = prim[prim.category == c]
    a, b = s.d_plddt <= -10, s.d_kept <= -10
    say(f"   {c}  whole-chain {int(a.sum()):5,}  kept-region {int(b.sum()):5,}  both {int((a & b).sum()):5,}  "
        f"Spearman d_plddt vs d_kept {stats.spearmanr(s.d_plddt, s.d_kept)[0]:+.2f}, vs d_matched "
        f"{stats.spearmanr(s.d_plddt, s.d_matched, nan_policy='omit')[0]:+.2f}")

say()
say("4. by wave (median d_kept / d_matched, n)")
for wv in prim.wave.unique():
    s = prim[prim.wave == wv]
    say(f"   {wv}: " + ", ".join(f"{c} {s[s.category == c].d_kept.median():+.2f} / {s[s.category == c].d_matched.median():+.2f}"
                                 f" ({(s.category == c).sum():,})" for c in CATS))

with open(f"{T3}/summary_region{TAG}.txt", "w") as fh:
    fh.write("\n".join(lines) + "\n")
print("done")
