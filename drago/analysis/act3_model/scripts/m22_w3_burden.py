#!/usr/bin/env python3
"""m22: burden check for the SECONDARY (W3) model; copy of m12 with the W3 config. Same pre-specified bar as v1,
but this model only feeds a sensitivity analysis. Reported for all W3 rows and for unpaired novel only (no "other").
Per sample s, over the W3 rows: burden = sum_i reads_si * x_i / sum_i reads_si, with x = calibrated
cross-fitted P(destabilised) of the chosen model (m11 oof_predictions p_chosen) or the AF3 label. Per-sample reads come
from collapsed_proteins (p12) via protein_to_structure, as m00 (sum must reproduce n_reads).
Gate (pre-specified): Lin's concordance >= 0.8 AND, in each tissue, old - young from predictions has the same sign as
from AF3 labels and lies inside the AF3 95% CI (bootstrap over homology groups). Descriptive (4 vs 4), not the age test."""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m_w3_config import BASE, COLLAPSED, FEATURES_TSV, INPUTS, LABEL

ap = argparse.ArgumentParser()
ap.add_argument("--outdir", default=str(BASE / "out_w3"))
ap.add_argument("--counts", default="", help="precomputed struct x sample counts (TEST ONLY)")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--seed", type=int, default=20261102)
ap.add_argument("--ccc_gate", type=float, default=0.8)
a = ap.parse_args()
out = Path(a.outdir)
L = []


def say(*x):
    s = " ".join(str(v) for v in x); L.append(s); print(s, flush=True)


d = pd.read_csv(out / "dataset.tsv.gz", sep="\t", index_col="struct_id", usecols=["struct_id", "group", "category"])
o = pd.read_csv(out / "oof_predictions.tsv", sep="\t", index_col="struct_id")
assert o.index.equals(d.index)
if a.counts:
    C = pd.read_csv(a.counts, sep="\t", index_col=0).reindex(d.index)
else:
    p2s = pd.read_csv(INPUTS / "protein_to_structure.tsv.gz", sep="\t", usecols=["protein_id", "struct_id"])
    p2s = p2s[p2s.struct_id.isin(d.index)].set_index("protein_id").struct_id
    head = pd.read_csv(COLLAPSED, sep="\t", nrows=0).columns
    # v2 2026-11-09: v1 also summed n_blocks / n_jxn (not samples) -> check 0.0000
    scols = [c for c in head if re.fullmatch(r"n_(cortex|hippo)_(old|young)_PB\d+", c)]
    assert len(scols) == 16, scols
    parts = []
    for ch in pd.read_csv(COLLAPSED, sep="\t", usecols=["protein_id"] + scols, chunksize=1_000_000):
        ch = ch[ch.protein_id.isin(p2s.index)]
        ch["struct_id"] = ch.protein_id.map(p2s)
        parts.append(ch.groupby("struct_id")[scols].sum())
    C = pd.concat(parts).groupby(level=0).sum().reindex(d.index).fillna(0)
    nr = pd.read_csv(FEATURES_TSV, sep="\t", usecols=["row_id", "n_reads"]).set_index("row_id").n_reads
    chk = (C.sum(1) == nr.reindex(d.index)).mean()
    say(f"per-sample reads reproduce n_reads for {chk:.4f} of rows")
    assert chk > 0.999
    C.to_csv(out / "counts_by_sample.tsv.gz", sep="\t")
meta = pd.DataFrame([dict(col=c, tissue=c.split("_")[1], age=c.split("_")[2]) for c in C.columns]).set_index("col")
Cm = C.to_numpy(float)
y = o[LABEL].to_numpy(float)
p = o["p_chosen"].to_numpy(float)
say(f"model: {o.chosen_model.iloc[0]}; rows {len(d):,}; samples {Cm.shape[1]}")


def burden(idx, x):
    c = Cm[idx]
    return (c * x[idx, None]).sum(0) / c.sum(0)


def contrast(b):
    s = pd.Series(b, index=C.columns)
    return {t: s[meta[(meta.tissue == t) & (meta.age == "old")].index].mean()
            - s[meta[(meta.tissue == t) & (meta.age == "young")].index].mean() for t in sorted(meta.tissue.unique())}


allix = np.arange(len(d))
bp, ba = burden(allix, p), burden(allix, y)
mx, my = bp.mean(), ba.mean()
ccc = 2 * np.cov(bp, ba, bias=True)[0, 1] / (bp.var() + ba.var() + (mx - my) ** 2)
r = np.corrcoef(bp, ba)[0, 1]
ps = pd.DataFrame(dict(burden_pred=bp, burden_af3=ba, diff=bp - ba, reads=Cm.sum(0)), index=C.columns).join(meta)
ps.to_csv(out / "burden_check.tsv", sep="\t")
nov = np.flatnonzero(d.category.to_numpy() != "other")
bpn, ban = burden(nov, p), burden(nov, y)
cccn = 2 * np.cov(bpn, ban, bias=True)[0, 1] / (bpn.var() + ban.var() + (bpn.mean() - ban.mean()) ** 2)
say(f"per-sample burden (% of W3 reads not well-folded): AF3 mean {100 * my:.2f}, predicted mean {100 * mx:.2f}")
say(f"unpaired novel only ({len(nov):,} rows): AF3 mean {100 * ban.mean():.2f}, predicted {100 * bpn.mean():.2f}, "
    f"Lin's CCC {cccn:.4f}")
say(f"Lin's CCC {ccc:.4f}; Pearson r {r:.4f}; bias (pred - AF3) mean {100 * (bp - ba).mean():.3f} pp, "
    f"limits of agreement ±{196 * (bp - ba).std(ddof=1):.3f} pp")
say((ps[["tissue", "age", "reads", "burden_af3", "burden_pred", "diff"]]
     .assign(burden_af3=lambda t: 100 * t.burden_af3, burden_pred=lambda t: 100 * t.burden_pred,
             diff=lambda t: 100 * t["diff"]).round(3).to_string()))
g = pd.factorize(d.group)[0]
ug = np.unique(g)
rows_of = {x: np.flatnonzero(g == x) for x in ug}
rng = np.random.default_rng(a.seed)
bA, bP = [], []
for _ in range(a.boot):
    idx = np.concatenate([rows_of[x] for x in rng.choice(ug, len(ug), replace=True)])
    bA.append(contrast(burden(idx, y)))
    bP.append(contrast(burden(idx, p)))
cA, cP = contrast(ba), contrast(bp)
ok = ccc >= a.ccc_gate
say(f"\nold - young per tissue (pp; 95% CI over homology groups):")
for t in cA:
    va, vp = np.array([x[t] for x in bA]), np.array([x[t] for x in bP])
    lo, hi = np.percentile(va, [2.5, 97.5])
    same = np.sign(cA[t]) == np.sign(cP[t])
    inside = lo <= cP[t] <= hi
    ok = ok and same and inside
    say(f"  {t}: AF3 {100 * cA[t]:+.3f} [{100 * lo:+.3f}, {100 * hi:+.3f}]  predicted {100 * cP[t]:+.3f} "
        f"[{100 * np.percentile(vp, 2.5):+.3f}, {100 * np.percentile(vp, 97.5):+.3f}]  same sign {same}, inside AF3 CI {inside}")
say(f"\nGATE {'PASSED' if ok else 'FAILED'} (CCC >= {a.ccc_gate} and both tissue contrasts agree in sign and lie in the AF3 CI)")
(out / "summary_m22.txt").write_text("\n".join(L) + "\n")
