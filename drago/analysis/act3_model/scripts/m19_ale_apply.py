#!/usr/bin/env python3
"""m19: apply the FROZEN Act 3 model to all Alejandro paired novel structures (76,146) and compute the per-sample
burden (approved by Igor 2026-11-11, after the ale_ext hold-out passed T1 + T2).

Burden (same definition as the brain m12 gate): per sample s, over paired novel rows,
  burden_s = sum_i reads_si * P_i / sum_i reads_si,  P = calibrated P(destab10) of the frozen model.
Per-sample reads from Alejandro collapsed_proteins (p12) via protein_to_structure (must reproduce n_reads).
Age (4 old 15 mo vs 5 young 3 mo; two sequencing pools, old 2+2 / young 3+2): DESCRIPTIVE.
  - old - young difference of sample means; CI from a gene-cluster bootstrap (structure-level uncertainty only,
    not animal-level); exact permutation p over the 126 age labelings (animal level, 9 samples);
    pool-adjusted OLS age coefficient (burden ~ old + pool2).
Primary: all 76,146 rows. Sensitivities: (S1) rows whose partner was folded in brain (Alejandro-only partners were
under-predicted ~2 pp in the hold-out); (S2) Alejandro-only rows (key not in the brain eligible set; the population
the hold-out validates); per category. No refit, recalibration or threshold on any Alejandro label.
"""
import hashlib
import itertools
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m_model_config import ALL_FEATURES, BASE, FEATURE_SET, check_columns  # noqa: E402

assert FEATURE_SET == "v1_esm"
HOME = Path.home()
ALE = HOME / "alejandro_protein/alejandro_protein_2026-10-15"
MODEL_MD5 = "7df5442bdad9ffe68b4c745985eced45"
SEED, NBOOT = 20261111, 2000
OUT = BASE / "out_ale/ale_app_burden"
OUT.mkdir(parents=True, exist_ok=True)
L = []


def say(*x):
    s = " ".join(str(v) for v in x); L.append(s); print(s, flush=True)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


mp = BASE / "frozen/act3_model_v1_esm.joblib"
assert md5(mp) == MODEL_MD5, "frozen model MD5 differs"
b = joblib.load(mp)
assert b["features"] == ALL_FEATURES
check_columns(ALL_FEATURES)

X = pd.read_csv(BASE / "out_ale/ale_app/X.tsv.gz", sep="\t", index_col="struct_id", low_memory=False)
assert len(X) == 76146 and X.index.is_unique
P = b["isotonic"].predict(b["model"].predict_proba(X[ALL_FEATURES].to_numpy(float))[:, 1])
X["p"] = P
X["orig"] = X.index.str.replace(r"^ALE_", "", regex=True)
el = pd.read_csv(HOME / "alejandro_protein/eligible_set.tsv", sep="\t").set_index("struct_id")
bm = el.brain_match_eligible.reindex(X.orig)
assert bm.notna().all(), "rows missing from eligible_set"
X["brain_key_match"] = bm.astype(str).isin(["True", "1"]).to_numpy()
X["brain_partner"] = (X.partner_source == "brain_w1").to_numpy()
say(f"m19: rows {len(X):,} {X.category.value_counts().to_dict()}; model md5 ok")
say(f"  brain key match {int(X.brain_key_match.sum()):,}; Alejandro-only {int((~X.brain_key_match).sum()):,}; "
    f"partner folded in brain {int(X.brain_partner.sum()):,}")

# hold-out consistency: ale_ext rows predicted here must equal m18
ev = pd.read_csv(BASE / "out_ale/ale_ext_eval/predictions.tsv", sep="\t", index_col="struct_id")
dmax = np.abs(X.loc[ev.index, "p"] - ev.p_m4_hgb_frozen).max()
say(f"  ale_ext rows: max |P here - P in m18| {dmax:.2e}")
assert dmax < 1e-4
assert (~X.loc[ev.index, "brain_key_match"]).all()

# ---------------- per-sample reads
samp = pd.read_csv(ALE / "samples.tsv", sep="\t").set_index("sample_id")
scols = [f"n_{s}" for s in samp.index]
p2s = pd.read_csv(ALE / "af_set_cds/protein_to_structure.tsv.gz", sep="\t", usecols=["protein_id", "struct_id"])
p2s = p2s[p2s.struct_id.isin(set(X.orig))].set_index("protein_id").struct_id
parts = []
for ch in pd.read_csv(ALE / "protein/collapsed_proteins.tsv.gz", sep="\t", usecols=["protein_id"] + scols,
                      chunksize=1_000_000):
    ch = ch[ch.protein_id.isin(p2s.index)]
    ch["orig"] = ch.protein_id.map(p2s)
    parts.append(ch.groupby("orig")[scols].sum())
C = pd.concat(parts).groupby(level=0).sum().reindex(X.orig).fillna(0)
C.columns = list(samp.index)
chk = (C.sum(1).to_numpy() == X.n_reads.to_numpy()).mean()
say(f"  per-sample reads reproduce n_reads for {chk:.4f} of rows; reads {int(C.values.sum()):,}")
assert chk > 0.999
C.index = X.index
C.to_csv(OUT / "counts_by_sample.tsv.gz", sep="\t")
Cm = C.to_numpy(float)
old = (samp.age_group == "old").to_numpy()
pool2 = (samp.pool == "pool2").to_numpy().astype(float)


def burden(idx, x):
    c = Cm[idx]
    return (c * x[idx, None]).sum(0) / c.sum(0)


def diff(bv):
    return bv[old].mean() - bv[~old].mean()


def ols_age(bv):
    A = np.column_stack([np.ones(len(bv)), old.astype(float), pool2])
    return np.linalg.lstsq(A, bv, rcond=None)[0][1]


perms = [np.isin(np.arange(9), c) for c in itertools.combinations(range(9), 4)]
assert len(perms) == 126


def perm_p(bv):
    obs = abs(diff(bv))
    return np.mean([abs(bv[m].mean() - bv[~m].mean()) >= obs - 1e-12 for m in perms])


genes = X.gene_id.to_numpy()
ug, ginv = np.unique(genes, return_inverse=True)
order = np.argsort(ginv, kind="stable")
starts = np.searchsorted(ginv[order], np.arange(len(ug)))
ends = np.append(starts[1:], len(order))
rng = np.random.default_rng(SEED)
boot_genes = [rng.integers(0, len(ug), len(ug)) for _ in range(NBOOT)]


def boot_ci(mask):
    out = []
    for gsel in boot_genes:
        idx = np.concatenate([order[starts[k]:ends[k]] for k in gsel])
        idx = idx[mask[idx]]
        out.append(diff(burden(idx, P)))
    return np.percentile(out, [2.5, 97.5])


sets = [("primary: all paired novel", np.ones(len(X), bool)),
        ("S1: partner folded in brain", X.brain_partner.to_numpy()),
        ("S2: Alejandro-only rows (hold-out population)", ~X.brain_key_match.to_numpy()),
        ("IPM", (X.category == "IPM").to_numpy()), ("NPE", (X.category == "NPE").to_numpy()),
        ("NPC", (X.category == "NPC").to_numpy())]
rows, per_sample = [], {}
say("\nburden = read-weighted mean P(destabilised) over paired novel reads; old (15 mo, n 4) vs young (3 mo, n 5)")
for name, m in sets:
    idx = np.flatnonzero(m)
    bv = burden(idx, P)
    per_sample[name] = bv
    lo, hi = boot_ci(m)
    r = dict(set=name, rows=int(m.sum()), reads=int(Cm[idx].sum()), mean_old=bv[old].mean(), mean_young=bv[~old].mean(),
             old_minus_young=diff(bv), ci_lo=lo, ci_hi=hi, perm_p=perm_p(bv), ols_age_pool_adj=ols_age(bv),
             within_pool1=bv[old & (pool2 == 0)].mean() - bv[~old & (pool2 == 0)].mean(),
             within_pool2=bv[old & (pool2 == 1)].mean() - bv[~old & (pool2 == 1)].mean())
    rows.append(r)
    say(f"  {name:46s} rows {r['rows']:6,}  old {100 * r['mean_old']:.2f}%  young {100 * r['mean_young']:.2f}%  "
        f"old-young {100 * r['old_minus_young']:+.2f} pp [{100 * lo:+.2f}, {100 * hi:+.2f}]  perm p {r['perm_p']:.3f}  "
        f"pool-adj {100 * r['ols_age_pool_adj']:+.2f}  within pool1/2 {100 * r['within_pool1']:+.2f}/{100 * r['within_pool2']:+.2f}")
R = pd.DataFrame(rows)

say("\nper sample (primary, %):")
PS = samp[["age_group", "pool"]].copy()
for name, bv in per_sample.items():
    PS[name] = bv
PS["reads_paired_novel"] = Cm.sum(0).astype(int)
say(PS[["age_group", "pool", "reads_paired_novel", "primary: all paired novel"]].assign(
    **{"primary: all paired novel": lambda t: (100 * t["primary: all paired novel"]).round(2)}).to_string())
say(f"\nexpected destabilised structures (sum P): {P.sum():,.0f} of {len(P):,} ({P.mean():.4f}); by category "
    + str(X.groupby('category').p.mean().round(4).to_dict()))
say("mean P by partner source: " + str(X.groupby("partner_source").p.mean().round(4).to_dict())
    + "; by brain key match: " + str(X.groupby("brain_key_match").p.mean().round(4).to_dict()))
say("brain reference (m12 v1_esm, AF3 labels): per-sample mean 9.68%; old - young cortex -0.34 pp, hippo -0.81 pp")
say("caveat: CI = gene-cluster bootstrap (structure-level); 4 vs 5 animals -> the permutation p is the animal-level test, "
    "minimum attainable p = 1/126 = 0.008")

R.to_csv(OUT / "age_contrasts.tsv", sep="\t", index=False, float_format="%.6f")
PS.to_csv(OUT / "per_sample.tsv", sep="\t", float_format="%.6f")
X[["category", "gene_id", "gene_name", "partner_source", "brain_key_match", "n_reads", "p"]].to_csv(
    OUT / "predictions.tsv.gz", sep="\t", float_format="%.6f")
(OUT / "summary_m19.txt").write_text("\n".join(L) + "\n")
say(f"\nwrote {OUT}")
