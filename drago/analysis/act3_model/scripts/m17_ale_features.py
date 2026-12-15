#!/usr/bin/env python3
"""m17: design matrix of the FROZEN Act 3 model (v1_esm, 87 features) for Alejandro paired novel structures.
Approved by Igor 2026-11-11 (step "Alejandro application features"). No novel AF3 output is read.

--dataset ale_ext  : the 1,500-structure hold-out (features act3_features/ale_ext, ESM esm/ale_ext)
--dataset ale_app  : all 76,146 Alejandro paired novel (act3_features/ale_app, esm/ale_app)

Columns, built exactly as for brain:
  m10 part   category one-hots, subtype flags, log lengths, m04 features (same names)
  partner_af p_mean_plddt / p_ptm / p_disorder_frac = partner's own AF3 fold; p_kept_plddt / p_lost_plddt =
             partner per-residue pLDDT over identical aligned positions / the rest (T3b rule, m04 aln_blocks)
             Partner AF3 source by partner key (~/af3/ale_partners/partner_sources.tsv -> results/ale_partner_metrics):
             brain_w1 -> results/w1_af3.tsv + w1_per_residue; ale_ext -> ale_ext_af3 rows with role == partner ONLY;
             ale_partners -> ale_partners_af3 + per-residue. Per-residue lines are read only for partner ids.
  esm        m14 rule; the PCA is the frozen out_esm/esm_pca.npz (MD5 checked), never refitted.
Output: out_ale/<dataset>/X.tsv.gz (struct_id, metadata, 87 features) + summary_m17.txt.
For ale_app, if out_ale/ale_ext/X.tsv.gz exists, the 1,500 shared rows are compared feature by feature.
"""
import argparse
import gzip
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m_model_config import ALL_FEATURES, BASE, ESM_FEATURES, FEATURE_SET, GROUPS, check_columns  # noqa: E402

assert FEATURE_SET == "v1_esm", "run with ACT3_FEATURE_SET=v1_esm"
HOME = Path.home()
PCA_MD5 = "4f376921b6e7402a9bcbe299d3bc3bcf"
EXPECT = {"ale_ext": 1500, "ale_app": 76146}
ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=sorted(EXPECT))
a = ap.parse_args()
DS = a.dataset
FD = HOME / "analysis/act3_features" / DS
OUT = BASE / "out_ale" / DS
OUT.mkdir(parents=True, exist_ok=True)
R = HOME / "af3/results"
L = []


def say(*x):
    s = " ".join(str(v) for v in x); L.append(s); print(s, flush=True)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_fasta(p):
    s, n = {}, None
    for ln in open(p):
        if ln.startswith(">"):
            n = ln[1:].split()[0]; s[n] = []
        else:
            s[n].append(ln.strip())
    return {k: "".join(v).rstrip("*") for k, v in s.items()}


# ---------------- m04 features (paired rows)
f = pd.read_csv(FD / "features.tsv.gz", sep="\t", low_memory=False)
f = f[f["paired"].astype(str).isin(["True", "1"])].set_index("row_id")
say(f"m17 [{DS}]: paired rows {len(f):,}  {f.category.value_counts().to_dict()}")
if len(f) != EXPECT[DS] or f.index.duplicated().any():
    sys.exit(f"expected {EXPECT[DS]} unique paired rows")

# ---------------- partner AF3 metrics by partner key
ps = pd.read_csv(HOME / "af3/ale_partners/partner_sources.tsv", sep="\t").set_index("key")
pm = pd.read_csv(R / "ale_partner_metrics.tsv", sep="\t").set_index("key")
assert pm.index.is_unique and ps.index.is_unique and set(pm.index) == set(ps.index)
miss = ~f.partner_key.isin(pm.index)
if miss.any():
    sys.exit(f"{int(miss.sum())} rows whose partner key has no AF3 metrics")
src = pm.loc[f.partner_key, ["source", "metrics_id", "aa_len", "mean_plddt", "ptm", "disorder_frac", "msa_depth"]]
src.index = f.index
if (src.aa_len.values != f.partner_len.values).any():
    sys.exit("partner aa_len (AF3 source) != features partner_len")
if DS == "ale_ext":
    # here features name a brain-reused partner by its brain id, an Alejandro-only one as ALE_<id>
    if (src.metrics_id.values != f.partner_id.values).any():
        sys.exit("ale_ext partner_id != partner_sources metrics_id")
say("partner AF3 source: " + str(src.source.value_counts().to_dict()))

need = {s: set(src.metrics_id[src.source == s]) for s in ("brain_w1", "ale_ext", "ale_partners")}
ale_ext_partner_ids = set(pd.read_csv(R / "ale_ext_af3.tsv", sep="\t", usecols=["struct_id", "role"])
                          .query("role == 'partner'").struct_id)
assert need["ale_ext"] <= ale_ext_partner_ids, "ale_ext source id is not a partner row"
novel_ids = set(f.index)
plddt = {}
for s, path in [("brain_w1", R / "w1_per_residue.tsv.gz"), ("ale_ext", R / "ale_ext_per_residue.tsv.gz"),
                ("ale_partners", R / "ale_partners_per_residue.tsv.gz")]:
    with gzip.open(path, "rt") as fh:
        next(fh)
        for ln in fh:
            sid, v = ln.split("\t", 1)
            if sid in need[s]:
                assert sid not in novel_ids
                plddt[sid] = np.array(v.rstrip("\n").split(","), float)
    lost = need[s] - plddt.keys()
    if lost:
        sys.exit(f"{len(lost)} {s} partners without per-residue pLDDT")
assert not (novel_ids & plddt.keys()), "a novel structure's AF3 output was read"

# ---------------- sequences, alignment blocks
seq = read_fasta(FD / "seqs.fasta")
blk = {}
with gzip.open(FD / "aln_blocks.tsv.gz", "rt") as fh:
    h = fh.readline().rstrip("\n").split("\t")
    ir, ib, ip = h.index("row_id"), h.index("blocks"), h.index("partner_id")
    for ln in fh:
        x = ln.rstrip("\n").split("\t")
        if x[ir] in novel_ids:
            blk[x[ir]] = (x[ip], [tuple(tuple(map(int, s.split("-"))) for s in b.split(":"))
                                  for b in x[ib].split(";") if b])
if set(blk) != novel_ids:
    sys.exit(f"{len(novel_ids - set(blk))} rows without aln_blocks")

# ---------------- ESM shards + frozen PCA
pca_path = BASE / "out_esm/esm_pca.npz"
if md5(pca_path) != PCA_MD5:
    sys.exit("frozen PCA file changed")
pca = np.load(pca_path)
mu, comp = pca["mean"], pca["components"]
ids, E, EN, LP, LPN, NN, LEN, RL = [], [], [], [], [], [], [], []
for s in sorted((HOME / "analysis/act3_features/esm" / DS).glob(f"esm_{DS}_s*.npz")):
    z = np.load(s)
    ids += z["ids"].tolist(); E.append(z["emb_mean"].astype(np.float32)); EN.append(z["emb_new"].astype(np.float32))
    LP.append(z["logp_mean"]); LPN.append(z["logp_new"]); NN.append(z["n_new"]); LEN.append(z["length"])
    off = z["res_off"]; r = z["res_logp"].astype(np.float32)
    RL += [r[off[i]:off[i + 1]] for i in range(len(off) - 1)]
E = np.vstack(E); EN = np.vstack(EN); LP = np.concatenate(LP); LPN = np.concatenate(LPN)
NN = np.concatenate(NN); LEN = np.concatenate(LEN)
ix = {k: i for i, k in enumerate(ids)}
if len(ix) != len(ids) or set(ids) != set(seq):
    sys.exit("ESM ids != seqs.fasta ids")
say(f"ESM: {len(ids):,} sequences; frozen PCA {comp.shape[0]} PCs (fit n {int(pca['n_fit']):,}, md5 ok)")

# ---------------- rows
d = pd.DataFrame(index=f.index)
d.index.name = "struct_id"
for c in ["category", "gene_id", "gene_name", "key", "partner_id", "partner_key", "len_bin", "read_bin", "n_reads",
          "aa_len", "partner_len", "protein_subtype"]:
    d[c] = f[c]
d["partner_source"] = src.source
d["partner_msa_depth"] = src.msa_depth          # metadata only (excluded from the model by design)
st = f["protein_subtype"].astype(str)
d["cat_NPE"] = (f.category == "NPE").astype(int)
d["cat_NPC"] = (f.category == "NPC").astype(int)
for tok in ["novel_nterm", "novel_splice", "combo_splice", "novel_cterm", "combo_nterm"]:
    d[f"st_{tok}"] = st.str.contains(tok).astype(int)
d["st_ntrunc"] = (st == "ntrunc").astype(int)
d["log_aa_len"] = np.log10(f["aa_len"])
d["log_partner_len"] = np.log10(f["partner_len"])
d["p_mean_plddt"] = src.mean_plddt
d["p_ptm"] = src.ptm
d["p_disorder_frac"] = src.disorder_frac

pk, pl, esm_rows = [], [], []
nov_agree = 0
no_block = []
for sid in d.index:
    pid, bl = blk[sid]
    if pid != f.at[sid, "partner_id"]:
        sys.exit(f"{sid}: aln_blocks partner {pid} != features partner {f.at[sid, 'partner_id']}")
    q, p = seq[sid], seq[pid]
    pv = plddt[src.at[sid, "metrics_id"]]
    if not (len(q) == f.at[sid, "aa_len"] and len(p) == len(pv) == f.at[sid, "partner_len"]):
        sys.exit(f"length mismatch {sid}/{pid}")
    kp = np.zeros(len(p), bool)      # identical aligned partner positions (T3b)
    keep = np.zeros(len(p), bool)    # all aligned partner positions (m14 ESM rule)
    for (t0, t1), (q0, q1) in bl:
        assert 0 <= t0 <= t1 <= len(p) and 0 <= q0 <= q1 <= len(q), sid
        kp[t0:t1] |= np.frombuffer(p[t0:t1].encode(), "S1") == np.frombuffer(q[q0:q1].encode(), "S1")
        keep[t0:t1] = True
    pk.append(pv[kp].mean() if kp.any() else np.nan)
    pl.append(pv[~kp].mean() if (~kp).any() else np.nan)
    i, j = ix[sid], ix[pid]
    if LEN[i] != len(q) or LEN[j] != len(p):
        sys.exit(f"ESM length mismatch {sid}")
    # rows with NO aligned block: m04 counts every residue as both nterm_novel and cterm_novel (sum = 2 x aa_len);
    # the ESM mask (whole protein new) is then correct. None in brain or ale_ext; 2 in ale_app (found 2026-11-11).
    if not bl:
        no_block.append(sid)
        nov_agree += int(NN[i] == len(q))
    else:
        nov_agree += int(NN[i] == f.at[sid, "nterm_novel"] + f.at[sid, "cterm_novel"] + f.at[sid, "int_ins"])
    en = EN[i]
    esm_rows.append(dict(
        esm_logp_nov=LP[i], esm_logp_par=LP[j], esm_logp_diff=LP[i] - LP[j],
        esm_logp_new=LPN[i] if NN[i] > 0 else np.nan,
        esm_logp_par_kept=RL[j][keep].mean() if keep.any() else np.nan,
        esm_logp_par_lost=RL[j][~keep].mean() if (~keep).any() else np.nan,
        esm_cos_np=float(E[i] @ E[j] / (np.linalg.norm(E[i]) * np.linalg.norm(E[j]))),
        esm_cos_new_par=float(en @ E[j] / (np.linalg.norm(en) * np.linalg.norm(E[j]))) if NN[i] > 0 else np.nan,
        **{f"esm_pc{k + 1:02d}": v for k, v in enumerate((E[i] - E[j]).astype(np.float64) @ comp.T)}))
d["p_kept_plddt"] = np.round(pk, 4)      # brain values passed through T3b's float_format="%.4f"
d["p_lost_plddt"] = np.round(pl, 4)
if nov_agree != len(d):
    sys.exit(f"ESM new-residue mask disagrees with m04 blocks in {len(d) - nov_agree} rows")
x = pd.DataFrame(esm_rows, index=d.index)
assert list(x.columns) == ESM_FEATURES
d = d.join(x)
for c in ALL_FEATURES:
    if c not in d.columns:
        d[c] = pd.to_numeric(f[c], errors="coerce")
check_columns(ALL_FEATURES)
assert len(ALL_FEATURES) == 87

say(f"rows {len(d):,}; features {len(ALL_FEATURES)} (feature set {FEATURE_SET}); ESM new-residue mask == m04 blocks in all rows")
say(f"rows with no aligned block (whole protein novel; m04 nterm/cterm_novel double-count, kept as m04 wrote them): "
    f"{len(no_block)} {no_block[:10]}")
miss = d[ALL_FEATURES].isna().mean()
say("missing fraction (> 0): " + str(miss[miss > 0].round(4).to_dict()))

# ---------------- shift vs brain (descriptive, no labels)
brain = pd.read_csv(BASE / "out/dataset.tsv.gz", sep="\t", index_col="struct_id", low_memory=False)
brain = brain.join(pd.read_csv(BASE / "out_esm/esm_features.tsv.gz", sep="\t", index_col="struct_id"))
key_cols = ["frac_kept", "novel_aa", "log_aa_len", "p_mean_plddt", "p_kept_plddt", "log_reads", "frac_samples",
            "esm_logp_diff", "esm_cos_np"]
say("\nmedians, brain training rows vs this dataset (by category):")
for c in ("IPM", "NPE", "NPC"):
    b, t = brain[brain.category == c], d[d.category == c]
    say(f"  {c}  n brain {len(b):,} / {DS} {len(t):,}")
    say("    " + "  ".join(f"{k} {b[k].median():.3g}/{t[k].median():.3g}" for k in key_cols))
say("partner pLDDT median by partner source: " +
    str(d.groupby("partner_source").p_mean_plddt.median().round(1).to_dict()))

d[["category", "gene_id", "gene_name", "key", "partner_id", "partner_key", "partner_source", "partner_msa_depth",
   "len_bin", "read_bin", "n_reads", "aa_len", "partner_len", "protein_subtype"] + ALL_FEATURES].to_csv(
    OUT / "X.tsv.gz", sep="\t")
say(f"\nwrote {OUT / 'X.tsv.gz'} ({len(d):,} rows)")

# ---------------- ale_app vs ale_ext on the shared rows (independent m00-m05 builds of the same structures)
other = BASE / "out_ale/ale_ext/X.tsv.gz"
if DS == "ale_app" and other.exists():
    e = pd.read_csv(other, sep="\t", index_col="struct_id", low_memory=False)
    sh = e.index.intersection(d.index)
    say(f"\nale_app vs ale_ext shared rows: {len(sh):,} of {len(e):,}")
    diff = (d.loc[sh, ALL_FEATURES] - e.loc[sh, ALL_FEATURES]).abs()
    both_nan = d.loc[sh, ALL_FEATURES].isna() & e.loc[sh, ALL_FEATURES].isna()
    one_nan = d.loc[sh, ALL_FEATURES].isna() ^ e.loc[sh, ALL_FEATURES].isna()
    mx = diff.where(~both_nan).max()
    bad = mx[mx > 1e-3]
    say(f"  features with max |diff| > 1e-3: {len(bad)} {bad.round(4).to_dict()}; NaN pattern differs in "
        f"{int(one_nan.values.sum())} cells")
    for k, cols in GROUPS.items():
        say(f"  {k:15s} max |diff| {np.nanmax(diff[cols].values):.2e}")
(OUT / "summary_m17.txt").write_text("\n".join(L) + "\n")
