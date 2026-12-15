#!/usr/bin/env python3
"""m14: ESM-2 features for the Act 3 ESM ablation (proposal ~/docs/act3_esm_ablation_proposal_2026-11-09.md,
approved by Igor 2026-11-10). Brain only; the ale_ext hold-out npz is NOT read here.

Input: m05 brain shards (esm/brain/esm_brain_s*.npz), m04 aln_blocks (partner t0-t1 : novel q0-q1, 0-based half-open),
v1 training table out/dataset.tsv.gz. Output: <outdir>/esm_features.tsv.gz = struct_id + 24 ESM columns (joined by m11 --join), <outdir>/esm_pca.npz
(PCA mean/components, to be applied unchanged to ale_ext after the freeze), <outdir>/summary_m14.txt.

Features (sequence only, no AF3 output of the novel structure):
  esm_logp_nov / esm_logp_par / esm_logp_diff   mean log P(residue) of novel, partner, novel - partner
  esm_logp_new                                  mean log P over novel residues outside every aligned block (NaN if none)
  esm_logp_par_kept / esm_logp_par_lost         partner mean log P over its residues inside / outside the blocks
  esm_cos_np                                    cosine(novel emb_mean, partner emb_mean)
  esm_cos_new_par                               cosine(novel emb_new, partner emb_mean) (NaN if no new residues)
  esm_pc01..16                                  (novel - partner) emb_mean projected on the first 16 PCs
PCA: fit once on emb_mean of all brain fold-set sequences (unsupervised, no label), numpy SVD, sign fixed so the
largest-|loading| of each component is positive.
"""
import argparse
import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m_model_config import BASE, ESM_FEATURES, FEATURES_TSV, check_columns

HOME = Path.home()
ap = argparse.ArgumentParser()
ap.add_argument("--esm_dir", default=str(HOME / "analysis/act3_features/esm/brain"))
ap.add_argument("--blocks", default=str(HOME / "analysis/act3_features/brain/aln_blocks.tsv.gz"))
ap.add_argument("--dataset", default=str(BASE / "out/dataset.tsv.gz"))
ap.add_argument("--outdir", default=str(BASE / "out_esm"))
ap.add_argument("--n_pc", type=int, default=16)
ap.add_argument("--expect_seqs", type=int, default=50563)
a = ap.parse_args()
out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
L = []


def say(*x):
    s = " ".join(str(v) for v in x); L.append(s); print(s, flush=True)


# ---- ESM shards
shards = sorted(Path(a.esm_dir).glob("esm_brain_s*.npz"))
assert "ale" not in a.esm_dir, "hold-out directory must not be read before the freeze"
ids, E, EN, LP, LPN, NN, LEN, RL = [], [], [], [], [], [], [], []
for s in shards:
    z = np.load(s)
    ids += z["ids"].tolist(); E.append(z["emb_mean"].astype(np.float32)); EN.append(z["emb_new"].astype(np.float32))
    LP.append(z["logp_mean"]); LPN.append(z["logp_new"]); NN.append(z["n_new"]); LEN.append(z["length"])
    off = z["res_off"]; r = z["res_logp"].astype(np.float32)
    RL += [r[off[i]:off[i + 1]] for i in range(len(off) - 1)]
E = np.vstack(E); EN = np.vstack(EN); LP = np.concatenate(LP); LPN = np.concatenate(LPN)
NN = np.concatenate(NN); LEN = np.concatenate(LEN)
say(f"m14: {len(shards)} shards, {len(ids):,} sequences")
if len(ids) != a.expect_seqs or len(set(ids)) != len(ids):
    sys.exit(f"expected {a.expect_seqs} unique sequences, got {len(ids)} ({len(set(ids))} unique)")
if not np.isfinite(E).all() or not np.isfinite(LP).all():
    sys.exit("non-finite emb_mean / logp_mean")
ix = {k: i for i, k in enumerate(ids)}
assert all(len(RL[i]) == LEN[i] for i in range(len(ids)))

# ---- PCA on all brain sequences
mu = E.mean(0, dtype=np.float64)
U, sv, Vt = np.linalg.svd((E - mu).astype(np.float64), full_matrices=False)
comp = Vt[:a.n_pc]
comp *= np.sign(comp[np.arange(a.n_pc), np.abs(comp).argmax(1)])[:, None]
evr = (sv ** 2 / (sv ** 2).sum())[:a.n_pc]
say(f"PCA on {len(ids):,} emb_mean: first {a.n_pc} PCs explain {evr.sum():.3f} (PC1 {evr[0]:.3f}, PC{a.n_pc} {evr[-1]:.4f})")
np.savez(out / "esm_pca.npz", mean=mu, components=comp, evr=evr, n_fit=len(ids))

# ---- rows
d = pd.read_csv(a.dataset, sep="\t", index_col="struct_id", low_memory=False)
blk = {}
with gzip.open(a.blocks, "rt") as fh:
    h = fh.readline().rstrip("\n").split("\t")
    ir, ib, ip = h.index("row_id"), h.index("blocks"), h.index("partner_id")
    for line in fh:
        f = line.rstrip("\n").split("\t")
        blk[f[ir]] = (f[ip], [tuple(tuple(map(int, s.split("-"))) for s in b.split(":")) for b in f[ib].split(";") if b])
miss = [r for r in d.index if r not in blk]
if miss:
    sys.exit(f"{len(miss)} dataset rows without aln_blocks, e.g. {miss[:3]}")
feat = pd.read_csv(FEATURES_TSV, sep="\t", usecols=["row_id", "partner_id", "aa_len", "partner_len", "nterm_novel", "cterm_novel", "int_ins"],
                   low_memory=False).set_index("row_id")
rows = []
bad_len = 0; nov_agree = 0
for sid in d.index:
    pid, bl = blk[sid]
    if pid != feat.at[sid, "partner_id"]:
        sys.exit(f"{sid}: partner in aln_blocks {pid} != features {feat.at[sid, 'partner_id']}")
    i, j = ix[sid], ix[pid]
    if LEN[i] != feat.at[sid, "aa_len"] or LEN[j] != feat.at[sid, "partner_len"]:
        bad_len += 1
    keep = np.zeros(LEN[j], bool)
    for (t0, t1), (q0, q1) in bl:
        assert 0 <= t0 <= t1 <= LEN[j] and 0 <= q0 <= q1 <= LEN[i], sid
        keep[t0:t1] = True
    nov_agree += int(NN[i] == feat.at[sid, "nterm_novel"] + feat.at[sid, "cterm_novel"] + feat.at[sid, "int_ins"])
    en = EN[i]
    rows.append(dict(
        struct_id=sid,
        esm_logp_nov=LP[i], esm_logp_par=LP[j], esm_logp_diff=LP[i] - LP[j],
        esm_logp_new=LPN[i] if NN[i] > 0 else np.nan,
        esm_logp_par_kept=RL[j][keep].mean() if keep.any() else np.nan,
        esm_logp_par_lost=RL[j][~keep].mean() if (~keep).any() else np.nan,
        esm_cos_np=float(E[i] @ E[j] / (np.linalg.norm(E[i]) * np.linalg.norm(E[j]))),
        esm_cos_new_par=float(en @ E[j] / (np.linalg.norm(en) * np.linalg.norm(E[j]))) if NN[i] > 0 else np.nan,
        **{f"esm_pc{k + 1:02d}": v for k, v in enumerate((E[i] - E[j]).astype(np.float64) @ comp.T)}))
if bad_len:
    sys.exit(f"{bad_len} rows whose ESM sequence length differs from features aa_len / partner_len")
x = pd.DataFrame(rows).set_index("struct_id")
assert list(x.columns) == ESM_FEATURES, (list(x.columns), ESM_FEATURES)
check_columns(ESM_FEATURES)
say(f"rows {len(x):,}; ESM n_new == m04 nterm_novel + cterm_novel + int_ins (residues outside blocks; m04 novel_aa also "
    f"counts mismatches inside blocks) in {nov_agree / len(x):.4f}; lengths agree in all rows")
if nov_agree != len(x):
    sys.exit("ESM new-residue mask disagrees with m04 block geometry")
say("missing fraction: " + str(x.isna().mean()[lambda s: s > 0].round(4).to_dict()))
long_ = ((10 ** d["log_aa_len"]).round() > 1022) | ((10 ** d["log_partner_len"]).round() > 1022)
say(f"rows with novel or partner > 1,022 aa (windowed ESM): {int(long_.sum()):,} ({long_.mean():.4f})")
say("\nmedians by category (descriptive):")
say(x.join(d["category"]).groupby("category")[ESM_FEATURES[:8]].median().round(3).to_string())
# ESM columns only: m11 joins them onto the original v1 table (--join), so v1 columns are parsed exactly as in the
# frozen run (a CSV round trip moves some floats by 1 ulp, which shifts the logistic fit; found 2026-11-10)
x.index.name = "struct_id"
x.to_csv(out / "esm_features.tsv.gz", sep="\t")
say(f"\nwrote {out / 'esm_features.tsv.gz'} ({x.shape[0]:,} x {x.shape[1]}), esm_pca.npz")
(out / "summary_m14.txt").write_text("\n".join(L) + "\n")
