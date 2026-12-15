#!/usr/bin/env python3
"""m05 (approved 2026-11-09 by Igor after model v1 + m13): ESM-2 650M sequence features, tier B of the Act 3 design.
Sequence only; AlphaFold3 stays the only source of structures and labels (ESMFold not used).

Per sequence (last layer, 33; one unmasked forward pass, no pseudo-perplexity):
  emb_mean   mean residue embedding (1,280)
  logp_mean  mean log P(true residue)
Per paired novel row with alignment blocks (m04 aln_blocks: partner t0-t1 : novel q0-q1, 0-based half-open), the
"new segment" = novel residues outside every aligned block (what m13 says is left to learn):
  emb_new    mean embedding over new residues (NaN if none), logp_new, n_new
Also saved: per-residue log P (float16, concatenated + offsets) for later region features.
Sequences > 1,022 aa: windows of 1,022 with 256 overlap; per-residue values averaged over the windows covering them.

Sharding: sequences sorted by length, dealt round-robin to --nshards, batched by --tok_budget tokens.
--sample N: random N sequences (seed), for the timing test only (never top-n).
Output: <out>/esm_<tag>_s<k>.npz + <out>/esm_<tag>_s<k>.log
"""
import argparse
import gzip
import os
import time
from pathlib import Path

import numpy as np
import torch
import esm

ap = argparse.ArgumentParser()
ap.add_argument("--fasta", required=True)
ap.add_argument("--blocks", default="", help="m04 aln_blocks.tsv.gz (paired novel rows); empty = none")
ap.add_argument("--out", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--sample", type=int, default=0)
ap.add_argument("--seed", type=int, default=20261109)
ap.add_argument("--tok_budget", type=int, default=4096)
ap.add_argument("--win", type=int, default=1022)
ap.add_argument("--overlap", type=int, default=256)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
stem = out / f"esm_{a.tag}_s{a.shard}"
logf = open(str(stem) + ".log", "w")


def log(*x):
    s = " ".join(str(v) for v in x); print(s, flush=True); logf.write(s + "\n"); logf.flush()


nth = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
torch.set_num_threads(nth)
seqs = {}
name = None
with open(a.fasta) as fh:
    for line in fh:
        line = line.strip()
        if line.startswith(">"):
            name = line[1:].split()[0]; seqs[name] = []
        elif line:
            seqs[name].append(line)
seqs = {k: "".join(v).rstrip("*") for k, v in seqs.items()}
assert all(seqs.values()), "empty sequence"
ids = sorted(seqs)
if a.sample:
    rng = np.random.default_rng(a.seed)
    ids = sorted(rng.choice(ids, size=min(a.sample, len(ids)), replace=False).tolist())
ids.sort(key=lambda k: (len(seqs[k]), k))
ids = ids[a.shard::a.nshards]

blocks = {}
if a.blocks:
    with gzip.open(a.blocks, "rt") as fh:
        h = fh.readline().rstrip("\n").split("\t")
        ir, ib = h.index("row_id"), h.index("blocks")
        for line in fh:
            f = line.rstrip("\n").split("\t")
            blocks[f[ir]] = [tuple(map(int, b.split(":")[1].split("-"))) for b in f[ib].split(";") if b]


def new_mask(rid, L):
    m = np.ones(L, bool)
    for q0, q1 in blocks[rid]:
        assert 0 <= q0 <= q1 <= L, (rid, q0, q1, L)
        m[q0:q1] = False
    return m


model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
model.eval()
bc = alphabet.get_batch_converter()
log(f"m05 {a.tag} shard {a.shard}/{a.nshards}: {len(ids):,} sequences, {sum(len(seqs[k]) for k in ids):,} aa, "
    f"threads {nth}, torch {torch.__version__}, blocks {len(blocks):,}")

# windows: (seq id, start) pieces; per-residue sums accumulated per sequence
pieces = []
for k in ids:
    L = len(seqs[k])
    if L <= a.win:
        pieces.append((k, 0))
    else:
        step = a.win - a.overlap
        st = list(range(0, L - a.win + 1, step))
        if st[-1] + a.win < L:
            st.append(L - a.win)
        pieces += [(k, s) for s in st]
acc_e = {}; acc_l = {}; acc_n = {}
t0 = time.time(); done_aa = 0; i = 0
with torch.no_grad():
    while i < len(pieces):
        batch = []
        mx = 0
        while i < len(pieces):
            k, s = pieces[i]
            ln = min(a.win, len(seqs[k]) - s)
            if batch and max(mx, ln + 2) * (len(batch) + 1) > a.tok_budget:
                break
            batch.append((k, s, ln)); mx = max(mx, ln + 2); i += 1
        _, _, toks = bc([(f"{k}|{s}", seqs[k][s:s + ln]) for k, s, ln in batch])
        r = model(toks, repr_layers=[33])
        rep = r["representations"][33].float().numpy()
        lp = torch.log_softmax(r["logits"].float(), -1)
        tl = lp.gather(-1, toks.unsqueeze(-1)).squeeze(-1).numpy()
        for j, (k, s, ln) in enumerate(batch):
            L = len(seqs[k])
            if k not in acc_e:
                acc_e[k] = np.zeros((L, 1280), np.float32); acc_l[k] = np.zeros(L); acc_n[k] = np.zeros(L)
            acc_e[k][s:s + ln] += rep[j, 1:ln + 1]; acc_l[k][s:s + ln] += tl[j, 1:ln + 1]; acc_n[k][s:s + ln] += 1
            done_aa += ln
        if len(acc_e) and i % 200 < len(batch):
            log(f"  pieces {i:,}/{len(pieces):,}  aa {done_aa:,}  {time.time() - t0:.0f} s  "
                f"{done_aa / max(time.time() - t0, 1e-9):.0f} aa/s")

n = len(ids)
E = np.zeros((n, 1280), np.float16); EN = np.full((n, 1280), np.nan, np.float16)
LP = np.zeros(n, np.float32); LPN = np.full(n, np.nan, np.float32); NN = np.full(n, -1, np.int32)
LEN = np.zeros(n, np.int32); res_lp = []
for r_, k in enumerate(ids):
    assert (acc_n[k] > 0).all(), k
    e = acc_e[k] / acc_n[k][:, None]; l_ = acc_l[k] / acc_n[k]
    E[r_] = e.mean(0); LP[r_] = l_.mean(); LEN[r_] = len(l_); res_lp.append(l_.astype(np.float16))
    if k in blocks:
        m = new_mask(k, len(l_)); NN[r_] = int(m.sum())
        if m.any():
            EN[r_] = e[m].mean(0); LPN[r_] = l_[m].mean()
off = np.concatenate([[0], np.cumsum(LEN)]).astype(np.int64)
np.savez(str(stem) + ".npz", ids=np.array(ids), length=LEN, emb_mean=E, logp_mean=LP, emb_new=EN, logp_new=LPN,
         n_new=NN, res_logp=np.concatenate(res_lp) if res_lp else np.zeros(0, np.float16), res_off=off)
el = time.time() - t0
log(f"done {n:,} sequences, {done_aa:,} aa (incl. window overlap) in {el:.0f} s = {done_aa / el:.0f} aa/s; "
    f"logp_mean median {np.median(LP):.3f}; rows with new residues {(NN > 0).sum():,} of {(NN >= 0).sum():,} paired")
