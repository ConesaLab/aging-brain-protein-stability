#!/usr/bin/env python3
"""Alejandro external-fold manifest + MSA input (Part B of ~/docs/act3_features_and_ale_ext_proposal_2026-10-21.md).

Pool: Alejandro eligible set (~/alejandro_protein/eligible_set.tsv, b23c) paired novel structures (IPM / NPE / NPC with
an FPM partner) whose key is not in the brain eligible set (not in training), aa_len <= 3072.
Draw: 500 per category, stratified random within category by len_bin x read_bin (proportional allocation, largest
remainder), seed 20261021. Never top-n by reads.
Partners: if the partner FPM key is a brain eligible FPM, its brain W1 fold is reused (AA identical for all 14,409
key-matched FPM, checked 2026-10-21; re-checked here); otherwise the partner is folded too.

Alejandro struct_ids collide with brain ones, so every Alejandro structure gets the prefix ALE_ (AF3 name ale_...).

Writes ~/af3/ale_ext/:
  w1_manifest.tsv   same first 11 columns as the W1 manifest (d05b reads columns 10-11 = chunk, task), plus
                    orig_struct_id, role (novel | partner), partner_id, partner_source (brain_w1 | ale_fold), key,
                    stratum, brain_match_fold
  c1/queries.fasta  sequences to fold (novel + Alejandro-only partners)
  summary.txt
"""
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path.home()
ALE = HOME / "alejandro_protein/alejandro_protein_2026-10-15/af_set_cds"
ELIG = HOME / "alejandro_protein/eligible_set.tsv"
BRAIN = HOME / "af3/inputs"
BRAIN_DROPS = HOME / "af3/drops"
OUT = HOME / "af3/ale_ext"
N_PER_CAT = 500
MAX_AA = 3072
TASK_SIZE = 1000
SEED = 20261021

log_lines = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)


def af3_name(sid):
    # alphafold3 folding_input.Input.sanitised_name(): output dir + <name>_data.json
    return re.sub(r"[^a-z0-9_\-.]", "", sid.lower().replace(" ", "_"))


def read_fasta(path):
    seqs, name, buf = {}, None, []
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if name:
                    seqs[name] = "".join(buf)
                name, buf = line[1:].split()[0], []
            else:
                buf.append(line.strip())
    if name:
        seqs[name] = "".join(buf)
    return seqs


def largest_remainder(counts, n):
    q = counts / counts.sum() * n
    k = np.floor(q).astype(int)
    k[np.argsort(-(q - k).to_numpy())[: n - k.sum()]] += 1
    return k


if (OUT / "w1_manifest.tsv").exists():
    raise SystemExit(f"{OUT}/w1_manifest.tsv exists; the draw is not redone (move it away first)")

el = pd.read_csv(ELIG, sep="\t", dtype={"ref_struct_id": str, "brain_struct_id": str})
st = pd.read_csv(ALE / "structures.tsv", sep="\t", usecols=["struct_id", "len_bin", "read_bin"]).set_index("struct_id")
el = el.join(st, on="struct_id")
assert el.len_bin.notna().all()

bst = pd.read_csv(BRAIN / "structures.tsv", sep="\t",
                  usecols=["struct_id", "in_af_set", "category_cds", "starts_M", "has_stop", "key"])
for c in ("in_af_set", "starts_M", "has_stop"):
    bst[c] = bst[c].astype(str) == "True"
bdrop = set(pd.concat([pd.read_csv(f, sep="\t") for f in sorted(BRAIN_DROPS.glob("*.tsv"))]).struct_id)
bel = bst[bst.in_af_set & bst.starts_M & bst.has_stop & ~bst.struct_id.isin(bdrop)]
bfpm = bel[bel.category_cds == "FPM"].set_index("key").struct_id
log(f"brain eligible {len(bel):,} (FPM {len(bfpm):,}); Alejandro eligible {len(el):,}")

fpm = el[el.category_cds == "FPM"].set_index("struct_id")
pool = el[el.category_cds.isin(["IPM", "NPE", "NPC"]) & el.ref_struct_id.notna() & ~el.brain_match_eligible].copy()
n_nofpm = int((~pool.ref_struct_id.isin(fpm.index)).sum())
log(f"excluded: partner is not an eligible Alejandro FPM (unpaired in b23c): {n_nofpm}")
pool = pool[pool.ref_struct_id.isin(fpm.index)]
n_long = int((pool.aa_len > MAX_AA).sum())
pool = pool[pool.aa_len <= MAX_AA]
log(f"pool: Alejandro-only paired novel {len(pool) + n_long:,}; excluded aa_len > {MAX_AA}: {n_long}; "
    f"left {len(pool):,}", pool.category_cds.value_counts().to_dict())

rng = np.random.default_rng(SEED)
picks = []
for cat in ("IPM", "NPE", "NPC"):
    sub = pool[pool.category_cds == cat].copy()
    sub["stratum"] = sub.len_bin.astype(str) + "|" + sub.read_bin.astype(str)
    cnt = sub.stratum.value_counts().sort_index()
    alloc = pd.Series(largest_remainder(cnt, N_PER_CAT), index=cnt.index)
    for s, k in alloc.items():
        g = sub[sub.stratum == s].sort_values("struct_id")
        picks.append(g.iloc[rng.choice(len(g), size=k, replace=False)])
    log(f"  {cat}: {len(sub):,} in {len(cnt)} strata -> {int(alloc.sum())}")
nov = pd.concat(picks, ignore_index=True)
assert len(nov) == 3 * N_PER_CAT and not nov.struct_id.duplicated().any()

# partners
nov["partner_key"] = nov.ref_struct_id.map(fpm.key)
nov["brain_partner"] = nov.partner_key.map(bfpm)
ale_seq = read_fasta(ALE / "structures.fasta")
br_seq = read_fasta(BRAIN / "structures.fasta")
m = nov[nov.brain_partner.notna()]
same = [ale_seq[a].rstrip("*") == br_seq[b].rstrip("*") for a, b in zip(m.ref_struct_id, m.brain_partner)]
log(f"partners: brain W1 {m.ref_struct_id.nunique():,} (AA identical {np.mean(same):.4f}), "
    f"Alejandro-only {nov[nov.brain_partner.isna()].ref_struct_id.nunique():,}")
assert all(same), "brain partner AA differs from the Alejandro partner"

nov["role"] = "novel"
nov["partner_source"] = np.where(nov.brain_partner.notna(), "brain_w1", "ale_fold")
nov["partner_id"] = np.where(nov.brain_partner.notna(), nov.brain_partner, "ALE_" + nov.ref_struct_id)
nov["stratum"] = nov.len_bin.astype(str) + "|" + nov.read_bin.astype(str)
pids = sorted(set(nov.ref_struct_id[nov.brain_partner.isna()]))
par = fpm.loc[pids].reset_index()
par = par.assign(role="partner", partner_source="", partner_id="", stratum="",
                 ref_struct_id=par.struct_id)
rows = pd.concat([nov, par], ignore_index=True)
rows["orig_struct_id"] = rows.struct_id
rows["struct_id"] = "ALE_" + rows.orig_struct_id
rows["af3_name"] = rows.struct_id.map(af3_name)
rows["ref_struct_id"] = "ALE_" + rows.ref_struct_id
rows["n_cand"] = "NA"
assert rows.af3_name.is_unique and rows.af3_name.str.startswith("ale_").all()

order = rows.sample(frac=1, random_state=SEED).struct_id.tolist()
task = {k: i // TASK_SIZE for i, k in enumerate(order)}
rows["chunk"] = 1
rows["task"] = rows.struct_id.map(task)
cols = ["struct_id", "af3_name", "category_cds", "gene_id", "ref_struct_id", "aa_len", "len_bin", "read_bin", "n_cand",
        "chunk", "task", "orig_struct_id", "role", "partner_id", "partner_source", "key", "stratum", "brain_match_fold",
        "n_reads"]
out = rows[cols].rename(columns={"category_cds": "category"})
(OUT / "c1").mkdir(parents=True, exist_ok=True)
out.to_csv(OUT / "w1_manifest.tsv", sep="\t", index=False)
with open(OUT / "c1/queries.fasta", "w") as f:
    for k in order:
        s = ale_seq[k[4:]].rstrip("*")
        assert s and "*" not in s
        f.write(f">{k}\n{s}\n")

log(f"\nfolds {len(out):,}: novel {int((out.role == 'novel').sum()):,} + partners {int((out.role == 'partner').sum()):,}; "
    f"tasks {out.task.nunique()}")
log("novel by category x partner_source:", pd.crosstab(nov.category_cds, nov.partner_source).to_dict("index"))
log("novel aa_len median", nov.aa_len.median(), "| partner (folded) aa_len median", par.aa_len.median(),
    "| total aa", int(out.aa_len.sum()))
log("novel read_bin:", nov.read_bin.value_counts().to_dict())
log("novel key in brain fold set but dropped there (brain_match_fold):", int(nov.brain_match_fold.sum()))
(OUT / "summary.txt").write_text("\n".join(log_lines) + "\n")
