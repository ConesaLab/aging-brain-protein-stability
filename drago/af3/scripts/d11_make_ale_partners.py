#!/usr/bin/env python3
"""Alejandro partner wave (approved by Igor 2026-11-09): fold every Alejandro eligible FPM that is the partner of an
Alejandro eligible paired novel structure (IPM / NPE / NPC) and has no AF3 fold yet, so partner AF features exist for
all Alejandro pairs when the Act 3 model is applied there.

Already folded, skipped:
  brain_w1  partner key is a brain eligible FPM (W1 fold reused; AA identity re-checked here for every one)
  ale_ext   partner folded in ~/af3/ale_ext (role partner, d07)
Partners only (no novel structures, no labels): the ale_ext hold-out is not touched.

Alejandro struct_ids collide with brain ones: struct_id = ALE_<orig>, AF3 name ale_<orig lower>. A clash with an ale_ext
af3_name stops the script.

Writes ~/af3/ale_partners/:
  w1_manifest.tsv   same first 11 columns as the W1 manifest (d05b reads columns 10-11 = chunk, task), plus orig_struct_id,
                    role (= partner), key, n_reads, n_novel (paired novel structures it serves), n_novel_reads
  c1/queries.fasta
  partner_sources.tsv  every Alejandro paired-novel partner: orig_struct_id, key, source (brain_w1 | ale_ext | ale_partners),
                       brain_struct_id / ALE_ struct_id to read its metrics from
  summary.txt
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path.home()
ALE = HOME / "alejandro_protein/alejandro_protein_2026-10-15/af_set_cds"
ELIG = HOME / "alejandro_protein/eligible_set.tsv"
BRAIN = HOME / "af3/inputs"
BRAIN_DROPS = HOME / "af3/drops"
ALE_EXT = HOME / "af3/ale_ext/w1_manifest.tsv"
W1_MAN = HOME / "af3/w1/w1_manifest.tsv"
OUT = HOME / "af3/ale_partners"
TASK_SIZE = 1000
SEED = 20261109
L = []


def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); L.append(s)


def af3_name(sid):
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


if (OUT / "w1_manifest.tsv").exists():
    raise SystemExit(f"{OUT}/w1_manifest.tsv exists; not rebuilt (move it away first)")

el = pd.read_csv(ELIG, sep="\t", dtype={"ref_struct_id": str, "brain_struct_id": str})
st = pd.read_csv(ALE / "structures.tsv", sep="\t", usecols=["struct_id", "len_bin", "read_bin"]).set_index("struct_id")
el = el.join(st, on="struct_id")
assert el.len_bin.notna().all()
fpm = el[el.category_cds == "FPM"].set_index("struct_id")
nov = el[el.category_cds.isin(["IPM", "NPE", "NPC"]) & el.ref_struct_id.notna()]
n_unel = int((~nov.ref_struct_id.isin(fpm.index)).sum())
nov = nov[nov.ref_struct_id.isin(fpm.index)]
log(f"Alejandro eligible {len(el):,}; paired novel with an eligible FPM partner {len(nov):,} "
    f"(partner not eligible, skipped: {n_unel})", nov.category_cds.value_counts().to_dict())

# brain eligible FPM by key (same definition as d07)
bst = pd.read_csv(BRAIN / "structures.tsv", sep="\t",
                  usecols=["struct_id", "in_af_set", "category_cds", "starts_M", "has_stop", "key"])
for c in ("in_af_set", "starts_M", "has_stop"):
    bst[c] = bst[c].astype(str) == "True"
bdrop = set(pd.concat([pd.read_csv(f, sep="\t") for f in sorted(BRAIN_DROPS.glob("*.tsv"))]).struct_id)
bel = bst[bst.in_af_set & bst.starts_M & bst.has_stop & ~bst.struct_id.isin(bdrop)]
bfpm = bel[bel.category_cds == "FPM"].set_index("key").struct_id
w1 = set(pd.read_csv(W1_MAN, sep="\t", usecols=["struct_id"]).struct_id)
assert bfpm.isin(w1).all(), "a brain eligible FPM is not in W1"

ext = pd.read_csv(ALE_EXT, sep="\t")
ext_par = set(ext.loc[ext.role == "partner", "orig_struct_id"])

agg = nov.groupby("ref_struct_id").agg(n_novel=("struct_id", "size"), n_novel_reads=("n_reads", "sum"))
par = fpm.loc[agg.index].join(agg)
par.index.name = "struct_id"
par["brain_struct_id_p"] = par.key.map(bfpm)
par["source"] = np.where(par.brain_struct_id_p.notna(), "brain_w1",
                         np.where(par.index.isin(ext_par), "ale_ext", "ale_partners"))

ale_seq = read_fasta(ALE / "structures.fasta")
br_seq = read_fasta(BRAIN / "structures.fasta")
m = par[par.source == "brain_w1"]
same = np.array([ale_seq[a].rstrip("*") == br_seq[b].rstrip("*") for a, b in zip(m.index, m.brain_struct_id_p)])
log(f"brain_w1 partners: {len(m):,}, AA identical {same.mean():.4f}")
assert same.all(), "brain partner AA differs from the Alejandro partner"

log("\npartners of Alejandro paired novel, by source:")
log(par.groupby("source").agg(partners=("n_novel", "size"), novel=("n_novel", "sum"),
                              novel_reads=("n_novel_reads", "sum"), aa_median=("aa_len", "median"),
                              aa_total=("aa_len", "sum")).to_string())
src = par.reset_index().rename(columns={"struct_id": "orig_struct_id"})
src["metrics_id"] = np.where(src.source == "brain_w1", src.brain_struct_id_p, "ALE_" + src.orig_struct_id)
OUT.mkdir(parents=True, exist_ok=True)
src[["orig_struct_id", "key", "source", "metrics_id", "aa_len", "n_reads", "n_novel", "n_novel_reads"]].to_csv(
    OUT / "partner_sources.tsv", sep="\t", index=False)

fold = par[par.source == "ale_partners"].reset_index()
max_w1 = int(pd.read_csv(W1_MAN, sep="\t", usecols=["aa_len"]).aa_len.max())
n_long = int((fold.aa_len > max_w1).sum())
log(f"\nto fold: {len(fold):,}; longer than the longest W1 fold ({max_w1} aa): {n_long} (kept; d06c buckets by length)")
fold["orig_struct_id"] = fold.struct_id
fold["struct_id"] = "ALE_" + fold.orig_struct_id
fold["af3_name"] = fold.struct_id.map(af3_name)
fold["ref_struct_id"] = fold.struct_id
fold["category_cds"] = "FPM"
fold["n_cand"] = "NA"
fold["role"] = "partner"
assert fold.af3_name.is_unique and fold.af3_name.str.startswith("ale_").all()
clash = set(fold.af3_name) & set(ext.af3_name)
assert not clash, f"af3_name clash with ale_ext: {sorted(clash)[:5]}"

order = fold.sample(frac=1, random_state=SEED).struct_id.tolist()
task = {k: i // TASK_SIZE for i, k in enumerate(order)}
fold["chunk"] = 1
fold["task"] = fold.struct_id.map(task)
cols = ["struct_id", "af3_name", "category_cds", "gene_id", "ref_struct_id", "aa_len", "len_bin", "read_bin", "n_cand",
        "chunk", "task", "orig_struct_id", "role", "key", "n_reads", "n_novel", "n_novel_reads"]
out = fold[cols].rename(columns={"category_cds": "category"})
(OUT / "c1").mkdir(parents=True, exist_ok=True)
out.to_csv(OUT / "w1_manifest.tsv", sep="\t", index=False)
with open(OUT / "c1/queries.fasta", "w") as f:
    for k in order:
        s = ale_seq[k[4:]].rstrip("*")
        assert s and "*" not in s and s[0] == "M"
        f.write(f">{k}\n{s}\n")
log(f"folds {len(out):,}; tasks {out.task.nunique()} (task size {TASK_SIZE}); total aa {int(out.aa_len.sum()):,}; "
    f"aa median {out.aa_len.median():.0f}, max {out.aa_len.max()}")
log("len_bin:", out.len_bin.value_counts().sort_index().to_dict())
(OUT / "summary.txt").write_text("\n".join(L) + "\n")
