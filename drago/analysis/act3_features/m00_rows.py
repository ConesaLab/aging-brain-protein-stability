#!/usr/bin/env python3
"""m00: feature rows + sequences for one DATASET.

brain:   all 50,563 eligible structures (fold set: in_af_set, starts_M, has_stop; minus ~/af3/drops). Paired = IPM / NPE /
         NPC whose ref_struct_id is an eligible FPM (the T3 pairing; "other" is never paired).
ale_ext: the 1,500 novel structures of the external fold; partner = brain W1 FPM or the folded Alejandro FPM.

Support features, pooled over samples (never per age): log reads, fraction of the dataset's samples with >= 1 read,
percentile of n_reads within the dataset's eligible set. Per-sample reads come from collapsed_proteins (p12) summed
over the proteins of each structure (protein_to_structure); their total must equal the structure's n_reads.

Outputs (OUT = ~/analysis/act3_features/<dataset>/): rows.tsv.gz, seqs.fasta (rows + partners), summary_m00.txt.
"""
import numpy as np
import pandas as pd

from m_config import (ALE, ALE_ELIG, ALE_EXT, BRAIN_COLLAPSED, BRAIN_DROPS, BRAIN_INP, DATASET, NOVEL, OUT,
                      load_structures, read_fasta)

log_lines = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)


COLS = ["struct_id", "in_af_set", "category_cds", "starts_M", "has_stop", "protein_subtype", "gene_id", "gene_name",
        "key", "aa_len", "n_reads", "n_proteins", "ref_struct_id", "len_bin", "read_bin"]


def support(inp, collapsed, ids):
    """Per-structure pooled support over the structures in ids (the dataset's eligible set)."""
    p2s = pd.read_csv(inp / "protein_to_structure.tsv.gz", sep="\t", usecols=["protein_id", "struct_id"])
    p2s = p2s[p2s.struct_id.isin(ids)]
    head = pd.read_csv(collapsed, sep="\t", nrows=0).columns.tolist()
    scols = head[head.index("n_reads") + 1: head.index("chrom")]
    parts = []
    for ch in pd.read_csv(collapsed, sep="\t", usecols=["protein_id"] + scols, chunksize=1_000_000):
        ch = ch.merge(p2s, on="protein_id")
        if len(ch):
            parts.append(ch.groupby("struct_id")[scols].sum())
    ps = pd.concat(parts).groupby(level=0).sum()
    return ps, scols


if DATASET == "brain":
    st = load_structures(BRAIN_INP / "structures.tsv", COLS)
    drops = set(pd.concat([pd.read_csv(f, sep="\t") for f in sorted(BRAIN_DROPS.glob("*.tsv"))]).struct_id)
    el = st[st.in_af_set & st.starts_M & st.has_stop & ~st.struct_id.isin(drops)].copy()
    fpm_ids = set(el.struct_id[el.category_cds == "FPM"])
    el["paired"] = el.category_cds.isin(NOVEL) & el.ref_struct_id.isin(fpm_ids)
    el["partner_id"] = np.where(el.paired, el.ref_struct_id, "")
    keyof = el.set_index("struct_id").key
    el["partner_key"] = el.partner_id.map(keyof).fillna("")
    ps, scols = support(BRAIN_INP, BRAIN_COLLAPSED, set(el.struct_id))
    seq = read_fasta(BRAIN_INP / "structures.fasta")
    rows = el
    pseq = {}
elif DATASET == "ale_app":
    ast = load_structures(ALE / "af_set_cds/structures.tsv", COLS).set_index("struct_id")
    eli = pd.read_csv(ALE_ELIG, sep="\t", usecols=["struct_id"])
    el = ast.loc[eli.struct_id].reset_index()          # Alejandro eligible set: percentile reference
    ps, scols = support(ALE / "af_set_cds", ALE / "protein/collapsed_proteins.tsv.gz", set(el.struct_id))
    fpm = set(el.struct_id[el.category_cds == "FPM"])
    rows = el[el.category_cds.isin(NOVEL) & el.ref_struct_id.isin(fpm)].copy()
    log(f"ale_app: eligible {len(el):,}; paired novel with an eligible FPM partner {len(rows):,}")
    assert len(rows) == 76146, "differs from the d11 count (76,146)"
    keyof = el.set_index("struct_id").key
    rows["partner_key"] = rows.ref_struct_id.map(keyof)
    rows["partner_id"] = "ALE_" + rows.ref_struct_id
    rows["struct_id"] = "ALE_" + rows.struct_id
    rows["paired"] = True
    aseq = read_fasta(ALE / "af_set_cds/structures.fasta")
    seq = {"ALE_" + k: v for k, v in aseq.items()}
    pseq = {}
    ps.index = ps.index.map(lambda x: "ALE_" + x)
    el["struct_id"] = "ALE_" + el.struct_id
else:
    man = pd.read_csv(ALE_EXT, sep="\t", dtype=str)
    nov = man[man.role == "novel"].copy()
    ast = load_structures(ALE / "af_set_cds/structures.tsv", COLS).set_index("struct_id")
    eli = pd.read_csv(ALE_ELIG, sep="\t", usecols=["struct_id"])
    el = ast.loc[eli.struct_id].reset_index()          # Alejandro eligible set: percentile reference
    ps, scols = support(ALE / "af_set_cds", ALE / "protein/collapsed_proteins.tsv.gz", set(el.struct_id))
    el = el.set_index("struct_id")
    rows = el.loc[nov.orig_struct_id].reset_index()
    rows["struct_id_orig"] = rows.struct_id
    rows["struct_id"] = "ALE_" + rows.struct_id
    rows["paired"] = True
    rows["partner_id"] = nov.partner_id.values
    rows["partner_key"] = el.loc[[r[4:] for r in nov.ref_struct_id], "key"].values
    aseq = read_fasta(ALE / "af_set_cds/structures.fasta")
    bseq = read_fasta(BRAIN_INP / "structures.fasta")
    seq = {"ALE_" + k: aseq[k] for k in rows.struct_id_orig}
    pseq = {p: (bseq[p] if not p.startswith("ALE_") else aseq[p[4:]]) for p in rows.partner_id}
    ps.index = ps.index.map(lambda x: "ALE_" + x)
    el = el.reset_index()
    el["struct_id"] = "ALE_" + el.struct_id

# support features (percentile within the dataset's eligible set)
tot = ps[scols].sum(axis=1)
ref = el.set_index("struct_id").n_reads
chk = (tot.reindex(ref.index).fillna(0).astype(int) == ref).mean()
log(f"dataset {DATASET}: rows {len(rows):,}; samples {len(scols)}; per-sample reads sum == n_reads: {chk:.4f}")
assert chk > 0.999, "per-sample counts do not reproduce n_reads"
pct = ref.rank(pct=True)
rows = rows.set_index("struct_id")
rows["log_reads"] = np.log10(rows.n_reads)
rows["frac_samples"] = (ps.reindex(rows.index)[scols] > 0).sum(axis=1) / len(scols)
rows["reads_pct"] = pct.reindex(rows.index)
rows["n_cds_exons"] = rows.key.str.split("|").str[3].str.count(",") + 1
assert rows.reads_pct.notna().all() and rows.frac_samples.gt(0).all()

keep = ["category_cds", "protein_subtype", "gene_id", "gene_name", "key", "aa_len", "n_reads", "n_proteins", "len_bin",
        "read_bin", "paired", "partner_id", "partner_key", "log_reads", "frac_samples", "reads_pct", "n_cds_exons"]
rows = rows[keep].rename(columns={"category_cds": "category"})
rows.insert(0, "dataset", DATASET)
rows.index.name = "row_id"
rows.to_csv(OUT / "rows.tsv.gz", sep="\t")

allseq = {k: seq[k] for k in rows.index}
for p in rows.partner_id[rows.paired]:
    allseq[p] = pseq.get(p) or seq[p]
assert all(allseq.values()) and not any("*" in s for s in allseq.values())
with open(OUT / "seqs.fasta", "w") as f:
    for k, s in allseq.items():
        f.write(f">{k}\n{s}\n")
log(f"sequences written {len(allseq):,} (rows {len(rows):,} + partners not among rows "
    f"{len(allseq) - len(rows):,}); residues {sum(map(len, allseq.values())):,}")
log("rows by category x paired:", pd.crosstab(rows.category, rows.paired).to_dict("index"))
log("partners:", rows.partner_id[rows.paired].nunique())
(OUT / "summary_m00.txt").write_text("\n".join(log_lines) + "\n")
