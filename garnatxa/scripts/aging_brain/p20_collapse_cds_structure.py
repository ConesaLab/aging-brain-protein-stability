#!/usr/bin/env python3
"""
Collapse the protein catalog by genomic CDS structure and build the AlphaFold set from it.

p12 collapsed reads by identical amino-acid sequence, so most "distinct proteins" differ only by
single-residue substitutions (read errors + CAST alleles in the B6xCAST F1): 75,411 FPM proteins
map to only 14,990 reference transcripts. This step groups all 6.3M p12 proteins by
(gene, chrom, strand, CDS exon coordinates) from the p13 CDS GTF, re-sums read support per
structure, re-applies the AlphaFold filter (>= --min-reads reads AND protein_coding gene), and
translates GRCm39 over each structure to get one clean sequence per structure (B6 allele, no read
errors).

The AA-level set from p19 is NOT modified. Its frozen copy lives in per_read/af_set_431k_frozen/.
Everything here goes to --out-dir (per_read/af_set_cds/).

Structures are excluded (kept in the table, flagged, not in the FASTA) when the genome translation
is not a clean ORF: CDS length not a multiple of 3, an internal stop, or an N base. These come from
indel-driven ORFs whose read sequence does not match the genome.

Labels: `category` is p14's call for the most-read protein; `category_cds` (used for the fold
order, the FASTA header and the analysis, decided 2026-09-24) is the same rules without the LRP2
5'UTR test, so identical CDS structures always get one label (p14 split 121,789 of them IPM/NPE by
the read's 5' end).

Fold order: tier 0 = every FPM structure (the within-gene references, ~15K); tier 1 = the rest,
ordered by a stratified random key (category_cds x length bin x read-support bin), so any prefix of
tier 1 is a proportionally stratified random sample. Sampling weights are computed after folding
(N_stratum / n_folded_stratum).

Outputs (--out-dir):
  structures.tsv                one row per structure passing the read + biotype filter
  structures.fasta              AF set (in_af_set: clean + >=2-read protein), fold order, header has category/reads
  protein_to_structure.tsv.gz   every p12 protein with a CDS -> struct_id (+ in frozen 431K set?)
  summary.txt                   counts, before/after, category conflicts, translation checks

Usage:
  python p20_collapse_cds_structure.py \
      --categories /storage/gge/Igor/per_read/protein/protein_categories.tsv \
      --gtf        /storage/gge/Igor/per_read/protein/isoforms.gtf \
      --fasta      /storage/gge/Igor/per_read/protein/collapsed_proteins.fasta \
      --genome     /storage/gge/Igor/aging_brain/ref/GRCm39.primary_assembly.genome.fa \
      --frozen     /storage/gge/Igor/per_read/af_set_431k_frozen/filtered_proteins.tsv \
      --out-dir    /storage/gge/Igor/per_read/af_set_cds
"""
import argparse
import gzip
import mmap
import os
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p14_sqanti_protein import SIMPLE, assign_category  # noqa: E402

CODON = {}
_b = "TCAG"
_aa = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
for i, a in enumerate(_b):
    for j, b in enumerate(_b):
        for k, c in enumerate(_b):
            CODON[a + b + c] = _aa[16 * i + 4 * j + k]
RC = str.maketrans("ACGTNacgtn", "TGCANtgcan")

LEN_BINS = [0, 150, 300, 500, 1000, 10**9]
LEN_LABELS = ["<150", "150-299", "300-499", "500-999", ">=1000"]
READ_BINS = [0, 2, 5, 20, 100, 10**12]
READ_LABELS = ["2", "3-5", "6-20", "21-100", ">100"]
CAT_ORDER = ["FPM", "IPM", "NPE", "NPC", "other"]


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- genome access (fai + mmap)
class Genome:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.idx = {}
        for line in open(path + ".fai"):
            name, length, offset, lb, lbytes = line.split("\t")[:5]
            self.idx[name] = (int(length), int(offset), int(lb), int(lbytes))

    def fetch(self, chrom, start, end):
        """1-based inclusive [start, end] on the + strand, upper case."""
        length, offset, lb, lbytes = self.idx[chrom]
        if start < 1 or end > length:
            raise ValueError(f"{chrom}:{start}-{end} outside 1..{length}")
        s, e = start - 1, end
        bs = offset + (s // lb) * lbytes + s % lb
        be = offset + ((e - 1) // lb) * lbytes + (e - 1) % lb + 1
        return self.mm[bs:be].replace(b"\n", b"").replace(b"\r", b"").decode().upper()


def translate(nt):
    return "".join(CODON.get(nt[i:i + 3], "X") for i in range(0, len(nt) - 2, 3))


# ---------------------------------------------------------------- GTF -> CDS structure per protein
def read_cds_structures(gtf_path, wanted):
    """Stream the p13 GTF (CDS lines grouped per transcript). Returns protein_id -> key, where
    key = 'gene_id|chrom|strand|s-e,s-e,...' (CDS coords in genomic order) and a dict of the
    first-CDS phase (5'-most CDS) per key."""
    rx = re.compile(r'gene_id "([^"]+)"; transcript_id "([^"]+)"')
    p2key, phase0 = {}, {}
    cur, segs, info = None, [], None
    done = set()

    def flush():
        if cur is None or not segs:
            return
        if cur in done:
            sys.exit(f"ERROR: CDS lines of {cur} are not contiguous in the GTF")
        done.add(cur)
        segs.sort()
        gene, chrom, strand = info
        key = f"{gene}|{chrom}|{strand}|" + ",".join(f"{s}-{e}" for s, e, _ in segs)
        p2key[cur] = key
        first = segs[0] if strand == "+" else segs[-1]
        phase0.setdefault(key, first[2])

    n = 0
    with open(gtf_path) as fh:
        for line in fh:
            f = line.split("\t", 9)
            if f[2] != "CDS":
                continue
            m = rx.search(f[8])
            t = m.group(2)
            if t not in wanted:
                continue
            if t != cur:
                flush()
                cur, segs, info = t, [], (m.group(1), f[0], f[6])
            segs.append((int(f[3]), int(f[4]), 0 if f[7] == "." else int(f[7])))
            n += 1
            if n % 10_000_000 == 0:
                log(f"  GTF: {n:,} CDS lines, {len(p2key):,} proteins")
    flush()
    return p2key, phase0


def genome_translate(g, key, phase):
    gene, chrom, strand, spans = key.split("|")
    segs = [tuple(map(int, s.split("-"))) for s in spans.split(",")]
    nt = "".join(g.fetch(chrom, s, e) for s, e in segs)
    if strand == "-":
        nt = nt.translate(RC)[::-1]
    nt = nt[phase:]
    aa = translate(nt)
    has_stop = aa.endswith("*")
    body = aa[:-1] if has_stop else aa
    return {
        "cds_nt": len(nt),
        "frame_ok": len(nt) % 3 == 0,
        "has_N": "N" in nt,
        "internal_stop": "*" in body,
        "has_stop": has_stop,
        "starts_M": body.startswith("M"),
        "genome_aa": body,
    }


def read_fasta_subset(path, wanted):
    seqs, cur, buf = {}, None, []
    with open(path) as fh:
        for line in fh:
            if line[0] == ">":
                if cur is not None:
                    seqs[cur] = "".join(buf)
                pid = line[1:].split(None, 1)[0]
                cur, buf = (pid if pid in wanted else None), []
            elif cur is not None:
                buf.append(line.strip())
    if cur is not None:
        seqs[cur] = "".join(buf)
    return seqs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--categories", required=True)
    ap.add_argument("--gtf", required=True)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--genome", required=True)
    ap.add_argument("--frozen", required=True, help="frozen p19 filtered_proteins.tsv (431K set)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-reads", type=int, default=2)
    ap.add_argument("--biotypes", default="protein_coding")
    ap.add_argument("--seed", type=int, default=20260924)
    ap.add_argument("--support", choices=["protein", "structure"], default="protein",
                    help="protein (default): the structure must contain an AA sequence "
                         "with >= --min-reads reads; structure: reads pooled over all its sequences")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    frozen_dir = os.path.dirname(os.path.abspath(args.frozen))
    out_abs = os.path.abspath(args.out_dir)
    if out_abs == frozen_dir or out_abs.startswith(frozen_dir + os.sep):
        sys.exit("ERROR: --out-dir must not be inside the frozen set")

    # ---------------------------------------------------------------- 1. categories (6.3M)
    cols = ["protein_id", "gene_id", "gene_name", "n_reads", "aa_len", "best_ref_tx",
            "category", "protein_subtype", "gene_type"]
    cat = pd.read_csv(args.categories, sep="\t", usecols=cols, dtype={"best_ref_tx": str})
    log(f"categories: {len(cat):,} proteins, {cat.n_reads.sum():,} reads")
    frozen_ids = set(pd.read_csv(args.frozen, sep="\t", usecols=["protein_id"]).protein_id)
    log(f"frozen AF set: {len(frozen_ids):,} proteins")

    # ---------------------------------------------------------------- 2. CDS structure per protein
    p2key, phase0 = read_cds_structures(args.gtf, set(cat.protein_id))
    cat["key"] = cat.protein_id.map(p2key)
    no_cds = cat.key.isna()
    log(f"proteins with a CDS: {(~no_cds).sum():,}; without: {no_cds.sum():,} "
        f"({cat.loc[no_cds, 'n_reads'].sum():,} reads)")
    missing_frozen = frozen_ids - set(cat.loc[~no_cds, "protein_id"])
    if missing_frozen:
        sys.exit(f"ERROR: {len(missing_frozen)} frozen AF proteins have no CDS in the GTF")
    cat = cat[~no_cds].copy()
    cat["in_frozen"] = cat.protein_id.isin(frozen_ids)

    # ---------------------------------------------------------------- 3. aggregate per structure
    # representative = most-read protein; its category / subtype / best_ref_tx label the structure
    cat = cat.sort_values(["key", "n_reads", "protein_id"], ascending=[True, False, True])
    g = cat.groupby("key", sort=False)
    st = g.agg(gene_id=("gene_id", "first"), gene_name=("gene_name", "first"),
               gene_type=("gene_type", "first"), rep_protein=("protein_id", "first"),
               category=("category", "first"), protein_subtype=("protein_subtype", "first"),
               best_ref_tx=("best_ref_tx", "first"), n_reads=("n_reads", "sum"),
               n_proteins=("protein_id", "size"), rep_reads=("n_reads", "first"),
               n_frozen=("in_frozen", "sum"), n_categories=("category", "nunique"))
    st = st.reset_index()
    log(f"distinct CDS structures (all proteins): {len(st):,}")

    biotypes = None if args.biotypes == "all" else set(args.biotypes.split(","))
    keep = st.n_reads >= args.min_reads
    if biotypes:
        keep &= st.gene_type.isin(biotypes)
    af = st[keep].copy()
    log(f"structures with >= {args.min_reads} reads & {args.biotypes}: {len(af):,}")

    # stable names: CDS_<gene>_<rank by reads within gene>
    af = af.sort_values(["gene_name", "n_reads", "key"], ascending=[True, False, True])
    rank = af.groupby("gene_name").cumcount() + 1
    safe_gene = af.gene_name.astype(str).str.replace(r"[^A-Za-z0-9_-]", "_", regex=True)
    af["struct_id"] = "CDS_" + safe_gene + "_" + rank.astype(str)

    # ---------------------------------------------------------------- 4. genome translation
    genome = Genome(args.genome)
    tr = [genome_translate(genome, k, phase0[k]) for k in af.key]
    tr = pd.DataFrame(tr, index=af.index)
    af = pd.concat([af, tr], axis=1)
    af["aa_len"] = af.genome_aa.str.len()
    af["clean"] = af.frame_ok & ~af.has_N & ~af.internal_stop
    # AF set: clean AND read support: proteins with >= 2 supporting reads,
    # i.e. the structure's most-read AA sequence has >= --min-reads reads. Structures that pass only
    # after pooling singletons stay in structures.tsv (in_af_set False) for later use.
    af["protein_support_ok"] = af.rep_reads >= args.min_reads
    af["in_af_set"] = af.clean & (af.protein_support_ok if args.support == "protein" else True)

    rep_seq = read_fasta_subset(args.fasta, set(af.rep_protein))
    af["rep_aa"] = af.rep_protein.map(rep_seq).str.rstrip("*")
    af["rep_equals_genome"] = af.rep_aa == af.genome_aa

    def n_diff(a, b):
        if not isinstance(a, str) or len(a) != len(b):
            return -1
        return sum(x != y for x, y in zip(a, b))

    af["rep_vs_genome_mismatch"] = [n_diff(a, b) for a, b in zip(af.rep_aa, af.genome_aa)]

    # ---------------------------------------------------------------- 4b. CDS-only category
    # p14 splits identical CDS structures into IPM vs NPE by the read's 5'UTR (LRP2 utr_cat): the
    # same in-frame N-truncated protein is IPM when the read's 5' end sits in a known structure and
    # NPE when it does not. category_cds reruns the p14 rules on the rep protein with that test
    # switched off (utr_cat forced to 'subset'); nothing else in the rules changes.
    mcols = ["protein_id", "pr_splice_cat", "pr_nterm_diff", "pr_cterm_diff", "pr_nterm_gene_diff",
             "pr_cterm_gene_diff", "pr_nhang", "utr_cat", "nterm_frame"]
    reps = set(af.rep_protein)
    met = []
    for ch in pd.read_csv(args.categories, sep="\t", usecols=mcols, chunksize=1_000_000,
                          dtype={"pr_splice_cat": str, "utr_cat": str, "nterm_frame": str}):
        met.append(ch[ch.protein_id.isin(reps)])
    met = pd.concat(met).set_index("protein_id")

    def num(x):
        return "NA" if pd.isna(x) else int(x)

    ccds = {}
    for pid, mono in zip(af.rep_protein, af.key.str.count(",") == 0):
        r = met.loc[pid]
        if pd.isna(r.pr_splice_cat) or r.pr_splice_cat == "NA":
            continue
        m = {"pr_splice_cat": r.pr_splice_cat, "pr_splice_subcat": "mono-exon" if mono else "multi-exon",
             "pr_nterm_diff": num(r.pr_nterm_diff), "pr_cterm_diff": num(r.pr_cterm_diff),
             "pr_nterm_gene_diff": num(r.pr_nterm_gene_diff), "pr_cterm_gene_diff": num(r.pr_cterm_gene_diff),
             "pr_nhang": num(r.pr_nhang), "utr_cat": "subset", "nterm_frame": r.nterm_frame}
        ccds[pid] = SIMPLE.get(assign_category(m)[0], "other")
    af["category_cds"] = af.rep_protein.map(ccds).fillna(af.category)
    af["rep_utr_cat"] = af.rep_protein.map(met.utr_cat)
    ipm = cat[cat.category == "IPM"].groupby("key").n_reads.sum()
    npe = cat[cat.category == "NPE"].groupby("key").n_reads.sum()
    tot = af.key.map(ipm).fillna(0) + af.key.map(npe).fillna(0)
    af["ipm_read_share"] = (af.key.map(ipm).fillna(0) / tot).where(tot > 0)

    # ---------------------------------------------------------------- 5. reference pairing + order
    fpm = af[af.in_af_set & (af.category_cds == "FPM")]
    ref_by_tx = fpm.sort_values("n_reads", ascending=False).drop_duplicates("best_ref_tx")
    ref_by_tx = ref_by_tx.set_index("best_ref_tx").struct_id
    af["ref_struct_id"] = np.where(af.category_cds == "FPM", af.struct_id,
                                   af.best_ref_tx.map(ref_by_tx))
    af["len_bin"] = pd.cut(af.aa_len, LEN_BINS, right=False, labels=LEN_LABELS).astype(str)
    af["read_bin"] = pd.cut(af.n_reads, READ_BINS, right=True, labels=READ_LABELS).astype(str)
    af["stratum"] = af.category_cds + "|" + af.len_bin + "|" + af.read_bin

    rng = np.random.default_rng(args.seed)
    af["fold_tier"] = np.where(af.category_cds == "FPM", 0, 1)
    af["_u"] = rng.random(len(af))
    clean = af.in_af_set
    # stratified key: position within the stratum's random order, scaled to (0, 1),
    # with a random offset so strata interleave rather than tie
    af.loc[clean, "_r"] = af[clean].groupby("stratum")["_u"].rank(method="first")
    af.loc[clean, "_n"] = af[clean].groupby("stratum")["_u"].transform("size")
    af.loc[clean, "_key"] = (af.loc[clean, "_r"] - rng.random(clean.sum())) / af.loc[clean, "_n"]
    af = af.sort_values(["in_af_set", "fold_tier", "_key"], ascending=[False, True, True])
    af["fold_order"] = np.where(af.in_af_set, np.arange(1, len(af) + 1), -1)

    # ---------------------------------------------------------------- 6. write
    out_cols = ["struct_id", "fold_order", "fold_tier", "in_af_set", "clean", "protein_support_ok", "gene_id", "gene_name",
                "category", "category_cds", "rep_utr_cat", "ipm_read_share", "protein_subtype", "best_ref_tx", "ref_struct_id", "n_reads",
                "n_proteins", "rep_protein", "rep_reads", "n_frozen", "n_categories", "aa_len",
                "len_bin", "read_bin", "stratum", "cds_nt", "frame_ok", "has_N", "internal_stop",
                "has_stop", "starts_M", "rep_equals_genome", "rep_vs_genome_mismatch", "key"]
    af[out_cols].to_csv(os.path.join(args.out_dir, "structures.tsv"), sep="\t", index=False)

    with open(os.path.join(args.out_dir, "structures.fasta"), "w") as fh:
        for r in af[af.in_af_set].itertuples():
            fh.write(f">{r.struct_id} gene={r.gene_name} category={r.category_cds} category_p14={r.category} n_reads={r.n_reads} "
                     f"n_proteins={r.n_proteins} aa_len={r.aa_len} fold_order={r.fold_order}\n")
            for i in range(0, len(r.genome_aa), 60):
                fh.write(r.genome_aa[i:i + 60] + "\n")

    k2s = dict(zip(af.key, af.struct_id))
    p2s = cat[["protein_id", "n_reads", "category", "in_frozen", "key"]].copy()
    p2s["struct_id"] = p2s.key.map(k2s)
    p2s.drop(columns="key").to_csv(os.path.join(args.out_dir, "protein_to_structure.tsv.gz"),
                                   sep="\t", index=False, compression="gzip")

    # ---------------------------------------------------------------- 7. summary
    L = []
    L.append("p20 CDS-structure collapse")
    L.append(f"input proteins with CDS: {len(cat):,} ({cat.n_reads.sum():,} reads)")
    L.append(f"distinct structures (all): {len(st):,}")
    L.append(f"AF filter (>= {args.min_reads} reads & {args.biotypes}): {len(af):,} structures")
    L.append(f"  clean: {af.clean.sum():,}")
    L.append(f"  AF set (clean + support={args.support}, in FASTA): {af.in_af_set.sum():,}")
    L.append(f"  excluded: frame {(~af.frame_ok).sum():,}, internal stop "
             f"{(af.frame_ok & af.internal_stop).sum():,}, N {af.has_N.sum():,}")
    L.append(f"  structures containing >= 1 frozen-431K protein: {(af.n_frozen > 0).sum():,}")
    L.append(f"  new structures (all members < {args.min_reads} reads): {(af.n_frozen == 0).sum():,}")
    fz = p2s[p2s.in_frozen]
    L.append(f"frozen 431K proteins mapped to a kept structure: {fz.struct_id.notna().sum():,} "
             f"of {len(fz):,}; in a clean one: "
             f"{fz.struct_id.isin(set(af.loc[af.clean, 'struct_id'])).sum():,}")
    L.append(f"structures with > 1 protein category: {(af.n_categories > 1).sum():,}")
    L.append("category (p14, rep protein) vs category_cds (5'UTR test off), clean structures:")
    L.append(pd.crosstab(af.loc[af.clean, "category"], af.loc[af.clean, "category_cds"]).to_string())
    L.append(f"rep protein == genome translation: {af.loc[af.clean, 'rep_equals_genome'].mean():.1%} "
             f"(clean); median mismatches when same length: "
             f"{af.loc[af.clean & (af.rep_vs_genome_mismatch > 0), 'rep_vs_genome_mismatch'].median()}")
    L.append(f"starts with M: {af.loc[af.clean, 'starts_M'].mean():.1%}; ends with stop: "
             f"{af.loc[af.clean, 'has_stop'].mean():.1%}")
    L.append("")
    L.append("category          frozen_proteins  structures  clean  AF_set  AF_set(cds label)  no_ref_partner(novel, AF set, cds label)")
    fcat = Counter(pd.read_csv(args.frozen, sep="\t", usecols=["category"]).category)
    for c in CAT_ORDER + sorted(set(af.category) - set(CAT_ORDER)):
        sub = af[af.category == c]
        sub_cds = af[af.in_af_set & (af.category_cds == c)]
        nopart = sub_cds.ref_struct_id.isna().sum() if c != "FPM" else 0
        n_cds = len(sub_cds)
        L.append(f"{c:<17} {fcat.get(c, 0):>15,} {len(sub):>11,} {sub.clean.sum():>6,} "
                 f"{sub.in_af_set.sum():>7,} {n_cds:>17,} {nopart:>10,}")
    L.append("")
    L.append(f"aa_len (clean): median {af.loc[af.clean, 'aa_len'].median():.0f}, "
             f"99% {af.loc[af.clean, 'aa_len'].quantile(.99):.0f}, max {af.loc[af.clean, 'aa_len'].max()}")
    L.append(f"fold tier 0 (FPM): {((af.fold_tier == 0) & af.in_af_set).sum():,}; "
             f"tier 1: {((af.fold_tier == 1) & af.in_af_set).sum():,}; strata: {af.loc[af.in_af_set, 'stratum'].nunique()}")
    txt = "\n".join(L)
    open(os.path.join(args.out_dir, "summary.txt"), "w").write(txt + "\n")
    log(txt)


if __name__ == "__main__":
    main()
