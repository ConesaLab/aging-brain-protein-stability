#!/usr/bin/env python3
"""
Where do the frameshifts in p20's non-clean CDS structures come from: read errors or real
CAST/EiJ alleles?

p20 found that 70% of >=2-read CDS structures do not translate cleanly from GRCm39: the genomic
CDS length is off by 1-2 nt from the read's ORF, i.e. the ORF was called through an indel in the
read. The mice are B6xCAST F1, so some of those indels can be real CAST alleles (heterozygous, the
protein is real but the B6 genome translation is wrong). This script checks every indel inside the
CDS of each structure's representative read (the read p13 used to place the CDS) against:

  1. Mouse Genomes Project REL-2112 CAST_EiJ indels (GRCm39): same signed length within
     +/- --window bp (repeat/homopolymer placement differs between aligners). A chance-match
     rate is estimated by repeating the match with every position shifted by +1 kb.
  2. The reads themselves: how many reads in all 16 brain samples carry the exact same indel
     (chrom, gpos, size), in how many samples, and what fraction of reads spanning the position
     (a heterozygous allele should sit near 0.5; allele-specific expression can skew it).

chain-table indel_gpos is the 0-based genomic position where the CIGAR I/D op occurs; for a VCF
indel (anchor base + inserted/deleted bases) that equals the 1-based VCF POS.

Outputs (--out-dir, default per_read/af_set_cds/):
  indel_origin.tsv        one row per structure: frameshift indels in the rep read CDS, how many
                          match CAST, allele fractions, verdict
  indel_events.tsv.gz     one row per (structure, indel)
  indel_origin_summary.txt
"""
import argparse
import gzip
import os
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd

SAMPLES = [
    "cortex_old_PB392", "cortex_old_PB393", "cortex_old_PB394", "cortex_old_PB395",
    "cortex_young_PB388", "cortex_young_PB389", "cortex_young_PB390", "cortex_young_PB391",
    "hippo_old_PB384", "hippo_old_PB385", "hippo_old_PB386", "hippo_old_PB387",
    "hippo_young_PB380", "hippo_young_PB381", "hippo_young_PB382", "hippo_young_PB383",
]
CHAIN_COLS = ["read_id", "chrom", "aln_start", "aln_end", "indel_gpos"]


def log(*a):
    print(*a, flush=True)


def parse_indels(s):
    if not isinstance(s, str) or not s:
        return []
    out = []
    for tok in s.split(","):
        p, z = tok.split(":")
        out.append((int(p), int(z)))
    return out


def read_chain(path, reads=None):
    it = pd.read_csv(path, sep="\t", usecols=CHAIN_COLS, chunksize=500_000,
                     dtype={"indel_gpos": str})
    for ch in it:
        if reads is not None:
            ch = ch[ch.read_id.isin(reads)]
        yield ch


# ---------------------------------------------------------------- pass 1: rep read indels
def pass1(args_):
    path, reads = args_
    out = {}
    for ch in read_chain(path, reads):
        for r in ch.itertuples(index=False):
            out[r.read_id] = (r.chrom, parse_indels(r.indel_gpos))
    return out


# ---------------------------------------------------------------- pass 2: recurrence + coverage
_TARGET = None


def _init(target):
    global _TARGET
    _TARGET = target


def pass2(path):
    hits = Counter()
    starts, ends = defaultdict(list), defaultdict(list)
    for ch in read_chain(path):
        for chrom, a, b in zip(ch.chrom.values, ch.aln_start.values, ch.aln_end.values):
            starts[chrom].append(a)
            ends[chrom].append(b)
        for chrom, s in zip(ch.chrom.values, ch.indel_gpos.values):
            tset = _TARGET.get(chrom)
            if tset is None or not isinstance(s, str):
                continue
            for tok in s.split(","):
                p, z = tok.split(":")
                k = (int(p), int(z))
                if k in tset:
                    hits[(chrom,) + k] += 1
    cov = {c: (np.sort(np.array(starts[c], dtype=np.int64)),
               np.sort(np.array(ends[c], dtype=np.int64))) for c in starts}
    return hits, cov


def coverage_at(cov_list, chrom, pos):
    n = 0
    for cov in cov_list:
        if chrom not in cov:
            continue
        s, e = cov[chrom]
        n += np.searchsorted(s, pos, side="right") - np.searchsorted(e, pos, side="right")
    return n


def load_cast(path):
    d = pd.read_csv(path, sep="\t", header=None, names=["chrom", "pos", "size", "gt"],
                    dtype={"chrom": str})
    idx = {}
    for (c, z), g in d.groupby(["chrom", "size"]):
        idx[(c, z)] = np.sort(g.pos.values)
    return idx, len(d)


def cast_match(idx, chrom, pos, size, window):
    arr = idx.get((chrom, size))
    if arr is None:
        return False
    i = np.searchsorted(arr, pos - window)
    return i < len(arr) and arr[i] <= pos + window


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P = "/storage/gge/Igor/per_read"
    ap.add_argument("--structures", default=f"{P}/af_set_cds/structures.tsv")
    ap.add_argument("--fasta", default=f"{P}/protein/collapsed_proteins.fasta")
    ap.add_argument("--read-to-protein", default=f"{P}/protein/read_to_protein.tsv.gz")
    ap.add_argument("--chains-dir", default=f"{P}/chains")
    ap.add_argument("--cast", default="/storage/gge/Igor/aging_brain/ref/mgp_REL2021/CAST_EiJ_indels.tsv.gz")
    ap.add_argument("--out-dir", default=f"{P}/af_set_cds")
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--samples", nargs="+", default=SAMPLES, help="(testing) subset of samples")
    ap.add_argument("--max-structures", type=int, default=0, help="(testing) first N structures")
    args = ap.parse_args()

    st = pd.read_csv(args.structures, sep="\t",
                     usecols=["struct_id", "clean", "frame_ok", "internal_stop", "category",
                              "n_reads", "n_proteins", "rep_protein", "rep_reads", "read_bin", "key"])
    if args.max_structures:
        st = st.head(args.max_structures)
    log(f"structures: {len(st):,}")

    # rep read of each rep protein (p13 placed the CDS from this read)
    want = set(st.rep_protein)
    rep_read = {}
    with open(args.fasta) as fh:
        for line in fh:
            if line[0] != ">":
                continue
            pid, rest = line[1:].split(None, 1)
            if pid in want:
                rep_read[pid] = rest.rsplit("rep_read=", 1)[1].split()[0]
    st["rep_read"] = st.rep_protein.map(rep_read)
    if st.rep_read.isna().any():
        sys.exit(f"ERROR: {st.rep_read.isna().sum()} rep proteins without rep_read")

    reads = set(st.rep_read)
    r2s = {}
    for ch in pd.read_csv(args.read_to_protein, sep="\t", chunksize=2_000_000):
        ch = ch[ch.read_id.isin(reads)]
        r2s.update(zip(ch.read_id, ch["sample"]))
    st["sample"] = st.rep_read.map(r2s)
    log(f"rep reads with sample: {st['sample'].notna().sum():,} of {len(st):,}")

    # ---------------------------------------------------------------- pass 1
    by_sample = st.groupby("sample").rep_read.apply(set).to_dict()
    jobs = [(os.path.join(args.chains_dir, f"{s}.chains.tsv.gz"), by_sample.get(s, set()))
            for s in args.samples]
    rep_indels = {}
    with Pool(args.threads) as pool:
        for d in pool.map(pass1, jobs):
            rep_indels.update(d)
    log(f"rep reads found in chain tables: {len(rep_indels):,}")

    # indels inside the CDS segments of each structure
    ev = []
    for r in st.itertuples(index=False):
        rec = rep_indels.get(r.rep_read)
        if rec is None:
            continue
        chrom, ind = rec
        _, kchrom, _, spans = r.key.split("|")
        if chrom != kchrom:
            continue
        segs = [tuple(map(int, x.split("-"))) for x in spans.split(",")]
        for p, z in ind:
            # CDS segment s..e is 1-based inclusive -> 0-based [s-1, e). A deletion at p removes
            # bases p..p-z-1 (0-based); an insertion at p sits before 0-based base p.
            if any(s - 1 <= p < e for s, e in segs) or (z > 0 and any(p == e for s, e in segs)):
                ev.append((r.struct_id, chrom, p, z))
    ev = pd.DataFrame(ev, columns=["struct_id", "chrom", "gpos", "size"])
    ev["frameshift"] = ev["size"] % 3 != 0
    log(f"CDS indels in rep reads: {len(ev):,} ({ev.frameshift.sum():,} frameshifting)")

    # ---------------------------------------------------------------- CAST match
    cast, n_cast = load_cast(args.cast)
    log(f"CAST_EiJ indels: {n_cast:,}")
    ev["cast"] = [cast_match(cast, c, p, z, args.window) for c, p, z in zip(ev.chrom, ev.gpos, ev["size"])]
    ev["cast_exact"] = [cast_match(cast, c, p, z, 0) for c, p, z in zip(ev.chrom, ev.gpos, ev["size"])]
    ev["cast_shift1kb"] = [cast_match(cast, c, p + 1000, z, args.window)
                           for c, p, z in zip(ev.chrom, ev.gpos, ev["size"])]

    # ---------------------------------------------------------------- pass 2
    target = defaultdict(set)
    for c, p, z in zip(ev.chrom, ev.gpos, ev["size"]):
        target[c].add((p, z))
    target = dict(target)
    paths = [os.path.join(args.chains_dir, f"{s}.chains.tsv.gz") for s in args.samples]
    hits_all, n_samp, covs = Counter(), Counter(), []
    with Pool(min(args.threads, 4), initializer=_init, initargs=(target,)) as pool:
        for hits, cov in pool.imap(pass2, paths):
            hits_all.update(hits)
            n_samp.update(hits.keys())
            covs.append(cov)
    keys = list(zip(ev.chrom, ev.gpos, ev["size"]))
    ev["n_reads_with"] = [hits_all.get(k, 0) for k in keys]
    ev["n_samples_with"] = [n_samp.get(k, 0) for k in keys]
    ucov = {k: coverage_at(covs, k[0], k[1]) for k in set(keys)}
    ev["coverage"] = [ucov[k] for k in keys]
    ev["allele_frac"] = ev.n_reads_with / ev.coverage.clip(lower=1)
    del covs

    # ---------------------------------------------------------------- per structure
    fs = ev[ev.frameshift]
    agg = fs.groupby("struct_id").agg(n_fs=("gpos", "size"), n_fs_cast=("cast", "sum"),
                                      n_fs_cast_shift=("cast_shift1kb", "sum"),
                                      fs_net=("size", "sum"),
                                      af_min=("allele_frac", "min"), af_max=("allele_frac", "max"),
                                      samples_min=("n_samples_with", "min"))
    n_ind = ev.groupby("struct_id").size().rename("n_cds_indels")
    out = st.drop(columns=["key"]).join(agg, on="struct_id").join(n_ind, on="struct_id")
    out[["n_fs", "n_fs_cast", "n_fs_cast_shift", "n_cds_indels"]] = \
        out[["n_fs", "n_fs_cast", "n_fs_cast_shift", "n_cds_indels"]].fillna(0).astype(int)

    def verdict(r):
        if r.n_fs == 0:
            return "no_fs_indel"
        if r.n_fs_cast == r.n_fs:
            return "all_fs_cast"
        if r.n_fs_cast == 0:
            return "no_fs_cast"
        return "mixed"

    out["fs_verdict"] = [verdict(r) for r in out.itertuples()]
    # a real heterozygous allele: in >= 12/16 samples and 20-80% of spanning reads
    out["fs_allelic_reads"] = (out.n_fs > 0) & (out.samples_min >= 12) & (out.af_min >= 0.2) & (out.af_max <= 0.8)

    out.to_csv(os.path.join(args.out_dir, "indel_origin.tsv"), sep="\t", index=False)
    ev.to_csv(os.path.join(args.out_dir, "indel_events.tsv.gz"), sep="\t", index=False, compression="gzip")

    # ---------------------------------------------------------------- summary
    L = ["p20b indel origin (rep read of each CDS structure vs MGP CAST_EiJ + read recurrence)"]
    L.append(f"window +/-{args.window} bp, same signed length; CAST indels {n_cast:,}")
    L.append(f"frameshift CDS indels: {len(fs):,}; CAST-matched {fs.cast.mean():.1%} "
             f"(exact {fs.cast_exact.mean():.1%}); shifted-1kb chance {fs.cast_shift1kb.mean():.1%}")
    L.append(f"in-frame CDS indels: {(~ev.frameshift).sum():,}; CAST-matched "
             f"{ev.loc[~ev.frameshift, 'cast'].mean():.1%}")
    L.append("")
    for lab, m in [("frame-fail", ~out.frame_ok), ("internal stop", out.frame_ok & out.internal_stop),
                   ("clean", out.clean)]:
        sub = out[m]
        L.append(f"{lab}: {len(sub):,} structures, {sub.n_reads.sum():,} reads")
        vc = sub.fs_verdict.value_counts()
        for k in ["all_fs_cast", "mixed", "no_fs_cast", "no_fs_indel"]:
            L.append(f"   {k:<12} {vc.get(k, 0):>9,} ({vc.get(k, 0) / max(len(sub), 1):.1%})")
        L.append(f"   allelic by reads (>=12/16 samples, AF 0.2-0.8): {sub.fs_allelic_reads.sum():,}")
        L.append(f"   all_fs_cast AND allelic: {(sub.fs_allelic_reads & (sub.fs_verdict == 'all_fs_cast')).sum():,}")
    L.append("")
    ff = out[~out.frame_ok]
    L.append("frame-fail, all frameshifts CAST-matched, by read bin:")
    L.append((pd.crosstab(ff.read_bin, ff.fs_verdict == "all_fs_cast", normalize="index").round(3)).to_string())
    L.append("frame-fail verdict by category:")
    L.append(pd.crosstab(ff.category, ff.fs_verdict).to_string())
    L.append("")
    L.append("frameshift indels: allele fraction by CAST match (median, IQR):")
    for c in [True, False]:
        a = fs.loc[fs.cast, "allele_frac"] if c else fs.loc[~fs.cast, "allele_frac"]
        L.append(f"   cast={c}: n={len(a):,} median {a.median():.3f} "
                 f"[{a.quantile(.25):.3f}, {a.quantile(.75):.3f}]; in >=12 samples "
                 f"{(fs.loc[a.index, 'n_samples_with'] >= 12).mean():.1%}")
    txt = "\n".join(L)
    open(os.path.join(args.out_dir, "indel_origin_summary.txt"), "w").write(txt + "\n")
    log(txt)


if __name__ == "__main__":
    main()
