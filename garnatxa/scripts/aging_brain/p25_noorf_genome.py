#!/usr/bin/env python3
"""
p25: do no-ORF reads come from transcripts that have no ORF, or from read errors? (16 brain)

p24c showed that ~73% of FSM no-ORF reads of protein-coding genes are read error: an indel
breaks the frame on the read, so TD2 finds no ORF >= 90 aa, although the transcript has one.
p25 asks the question on the GENOME sequence instead of the read, the same idea as the p20
genome-clean filter and as SQANTI3's genome-corrected sequence:

  unit (multi-exon) = junction chain (strand + p02 chain_key) carried by >= 2 no-ORF reads
                      (p24 keep_A; pooled over the 16 samples)
  unit (mono-exon)  = chrom + strand + 100-nt start/end bins with >= 2 mono-exon no-ORF
                      reads (p24 mono_keep proxy; reported as its own stratum)
  genome sequence   = the unit's exons cut from GRCm39 and oriented to the transcript strand.
                      Primary span: first-exon start / last-exon end = the outermost ends of
                      ALL reads of the chain (any ORF status: the longest observed version).
                      Sensitivity span: median start / end of the unit's no-ORF reads.
  ORF call          = TD2 exactly as p03 (LongOrfs -S, Predict -P 0.5 --retain-long-orfs-mode
                      strict), run by the sbatch between the two stages of this script.

Verdict per unit, ordered (first match wins), decided 2026-10-30:
  discard_small    the unit's reference transcript (p02 ref_tx, modal over its no-ORF reads)
                   has an annotated CDS < 273 nt (90 aa + stop): proteins < 90 aa are out of
                   scope (neither productive nor non-productive)
  undetermined     TD2 finds an ORF on the genome sequence: the read's missing ORF is error
  non_productive   no ORF on the genome sequence: a genuine no-ORF transcript
No-ORF reads whose chain / bin has < 2 no-ORF reads get low_support (excluded, like proteins
with 1 read).

Stages:
  build    reads p02 chains + p04 features + GTF + genome; writes units.tsv.gz, genome.fa
           (ids P_<unit> primary, S_<unit> sensitivity, C_<unit> positive control) and
           read_units.tsv.gz (unit x sample no-ORF read counts)
  verdict  reads units + TD2 .TD2.pep (+ longest_orfs.pep); writes the outputs below.

Positive control: up to --n-control FSM_chain pc_sense chains with ref CDS >= 273 nt carried
by >= 2 ORF reads and no no-ORF read. Their genome sequence must give an ORF in >= 95% of
cases (GATE), otherwise the summary headline says GATE FAILED and no verdict should be used.

Outputs (verdict): units.tsv.gz (+ verdict columns), per_sample.tsv, by_class.tsv,
top_genes.tsv, control.tsv, summary.txt.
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

CHAIN_COLS = ["read_id", "chrom", "strand", "aln_start", "aln_end", "n_jxn", "category",
              "gene_id", "gene_name", "locus_class", "ref_tx", "ref_cds_len", "chain_key"]
FEAT_COLS = ["read_id", "undetermined_reason"]
MIN_CDS_NT = 273            # 90 aa + terminator, as p24c
CLASSES = ["pc_sense", "pc_antisense", "lncRNA", "other_type", "intergenic"]
VERDICTS = ["discard_small", "undetermined", "non_productive"]
RC = str.maketrans("ACGTNacgtn", "TGCANtgcan")
RE_ID = re.compile(r'gene_id "([^"]+)"')
RE_TYPE = re.compile(r'gene_type "([^"]+)"')
RE_TX = re.compile(r'transcript_id "([^"]+)"')
RE_TAG = re.compile(r'tag "([^"]+)"')
INCOMPLETE_TAGS = {"cds_start_NF", "cds_end_NF"}
# TD2 headers end in SEQ:START-END(STRAND); ids here never contain ':'.
RE_COORDS = re.compile(r"(\S+):(\d+)-(\d+)\(([+-])\)\s*$")
RE_LEN = re.compile(r"len:(\d+)")
RE_TYPE_ORF = re.compile(r"type:(\S+)")
RE_PS = re.compile(r"psauron_score=([\d.]+)")


def log(msg):
    print(msg, flush=True)


# ------------------------------------------------------------------ reference
class Genome:
    """mmap FASTA + .fai, as p20."""
    def __init__(self, path):
        if not os.path.exists(path + ".fai"):
            sys.exit(f"no .fai index next to {path} (samtools faidx)")
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.idx = {}
        for line in open(path + ".fai"):
            name, length, offset, lb, lbytes = line.split("\t")[:5]
            self.idx[name] = (int(length), int(offset), int(lb), int(lbytes))

    def fetch(self, chrom, start, end):
        """0-based half-open [start, end) on the + strand, upper case."""
        if chrom not in self.idx:
            raise ValueError(f"{chrom} not in the genome index")
        length, offset, lb, lbytes = self.idx[chrom]
        if start < 0 or end > length or start >= end:
            raise ValueError(f"{chrom}:{start}-{end} outside 0..{length}")
        bs = offset + (start // lb) * lbytes + start % lb
        be = offset + ((end - 1) // lb) * lbytes + (end - 1) % lb + 1
        return self.mm[bs:be].replace(b"\n", b"").replace(b"\r", b"").decode().upper()


def read_gtf(path):
    """gene_type per gene; longest complete annotated CDS (CDS + stop_codon nt) per gene and
    per transcript."""
    opener = gzip.open if path.endswith(".gz") else open
    gtype, cds_nt, tx_gene, incomplete = {}, Counter(), {}, set()
    with opener(path, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split("\t", 8)
            if len(p) < 9:
                continue
            if p[2] == "gene":
                g, t = RE_ID.search(p[8]), RE_TYPE.search(p[8])
                if g and t:
                    gtype[g.group(1)] = t.group(1)
            elif p[2] in ("CDS", "stop_codon", "transcript"):
                t = RE_TX.search(p[8])
                if not t:
                    continue
                tid = t.group(1)
                if p[2] == "transcript":
                    tx_gene[tid] = RE_ID.search(p[8]).group(1)
                    if set(RE_TAG.findall(p[8])) & INCOMPLETE_TAGS:
                        incomplete.add(tid)
                else:
                    cds_nt[tid] += int(p[4]) - int(p[3]) + 1
    if not gtype:
        sys.exit(f"no gene records with gene_type in {path}")
    gene_max = {}
    for tid, n in cds_nt.items():
        if tid in incomplete or tid not in tx_gene:
            continue
        g = tx_gene[tid]
        gene_max[g] = max(gene_max.get(g, 0), n)
    return gtype, dict(cds_nt), gene_max


def gene_class(gene_type, locus_class):
    """p24b classes, identical rules."""
    gc = pd.Series("other_type", index=gene_type.index)
    gc[gene_type == "lncRNA"] = "lncRNA"
    pc = gene_type == "protein_coding"
    gc[pc] = "pc_sense"
    gc[pc & (locus_class == "antisense")] = "pc_antisense"
    gc[gene_type == ""] = "intergenic"
    return gc


def unit_seq(genome, chrom, strand, start, end, chain_key):
    """Spliced genome sequence of [start, end) with the chain's introns removed (p02 introns
    are 0-based half-open), oriented to the transcript strand."""
    introns = []
    if chain_key:
        for iv in chain_key.split(":", 1)[1].split(","):
            s, e = iv.split("-")
            introns.append((int(s), int(e)))
    if introns and not (start < introns[0][0] and introns[-1][1] < end):
        raise ValueError(f"span {start}-{end} does not enclose the chain {chain_key}")
    exons, cur = [], start
    for s, e in introns:
        exons.append((cur, s))
        cur = e
    exons.append((cur, end))
    seq = "".join(genome.fetch(chrom, a, b) for a, b in exons)
    return seq.translate(RC)[::-1] if strand == "-" else seq


def mode_pair(df, cols):
    """Most common value combination of cols per unit (ties: first in sort order)."""
    c = df.groupby(["unit"] + cols, sort=True).size().rename("n").reset_index()
    c = c.sort_values(["unit", "n"], ascending=[True, False], kind="stable")
    return c.drop_duplicates("unit").set_index("unit")[cols]


# ------------------------------------------------------------------ build
def build(args):
    os.makedirs(args.outdir, exist_ok=True)
    samples = pd.read_csv(args.samples, sep="\t")
    gtype, tx_cds, gene_max = read_gtf(args.ref_gtf)
    genome = Genome(args.genome)
    log(f"GTF {len(gtype):,} genes, {len(tx_cds):,} transcripts with CDS; genome "
        f"{len(genome.idx)} sequences")

    agg_parts, no_parts, per = [], [], []
    for _, r in samples.iterrows():
        sid = r["sample_id"]
        ch = pd.read_csv(os.path.join(args.chains_dir, f"{sid}.chains.tsv.gz"), sep="\t",
                         usecols=CHAIN_COLS, keep_default_na=False,
                         dtype={c: str for c in CHAIN_COLS
                                if c not in ("aln_start", "aln_end", "n_jxn", "ref_cds_len")})
        ft = pd.read_csv(os.path.join(args.features_dir, f"{sid}.features.tsv.gz"), sep="\t",
                         usecols=FEAT_COLS, dtype=str, keep_default_na=False)
        if len(ch) != len(ft):
            sys.exit(f"{sid}: {len(ch):,} chain rows vs {len(ft):,} feature rows")
        df = ch.merge(ft, on="read_id", how="left", validate="one_to_one")
        if df["undetermined_reason"].isna().any():
            sys.exit(f"{sid}: chain reads missing from features")
        sm = pd.read_csv(os.path.join(args.features_dir, "summaries", f"{sid}.summary.tsv"),
                         sep="\t")
        no = (df["undetermined_reason"] == "no_orf").to_numpy()
        if int(sm["n_no_orf"].iloc[0]) != int(no.sum()):
            sys.exit(f"{sid}: p04 summary n_no_orf {sm['n_no_orf'].iloc[0]} != {no.sum()}")
        missing = set(df.loc[df["gene_id"] != "", "gene_id"]) - set(gtype)
        if missing:
            sys.exit(f"{sid}: {len(missing):,} gene_ids not in the GTF, e.g. {sorted(missing)[:3]}")
        df["gene_class"] = gene_class(df["gene_id"].map(gtype).fillna(""), df["locus_class"])
        df["no_orf"] = no
        multi = df["n_jxn"] > 0
        df["ckey"] = np.where(multi, df["strand"] + "|" + df["chain_key"], "")

        # all multi-exon reads: per-chain span + ORF-read counts (for span and control)
        m = df[multi]
        a = m.groupby("ckey").agg(n_all=("ckey", "size"), n_noorf=("no_orf", "sum"),
                                  min_start=("aln_start", "min"), max_end=("aln_end", "max"))
        orf_fsm = m[(~m["no_orf"]) & (m["category"] == "FSM_chain")
                    & (m["gene_class"] == "pc_sense") & (m["ref_cds_len"] >= MIN_CDS_NT)]
        a["n_orf_fsm_long"] = orf_fsm.groupby("ckey").size().reindex(a.index).fillna(0)
        a["ctl_ref_cds_len"] = orf_fsm.groupby("ckey")["ref_cds_len"].max().reindex(a.index)
        agg_parts.append(a)

        sub = df.loc[no, ["chrom", "strand", "aln_start", "aln_end", "n_jxn", "category",
                          "gene_id", "gene_name", "gene_class", "ref_tx", "ref_cds_len",
                          "chain_key", "ckey"]].copy()
        sub["sample_id"] = sid
        no_parts.append(sub)
        per.append({"sample_id": sid, "tissue": r["tissue"], "age_group": r["age_group"],
                    "sex": r["sex"], "n_reads": len(df), "n_no_orf": int(no.sum()),
                    **{f"n_reads_{c}": int((df["gene_class"] == c).sum()) for c in CLASSES}})
        log(f"  {sid:<24} reads {len(df):>9,}  no-ORF {int(no.sum()):>8,}")
        del df, ch, ft, m

    allc = pd.concat(agg_parts).groupby(level=0).agg(
        n_all=("n_all", "sum"), n_noorf=("n_noorf", "sum"), min_start=("min_start", "min"),
        max_end=("max_end", "max"), n_orf_fsm_long=("n_orf_fsm_long", "sum"),
        ctl_ref_cds_len=("ctl_ref_cds_len", "max"))
    no = pd.concat(no_parts, ignore_index=True)
    del agg_parts, no_parts
    multi = no["n_jxn"] > 0

    # ---- units: multi-exon chains (keep_A) and mono-exon bins (mono_keep), as p24
    b = args.bin
    mkey = (no["chrom"] + "|" + no["strand"] + "|" + (no["aln_start"] // b).astype(str)
            + "|" + (no["aln_end"] // b).astype(str))
    no["ukey"] = np.where(multi, "M|" + no["ckey"], "O|" + mkey)
    n_by_key = no["ukey"].value_counts()
    keep = no["ukey"].map(n_by_key) >= 2
    kept_keys = n_by_key[n_by_key >= 2].index
    ids = {}
    for kind, pref in (("M", "m"), ("O", "o")):
        ks = sorted(k for k in kept_keys if k[0] == kind)
        ids.update({k: f"{pref}{i:07d}" for i, k in enumerate(ks)})
    no["unit"] = no["ukey"].map(ids).where(keep, "")
    ukey_of = {v: k for k, v in ids.items()}

    # regression vs p24 / p24b (exact)
    n_keepA = int((keep & multi).sum())
    n_mono_keep = int((keep & ~multi).sum())
    pc = no["gene_class"] == "pc_sense"
    got = {"no_orf": len(no), "keep_A": n_keepA, "mono_keep": n_mono_keep,
           "pc_sense_no_orf": int(pc.sum())}
    if args.expect:
        exp = dict(zip(["no_orf", "keep_A", "mono_keep", "pc_sense_no_orf"],
                       [int(x) for x in args.expect.split(",")]))
        bad = {k: (got[k], exp[k]) for k in exp if got[k] != exp[k]}
        if bad:
            sys.exit(f"REGRESSION FAILED vs p24/p24b (got, expected): {bad}")
    log(f"regression {got}")

    k = no[keep]
    u = k.groupby("unit").agg(chrom=("chrom", "first"), strand=("strand", "first"),
                              chain_key=("chain_key", "first"),
                              n_noorf=("ukey", "size"), n_samples=("sample_id", "nunique"),
                              med_start=("aln_start", "median"), med_end=("aln_end", "median"),
                              nf_min_start=("aln_start", "min"), nf_max_end=("aln_end", "max"))
    u.insert(0, "kind", [ukey_of[i][0] for i in u.index])
    u.insert(1, "key", [ukey_of[i][2:] for i in u.index])
    u = u.join(mode_pair(k, ["gene_id", "gene_name", "gene_class"]))
    u = u.join(mode_pair(k, ["category"]))
    u = u.join(mode_pair(k, ["ref_tx", "ref_cds_len"]))
    # primary span: chains -> outermost ends of ALL reads of the chain; bins -> no-ORF reads
    ck = u["key"].where(u["kind"] == "M")
    u["n_all_reads"] = ck.map(allc["n_all"]).fillna(u["n_noorf"]).astype(int)
    u["span_start"] = ck.map(allc["min_start"]).fillna(u["nf_min_start"]).astype(int)
    u["span_end"] = ck.map(allc["max_end"]).fillna(u["nf_max_end"]).astype(int)
    u["med_start"] = u["med_start"].round().astype(int)
    u["med_end"] = u["med_end"].round().astype(int)
    u["gene_max_cds_nt"] = u["gene_id"].map(gene_max).fillna(-1).astype(int)
    u["gtf_ref_cds_nt"] = u["ref_tx"].map(tx_cds).fillna(-1).astype(int)

    # positive control: FSM pc_sense chains with long ref CDS, >= 2 ORF reads, no no-ORF read
    cc = allc[(allc["n_noorf"] == 0) & (allc["n_orf_fsm_long"] >= 2)]
    cc = cc.sample(n=min(args.n_control, len(cc)), random_state=20261030).sort_index()
    log(f"units: {len(u):,} ({(u['kind'] == 'M').sum():,} chains, {(u['kind'] == 'O').sum():,} "
        f"mono bins); control chains {len(cc):,}")

    ctl_rows, seq_len, seq_len_med = [], {}, {}
    n_bad = 0
    with open(os.path.join(args.outdir, "genome.fa"), "w") as fa:
        for uid, r in u.iterrows():
            try:
                s1 = unit_seq(genome, r["chrom"], r["strand"], r["span_start"], r["span_end"],
                              r["chain_key"])
                # sensitivity span: medians, clipped so the chain stays enclosed
                ms, me = r["med_start"], r["med_end"]
                if r["chain_key"]:
                    iv = r["chain_key"].split(":", 1)[1].split(",")
                    ms = min(ms, int(iv[0].split("-")[0]) - 1)
                    me = max(me, int(iv[-1].split("-")[1]) + 1)
                s2 = unit_seq(genome, r["chrom"], r["strand"], ms, me, r["chain_key"])
            except ValueError as e:
                n_bad += 1
                if n_bad <= 5:
                    log(f"  sequence error {uid}: {e}")
                continue
            fa.write(f">P_{uid}\n{s1}\n>S_{uid}\n{s2}\n")
            seq_len[uid], seq_len_med[uid] = len(s1), len(s2)
        for i, (key, r) in enumerate(cc.iterrows()):
            strand, chain_key = key.split("|", 1)
            chrom = chain_key.split(":", 1)[0]
            cid = f"c{i:06d}"
            try:
                s = unit_seq(genome, chrom, strand, int(r["min_start"]), int(r["max_end"]),
                             chain_key)
            except ValueError as e:
                n_bad += 1
                log(f"  sequence error {cid}: {e}")
                continue
            fa.write(f">C_{cid}\n{s}\n")
            ctl_rows.append({"cid": cid, "key": key, "n_orf_reads": int(r["n_all"]),
                             "ref_cds_len": int(r["ctl_ref_cds_len"]), "seq_len": len(s)})
    if n_bad > args.max_seq_errors:
        sys.exit(f"{n_bad} units failed sequence extraction (> {args.max_seq_errors})")

    u["seq_len"] = pd.Series(seq_len)
    u["seq_len_med"] = pd.Series(seq_len_med)
    ctl = pd.DataFrame(ctl_rows, columns=["cid", "key", "n_orf_reads", "ref_cds_len", "seq_len"])
    ctl.to_csv(os.path.join(args.outdir, "control_units.tsv.gz"), sep="\t", index=False)
    u.drop(columns=["med_start", "med_end", "nf_min_start", "nf_max_end"]).to_csv(
        os.path.join(args.outdir, "units.tsv.gz"), sep="\t")
    # unit x sample no-ORF read counts + every no-ORF read's status inputs per sample/class
    no["kind"] = np.where(multi, "multi", "mono")
    rc = no.groupby(["unit", "sample_id", "gene_class", "kind"], sort=True).size().rename("n_noorf")
    rc.reset_index().to_csv(os.path.join(args.outdir, "read_units.tsv.gz"), sep="\t", index=False)
    pd.DataFrame(per).to_csv(os.path.join(args.outdir, "per_sample_reads.tsv"), sep="\t",
                             index=False)
    with open(os.path.join(args.outdir, "build_regression.txt"), "w") as f:
        f.write("\t".join(f"{k}={v}" for k, v in got.items()) + f"\tseq_errors={n_bad}\n")
    log("build done")


# ------------------------------------------------------------------ verdict
def parse_pep(path):
    """seq id -> (n_orfs, max_aa, type of longest, psauron of longest, nt span of longest)."""
    res = {}
    opener = gzip.open if path.endswith(".gz") else open
    n = 0
    with opener(path, "rt") as f:
        for line in f:
            if line[0] != ">":
                continue
            n += 1
            m = RE_COORDS.search(line)
            if not m:
                sys.exit(f"unparsed TD2 header in {path}: {line.strip()[:160]}")
            sid = m.group(1)
            s, e = int(m.group(2)), int(m.group(3))
            nt = abs(e - s) + 1
            ml = RE_LEN.search(line)
            aa = int(ml.group(1)) if ml else nt // 3
            mt, mp = RE_TYPE_ORF.search(line), RE_PS.search(line)
            r = res.get(sid)
            if r is None or aa > r[1]:
                res[sid] = [(r[0] if r else 0) + 1, aa, mt.group(1) if mt else "NA",
                            float(mp.group(1)) if mp else np.nan, nt]
            else:
                r[0] += 1
    return res, n


def verdict(args):
    d = args.outdir
    u = pd.read_csv(os.path.join(d, "units.tsv.gz"), sep="\t", index_col=0,
                    keep_default_na=False, na_values=[""],
                    dtype={"chain_key": str, "ref_tx": str, "gene_id": str})
    u["chain_key"] = u["chain_key"].fillna("")
    u["ref_tx"] = u["ref_tx"].fillna("")
    ctl = pd.read_csv(os.path.join(d, "control_units.tsv.gz"), sep="\t")
    pred, n_pred = parse_pep(args.pep)
    lo, n_lo = parse_pep(args.longorfs) if args.longorfs else ({}, 0)
    log(f"TD2.Predict headers {n_pred:,}, LongOrfs headers {n_lo:,}")

    def take(prefix, df, idcol=None):
        ids = (prefix + "_" + (df.index if idcol is None else df[idcol]).astype(str))
        g = pd.DataFrame([pred.get(i, [0, 0, "", np.nan, 0]) for i in ids],
                         columns=["n_orf", "orf_aa", "orf_type", "psauron", "orf_nt"],
                         index=df.index)
        g["lo_aa"] = [lo.get(i, [0, 0])[1] for i in ids]
        return g

    has_seq = u["seq_len"].notna()
    p = take("P", u)
    s = take("S", u)
    u = u.join(p).join(s.add_suffix("_med"))
    small = (u["ref_cds_len"] > 0) & (u["ref_cds_len"] < MIN_CDS_NT)
    for suf in ("", "_med"):
        v = pd.Series("non_productive", index=u.index)
        v[u["n_orf" + suf] > 0] = "undetermined"
        v[small] = "discard_small"
        v[~has_seq] = "no_sequence"
        u["verdict" + suf] = v
    # gene-level small flag (descriptive): gene's longest complete annotated CDS < 273 nt
    u["gene_small_only"] = (u["gene_max_cds_nt"] > 0) & (u["gene_max_cds_nt"] < MIN_CDS_NT)

    c = take("C", ctl, "cid")
    ctl = ctl.join(c)
    gate_rate = float((ctl["n_orf"] > 0).mean()) if len(ctl) else float("nan")
    gate_ok = len(ctl) > 0 and gate_rate >= args.gate

    # reads per sample x class x kind x verdict
    rc = pd.read_csv(os.path.join(d, "read_units.tsv.gz"), sep="\t", keep_default_na=False)
    rc["verdict"] = rc["unit"].map(u["verdict"]).where(rc["unit"] != "", "low_support")
    rc["verdict_med"] = rc["unit"].map(u["verdict_med"]).where(rc["unit"] != "", "low_support")
    if rc["verdict"].isna().any():
        sys.exit("read_units has units missing from units.tsv.gz")
    order = ["low_support"] + VERDICTS + ["no_sequence"]
    ps = rc.pivot_table(index=["sample_id", "gene_class", "kind"], columns="verdict",
                        values="n_noorf", aggfunc="sum", fill_value=0)
    ps = ps.reindex(columns=order, fill_value=0).reset_index()
    meta = pd.read_csv(os.path.join(d, "per_sample_reads.tsv"), sep="\t")
    ps = ps.merge(meta[["sample_id", "tissue", "age_group", "sex"]], on="sample_id")
    ps.to_csv(os.path.join(d, "per_sample.tsv"), sep="\t", index=False)

    by = rc.pivot_table(index=["gene_class", "kind"], columns="verdict", values="n_noorf",
                        aggfunc="sum", fill_value=0).reindex(columns=order, fill_value=0)
    by_med = rc.pivot_table(index=["gene_class", "kind"], columns="verdict_med",
                            values="n_noorf", aggfunc="sum", fill_value=0
                            ).reindex(columns=order, fill_value=0)
    by.to_csv(os.path.join(d, "by_class.tsv"), sep="\t")

    pcm = u[(u["gene_class"] == "pc_sense") & (u["kind"] == "M")]
    tg = (pcm.groupby(["verdict", "gene_name"])["n_noorf"].sum().rename("n_noorf_reads")
          .reset_index().sort_values(["verdict", "n_noorf_reads"], ascending=[True, False])
          .groupby("verdict").head(30))
    tg.to_csv(os.path.join(d, "top_genes.tsv"), sep="\t", index=False)
    ctl.to_csv(os.path.join(d, "control.tsv"), sep="\t", index=False)
    u.to_csv(os.path.join(d, "units.tsv.gz"), sep="\t")

    # ---------------- summary
    tot = {k: int(v) for k, v in ps[["low_support"] + VERDICTS + ["no_sequence"]].sum().items()}
    n_all = int(meta["n_reads"].sum())
    out = [f"p25 no-ORF reads: ORF call on the genome sequence of each >= 2-read unit "
           f"({len(meta)} brain samples)",
           ("GATE PASSED" if gate_ok else "GATE FAILED: do not use the verdicts") +
           f": positive-control chains with a genome ORF {gate_rate:.4f} (n {len(ctl):,}; "
           f"gate >= {args.gate})",
           f"  control: longest genome ORF nt == p02 ref_cds_len (stop included) "
           f"{(ctl['orf_nt'] == ctl['ref_cds_len']).mean():.4f}",
           open(os.path.join(d, "build_regression.txt")).read().strip(),
           "",
           f"all reads {n_all:,}; no-ORF reads {sum(tot.values()):,}",
           "no-ORF reads by verdict (primary span), all classes:"]
    for k in order:
        out.append(f"  {k:<16} {tot[k]:>10,}")
    out += ["", "by gene class x kind (primary span; reads):", by.to_string(), "",
            "same, sensitivity span (median ends of the no-ORF reads):", by_med.to_string(), ""]
    for kind in ("M", "O"):
        x = u[(u["kind"] == kind) & (u["gene_class"] == "pc_sense")]
        out.append(f"pc_sense {'chains' if kind == 'M' else 'mono bins'}: {len(x):,} units; "
                   f"verdict by unit: {x['verdict'].value_counts().to_dict()}")
        out.append(f"  primary vs sensitivity verdict agreement "
                   f"{(x['verdict'] == x['verdict_med']).mean():.4f}")
    pm = u[(u["kind"] == "M") & (u["gene_class"] == "pc_sense")]
    out += ["",
            "pc_sense chains by p02 category x verdict (reads):",
            pm.pivot_table(index="category", columns="verdict", values="n_noorf",
                           aggfunc="sum", fill_value=0).to_string(),
            "",
            f"non_productive pc_sense chains in genes whose longest complete CDS < 273 nt "
            f"(not discarded; ref_tx is not a small CDS): "
            f"{int(pm.loc[(pm['verdict'] == 'non_productive') & pm['gene_small_only'], 'n_noorf'].sum()):,} reads",
            f"non_productive units whose genome sequence has a TD2.LongOrfs ORF >= 90 aa "
            f"dropped by PSAURON: {int(((u['verdict'] == 'non_productive') & (u['lo_aa'] > 0)).sum()):,}"
            + ("" if args.longorfs else " (LongOrfs not given)"),
            f"p02 ref_cds_len vs GTF CDS+stop nt of the same ref_tx (units with ref_tx): "
            f"agree {((u['ref_tx'] != '') & (u['ref_cds_len'] == u['gtf_ref_cds_nt'])).sum():,} "
            f"of {(u['ref_tx'] != '').sum():,}",
            ""]
    # descriptive age table: % of pc_sense reads that are non_productive (multi-exon only)
    t = ps[(ps["gene_class"] == "pc_sense")].groupby(["sample_id", "kind"])[VERDICTS].sum()
    t = t.reset_index().pivot_table(index="sample_id", columns="kind",
                                    values="non_productive", fill_value=0)
    t = t.join(meta.set_index("sample_id")[["tissue", "age_group", "n_reads_pc_sense"]])
    for kcol in ("multi", "mono"):
        if kcol in t:
            t[f"pct_np_{kcol}"] = 100 * t[kcol] / t["n_reads_pc_sense"]
    cols = [c for c in ("pct_np_multi", "pct_np_mono") if c in t]
    out += ["young vs old, mean % of pc_sense reads called non_productive (descriptive; "
            "n = 4 vs 4; no p-values):",
            t.groupby(["tissue", "age_group"])[cols].mean().round(3).to_string()]
    with open(os.path.join(d, "summary.txt"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))
    if not gate_ok:
        log("WARNING: positive-control gate failed")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="stage", required=True)
    b = sp.add_parser("build")
    b.add_argument("--samples", required=True)
    b.add_argument("--chains-dir", required=True)
    b.add_argument("--features-dir", required=True)
    b.add_argument("--ref-gtf", required=True)
    b.add_argument("--genome", required=True)
    b.add_argument("--outdir", required=True)
    b.add_argument("--bin", type=int, default=100)
    b.add_argument("--n-control", type=int, default=5000)
    b.add_argument("--max-seq-errors", type=int, default=0)
    b.add_argument("--expect", default="4917199,1695414,2609993,3838686",
                   help="no_orf,keep_A,mono_keep,pc_sense_no_orf from p24/p24b ('' = skip)")
    v = sp.add_parser("verdict")
    v.add_argument("--outdir", required=True)
    v.add_argument("--pep", required=True, help="TD2.Predict *.TD2.pep of genome.fa")
    v.add_argument("--longorfs", default="", help="TD2.LongOrfs longest_orfs.pep (optional)")
    v.add_argument("--gate", type=float, default=0.95)
    args = ap.parse_args()
    build(args) if args.stage == "build" else verdict(args)


if __name__ == "__main__":
    main()
