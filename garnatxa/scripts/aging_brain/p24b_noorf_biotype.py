#!/usr/bin/env python3
"""p24b: the p24 no-ORF chain-recurrence counts, split by the gene class of each read.

p24 counted no-ORF reads of all genes, but the >= 2-read protein set keeps only GENCODE
gene_type protein_coding (p19 --biotypes, gene_type from p14). Many FSM-chain no-ORF reads
are expected to be lncRNA transcripts, which have no ORF by nature. p24b uses the same gene
assignment as the proteins (p02 `gene_id`, which p12 also uses) and the same GTF as p14.

Gene class per read (p02 gene_id + locus_class; gene_type from --ref-gtf):
  pc_sense      gene_type protein_coding, read on the gene's strand (locus_class genic)
  pc_antisense  gene_type protein_coding, read on the opposite strand
  lncRNA        gene_type lncRNA (either strand)
  other_type    any other gene_type (pseudogenes, small RNA hosts, ...)
  intergenic    no gene (empty gene_id)
Any non-empty gene_id missing from the GTF stops the run.

No-ORF definition and keep flags (keep_A, keep_A2, keep_B, mono_keep) are p24's,
computed over ALL reads exactly as in p24, so the totals over classes must reproduce p24.

Outputs in --outdir: per_sample_class.tsv (sample x gene class, all reads and no-ORF
counts), by_category_class.tsv (p02 category x gene class), no_orf_gene_type.tsv (no-ORF
reads by GENCODE gene_type), summary.txt.
"""
import argparse
import gzip
import os
import re
import sys
from collections import Counter

import pandas as pd

CHAIN_COLS = ["read_id", "chrom", "strand", "aln_start", "aln_end", "aln_len", "n_jxn",
              "category", "chain_key", "gene_id", "locus_class"]
FEAT_COLS = ["read_id", "undetermined_reason"]
FLAGS = ["keep_A", "keep_A2", "keep_B", "mono_keep"]
CLASSES = ["pc_sense", "pc_antisense", "lncRNA", "other_type", "intergenic"]
RE_ID = re.compile(r'gene_id "([^"]+)"')
RE_TYPE = re.compile(r'gene_type "([^"]+)"')


def read_gene_types(path):
    opener = gzip.open if path.endswith(".gz") else open
    types = {}
    with opener(path, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split("\t", 8)
            if len(p) < 9 or p[2] != "gene":
                continue
            gid, gt = RE_ID.search(p[8]), RE_TYPE.search(p[8])
            if gid and gt:
                types[gid.group(1)] = gt.group(1)
    if not types:
        sys.exit(f"no gene records with gene_type in {path}")
    return types


def gene_class(gene_type, locus_class):
    gc = pd.Series("other_type", index=gene_type.index)
    gc[gene_type == "lncRNA"] = "lncRNA"
    pc = gene_type == "protein_coding"
    gc[pc] = "pc_sense"
    gc[pc & (locus_class == "antisense")] = "pc_antisense"
    gc[gene_type == ""] = "intergenic"
    return gc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--chains-dir", required=True)
    ap.add_argument("--features-dir", required=True)
    ap.add_argument("--ref-gtf", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--bin", type=int, default=100)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    gtypes = read_gene_types(args.ref_gtf)
    print(f"GTF genes with gene_type: {len(gtypes):,}", flush=True)

    samples = pd.read_csv(args.samples, sep="\t")
    all_chain = Counter()       # strand|chain_key -> reads of any ORF status, pooled
    parts, per, locus_seen = [], [], Counter()

    for _, r in samples.iterrows():
        sid = r["sample_id"]
        ch = pd.read_csv(os.path.join(args.chains_dir, f"{sid}.chains.tsv.gz"), sep="\t",
                         usecols=CHAIN_COLS, dtype={"chrom": str, "chain_key": str,
                                                    "gene_id": str, "locus_class": str},
                         keep_default_na=False)
        ft = pd.read_csv(os.path.join(args.features_dir, f"{sid}.features.tsv.gz"), sep="\t",
                         usecols=FEAT_COLS, dtype=str, keep_default_na=False)
        if len(ch) != len(ft):
            sys.exit(f"{sid}: {len(ch):,} chain rows vs {len(ft):,} feature rows")
        df = ch.merge(ft, on="read_id", how="left", validate="one_to_one")
        if df["undetermined_reason"].isna().any():
            sys.exit(f"{sid}: chain reads missing from features")

        sm = pd.read_csv(os.path.join(args.features_dir, "summaries", f"{sid}.summary.tsv"),
                         sep="\t")
        no = df["undetermined_reason"] == "no_orf"
        if int(sm["n_no_orf"].iloc[0]) != int(no.sum()):
            sys.exit(f"{sid}: p04 summary n_no_orf {sm['n_no_orf'].iloc[0]} != {no.sum()}")

        has_gene = df["gene_id"] != ""
        missing = set(df.loc[has_gene, "gene_id"]) - gtypes.keys()
        if missing:
            sys.exit(f"{sid}: {len(missing):,} gene_ids not in the GTF, e.g. "
                     f"{sorted(missing)[:3]}")
        df["gene_type"] = df["gene_id"].map(gtypes).fillna("")
        df["gene_class"] = gene_class(df["gene_type"], df["locus_class"])
        locus_seen.update(df["locus_class"].value_counts().to_dict())

        multi = df["n_jxn"] > 0
        key = df["strand"] + "|" + df["chain_key"]
        all_chain.update(key[multi].value_counts().to_dict())

        sub = df.loc[no, ["chrom", "strand", "aln_start", "aln_end", "aln_len", "n_jxn",
                          "category", "gene_type", "gene_class"]].copy()
        sub["key"] = key[no]
        sub["sample_id"] = sid
        parts.append(sub)
        n_all = df["gene_class"].value_counts()
        for c in CLASSES:
            per.append({"sample_id": sid, "tissue": r["tissue"], "age_group": r["age_group"],
                        "sex": r["sex"], "gene_class": c, "n_reads": int(n_all.get(c, 0))})
        print(f"  {sid:<24} reads {len(df):>9,}  no-ORF {no.sum():>8,}  "
              f"pc_sense {int(n_all.get('pc_sense', 0)):>9,}", flush=True)

    no = pd.concat(parts, ignore_index=True)
    multi = no["n_jxn"] > 0
    no["multi"] = multi

    m = no[multi]
    n_noorf = m["key"].value_counts()
    n_samp = m.groupby("key")["sample_id"].nunique()
    no["chain_noorf_reads"] = no["key"].map(n_noorf).fillna(0).astype(int)
    no["chain_noorf_samples"] = no["key"].map(n_samp).fillna(0).astype(int)
    no["chain_all_reads"] = no["key"].map(all_chain).fillna(0).astype(int)

    b = args.bin
    mkey = (no["chrom"] + "|" + no["strand"] + "|" + (no["aln_start"] // b).astype(str)
            + "|" + (no["aln_end"] // b).astype(str))
    mono_n = mkey[~multi].value_counts()
    no["mono_noorf_reads"] = mkey.map(mono_n).fillna(0).astype(int).where(~multi, 0)

    no["keep_A"] = multi & (no["chain_noorf_reads"] >= 2)
    no["keep_A2"] = multi & (no["chain_noorf_samples"] >= 2)
    no["keep_B"] = multi & (no["chain_all_reads"] >= 2)
    no["mono_keep"] = ~multi & (no["mono_noorf_reads"] >= 2)

    # ---- per sample x gene class --------------------------------------------------------
    ps = pd.DataFrame(per).set_index(["sample_id", "gene_class"])
    g = no.groupby(["sample_id", "gene_class"])
    agg = g.agg(n_no_orf=("keep_A", "size"), n_no_orf_multi=("multi", "sum"),
                med_aln_len_no_orf=("aln_len", "median"),
                **{f: (f, "sum") for f in FLAGS})
    ps = ps.join(agg)
    cnt = ["n_no_orf", "n_no_orf_multi"] + FLAGS
    ps[cnt] = ps[cnt].fillna(0).astype(int)
    ps.insert(ps.columns.get_loc("n_no_orf_multi") + 1, "n_no_orf_mono",
              ps["n_no_orf"] - ps["n_no_orf_multi"])
    for c in ["n_no_orf"] + FLAGS:
        ps[f"pct_{c}"] = 100 * ps[c] / ps["n_reads"].where(ps["n_reads"] > 0)
    ps = ps.reset_index()
    ps.to_csv(os.path.join(args.outdir, "per_sample_class.tsv"), sep="\t", index=False,
              float_format="%.4f")

    bc = no.groupby(["category", "gene_class"]).agg(n_no_orf=("keep_A", "size"),
                                                    **{f: (f, "sum") for f in FLAGS})
    bc.to_csv(os.path.join(args.outdir, "by_category_class.tsv"), sep="\t")

    gt = no.assign(gene_type=no["gene_type"].replace("", "(intergenic)")).groupby(
        "gene_type").agg(n_no_orf=("keep_A", "size"), n_multi=("multi", "sum"),
                         **{f: (f, "sum") for f in FLAGS}).sort_values("n_no_orf",
                                                                       ascending=False)
    gt.to_csv(os.path.join(args.outdir, "no_orf_gene_type.tsv"), sep="\t")

    # ---- summary ------------------------------------------------------------------------
    N = int(ps["n_reads"].sum())
    nm, nmo = int(multi.sum()), int((~multi).sum())

    def line(label, k, base):
        return f"  {label:<46} {k:>10,}  {100*k/max(base,1):6.2f}% of {base:,}"

    out = [f"p24b no-ORF reads by gene class, {samples.shape[0]} samples, pooled",
           f"GTF: {args.ref_gtf} ({len(gtypes):,} genes)",
           f"p02 locus_class values (all reads): {dict(locus_seen)}",
           "",
           "regression vs p24 (must match p24 summary.txt exactly):",
           f"  all reads                                       {N:>10,}",
           line("no-ORF reads", len(no), N),
           line("  multi-exon", nm, len(no)),
           line("  mono-exon (no chain)", nmo, len(no))]
    out += [line(f, int(no[f].sum()), nm if f != "mono_keep" else nmo) for f in FLAGS]
    out += ["", "by gene class, pooled (pct_* = % of ALL reads of that class):"]
    pooled = ps.groupby("gene_class")[["n_reads", "n_no_orf", "n_no_orf_multi",
                                      "n_no_orf_mono"] + FLAGS].sum().reindex(CLASSES)
    pooled["pct_no_orf"] = 100 * pooled["n_no_orf"] / pooled["n_reads"]
    pooled["pct_keep_A"] = 100 * pooled["keep_A"] / pooled["n_reads"]
    pooled["pct_keepA_or_mono"] = 100 * (pooled["keep_A"] + pooled["mono_keep"]) / \
        pooled["n_reads"]
    pooled["share_of_no_orf"] = 100 * pooled["n_no_orf"] / len(no)
    out.append(pooled.round(2).to_string())

    pc = no[no["gene_class"] == "pc_sense"]
    pcm = pc["multi"]
    npc = int(pooled.loc["pc_sense", "n_reads"])
    out += ["",
            "pc_sense (protein_coding gene, sense strand: the protein set's population):",
            f"  pc_sense reads                                  {npc:>10,}",
            line("no-ORF reads", len(pc), npc),
            line("  multi-exon", int(pcm.sum()), len(pc)),
            line("  mono-exon (no chain)", int((~pcm).sum()), len(pc)),
            line("keep_A  chain >= 2 no-ORF reads", int(pc["keep_A"].sum()), int(pcm.sum())),
            line("keep_A2 chain no-ORF in >= 2 samples", int(pc["keep_A2"].sum()),
                 int(pcm.sum())),
            line("keep_B  chain >= 2 reads, any ORF status", int(pc["keep_B"].sum()),
                 int(pcm.sum())),
            line("mono_keep (span proxy, exploratory)", int(pc["mono_keep"].sum()),
                 int((~pcm).sum())),
            line("keep_A, share of pc_sense reads", int(pc["keep_A"].sum()), npc),
            line("keep_A + mono_keep, share of pc_sense reads",
                 int((pc["keep_A"] | pc["mono_keep"]).sum()), npc),
            "",
            "by p02 chain category x gene class (counts): see by_category_class.tsv",
            bc.to_string(),
            "",
            "top GENCODE gene_types among no-ORF reads: see no_orf_gene_type.tsv",
            gt.head(12).to_string(),
            "",
            "pc_sense, young vs old: mean % of pc_sense reads per sample (descriptive;",
            "n = 4 vs 4 per tissue, N50 = run batch in cortex, so no p-values here):"]
    cols = ["pct_n_no_orf", "pct_keep_A", "pct_keep_B", "pct_mono_keep",
            "med_aln_len_no_orf"]
    p = ps[ps["gene_class"] == "pc_sense"]
    t = p.groupby(["tissue", "age_group"])[cols].mean()
    t.insert(0, "n", p.groupby(["tissue", "age_group"]).size())
    out.append(t.round(3).to_string())
    txt = "\n".join(out) + "\n"
    with open(os.path.join(args.outdir, "summary.txt"), "w") as fh:
        fh.write(txt)
    print("\n" + txt, flush=True)


if __name__ == "__main__":
    main()
