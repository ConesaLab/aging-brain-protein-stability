#!/usr/bin/env python3
"""
p24: how many no-ORF reads would a junction-chain recurrence filter keep? (16 brain samples)

The thesis population is >= 2-read proteins (decided 2026-10-06), but a no-ORF read
has no protein to count reads against. The candidate rule is the same idea one level up: keep
a no-ORF read only if its junction chain is seen at least twice. This script only counts; it
changes nothing upstream.

No-ORF = p04 call `undetermined` with reason `no_orf` (no TD2 ORF >= 90 aa on the read). In the
current rule-based burden these reads are excluded from numerator and denominator.

Recurrence is pooled over all 16 brain samples, like the protein n_reads filter. Chain key =
strand + p02 `chain_key` (genomic junction coordinates; p02 leaves strand out of it). Variants:
  keep_A   chain carried by >= 2 no-ORF reads           (closest analogue of the protein rule)
  keep_A2  chain carried by no-ORF reads in >= 2 samples (stricter)
  keep_B   chain carried by >= 2 reads of any ORF status (looser: only asks the chain is real)
Mono-exon reads have an empty chain_key, so a chain rule is undefined for them. They are
counted apart, with an exploratory proxy:
  mono_keep  >= 2 mono-exon no-ORF reads with the same chrom, strand and start/end in the
             same --bin nt bins (boundary effects; a ballpark, not a proposed rule)

Outputs in --outdir: per_sample.tsv, by_category.tsv, summary.txt.
"""
import argparse
import os
import sys
from collections import Counter

import pandas as pd

CHAIN_COLS = ["read_id", "chrom", "strand", "aln_start", "aln_end", "aln_len", "n_jxn",
              "category", "chain_key"]
FEAT_COLS = ["read_id", "undetermined_reason"]
FLAGS = ["keep_A", "keep_A2", "keep_B", "mono_keep"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--chains-dir", required=True)
    ap.add_argument("--features-dir", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--bin", type=int, default=100)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    samples = pd.read_csv(args.samples, sep="\t")
    all_chain = Counter()       # strand|chain_key -> reads of any ORF status, pooled
    parts, per = [], []

    for _, r in samples.iterrows():
        sid = r["sample_id"]
        ch = pd.read_csv(os.path.join(args.chains_dir, f"{sid}.chains.tsv.gz"), sep="\t",
                         usecols=CHAIN_COLS, dtype={"chrom": str, "chain_key": str},
                         keep_default_na=False)
        ft = pd.read_csv(os.path.join(args.features_dir, f"{sid}.features.tsv.gz"), sep="\t",
                         usecols=FEAT_COLS, dtype=str, keep_default_na=False)
        if len(ch) != len(ft):
            sys.exit(f"{sid}: {len(ch):,} chain rows vs {len(ft):,} feature rows")
        df = ch.merge(ft, on="read_id", how="left", validate="one_to_one")
        if df["undetermined_reason"].isna().any():
            sys.exit(f"{sid}: chain reads missing from features")

        # Cross-check against the p04 summary so the no-ORF definition is p04's own.
        sm = pd.read_csv(os.path.join(args.features_dir, "summaries", f"{sid}.summary.tsv"),
                         sep="\t")
        no = df["undetermined_reason"] == "no_orf"
        if int(sm["n_no_orf"].iloc[0]) != int(no.sum()):
            sys.exit(f"{sid}: p04 summary n_no_orf {sm['n_no_orf'].iloc[0]} != {no.sum()}")

        multi = df["n_jxn"] > 0
        key = df["strand"] + "|" + df["chain_key"]
        all_chain.update(key[multi].value_counts().to_dict())

        sub = df.loc[no, ["chrom", "strand", "aln_start", "aln_end", "n_jxn",
                          "category"]].copy()
        sub["key"] = key[no]
        sub["sample_id"] = sid
        parts.append(sub)
        per.append({"sample_id": sid, "tissue": r["tissue"], "age_group": r["age_group"],
                    "sex": r["sex"], "n_reads": len(df), "n_no_orf": int(no.sum()),
                    "n_no_orf_multi": int((no & multi).sum()),
                    "n_no_orf_mono": int((no & ~multi).sum()),
                    "med_aln_len_all": float(df["aln_len"].median()),
                    "med_aln_len_no_orf": float(df.loc[no, "aln_len"].median())})
        print(f"  {sid:<24} reads {len(df):>9,}  no-ORF {no.sum():>8,}", flush=True)

    no = pd.concat(parts, ignore_index=True)
    multi = no["n_jxn"] > 0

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

    ps = pd.DataFrame(per).set_index("sample_id")
    kept = no.groupby("sample_id")[FLAGS].sum()
    ps = ps.join(kept)
    for c in ["n_no_orf"] + FLAGS:
        ps[f"pct_{c}"] = 100 * ps[c] / ps["n_reads"]
    ps.reset_index().to_csv(os.path.join(args.outdir, "per_sample.tsv"), sep="\t",
                            index=False, float_format="%.4f")

    bc = no.groupby("category").agg(n_no_orf=("keep_A", "size"),
                                    **{f: (f, "sum") for f in FLAGS})
    bc.to_csv(os.path.join(args.outdir, "by_category.tsv"), sep="\t")

    N, n = int(ps["n_reads"].sum()), len(no)
    nm, nmo = int(multi.sum()), int((~multi).sum())

    def line(label, k, base):
        return f"  {label:<46} {k:>10,}  {100*k/max(base,1):6.2f}% of {base:,}"

    out = [f"p24 no-ORF chain recurrence, {len(ps)} samples, pooled",
           f"  all reads                                       {N:>10,}",
           line("no-ORF reads", n, N),
           line("  multi-exon", nm, n),
           line("  mono-exon (no chain)", nmo, n),
           "",
           "multi-exon no-ORF reads kept (share of multi-exon no-ORF):",
           line("keep_A  chain >= 2 no-ORF reads", int(no["keep_A"].sum()), nm),
           line("keep_A2 chain no-ORF in >= 2 samples", int(no["keep_A2"].sum()), nm),
           line("keep_B  chain >= 2 reads, any ORF status", int(no["keep_B"].sum()), nm),
           f"  distinct no-ORF chains {len(n_noorf):,}; singletons "
           f"{int((n_noorf == 1).sum()):,}",
           "",
           f"mono-exon no-ORF reads kept by span proxy (bin {b} nt, exploratory):",
           line("mono_keep", int(no["mono_keep"].sum()), nmo),
           "",
           "total no-ORF reads kept (share of ALL reads):",
           line("keep_A + mono_keep", int((no["keep_A"] | no["mono_keep"]).sum()), N),
           line("keep_A only (mono-exon excluded)", int(no["keep_A"].sum()), N),
           "",
           "by p02 chain category (counts): see by_category.tsv",
           bc.to_string(),
           "",
           "young vs old, mean % of all reads per sample (descriptive; n = 4 vs 4 per tissue,",
           "N50 = run batch in cortex, so no p-values here):"]
    cols = ["pct_n_no_orf", "pct_keep_A", "pct_keep_B", "pct_mono_keep",
            "med_aln_len_all", "med_aln_len_no_orf"]
    g = ps.groupby(["tissue", "age_group"])[cols].mean()
    g.insert(0, "n", ps.groupby(["tissue", "age_group"]).size())
    out.append(g.round(3).to_string())
    txt = "\n".join(out) + "\n"
    with open(os.path.join(args.outdir, "summary.txt"), "w") as fh:
        fh.write(txt)
    print("\n" + txt, flush=True)


if __name__ == "__main__":
    main()
