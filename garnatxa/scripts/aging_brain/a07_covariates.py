#!/usr/bin/env python3
"""
Compute per-sample covariates (N50, read count, etc.) from chain tables.

The brain pipeline (p00) used NanoPlot stats, but the application arm has no
NanoPlot run. Chain-table aln_len is the aligned read length for every primary
alignment — a close proxy for raw read length and the one that matters for
downstream analysis, since unmapped reads don't enter any rate calculation.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd


def compute_n50(lengths):
    s = np.sort(lengths)[::-1]
    cumsum = np.cumsum(s)
    half = cumsum[-1] / 2
    return int(s[np.searchsorted(cumsum, half)])


def process_sample(sample_id, chains_dir):
    path = os.path.join(chains_dir, f"{sample_id}.chains.tsv.gz")
    lengths = pd.read_csv(path, sep="\t", usecols=["aln_len"])["aln_len"].values
    return {
        "n_reads": len(lengths),
        "median_len": int(np.median(lengths)),
        "mean_len": int(np.mean(lengths)),
        "n50": compute_n50(lengths),
        "total_bases": int(lengths.sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True, help="samples.tsv")
    ap.add_argument("--chains-dir", required=True)
    ap.add_argument("--out", required=True, help="covariates.tsv (overwritten)")
    args = ap.parse_args()

    samples = pd.read_csv(args.samples, sep="\t")
    rows = []
    for _, row in samples.iterrows():
        sid = row["sample_id"]
        print(f"  {sid} ...", end=" ", flush=True)
        s = process_sample(sid, args.chains_dir)
        s.update({
            "sample_id": sid,
            "tissue": row["tissue"],
            "age_group": row["age_group"],
            "sex": row["sex"],
            "biosample": row["biosample"],
        })
        print(f"n={s['n_reads']:,}  N50={s['n50']:,}")
        rows.append(s)

    out = pd.DataFrame(rows)[
        ["sample_id", "tissue", "age_group", "sex", "biosample",
         "n_reads", "median_len", "mean_len", "n50", "total_bases"]
    ]
    out.to_csv(args.out, sep="\t", index=False)

    print(f"\n=== N50 by tissue x age ===")
    for (tis, age), g in out.groupby(["tissue", "age_group"]):
        print(f"  {tis:<8} {age:<6}  N50 {g['n50'].min():,}-{g['n50'].max():,}  "
              f"(mean {g['n50'].mean():,.0f})")
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
