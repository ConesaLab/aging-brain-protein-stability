#!/usr/bin/env python3
"""
Read-length-matched subsampling: equalize the read-length distribution across
all samples within each tissue, then recompute per-sample burden summaries.

The confound: read-length N50 correlates with age group in every tissue tested.
Any rate that depends on read length (retained intron, PTC, non-productive) will
inherit this correlation. Statistical adjustment (OLS with N50 covariate) is
unreliable at n=4 vs 4, especially when age and N50 are nearly collinear.

The fix: bin reads by aligned length, find the minimum count per bin across all
samples in the tissue, and subsample each sample to that minimum. After matching,
every sample has an identical read-length distribution, so any remaining age
difference cannot be driven by read length.

Usage:
  python length_matched_burden.py \
    --chains-dir  /storage/gge/Igor/per_read/chains \
    --feat-dir    /storage/gge/Igor/per_read/features \
    --covariates  /storage/gge/Igor/per_read/covariates.tsv \
    --outdir      /storage/gge/Igor/per_read/length_matched \
    --bin-size    200 \
    --seed        42
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

SEED = 42
BIN_SIZE = 200
MIN_BIN_COUNT = 10

CHAIN_COLS = ["read_id", "aln_len"]
FEAT_COLS = ["read_id", "call", "ptc", "retained_intron"]


def load_sample(sample_id, chains_dir, feat_dir):
    chain_path = os.path.join(chains_dir, f"{sample_id}.chains.tsv.gz")
    feat_path = os.path.join(feat_dir, f"{sample_id}.features.tsv.gz")

    chains = pd.read_csv(chain_path, sep="\t", usecols=CHAIN_COLS,
                         dtype={"read_id": "string"})
    feats = pd.read_csv(feat_path, sep="\t", usecols=FEAT_COLS,
                        dtype={"read_id": "string"})

    df = chains.merge(feats, on="read_id", how="inner")
    return df


def match_within_tissue(samples_df, tissue_samples, chains_dir, feat_dir,
                        bin_size, rng):
    data = {}
    for sid in tissue_samples:
        data[sid] = load_sample(sid, chains_dir, feat_dir)
        data[sid]["length_bin"] = (data[sid]["aln_len"] // bin_size) * bin_size

    all_bins = set()
    for sid in tissue_samples:
        all_bins.update(data[sid]["length_bin"].unique())
    all_bins = sorted(all_bins)

    bin_counts = pd.DataFrame(index=all_bins, columns=tissue_samples, dtype=int)
    for sid in tissue_samples:
        counts = data[sid]["length_bin"].value_counts()
        for b in all_bins:
            bin_counts.loc[b, sid] = counts.get(b, 0)

    bin_min = bin_counts.min(axis=1)
    usable_bins = bin_min[bin_min >= MIN_BIN_COUNT].index.tolist()

    total_before = sum(len(data[sid]) for sid in tissue_samples)
    target_per_sample = int(bin_min[usable_bins].sum())

    matched = {}
    for sid in tissue_samples:
        df = data[sid]
        pieces = []
        for b in usable_bins:
            pool = df[df["length_bin"] == b]
            n = int(bin_min[b])
            pieces.append(pool.sample(n=n, random_state=rng))
        matched[sid] = pd.concat(pieces, ignore_index=True)

    total_after = sum(len(matched[sid]) for sid in tissue_samples)
    pct = 100 * total_after / total_before if total_before else 0

    return matched, {
        "n_bins_total": len(all_bins),
        "n_bins_usable": len(usable_bins),
        "reads_per_sample": target_per_sample,
        "total_before": total_before,
        "total_after": total_after,
        "pct_retained": pct,
    }


def compute_summary(sample_id, df):
    n = len(df)
    evaluable = df[df["call"].isin(["productive", "non_productive"])]
    n_ev = len(evaluable)
    n_prod = (evaluable["call"] == "productive").sum()
    n_nprod = (evaluable["call"] == "non_productive").sum()

    ri_total = df["retained_intron"].astype(int).sum()
    ptc_total = evaluable["ptc"].astype(int).sum()

    np_rate = n_nprod / n_ev if n_ev else 0
    ptc_rate = ptc_total / n_ev if n_ev else 0
    ri_rate = ri_total / n if n else 0

    return {
        "sample": sample_id,
        "n_reads": n,
        "n_evaluable": n_ev,
        "pct_evaluable": 100 * n_ev / n if n else 0,
        "n_productive": int(n_prod),
        "n_nonproductive": int(n_nprod),
        "nonproductive_rate": np_rate,
        "ptc_rate": ptc_rate,
        "retained_intron_rate": ri_rate,
        "n_no_orf": 0,
        "n_no_terminator": 0,
        "n_indel_frame_break": 0,
        "n_orientation_unknown": 0,
        "n_anchor_ref_start": 0,
        "n_anchor_top_score": 0,
    }


def compare(df, measure):
    o = df.loc[df.age_group == "old", measure].to_numpy(float)
    y = df.loc[df.age_group == "young", measure].to_numpy(float)
    if len(o) < 2 or len(y) < 2:
        return None
    u = stats.mannwhitneyu(o, y, alternative="two-sided")
    return dict(old=o.mean(), young=y.mean(), diff=o.mean() - y.mean(),
                p=float(u.pvalue))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains-dir", required=True)
    ap.add_argument("--feat-dir", required=True)
    ap.add_argument("--covariates", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--bin-size", type=int, default=BIN_SIZE)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    sumdir = os.path.join(args.outdir, "summaries")
    os.makedirs(sumdir, exist_ok=True)

    rng = np.random.RandomState(args.seed)
    cov = pd.read_csv(args.covariates, sep="\t")

    print(f"bin size: {args.bin_size} bp")
    print(f"min bin count: {MIN_BIN_COUNT}")
    print(f"seed: {args.seed}")

    all_summaries = []

    for tissue, group in cov.groupby("tissue"):
        sids = group["sample_id"].tolist()
        print(f"\n{'='*70}")
        print(f"TISSUE: {tissue} ({len(sids)} samples)")
        print(f"{'='*70}")

        matched, info = match_within_tissue(
            group, sids, args.chains_dir, args.feat_dir, args.bin_size, rng)

        print(f"  bins: {info['n_bins_usable']}/{info['n_bins_total']} usable "
              f"(>= {MIN_BIN_COUNT} reads in every sample)")
        print(f"  reads per sample after matching: {info['reads_per_sample']:,}")
        print(f"  total: {info['total_after']:,}/{info['total_before']:,} "
              f"({info['pct_retained']:.1f}% retained)")

        # Verify distributions match
        dists = {}
        for sid in sids:
            dists[sid] = matched[sid]["length_bin"].value_counts().sort_index()
        ref = dists[sids[0]]
        all_match = all(dists[sid].equals(ref) for sid in sids[1:])
        print(f"  length distributions identical: {all_match}")

        # Compute summaries
        for sid in sids:
            sm = compute_summary(sid, matched[sid])
            all_summaries.append(sm)
            age = group.loc[group.sample_id == sid, "age_group"].iloc[0]
            print(f"    [{sid:<24s}] {age:<6s} "
                  f"n={sm['n_reads']:>9,}  "
                  f"eval={sm['pct_evaluable']:.1f}%  "
                  f"RI={100*sm['retained_intron_rate']:.3f}%  "
                  f"PTC={100*sm['ptc_rate']:.3f}%  "
                  f"NP={100*sm['nonproductive_rate']:.3f}%")

            pd.DataFrame([sm]).to_csv(
                os.path.join(sumdir, f"{sid}.summary.tsv"),
                sep="\t", index=False)

    # --- burden analysis ---
    per = pd.DataFrame(all_summaries)
    burden = cov.merge(per, left_on="sample_id", right_on="sample", how="inner",
                       suffixes=("_qc", ""))

    print(f"\n{'='*70}")
    print("LENGTH-MATCHED BURDEN vs AGE")
    print(f"{'='*70}")
    print("  N50 is now irrelevant — every sample within a tissue has an identical")
    print("  read-length distribution. Any age difference is NOT read-length-driven.\n")

    measures = [
        ("retained_intron_rate", "retained intron rate"),
        ("ptc_rate", "PTC rate"),
        ("nonproductive_rate", "non-productive rate"),
    ]

    verdicts = {}
    for col, label in measures:
        print(f"  {label}")
        res = {}
        for tis, g in burden.groupby("tissue"):
            c = compare(g, col)
            if c:
                res[tis] = c
                print(f"    {tis:<8} old {c['old']:.5f}  young {c['young']:.5f}  "
                      f"diff {c['diff']:+.5f}  p={c['p']:.3f}")
        verdicts[col] = res
        print()

    print(f"{'='*70}")
    print("CROSS-TISSUE REPLICATION (length-matched)")
    print(f"{'='*70}")
    for col, label in measures:
        res = verdicts.get(col, {})
        if len(res) < 2:
            print(f"  {label:<24} INCONCLUSIVE (need both tissues)")
            continue
        signs = {t: np.sign(c["diff"]) for t, c in res.items()}
        ps = {t: c["p"] for t, c in res.items()}
        same = len(set(signs.values())) == 1 and 0 not in signs.values()
        both_sig = all(p < 0.05 for p in ps.values())
        if same and both_sig:
            v = "REPLICATED"
        elif same:
            v = "DIRECTIONALLY CONSISTENT (not both significant)"
        else:
            v = "NOT REPLICATED (sign reversal)"
        detail = "  ".join(
            f"{t}:{'+' if signs[t]>0 else '-'}(p={ps[t]:.3f})"
            for t in sorted(res))
        print(f"  {label:<24} {v}")
        print(f"  {'':<24} {detail}")

    burden.to_csv(os.path.join(args.outdir, "burden_length_matched.tsv"),
                  sep="\t", index=False)
    print(f"\n-> {args.outdir}/burden_length_matched.tsv")
    print(f"-> {sumdir}/")


if __name__ == "__main__":
    main()
