#!/usr/bin/env python3
"""
Protein catalog summary statistics, equivalence table, and ColabFold filtering.

Three outputs:
  1. Equivalence table: transcript-level SQANTI categories vs protein categories
  2. Read-support distribution + filtered protein set for ColabFold
  3. Comprehensive summary statistics of the protein catalog

Runs on a login node (~3 GB RAM for protein_categories.tsv).

Usage:
  python p19_protein_summary.py \
      --categories /storage/gge/Igor/per_read/protein/protein_categories.tsv \
      --collapsed  /storage/gge/Igor/per_read/protein/collapsed_proteins.tsv.gz \
      --fasta      /storage/gge/Igor/per_read/protein/collapsed_proteins.fasta \
      --burden     /storage/gge/Igor/per_read/burden_per_sample.tsv \
      --out-dir    /storage/gge/Igor/per_read/summary \
      --min-reads  2 \
      --biotypes   protein_coding

The AlphaFold set keeps proteins with >= --min-reads reads AND a GENCODE gene_type in
--biotypes (p14 `gene_type` column; default protein_coding). The biotype filter drops
ORFs called on rRNA, pseudogene and lncRNA loci (e.g. Rn18s-rs5, 24K "proteins"),
which have no reference protein to compare against. `--biotypes all` disables it.
"""
import argparse
import gzip
import os
import sys
import textwrap
from io import StringIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- design tokens
CAT_COLORS = {
    "FPM": "#7b7b7a",
    "IPM": "#2a78d6",
    "NPE": "#eb6834",
    "NPC": "#8e44ad",
    "other": "#b3b0a7",
}
CAT_ORDER = ["FPM", "IPM", "NPE", "NPC", "other"]
CAT_LABELS = {
    "FPM": "FPM (exact match)",
    "IPM": "IPM (N-trunc.)",
    "NPE": "NPE (novel element)",
    "NPC": "NPC (novel combo)",
    "other": "other (no ref CDS)",
}

SURFACE = "#fcfcfb"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Nimbus Sans"],
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK,
    "axes.labelcolor": INK2,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.edgecolor": AXIS,
    "font.size": 9,
})


TX_CAT_ORDER = ["FSM_chain", "ISM_chain", "NIC", "NNC", "mono_exon"]


# ===================================================================== helpers

def fmt_pct(n, total):
    """Format as 'N (XX.X%)'."""
    return f"{n:,} ({100*n/total:.1f}%)" if total else "0"


def fmt_int(n):
    return f"{n:,}"


# ===================================================================== part 1
# Equivalence table

def equivalence_table(df, out_dir, report):
    """Cross-tab: tx_category × protein category."""
    print("\n=== Part 1: Equivalence table ===", flush=True)

    # Counts
    ct = pd.crosstab(df["tx_category"], df["category"], margins=True,
                     margins_name="total")
    # Reorder
    cols = [c for c in CAT_ORDER if c in ct.columns] + ["total"]
    rows = [r for r in TX_CAT_ORDER if r in ct.index] + ["total"]
    ct = ct.reindex(index=rows, columns=cols, fill_value=0)

    ct.to_csv(os.path.join(out_dir, "equiv_table_counts.tsv"), sep="\t")

    # Percentages (row-wise)
    ct_pct = ct.div(ct["total"], axis=0).mul(100).round(1)
    ct_pct.to_csv(os.path.join(out_dir, "equiv_table_pct.tsv"), sep="\t")

    # Read-weighted
    ct_reads = pd.crosstab(df["tx_category"], df["category"],
                           values=df["n_reads"], aggfunc="sum",
                           margins=True, margins_name="total").fillna(0).astype(int)
    ct_reads = ct_reads.reindex(index=rows, columns=cols, fill_value=0)
    ct_reads.to_csv(os.path.join(out_dir, "equiv_table_reads.tsv"), sep="\t")

    report.append("EQUIVALENCE TABLE: TRANSCRIPT CATEGORY → PROTEIN CATEGORY\n")
    report.append("(protein counts)\n")
    report.append(ct.to_string())
    report.append("\n\n(row percentages)\n")
    report.append(ct_pct.to_string())
    report.append("\n\n(read-weighted counts)\n")
    report.append(ct_reads.to_string())
    report.append("\n")

    print(f"  wrote equiv_table_counts.tsv, equiv_table_pct.tsv, equiv_table_reads.tsv",
          flush=True)


# ===================================================================== part 2
# Read-support distribution + ColabFold filtering

def read_support_analysis(df, fasta_path, out_dir, min_reads, biotypes, report):
    """Analyze read-support distribution and export filtered set."""
    print("\n=== Part 2: Read-support distribution ===", flush=True)

    n_total = len(df)
    n_reads_total = df["n_reads"].sum()

    # --- 2a. Distribution table at multiple thresholds ---
    thresholds = [1, 2, 3, 5, 10, 20, 50]
    rows = []
    for thr in thresholds:
        for cat in CAT_ORDER:
            sub = df[df["category"] == cat]
            mask = sub["n_reads"] >= thr
            rows.append({
                "threshold": thr,
                "category": cat,
                "n_proteins": mask.sum(),
                "n_reads": sub.loc[mask, "n_reads"].sum(),
                "pct_proteins": 100 * mask.sum() / len(sub) if len(sub) else 0,
                "pct_reads": 100 * sub.loc[mask, "n_reads"].sum() / sub["n_reads"].sum()
                            if sub["n_reads"].sum() else 0,
            })
        # Overall row
        mask = df["n_reads"] >= thr
        rows.append({
            "threshold": thr,
            "category": "ALL",
            "n_proteins": mask.sum(),
            "n_reads": df.loc[mask, "n_reads"].sum(),
            "pct_proteins": 100 * mask.sum() / n_total,
            "pct_reads": 100 * df.loc[mask, "n_reads"].sum() / n_reads_total,
        })

    rs = pd.DataFrame(rows)
    rs.to_csv(os.path.join(out_dir, "read_support_summary.tsv"),
              sep="\t", index=False, float_format="%.1f")

    # --- Report summary for key thresholds ---
    report.append("\n" + "=" * 70)
    report.append("READ-SUPPORT DISTRIBUTION\n")
    report.append(f"Total proteins: {n_total:,}")
    report.append(f"Total reads:    {n_reads_total:,}")
    report.append(f"Singletons (1 read): {(df.n_reads == 1).sum():,} "
                  f"({100*(df.n_reads == 1).sum()/n_total:.1f}%)\n")

    # Per-category singleton stats
    report.append(f"{'Category':>10s}  {'Total':>10s}  {'Singletons':>12s}  {'Singleton %':>11s}  "
                  f"{'Median reads':>12s}  {'Mean reads':>10s}  {'Max reads':>10s}")
    for cat in CAT_ORDER:
        sub = df[df["category"] == cat]
        if len(sub) == 0:
            continue
        n_sing = (sub.n_reads == 1).sum()
        report.append(f"{cat:>10s}  {len(sub):>10,}  {n_sing:>12,}  "
                      f"{100*n_sing/len(sub):>10.1f}%  "
                      f"{sub.n_reads.median():>12.0f}  "
                      f"{sub.n_reads.mean():>10.1f}  "
                      f"{sub.n_reads.max():>10,}")

    report.append("\nFiltering impact:")
    report.append(f"{'Threshold':>10s}  {'Proteins':>12s}  {'% of catalog':>12s}  "
                  f"{'Reads':>12s}  {'% of reads':>10s}")
    for thr in thresholds:
        row = rs[(rs.threshold == thr) & (rs.category == "ALL")].iloc[0]
        report.append(f"  >= {thr:<6d}  {int(row.n_proteins):>12,}  "
                      f"{row.pct_proteins:>11.1f}%  "
                      f"{int(row.n_reads):>12,}  "
                      f"{row.pct_reads:>9.1f}%")
    report.append("")

    # --- 2b. Figures ---
    _fig_read_support_hist(df, out_dir)
    _fig_filtering_impact(rs, out_dir)

    # --- 2c. Export filtered set ---
    filt = df[df["n_reads"] >= min_reads].copy()
    n_before_bt = len(filt)
    if biotypes is not None:
        if "gene_type" not in filt.columns:
            sys.exit("--biotypes needs the gene_type column from p14 (2026-09-23+)")
        dropped = filt.loc[~filt["gene_type"].isin(biotypes), "gene_type"].value_counts()
        filt = filt[filt["gene_type"].isin(biotypes)]
    n_filt = len(filt)
    n_reads_filt = filt["n_reads"].sum()

    filt.to_csv(os.path.join(out_dir, "filtered_proteins.tsv"),
                sep="\t", index=False)

    # Extract FASTA
    filt_ids = set(filt["protein_id"].tolist())
    fasta_out = os.path.join(out_dir, "filtered_proteins.fasta")
    n_written = _extract_fasta(fasta_path, filt_ids, fasta_out)

    report.append(f"AlphaFold filter: >= {min_reads} reads"
                  + (f", gene_type in {sorted(biotypes)}" if biotypes is not None else ""))
    if biotypes is not None:
        report.append(f"  Biotype filter removed {n_before_bt - n_filt:,} of "
                      f"{n_before_bt:,} read-filtered proteins:")
        for bt, n in dropped.head(10).items():
            report.append(f"    {bt:<36s} {n:>9,}")
    report.append(f"  Proteins: {n_filt:,} / {n_total:,} ({100*n_filt/n_total:.1f}%)")
    report.append(f"  Reads:    {n_reads_filt:,} / {n_reads_total:,} ({100*n_reads_filt/n_reads_total:.1f}%)")
    report.append(f"  FASTA:    {n_written:,} sequences written")

    # Per-category breakdown of filtered set
    report.append(f"\n  {'Category':>10s}  {'Before':>10s}  {'After':>10s}  {'Kept %':>8s}")
    for cat in CAT_ORDER:
        before = (df.category == cat).sum()
        after = (filt.category == cat).sum()
        pct = 100 * after / before if before else 0
        report.append(f"  {cat:>10s}  {before:>10,}  {after:>10,}  {pct:>7.1f}%")
    report.append("")

    print(f"  filtered set: {n_filt:,} proteins (>= {min_reads} reads), "
          f"{n_written:,} FASTA sequences", flush=True)


def _extract_fasta(fasta_path, keep_ids, out_path):
    """Extract sequences for a set of protein IDs."""
    writing = False
    n_written = 0
    with open(fasta_path) as fin, open(out_path, "w") as fout:
        for line in fin:
            if line.startswith(">"):
                pid = line.split()[0][1:]
                if pid in keep_ids:
                    writing = True
                    fout.write(line)
                    n_written += 1
                else:
                    writing = False
            elif writing:
                fout.write(line)
    return n_written


def _fig_read_support_hist(df, out_dir):
    """Histogram of read counts per protein by category (log x-axis)."""
    fig, ax = plt.subplots(figsize=(7, 4))

    bins = np.logspace(0, np.log10(df.n_reads.max() + 1), 60)

    for cat in CAT_ORDER:
        vals = df.loc[df.category == cat, "n_reads"].values
        if len(vals) == 0:
            continue
        ax.hist(vals, bins=bins, alpha=0.65, color=CAT_COLORS[cat],
                label=f"{cat} (n={len(vals):,})", edgecolor="none")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Supporting reads per protein")
    ax.set_ylabel("Number of proteins")
    ax.set_title("Read-support distribution by SQANTI-Protein category")
    ax.legend(fontsize=7, frameon=False)
    ax.axvline(1.5, color=MUTED, ls="--", lw=0.8, alpha=0.7)
    ax.text(1.7, ax.get_ylim()[1] * 0.5, "singletons ←", fontsize=7,
            color=MUTED, va="center")
    ax.grid(True, which="major", color=GRID, lw=0.5)
    ax.set_axisbelow(True)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"read_support_distribution.{ext}"), dpi=200)
    plt.close(fig)
    print("  figure: read_support_distribution", flush=True)


def _fig_filtering_impact(rs, out_dir):
    """Line plot: proteins and reads retained at each threshold."""
    overall = rs[rs.category == "ALL"].copy()

    fig, ax1 = plt.subplots(figsize=(6, 3.5))
    ax2 = ax1.twinx()

    thresholds = overall.threshold.values
    ax1.plot(thresholds, overall.pct_proteins, "o-", color=CAT_COLORS["IPM"],
             label="% proteins retained", markersize=5)
    ax2.plot(thresholds, overall.pct_reads, "s--", color=CAT_COLORS["NPE"],
             label="% reads retained", markersize=5)

    ax1.set_xlabel("Minimum read-support threshold")
    ax1.set_ylabel("% proteins retained", color=CAT_COLORS["IPM"])
    ax2.set_ylabel("% reads retained", color=CAT_COLORS["NPE"])
    ax1.set_xscale("log")

    ax1.tick_params(axis="y", labelcolor=CAT_COLORS["IPM"])
    ax2.tick_params(axis="y", labelcolor=CAT_COLORS["NPE"])

    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=7,
               frameon=False, loc="center right")

    ax1.set_title("AlphaFold filtering impact")
    ax1.grid(True, which="major", color=GRID, lw=0.5, axis="x")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"filtering_impact.{ext}"), dpi=200)
    plt.close(fig)
    print("  figure: filtering_impact", flush=True)


# ===================================================================== part 3
# Summary statistics

def summary_stats(df, burden_path, collapsed_path, out_dir, report):
    """Comprehensive summary of the protein catalog."""
    print("\n=== Part 3: Summary statistics ===", flush=True)

    tables_dir = os.path.join(out_dir, "summary_tables")
    os.makedirs(tables_dir, exist_ok=True)

    n_total = len(df)
    n_reads_total = df["n_reads"].sum()

    # --- 3a. Pipeline funnel ---
    report.append("\n" + "=" * 70)
    report.append("PIPELINE FUNNEL (per-sample)\n")

    burden = pd.read_csv(burden_path, sep="\t")
    funnel_cols = ["sample", "tissue", "age_group",
                   "n_reads_qc", "n_mapped", "n_evaluable",
                   "n_productive", "n_nonproductive"]
    existing = [c for c in funnel_cols if c in burden.columns]
    funnel = burden[existing].copy()
    funnel.to_csv(os.path.join(tables_dir, "pipeline_funnel.tsv"),
                  sep="\t", index=False)

    report.append(f"{'Metric':30s}  {'Total':>12s}  {'Median/sample':>14s}  {'Range':>20s}")
    for col in ["n_reads_qc", "n_mapped", "n_evaluable", "n_productive"]:
        if col not in burden.columns:
            continue
        vals = burden[col]
        total = vals.sum()
        report.append(f"{col:30s}  {total:>12,}  {vals.median():>14,.0f}  "
                      f"{vals.min():,.0f} – {vals.max():,.0f}")
    report.append(f"{'unique proteins (catalog)':30s}  {n_total:>12,}")
    report.append(f"{'total reads→protein':30s}  {n_reads_total:>12,}")
    report.append("")

    # --- 3b. Category breakdown ---
    report.append("=" * 70)
    report.append("PROTEIN CATEGORY BREAKDOWN\n")
    report.append(f"{'Category':>10s}  {'Proteins':>12s}  {'%':>7s}  "
                  f"{'Reads':>12s}  {'% reads':>8s}")
    cat_rows = []
    for cat in CAT_ORDER:
        sub = df[df.category == cat]
        n_p = len(sub)
        n_r = sub.n_reads.sum()
        cat_rows.append({"category": cat, "n_proteins": n_p,
                         "pct_proteins": 100 * n_p / n_total,
                         "n_reads": n_r,
                         "pct_reads": 100 * n_r / n_reads_total})
        report.append(f"{cat:>10s}  {n_p:>12,}  {100*n_p/n_total:>6.1f}%  "
                      f"{n_r:>12,}  {100*n_r/n_reads_total:>7.1f}%")
    cat_rows.append({"category": "TOTAL", "n_proteins": n_total,
                     "pct_proteins": 100.0,
                     "n_reads": n_reads_total, "pct_reads": 100.0})
    report.append(f"{'TOTAL':>10s}  {n_total:>12,}  {'100.0':>6s}%  "
                  f"{n_reads_total:>12,}  {'100.0':>7s}%")
    pd.DataFrame(cat_rows).to_csv(
        os.path.join(tables_dir, "category_breakdown.tsv"),
        sep="\t", index=False, float_format="%.2f")
    report.append("")

    # --- 3c. Protein length distribution ---
    report.append("=" * 70)
    report.append("PROTEIN LENGTH (amino acids) BY CATEGORY\n")
    report.append(f"{'Category':>10s}  {'Median':>8s}  {'Mean':>8s}  "
                  f"{'Q25':>8s}  {'Q75':>8s}  {'Min':>6s}  {'Max':>8s}")
    len_rows = []
    for cat in CAT_ORDER:
        sub = df.loc[df.category == cat, "aa_len"]
        if len(sub) == 0:
            continue
        row = {"category": cat, "median": sub.median(), "mean": sub.mean(),
               "q25": sub.quantile(0.25), "q75": sub.quantile(0.75),
               "min": sub.min(), "max": sub.max(), "n": len(sub)}
        len_rows.append(row)
        report.append(f"{cat:>10s}  {row['median']:>8.0f}  {row['mean']:>8.0f}  "
                      f"{row['q25']:>8.0f}  {row['q75']:>8.0f}  "
                      f"{row['min']:>6.0f}  {row['max']:>8.0f}")
    # Overall
    sub = df["aa_len"]
    row = {"category": "ALL", "median": sub.median(), "mean": sub.mean(),
           "q25": sub.quantile(0.25), "q75": sub.quantile(0.75),
           "min": sub.min(), "max": sub.max(), "n": len(sub)}
    len_rows.append(row)
    report.append(f"{'ALL':>10s}  {row['median']:>8.0f}  {row['mean']:>8.0f}  "
                  f"{row['q25']:>8.0f}  {row['q75']:>8.0f}  "
                  f"{row['min']:>6.0f}  {row['max']:>8.0f}")
    pd.DataFrame(len_rows).to_csv(
        os.path.join(tables_dir, "protein_length.tsv"),
        sep="\t", index=False, float_format="%.1f")
    report.append("")

    # --- 3d. Gene coverage ---
    report.append("=" * 70)
    report.append("GENE COVERAGE\n")

    genes = df.groupby("gene_id").agg(
        gene_name=("gene_name", "first"),
        n_proteins=("protein_id", "count"),
        n_reads=("n_reads", "sum"),
    ).reset_index()

    n_genes = len(genes)
    report.append(f"Unique genes with proteins: {n_genes:,}")
    report.append(f"Proteins per gene:  median {genes.n_proteins.median():.0f}, "
                  f"mean {genes.n_proteins.mean():.0f}, "
                  f"max {genes.n_proteins.max():,} ({genes.loc[genes.n_proteins.idxmax(), 'gene_name']})")
    report.append(f"Genes with >1 protein: {(genes.n_proteins > 1).sum():,} "
                  f"({100*(genes.n_proteins > 1).sum()/n_genes:.1f}%)")
    report.append(f"Genes with >10 proteins: {(genes.n_proteins > 10).sum():,}")
    report.append(f"Genes with >100 proteins: {(genes.n_proteins > 100).sum():,}")
    report.append(f"Genes with >1000 proteins: {(genes.n_proteins > 1000).sum():,}")

    # Top 20 genes
    top20 = genes.nlargest(20, "n_proteins")
    report.append(f"\nTop 20 genes by protein isoform count:")
    report.append(f"  {'Gene':20s}  {'Proteins':>10s}  {'Reads':>10s}")
    for _, g in top20.iterrows():
        report.append(f"  {g.gene_name:20s}  {g.n_proteins:>10,}  {g.n_reads:>10,}")
    report.append("")

    genes.sort_values("n_proteins", ascending=False).to_csv(
        os.path.join(tables_dir, "gene_coverage.tsv"),
        sep="\t", index=False)

    # --- 3e. Cross-sample detection ---
    print("  loading collapsed proteins for cross-sample stats ...", flush=True)
    # Sample count columns are n_<tissue>_<age>_<id> — exclude n_reads, n_blocks, n_jxn
    sample_cols = [c for c in _get_collapsed_header(collapsed_path)
                   if c.startswith("n_") and c not in ("n_reads", "n_blocks", "n_jxn")]

    if sample_cols:
        # Stream through to compute n_samples_detected per protein
        # (avoid loading full 1.1GB file — read only sample count columns)
        chunks = pd.read_csv(collapsed_path, sep="\t", compression="gzip",
                             usecols=["protein_id"] + sample_cols,
                             chunksize=500_000)
        detect_rows = []
        per_sample_counts = {c: 0 for c in sample_cols}
        for chunk in chunks:
            n_det = (chunk[sample_cols] > 0).sum(axis=1)
            detect_rows.extend(n_det.tolist())
            for c in sample_cols:
                per_sample_counts[c] += (chunk[c] > 0).sum()

        n_det_series = pd.Series(detect_rows)
        n_samples = len(sample_cols)

        report.append("=" * 70)
        report.append("CROSS-SAMPLE DETECTION\n")

        bins = [(1, 1), (2, 4), (5, 8), (9, 12), (13, 15), (n_samples, n_samples)]
        report.append(f"{'Samples detected':>17s}  {'Proteins':>12s}  {'%':>7s}")
        for lo, hi in bins:
            label = str(lo) if lo == hi else f"{lo}-{hi}"
            mask = (n_det_series >= lo) & (n_det_series <= hi)
            n = mask.sum()
            report.append(f"{label:>17s}  {n:>12,}  {100*n/len(n_det_series):>6.1f}%")

        # Per-sample protein counts
        report.append(f"\nPer-sample protein counts:")
        report.append(f"  {'Sample':40s}  {'Proteins detected':>18s}")
        for c in sorted(sample_cols):
            sname = c.replace("n_", "")
            report.append(f"  {sname:40s}  {per_sample_counts[c]:>18,}")
        report.append("")

    print("  summary stats complete", flush=True)


def _get_collapsed_header(path):
    """Read just the header of the collapsed TSV."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fh:
        return fh.readline().rstrip("\n").split("\t")


# ===================================================================== main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--categories", required=True,
                    help="protein_categories.tsv (corrected)")
    ap.add_argument("--collapsed", required=True,
                    help="collapsed_proteins.tsv.gz")
    ap.add_argument("--fasta", required=True,
                    help="collapsed_proteins.fasta")
    ap.add_argument("--burden", required=True,
                    help="burden_per_sample.tsv")
    ap.add_argument("--out-dir", required=True,
                    help="output directory")
    ap.add_argument("--min-reads", type=int, default=2,
                    help="minimum reads for ColabFold filter (default 2)")
    ap.add_argument("--biotypes", default="protein_coding",
                    help="comma-separated GENCODE gene_types kept in the AlphaFold set, "
                         "or 'all' (default protein_coding)")
    args = ap.parse_args()
    biotypes = None if args.biotypes == "all" else set(args.biotypes.split(","))

    os.makedirs(args.out_dir, exist_ok=True)

    print("=== p19: Protein summary, equivalence table, ColabFold filter ===",
          flush=True)

    # Load protein categories
    print("  loading protein categories ...", flush=True)
    df = pd.read_csv(args.categories, sep="\t")
    print(f"    {len(df):,} proteins loaded", flush=True)

    # Report buffer
    report = []
    report.append("=" * 70)
    report.append("PROTEIN CATALOG SUMMARY REPORT")
    report.append(f"Generated by p19_protein_summary.py")
    report.append(f"Input: {args.categories}")
    report.append(f"Proteins: {len(df):,}  |  Reads: {df.n_reads.sum():,}")
    report.append("=" * 70)

    # Part 1: Equivalence table
    equivalence_table(df, args.out_dir, report)

    # Part 2: Read support + filtering
    read_support_analysis(df, args.fasta, args.out_dir, args.min_reads, biotypes, report)

    # Part 3: Summary stats
    summary_stats(df, args.burden, args.collapsed, args.out_dir, report)

    # Write report
    report_path = os.path.join(args.out_dir, "summary_report.txt")
    with open(report_path, "w") as fh:
        fh.write("\n".join(report) + "\n")
    print(f"\n  report → {report_path}", flush=True)
    print("  done.", flush=True)


if __name__ == "__main__":
    main()
