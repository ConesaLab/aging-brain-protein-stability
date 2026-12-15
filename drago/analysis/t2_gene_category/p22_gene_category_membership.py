#!/usr/bin/env python3
"""T2: gene x category membership on the 113,090-structure AF set (label = category_cds).

Outputs (in --out_dir):
  gene_category_membership.tsv   per gene: n structures and summed reads per category, has_all4, has_fpm
  upset_gene_categories.{png,pdf} UpSet-style plot of gene sets FPM/IPM/NPE/NPC/other
  fpm_ipm_genes.{png,pdf}        FPM+IPM genes: IPM per gene, N-term truncation length, IPM read share
  pairing_transcript_level.tsv   T3 pairing (ref_struct_id only) per category
  summary.txt                    key numbers + reproduction checks

Nothing is selected by reads. Read share is descriptive only (FPM structures have far more
reads than novel ones by construction of the categories and expression).

Run: bash -lc 'module purge; module load rama0.4; module load GCC/13.3.0;
     module load SciPy-bundle/2024.05 matplotlib/3.9.2; python3 p22_gene_category_membership.py'
"""

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CATS = ["FPM", "IPM", "NPE", "NPC", "other"]
NOVEL = ["IPM", "NPE", "NPC"]
COL = {"FPM": "#2b6cb0", "IPM": "#d69e2e", "NPE": "#c53030", "NPC": "#6b46c1", "other": "#718096"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures_tsv", default=str(Path.home() / "af3/inputs/structures.tsv"))
    ap.add_argument("--out_dir", default=str(Path(__file__).resolve().parent))
    a = ap.parse_args()
    out = Path(a.out_dir)
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})

    use = ["struct_id", "in_af_set", "gene_id", "gene_name", "category_cds", "ref_struct_id",
           "n_reads", "aa_len"]
    df = pd.read_csv(a.structures_tsv, sep="\t", usecols=use, dtype={"ref_struct_id": str},
                     keep_default_na=False)
    df = df[df["in_af_set"].astype(str) == "True"].copy()
    df["n_reads"] = df["n_reads"].astype(int)
    df["aa_len"] = df["aa_len"].astype(int)
    df["cat"] = df["category_cds"]
    assert len(df) == 113090, len(df)
    assert set(df["cat"]) <= set(CATS), set(df["cat"])
    L = []  # summary lines

    def say(s=""):
        L.append(s)

    say("T2 gene x category membership, AF set (113,090 CDS structures, label category_cds)")
    say("input: " + a.structures_tsv)
    say("structures per category: " + ", ".join(
        "{} {:,}".format(c, (df["cat"] == c).sum()) for c in CATS))
    say()

    # 1. per-gene table
    n = df.pivot_table(index="gene_id", columns="cat", values="struct_id", aggfunc="count",
                       fill_value=0).reindex(columns=CATS, fill_value=0)
    r = df.pivot_table(index="gene_id", columns="cat", values="n_reads", aggfunc="sum",
                       fill_value=0).reindex(columns=CATS, fill_value=0)
    names = df.groupby("gene_id")["gene_name"].first()
    g = pd.DataFrame({"gene_name": names})
    for c in CATS:
        g["n_" + c] = n[c]
        g["reads_" + c] = r[c]
    pres = n > 0
    g["has_fpm"] = pres["FPM"]
    g["has_all4"] = pres[["FPM", "IPM", "NPE", "NPC"]].all(axis=1)
    g.sort_values("gene_name").to_csv(out / "gene_category_membership.tsv", sep="\t")
    say("genes: {:,}; with FPM {:,}; with all four classes (FPM+IPM+NPE+NPC) {:,}".format(
        len(g), int(g["has_fpm"].sum()), int(g["has_all4"].sum())))
    say("genes per category: " + ", ".join("{} {:,}".format(c, int(pres[c].sum())) for c in CATS))

    # gene-level overlap checks
    say()
    say("Novel structures whose gene has >= 1 FPM structure in the AF set:")
    gene_has_fpm = df["gene_id"].map(g["has_fpm"])
    share = {}
    for c in NOVEL + ["other"]:
        m = df["cat"] == c
        share[c] = 100 * gene_has_fpm[m].mean()
        say("  {}: {:,} of {:,} = {:.1f}%; no FPM in gene: {:,}".format(
            c, int(gene_has_fpm[m].sum()), int(m.sum()), share[c], int((~gene_has_fpm[m]).sum())))
    fpm_g = pres["FPM"]
    co = {c: 100 * (pres[c] & fpm_g).sum() / fpm_g.sum() for c in ["IPM", "NPE", "NPC", "other"]}
    say("FPM genes ({:,}) that also carry: ".format(int(fpm_g.sum())) + ", ".join(
        "{} {:.1f}%".format(c, v) for c, v in co.items()))
    say("FPM+IPM genes: {:,}".format(int((fpm_g & pres["IPM"]).sum())))

    # 2. UpSet-style plot
    key = pres.apply(lambda row: tuple(c for c in CATS if row[c]), axis=1)
    inter = key.value_counts()
    top = inter.head(20)
    fig = plt.figure(figsize=(14, 7.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 4.5], height_ratios=[3, 1.6], wspace=0.12, hspace=0.05)
    axb = fig.add_subplot(gs[0, 1])
    axm = fig.add_subplot(gs[1, 1], sharex=axb)
    axs = fig.add_subplot(gs[1, 0], sharey=axm)
    x = np.arange(len(top))
    axb.bar(x, top.values, color="#2d3748", width=0.7)
    for xi, v in zip(x, top.values):
        axb.text(xi, v, "{:,}".format(v), ha="center", va="bottom", fontsize=10, rotation=90)
    axb.set_ylabel("genes")
    axb.set_title("Gene sets by SQANTI-Protein category (AF set, category_cds; top 20 of {} intersections)"
                  .format(len(inter)), fontsize=13)
    axb.tick_params(labelbottom=False)
    axb.set_ylim(0, top.values.max() * 1.18)
    yc = {c: i for i, c in enumerate(reversed(CATS))}
    for xi, k in zip(x, top.index):
        axm.scatter([xi] * len(CATS), list(yc.values()), color="#e2e8f0", s=90, zorder=1)
        ys = [yc[c] for c in k]
        axm.scatter([xi] * len(ys), ys, color="#2d3748", s=90, zorder=3)
        if len(ys) > 1:
            axm.plot([xi, xi], [min(ys), max(ys)], color="#2d3748", lw=2.5, zorder=2)
    axm.set_yticks(list(yc.values()))
    axm.set_yticklabels(list(yc.keys()))
    axm.set_xticks([])
    for s in ["left", "bottom"]:
        axm.spines[s].set_visible(False)
    axm.tick_params(axis="y", length=0, pad=4)
    for lab in axm.get_yticklabels():
        lab.set_fontweight("bold")
    sizes = [int(pres[c].sum()) for c in yc]
    axs.barh(list(yc.values()), sizes, color=[COL[c] for c in yc], height=0.6)
    axs.invert_xaxis()
    axs.set_xlabel("genes per set")
    axs.tick_params(labelleft=False, length=0)
    axs.spines["left"].set_visible(False)
    for c, v in zip(yc, sizes):
        axs.text(v, yc[c], "{:,} ".format(v), ha="right", va="center", fontsize=10)
    axs.set_xlim(max(sizes) * 1.45, 0)
    for ext in ("png", "pdf"):
        fig.savefig(out / ("upset_gene_categories." + ext), dpi=200, bbox_inches="tight")
    plt.close(fig)
    say()
    say("Top 10 gene-set intersections (exact membership):")
    for k, v in inter.head(10).items():
        say("  {:<26} {:,}".format("+".join(k), v))

    # 3. FPM+IPM genes
    fi = g[g["has_fpm"] & (g["n_IPM"] > 0)]
    ipm = df[df["cat"] == "IPM"]
    fpm_len = df[df["cat"] == "FPM"].set_index("struct_id")["aa_len"]
    ipm_ref = ipm[ipm["ref_struct_id"] != ""].copy()
    assert ipm_ref["ref_struct_id"].isin(fpm_len.index).all()
    ipm_ref["trunc"] = ipm_ref["ref_struct_id"].map(fpm_len) - ipm_ref["aa_len"]
    share_ipm = fi["reads_IPM"] / (fi["reads_IPM"] + fi["reads_FPM"])
    say()
    say("FPM+IPM genes: {:,}".format(len(fi)))
    say("  IPM structures per gene: median {:.0f}, mean {:.2f}, max {:,}; genes with 1 IPM {:.1f}%, >= 5 IPM {:.1f}%".format(
        fi["n_IPM"].median(), fi["n_IPM"].mean(), int(fi["n_IPM"].max()),
        100 * (fi["n_IPM"] == 1).mean(), 100 * (fi["n_IPM"] >= 5).mean()))
    t = ipm_ref["trunc"]
    say("  N-terminal truncation (aa_len FPM partner via ref_struct_id - aa_len IPM), n = {:,} IPM:".format(len(t)))
    say("    median {:.0f} aa, IQR {:.0f}-{:.0f}; <= 0 aa: {:,} ({:.2f}%); truncated fraction of FPM length median {:.2f}".format(
        t.median(), t.quantile(.25), t.quantile(.75), int((t <= 0).sum()), 100 * (t <= 0).mean(),
        (t / ipm_ref["ref_struct_id"].map(fpm_len)).median()))
    say("    min {:.0f} aa; IPM longer than its FPM partner (< 0): {:,} (not inspected yet)".format(t.min(), int((t < 0).sum())))
    say("  IPM read share per gene = IPM reads / (IPM + FPM reads): median {:.3f}, IQR {:.3f}-{:.3f}; genes with share > 0.5: {:.1f}%".format(
        share_ipm.median(), share_ipm.quantile(.25), share_ipm.quantile(.75), 100 * (share_ipm > 0.5).mean()))
    say("    (descriptive only: FPM structures carry far more reads per structure than novel ones)")

    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    cnt = fi["n_IPM"].clip(upper=20).value_counts().sort_index()
    ax[0].bar(cnt.index, cnt.values, color=COL["IPM"])
    ax[0].set_xticks([1, 5, 10, 15, 20])
    ax[0].set_xticklabels(["1", "5", "10", "15", "20+"])
    ax[0].set_xlabel("IPM structures per gene")
    ax[0].set_ylabel("FPM+IPM genes")
    ax[0].set_title("IPM per gene (n = {:,} genes)".format(len(fi)), fontsize=13)
    ax[1].hist(t.clip(lower=-50, upper=1000), bins=105, range=(-50, 1000), color=COL["IPM"])
    ax[1].axvline(t.median(), color="k", ls="--", lw=1.2)
    ax[1].text(t.median(), ax[1].get_ylim()[1] * 0.92, "  median = {:.0f} aa".format(t.median()), fontsize=11)
    ax[1].set_xlabel("aa missing vs FPM partner (clipped to -50..1,000)")
    ax[1].set_ylabel("IPM structures")
    ax[1].set_title("N-terminal truncation (n = {:,} IPM with partner)".format(len(t)), fontsize=13)
    ax[2].hist(share_ipm, bins=50, color=COL["IPM"])
    ax[2].axvline(share_ipm.median(), color="k", ls="--", lw=1.2)
    ax[2].set_xlabel("IPM reads / (IPM + FPM reads)")
    ax[2].set_ylabel("FPM+IPM genes")
    ax[2].set_title("IPM read share per gene (descriptive)", fontsize=13)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / ("fpm_ipm_genes." + ext), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 4. transcript-level pairing (T3: ref_struct_id only)
    rows = []
    for c in NOVEL + ["other"]:
        m = df["cat"] == c
        p = df[m & (df["ref_struct_id"] != "")]
        nop = df[m & (df["ref_struct_id"] == "")]
        gh = nop["gene_id"].map(g["has_fpm"])
        rows.append({"category": c, "n_structures": int(m.sum()), "n_paired": len(p),
                     "pct_paired": round(100 * len(p) / m.sum(), 1),
                     "n_genes_paired": p["gene_id"].nunique(),
                     "n_fpm_partners": p["ref_struct_id"].nunique(),
                     "unpaired_gene_has_fpm": int(gh.sum()), "unpaired_no_fpm_in_gene": int((~gh).sum())})
    pt = pd.DataFrame(rows)
    pt.to_csv(out / "pairing_transcript_level.tsv", sep="\t", index=False)
    allp = df[df["cat"].isin(NOVEL) & (df["ref_struct_id"] != "")]
    say()
    say("T3 pairing, transcript level (novel paired with its ref_struct_id FPM, no gene fallback):")
    for rr in rows:
        say("  {category}: {n_paired:,} of {n_structures:,} paired ({pct_paired}%), {n_genes_paired:,} genes, "
            "{n_fpm_partners:,} FPM partners; unpaired with an FPM elsewhere in gene {unpaired_gene_has_fpm:,}, "
            "unpaired with no FPM in gene {unpaired_no_fpm_in_gene:,}".format(**rr))
    say("  IPM+NPE+NPC paired: {:,} structures, {:,} genes, {:,} of {:,} FPM structures used as partners".format(
        len(allp), allp["gene_id"].nunique(), allp["ref_struct_id"].nunique(), int((df["cat"] == "FPM").sum())))
    say("  ('other' rows are listed for completeness; 'other' is not part of T3.)")

    # 5. reproduction checks
    say()
    say("Reproduction checks vs earlier numbers (recorded values / plan 2026-09-29):")
    paired = {rr["category"]: rr["n_paired"] for rr in rows}
    checks = [
        ("genes with all four classes", int(g["has_all4"].sum()), 1751, "{:,}"),
        ("IPM share gene with FPM (%)", round(share["IPM"], 1), 89.6, "{}"),
        ("NPE share gene with FPM (%)", round(share["NPE"], 1), 87.2, "{}"),
        ("NPC share gene with FPM (%)", round(share["NPC"], 1), 93.7, "{}"),
        ("FPM genes with NPE (%)", round(co["NPE"], 1), 54.9, "{}"),
        ("FPM genes with NPC (%)", round(co["NPC"], 1), 21.6, "{}"),
        ("transcript-paired IPM", paired["IPM"], 45925, "{:,}"),
        ("transcript-paired NPE", paired["NPE"], 15248, "{:,}"),
        ("transcript-paired NPC", paired["NPC"], 3057, "{:,}"),
    ]
    for name, got, exp, f in checks:
        say("  {:<32} got {:<8} expected {:<8} {}".format(
            name, f.format(got), f.format(exp), "OK" if got == exp else "MISMATCH"))

    (out / "summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
