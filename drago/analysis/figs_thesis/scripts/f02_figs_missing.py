#!/usr/bin/env python3
"""Thesis figures that were missing on 2026-11-16 (reads existing outputs only, computes nothing new).

fig4  cleanup funnel: CDS structures -> fold set 50,563, categories through the drops
fig5  no-ORF reads: cause of FSM no-ORF (p24c v2), genome-chain verdict (p25b), age per sample
fig6  T3 paired result W1 + W2, IPM as two rows (strict / novel; decided 2026-11-17)
fig7  T3b region-matched sensitivity (whole / kept region / matched residues; novel-only residues), IPM two rows
fig8  W3 secondary model (unpaired + other, absolute not-well-folded label)

Every number that is also recorded in the thesis notes is asserted, so a wrong input stops the script.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

H = Path.home()
A = H / "analysis"
OUT = A / "figs_thesis/figs_2026-12-14"  # 2026-12-14: "=" in all stat labels (v5 = f02_figs_missing.v5_2026-12-14.py); 2026-11-30: no internal names in plot text, fig7 marker legend (v4 = f02_figs_missing.v4_2026-11-17.py)
# was: OUT = A / "figs_thesis/figs_2026-11-17"  # audit 2026-11-17 (v2 = f02_figs_missing.v2_2026-11-16.py, figs_2026-11-16/)
OUT.mkdir(parents=True, exist_ok=True)

# style = f01_figs_ana.py (2026-11-11)
GRAY, INK, INK2, MUTED, GRID, AXIS, SURF = "#898781", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"   # categorical slots 1-4, fixed order
CAT = {"FPM": BLUE, "IPM": ORANGE, "NPE": AQUA, "NPC": YELLOW, "other": "#b9b8b0"}  # colour follows the category
plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False,
                     "axes.titlelocation": "left"})
LOG = []


def sg(x, d=2):
    """signed number with a true minus sign"""
    return f"{x:+.{d}f}".replace("-", "\u2212")


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    LOG.append(f"wrote {name}.png/.pdf")


def grid_x(ax):
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def grid_y(ax):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


# =====================================================================================================
# fig4: cleanup funnel
# =====================================================================================================
st = pd.read_csv(H / "af3/inputs/structures.tsv", sep="\t", low_memory=False,
                 usecols=["struct_id", "clean", "in_af_set", "category_cds", "starts_M", "has_stop"])
for c in ["clean", "in_af_set", "starts_M", "has_stop"]:
    st[c] = st[c].astype(str) == "True"
drops = {f: set(pd.read_csv(H / f"af3/drops/{f}.tsv", sep="\t").struct_id)
         for f in ["ipm_ruleB_paired", "ipm_ruleB_unpaired", "ipm_5p_fragments"]}
ruleB = drops["ipm_ruleB_paired"] | drops["ipm_ruleB_unpaired"]

af = st[st.in_af_set]
s_met = af[af.starts_M]
s_stop = s_met[s_met.has_stop]
s_ruleB = s_stop[~s_stop.struct_id.isin(ruleB)]
s_final = s_ruleB[~s_ruleB.struct_id.isin(drops["ipm_5p_fragments"])]
assert len(st) == 758_568 and st.clean.sum() == 150_170 and len(af) == 113_090
assert len(s_met) == 103_784 and len(s_stop) == 98_461 and len(s_ruleB) == 58_755 and len(s_final) == 50_563
fin = s_final.category_cds.value_counts()
assert fin.to_dict() == {"NPE": 16_598, "FPM": 14_973, "other": 8_577, "IPM": 6_168, "NPC": 4_247}, fin.to_dict()

# stage label, n, why the next cut happens; first stage from p20 summary.txt (structures.tsv starts at the >= 2-read filter)
funnel = [("All distinct CDS structures (16 brain samples)", 2_377_201),
          ("≥ 2 reads, protein-coding gene", len(st)),
          ("Genome-clean (ORF = genome translation)", int(st.clean.sum())),
          ("AA sequence seen in ≥ 2 reads (AF set)", len(af)),
          ("Starts with Met", len(s_met)),
          ("Has a stop codon", len(s_stop)),
          ("IPM: no read frame break upstream", len(s_ruleB)),
          ("IPM: not a 5′ read fragment (fold set)", len(s_final))]
LOG.append("funnel: " + ", ".join(f"{n:,}" for _, n in funnel))

fig = plt.figure(figsize=(10.4, 6.6))
gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.05], hspace=0.55)
ax = fig.add_subplot(gs[0])
y = np.arange(len(funnel))[::-1]
for (lab, n), yy in zip(funnel, y):
    ax.barh(yy, n, height=0.62, color=GRAY if n != funnel[-1][1] else INK2, edgecolor=SURF, lw=2)
    ax.text(n * 1.12, yy, f"{n:,}", va="center", ha="left", color=INK, fontsize=8)
ax.set_xscale("log")
ax.set_xlim(2e4, 1.2e7)
ax.set_yticks(y, [lab for lab, _ in funnel])
grid_x(ax)
ax.set_xlabel("CDS structures (log scale)")
ax.set_title("A  From 2.4 million CDS structures to the 50,563-structure fold set")
# the cut that matters most: genome-clean
ax.text(funnel[2][1] * 2.3, y[2], "← 80% of ≥ 2-read structures dropped: ORF translated through a read-error\n    frameshift (530,854) or with an internal stop (77,544)",
        fontsize=7.5, color=INK2, va="center")

# B: category composition through the last cuts (linear)
ax = fig.add_subplot(gs[1])
stages = [("AF set", af), ("+ starts Met", s_met), ("+ has stop", s_stop),
          ("+ IPM rule B", s_ruleB), ("+ IPM 5′ fragments\n= fold set", s_final)]
cats = ["FPM", "IPM", "NPE", "NPC", "other"]
x = np.arange(len(stages))
bottom = np.zeros(len(stages))
for c in cats:
    v = np.array([(d.category_cds == c).sum() for _, d in stages])
    ax.bar(x, v, bottom=bottom, width=0.6, color=CAT[c], edgecolor=SURF, lw=2, label=c)
    for xi, (vv, bb) in enumerate(zip(v, bottom)):
        if vv > 6000:
            ax.text(xi, bb + vv / 2, f"{vv:,}", ha="center", va="center", fontsize=7,
                    color="white" if c in ("FPM", "NPE") else INK)
    bottom += v
for xi, t in enumerate(bottom):
    ax.text(xi, t + 1500, f"{int(t):,}", ha="center", va="bottom", fontsize=8, color=INK)
ax.set_xticks(x, [s for s, _ in stages])
ax.set_ylabel("CDS structures")
ax.set_ylim(0, 125_000)
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v / 1000)}K" if v else "0"))
grid_y(ax)
ax.legend(loc="upper right", ncol=5, fontsize=8, handlelength=1.2, bbox_to_anchor=(1, 1.08))
ax.set_title("B  IPM falls from 60,085 to 6,168: most N-terminal truncations are read errors")
save(fig, "fig4_cleanup_funnel")

# =====================================================================================================
# fig5: no-ORF reads
# =====================================================================================================
casc = pd.read_csv(A / "p24c_noorf_fsm/out/noorf_fsm_v2/cascade.tsv", sep="\t").set_index("category").loc["FSM_chain"]
assert casc.n_no_orf == 1_130_964
# median indels/kb per bucket, from p24c v2 summary.txt (lines 31-37); checked below against the file
ind = {"noncoding_ref": 3.12, "ref_cds_short": 1.69, "longorf_scored_out": 13.55, "ref_start_not_in_read": 8.93,
       "ref_frame_broken": 11.70, "other": 13.89}
summ = (A / "p24c_noorf_fsm/out/noorf_fsm_v2/summary.txt").read_text()
for k, v in ind.items():
    assert f"{v:.2f}" in [ln.split()[-1] for ln in summ.splitlines() if ln.strip().startswith(k)], k
buckets = [("ref_cds_short", "Annotated protein < 90 aa", "bio"),
           ("noncoding_ref", "Reference transcript is noncoding", "bio"),
           ("longorf_scored_out", "ORF ≥ 90 aa rejected by PSAURON\n(CDS fragment, median 131 vs 293 aa)", "err"),
           ("ref_frame_broken", "Read indel breaks the reference frame", "err"),
           ("ref_start_not_in_read", "Reference start codon not in read", "err"),
           ("other", "Other", "err")]

pb = pd.read_csv(A / "p25_noorf_genome/out/p25b/by_class.tsv", sep="\t").set_index(["gene_class", "kind"])
pbn = pd.read_csv(A / "p25_noorf_genome/out/p25b/by_class_nops.tsv", sep="\t").set_index(["gene_class", "kind"])
v = pb.loc[("pc_sense", "multi")]
assert v.non_productive == 218_136 and pbn.loc[("pc_sense", "multi")].non_productive == 99_588
verd = [("undetermined", "Chain has a genome ORF ≥ 90 aa\n(read error → undetermined)", GRAY),
        ("discard_small", "Annotated CDS < 90 aa (discarded)", "#b9b8b0"),
        ("low_support", "Chain seen in < 2 reads (excluded)", "#d6d5cd"),
        ("undetermined_refcds", "Annotated CDS intact in chain\n(TD2 miss, rescued)", "#a3a29a"),
        ("non_productive", "No ORF in the genome sequence\n(non-productive)", ORANGE)]
tot_multi = int(sum(v[k] for k, _, _ in verd))
assert tot_multi == 1_822_446, tot_multi

ps = pd.read_csv(A / "p25_noorf_genome/out/p25b/per_sample.tsv", sep="\t")
ps = ps[(ps.gene_class == "pc_sense") & (ps.kind == "multi")]
den = pd.read_csv(A / "p24b_noorf_biotype/out/noorf_biotype/per_sample_class.tsv", sep="\t")
den = den[den.gene_class == "pc_sense"][["sample_id", "n_reads"]]
psn = pd.read_csv(A / "p25_noorf_genome/out/p25b/per_sample_nops.tsv", sep="\t")
psn = psn[(psn.gene_class == "pc_sense") & (psn.kind == "multi")][["sample_id", "non_productive"]]
ps = ps.merge(den, on="sample_id", validate="1:1").merge(psn, on="sample_id", suffixes=("", "_nops"), validate="1:1")
assert len(ps) == 16
ps["pct"] = 100 * ps.non_productive / ps.n_reads
ps["pct_nops"] = 100 * ps.non_productive_nops / ps.n_reads
gm = ps.groupby(["tissue", "age_group"]).pct.mean().round(3)
assert gm.to_dict() == {("cortex", "old"): 1.653, ("cortex", "young"): 1.36, ("hippo", "old"): 1.413,
                        ("hippo", "young"): 1.724}, gm.to_dict()

fig = plt.figure(figsize=(10.6, 7.0))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], width_ratios=[1.35, 1], hspace=0.55, wspace=0.55)
ax = fig.add_subplot(gs[0, :])
yb = np.arange(len(buckets))[::-1]
for (k, lab, kind), yy in zip(buckets, yb):
    sh = 100 * casc[k] / casc.n_no_orf
    ax.barh(yy, sh, height=0.62, color=BLUE if kind == "bio" else ORANGE, edgecolor=SURF, lw=2)
    ax.text(sh + 0.6, yy, f"{sh:.1f}%   ({casc[k]:,} reads; {ind[k]:.1f} indels/kb)", va="center", fontsize=7.5, color=INK)
ax.set_yticks(yb, [lab for _, lab, _ in buckets])
ax.set_xlim(0, 75)
ax.set_xlabel("% of FSM no-ORF reads in protein-coding genes (n = 1,130,964)")
grid_x(ax)
ax.legend(handles=[Patch(color=BLUE, label="Biology (clean reads)"), Patch(color=ORANGE, label="Read-error driven")],
          loc="lower right", fontsize=8)
ax.set_title("A  Why full-splice-match reads have no ORF: ~73% read error  (reads with an ORF: 1.5 indels/kb)")

ax = fig.add_subplot(gs[1, 0])
yv5 = np.arange(len(verd))[::-1]
for (k, lab, col), yy in zip(verd, yv5):
    n = v[k]
    ax.barh(yy, n, height=0.62, color=col, edgecolor=SURF, lw=2)
    ax.text(n + 2e4, yy, f"{n:,} ({100 * n / tot_multi:.1f}%)", va="center", fontsize=7.5, color=INK)
ax.set_yticks(yv5, [lab for _, lab, _ in verd], fontsize=8)
ax.set_xlim(0, 1.6e6)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1e6:.1f}M" if x else "0"))
ax.set_xlabel(f"Multi-exon no-ORF reads, protein-coding genes (n = {tot_multi:,})")
grid_x(ax)
ax.text(v["non_productive"] + 2e4, yv5[-1] - 0.42, "99,588 without the PSAURON filter", fontsize=7, color=MUTED, va="center")
ax.set_title("B  Genome check of each junction chain")

ax = fig.add_subplot(gs[1, 1])
groups = [("cortex", "young"), ("cortex", "old"), ("hippo", "young"), ("hippo", "old")]
rng = np.random.default_rng(1)
for gi, (t, a) in enumerate(groups):
    d = ps[(ps.tissue == t) & (ps.age_group == a)]
    xs = gi + rng.uniform(-0.08, 0.08, len(d))
    col = BLUE if a == "young" else ORANGE
    ax.scatter(xs, d.pct, s=36, color=col, edgecolor=SURF, lw=1.5, zorder=3)
    ax.plot([gi - 0.22, gi + 0.22], [d.pct.mean()] * 2, color=INK2, lw=2, zorder=2, solid_capstyle="round")
ax.set_xticks(range(4), ["cortex\nyoung", "cortex\nold", "hippo\nyoung", "hippo\nold"])
ax.set_ylabel("% of protein-coding reads\nnon-productive (no ORF)")
ax.set_ylim(0, max(2.6, ps.pct.max() * 1.15))
grid_y(ax)
for t, x0 in [("cortex", 0.5), ("hippo", 2.5)]:
    o = gm[(t, "old")]; yv = gm[(t, "young")]
    ax.text(x0, ax.get_ylim()[1] * 0.97, f"old − young =\n{sg(o - yv)} pp", ha="center", va="top", fontsize=7.5, color=INK)
ax.set_title("C  No consistent age effect (4 vs 4)")
save(fig, "fig5_noorf_reads")
LOG.append("no-ORF old-young pp: " + ", ".join(f"{t} {gm[(t, 'old')] - gm[(t, 'young')]:+.3f}" for t in ["cortex", "hippo"]))

# =====================================================================================================
# fig6: T3 paired, W1 + W2 -- IPM as TWO rows (decided by Igor 2026-11-17, audit B2): IPM strict = known splice +
# known C-term (clean N-terminal truncation); IPM novel = p14 calls IPM but splice or C-term is novel.
# Source: t3c v2 (out_v2/pairs_ipm_split.tsv + ipm_split_stats.tsv; one gene-cluster bootstrap for all four groups).
# Previous 3-row version: f02_figs_missing.v3_2026-11-17.py.
# =====================================================================================================
T3 = A / "t3_paired_w12/out_v2"
pp = pd.read_csv(T3 / "pairs_ipm_split.tsv", sep="\t", low_memory=False)
for c in ("wf", "p_wf", "destab10"):
    pp[c] = pp[c].astype(str) == "True"
G = ["IPM_strict", "IPM_novel", "NPE", "NPC"]
GL = {"IPM_strict": "IPM strict", "IPM_novel": "IPM novel", "NPE": "NPE", "NPC": "NPC"}
ORANGE_L = "#f6b89f"  # light tint of ORANGE, IPM novel (also hatched where it is a patch)
GC = {"IPM_strict": ORANGE, "IPM_novel": ORANGE_L, "NPE": AQUA, "NPC": YELLOW}
GE = {"IPM_strict": SURF, "IPM_novel": ORANGE, "NPE": SURF, "NPC": SURF}  # edge (= hatch colour)
GH = {"IPM_strict": None, "IPM_novel": "////", "NPE": None, "NPC": None}
cnt = pp.group3.value_counts().to_dict()
assert cnt == {"NPE": 11_645, "NPC": 3_049, "IPM_strict": 1_863, "IPM_novel": 1_044}, cnt
assert (pp.category == "IPM").sum() == 2_907
stt = pd.read_csv(T3 / "ipm_split_stats.tsv", sep="\t").set_index(["metric", "group"])
REC = {"d_plddt": {"IPM_strict": 1.98, "IPM_novel": -0.53, "NPE": -2.00, "NPC": -0.56},
       "d_kept": {"IPM_strict": 0.44, "IPM_novel": -2.96, "NPE": -2.22, "NPC": -0.75},
       "d_matched": {"IPM_strict": 0.45, "IPM_novel": -1.26, "NPE": -0.61, "NPC": -0.38},
       "destab10_pct": {"IPM_strict": 5.0, "IPM_novel": 16.3, "NPE": 17.3, "NPC": 5.4}}
for k, d in REC.items():
    for g, v in d.items():
        assert abs(stt.loc[(k, g), "median"] - v) < 0.051, (k, g, stt.loc[(k, g), "median"])
for g in G:
    assert abs(np.median(pp[pp.group3 == g].d_plddt) - stt.loc[("d_plddt", g), "median"]) < 1e-3, g
assert abs(stt.loc[("novel_wf_pct", "NPE"), "median"] - 51.7) < 0.05 and abs(stt.loc[("partner_wf_pct", "NPE"), "median"] - 61.7) < 0.05


def gpatch(g, **kw):
    return dict(color=GC[g], edgecolor=GE[g], hatch=GH[g], **kw)


fig = plt.figure(figsize=(12.6, 6.8))
gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05], hspace=0.6, wspace=0.38)
bins = np.arange(-40, 41, 2)
axs = [fig.add_subplot(gs[0, i]) for i in range(4)]
for i, (ax, g) in enumerate(zip(axs, G)):
    x = pp[pp.group3 == g]
    d = x.d_plddt.clip(-40, 40)
    ax.hist(d, bins=bins, lw=0.6, **gpatch(g))
    ax.axvline(-10, color=INK2, lw=1, ls="--")
    ax.axvline(0, color=AXIS, lw=1)
    r = stt.loc[("d_plddt", g)]
    ax.text(0.98, 0.96, f"n = {len(d):,} pairs\nmedian = {sg(r['median'])}\n[{sg(r.ci_lo)}, {sg(r.ci_hi)}]\n"
            f"≤ −10: {100 * (x.d_plddt <= -10).mean():.1f}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=INK)
    ax.set_title(("A  " if i == 0 else "") + GL[g])
    ax.set_xlabel("ΔpLDDT (novel − FPM partner)")
    grid_y(ax)
    if i == 0:
        ax.set_ylabel("pairs")
axs[0].text(-10.5, axs[0].get_ylim()[1] * 0.5, "label\n≤ −10", ha="right", fontsize=7, color=INK2)

ax = fig.add_subplot(gs[1, 0:3])
bl = ["<50", "50–70", "70–90", "≥90"]
pp["pbin"] = pd.cut(pp.p_mean_plddt, [0, 50, 70, 90, 101], right=False, labels=bl)
w = 0.2
for j, g in enumerate(G):
    sub = pp[pp.group3 == g]
    rate = sub.groupby("pbin", observed=False).destab10.mean() * 100
    nn = sub.groupby("pbin", observed=False).size()
    xs = np.arange(4) + (j - 1.5) * w
    ax.bar(xs, rate.values, width=w - 0.02, lw=1.2, label=GL[g], **gpatch(g))
    for xx, rr, n in zip(xs, rate.values, nn.values):
        if n:
            ax.text(xx, rr + 0.5, f"{rr:.0f}", ha="center", va="bottom", fontsize=6.5, color=INK2)
ax.set_xticks(range(4), [f"{b}\n(n = {int((pp.pbin == b).sum()):,})" for b in bl])
ax.set_xlabel("pLDDT of the FPM partner")
ax.set_ylabel("% destabilised (ΔpLDDT ≤ −10)")
grid_y(ax)
ax.legend(loc="upper left", fontsize=8)
ax.set_title("B  Destabilisation is highest where the partner is well folded")

ax = fig.add_subplot(gs[1, 3])
for j, g in enumerate(G[::-1]):
    pw, nw = stt.loc[("partner_wf_pct", g), "median"], stt.loc[("novel_wf_pct", g), "median"]
    ax.plot([pw, nw], [j, j], color=AXIS, lw=2, zorder=1)
    ax.scatter(pw, j, s=60, color=SURF, edgecolor=GE[g] if g == "IPM_novel" else GC[g], lw=2, zorder=3)
    ax.scatter(nw, j, s=60, color=GC[g], edgecolor=ORANGE if g == "IPM_novel" else SURF, lw=1.5, zorder=3)
    ax.text(max(pw, nw) + 1.5, j, sg(nw - pw, 1) + " pp", va="center", fontsize=7.5, color=INK)
ax.set_yticks(range(4), [GL[g] for g in G[::-1]])
ax.set_xlim(40, 76)
ax.set_ylim(-0.6, 3.9)
ax.set_xlabel("% well folded\n(pLDDT ≥ 70 and pTM ≥ 0.5)")
grid_x(ax)
ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc=SURF, mec=INK2, mew=2, ms=7, label="FPM partner"),
                   Line2D([], [], marker="o", ls="", color=INK2, ms=7, label="Novel")],
          loc="upper left", fontsize=7.5, ncol=2, handletextpad=0.2, columnspacing=0.8)
ax.set_title("C  Well folded")
save(fig, "fig6_t3_paired")
LOG.append("fig6 well folded novel/partner %: " + ", ".join(
    f"{g} {stt.loc[('novel_wf_pct', g), 'median']:.1f}/{stt.loc[('partner_wf_pct', g), 'median']:.1f}" for g in G))

# =====================================================================================================
# fig7: T3b region-matched, IPM as two rows (same source and bootstrap as fig6; identity runs >= 5 aa, audit B3)
# =====================================================================================================
meas = [("d_plddt", "Whole protein"), ("d_kept", "Only the reference region kept"),
        ("d_matched", "Identical aligned residues only (runs ≥ 5 aa)")]
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.4), gridspec_kw=dict(width_ratios=[1.3, 1], wspace=0.32))
ylab, yv = [], []
yy = 0
for g in G[::-1]:
    for k, lab in meas[::-1]:
        r = stt.loc[(k, g)]
        lc = ORANGE if g == "IPM_novel" else GC[g]
        ax.plot([r.ci_lo, r.ci_hi], [yy, yy], color=GC[g], lw=2.2, solid_capstyle="round")
        mk = {"d_plddt": "o", "d_kept": "s", "d_matched": "D"}[k]
        ax.plot(r["median"], yy, mk, ms=7, color=GC[g], mec=lc if g == "IPM_novel" else SURF, mew=1.5, zorder=3)
        ax.text(3.05, yy, sg(r["median"]), va="center", fontsize=7.5, color=INK)
        ylab.append(GL[g] if k == "d_kept" else "")
        yv.append(yy)
        yy += 1
    yy += 0.6
ax.axvline(0, color=AXIS, lw=1)
ax.set_yticks(yv, ylab, fontsize=9)
ax.tick_params(axis="y", length=0)
ax.set_xlim(-3.7, 2.9)
from matplotlib.lines import Line2D  # noqa: E402
ax.legend(handles=[Line2D([], [], marker=mk, ls="", color=INK2, ms=7, label=lab) for mk, (_, lab) in zip("osD", meas)],
          loc="upper center", bbox_to_anchor=(0.45, -0.12), ncol=3, fontsize=8, title="Residues compared",
          title_fontsize=8, columnspacing=1.2, handletextpad=0.3)
ax.set_xlabel("Median ΔpLDDT, novel − FPM partner (95% CI, gene bootstrap)")
grid_x(ax)
ax.set_title("A  Same comparison, three region definitions", pad=16)
ax.text(3.05, 1.0, "Median ΔpLDDT", transform=matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes), va="bottom", ha="left", fontsize=7, color=MUTED)  # 2026-12-14: header of the value column

pp7 = pp[pp.n_matched.gt(0)]
nn = pp7[pp7.n_novel_res > 0]
data, pos, cols, edges, hatches = [], [], [], [], []
for j, g in enumerate(G):
    s7 = nn[nn.group3 == g]
    data += [s7.q_shared_plddt.dropna().values, s7.q_novel_plddt.dropna().values]
    pos += [3 * j, 3 * j + 1]
    cols += [SURF, GC[g]]
    edges += [ORANGE if g.startswith("IPM") else GC[g]] * 2
    hatches += [None, GH[g]]
bp = ax2.boxplot(data, positions=pos, widths=0.7, patch_artist=True, showfliers=False,
                 medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
for patch, fc, ec, h in zip(bp["boxes"], cols, edges, hatches):
    patch.set_facecolor(fc)
    patch.set_edgecolor(ec)
    patch.set_hatch(h)
    patch.set_linewidth(1.5)
ax2.set_xticks([3 * j + 0.5 for j in range(4)],
               [f"{GL[g]}\n{(nn.group3 == g).sum():,} of\n{(pp7.group3 == g).sum():,} pairs" for g in G])
ax2.set_ylabel("Mean pLDDT of residues in the novel protein")
ax2.set_ylim(0, 100)
ax2.axhline(70, color=AXIS, lw=1, ls="--")
grid_y(ax2)
ax2.legend(handles=[Patch(facecolor=SURF, edgecolor=INK2, lw=1.5, label="Shared with partner"),
                    Patch(facecolor=INK2, label="Novel-only residues")], loc="lower left", fontsize=7.5, ncol=2)
ax2.set_title("B  Novel-only residues fold poorly", pad=16)
LOG.append("novel-only residue median pLDDT: " + ", ".join(f"{g} {nn[nn.group3 == g].q_novel_plddt.median():.1f}" for g in G))
save(fig, "fig7_t3b_region_matched")

# =====================================================================================================
# fig8: W3 secondary model
# =====================================================================================================
B3 = A / "act3_model/out_w3"
m = pd.read_csv(B3 / "metrics.tsv", sep="\t").set_index("model")
assert abs(m.loc["m4_hgb", "auprc"] - 0.933) < 1e-3  # ensemble value recorded 2026-11-09
# audit 2026-11-17 (B1): plot ONE model = mean over the 5 repeats; bar = range over repeats
mr = pd.read_csv(B3 / "metrics_repeats.tsv", sep="\t").groupby("model")
m = pd.DataFrame(dict(auprc=mr.auprc.mean(), auprc_lo=mr.auprc.min(), auprc_hi=mr.auprc.max(), prior=mr.prior.first(),
                      n=mr.n.first()))
ag8 = pd.read_csv(A / "act3_model/out_fix/b4_age_animal_level.tsv", sep="\t")
w3p = {t: ag8[(ag8.dataset == f"brain {t}") & ag8.measure.str.startswith("W3")].iloc[0] for t in ("cortex", "hippo")}
bc = pd.read_csv(B3 / "burden_check.tsv", sep="\t", index_col=0)
assert len(bc) == 16
mods = [("m1_category", "Category"), ("m1_length", "Length"),
        ("m1_topidp", "Disorder propensity (TOP-IDP)"), ("m2_two_feature", "TOP-IDP + length (baseline)"),
        ("m3_logistic", "Logistic, 24 features"), ("m4_hgb", "Gradient boosting, 24 features (chosen)")]
s22 = (B3 / "summary_m22.txt").read_text()
ccc = [ln for ln in s22.splitlines() if ln.startswith("Lin's CCC")][0].split()[2].rstrip(";")
assert "cortex: AF3 -1.988" in s22 and "hippo: AF3 +1.001" in s22  # age text in panel B
assert 530_854 + 77_544 == 608_398 and round(100 * 608_398 / 758_568) == 80  # fig4 annotation

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.0), gridspec_kw=dict(width_ratios=[1.3, 1], wspace=0.5))
yv = np.arange(len(mods))[::-1]
for (k, lab), yy in zip(mods, yv):
    r = m.loc[k]
    col = BLUE if k == "m4_hgb" else GRAY
    ax.plot([r.auprc_lo, r.auprc_hi], [yy, yy], color=col, lw=2.2, solid_capstyle="round")
    ax.plot(r.auprc, yy, "o", ms=7, color=col, mec=SURF, mew=1.5, zorder=3)
    ax.text(1.005, yy, f"{r.auprc:.3f}", va="center", fontsize=7.5, color=INK)
pv = m.loc["m4_hgb", "prior"]
ax.axvline(pv, color=AXIS, lw=1, ls="--")
ax.set_ylim(-0.9, len(mods) - 0.5)
ax.text(pv + 0.004, -0.65, f"prevalence = {pv:.2f}", fontsize=7, color=MUTED, va="center")
ax.set_yticks(yv, [lab for _, lab in mods])
ax.set_xlim(0.5, 1.0)
ax.set_xlabel("AUPRC, not well folded (one model: mean of 5 CV repeats; bar = range)")
grid_x(ax)
ax.set_title(f"A  Absolute label, unpaired novel + other (n = {int(m.loc['m4_hgb', 'n']):,})", pad=16)
ax.text(1.005, 1.0, "AUPRC", transform=matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes), va="bottom", ha="left", fontsize=7, color=MUTED)  # 2026-12-14: header of the value column

for t, col in [("cortex", BLUE), ("hippo", ORANGE)]:
    for a, mk in [("young", "o"), ("old", "s")]:
        d = bc[(bc.tissue == t) & (bc.age == a)]
        ax2.scatter(100 * d.burden_af3, 100 * d.burden_pred, s=40, marker=mk, color=col, edgecolor=SURF, lw=1.5,
                    zorder=3, label=f"{t} {a}")
lo, hi = 100 * min(bc.burden_af3.min(), bc.burden_pred.min()) - 1, 100 * max(bc.burden_af3.max(), bc.burden_pred.max()) + 1
ax2.plot([lo, hi], [lo, hi], color=AXIS, lw=1, ls="--", zorder=1)
ax2.set_xlim(lo, hi); ax2.set_ylim(lo, hi)
ax2.set_xlabel("% of reads not well folded, AF3\n(unpaired novel + other)")
ax2.set_ylabel("% predicted by the model")
ax2.grid(color=GRID, lw=0.6); ax2.set_axisbelow(True)
ax2.legend(fontsize=7.5, loc="upper left", handletextpad=0.2)
ax2.text(0.98, 0.04, f"Lin's CCC = {float(ccc):.2f}\nold − young (AF3): cortex = {sg(w3p['cortex'].old_minus_young_pp)} pp, p = {w3p['cortex'].perm_p:.2f}\n"
         f"hippo = {sg(w3p['hippo'].old_minus_young_pp)} pp, p = {w3p['hippo'].perm_p:.2f} (animal-level)", transform=ax2.transAxes, ha="right", fontsize=8, color=INK)
ax2.set_title("B  Per-sample burden agrees", pad=16)
save(fig, "fig8_w3_secondary")

(OUT / "f02_log.txt").write_text("\n".join(LOG) + "\n")
print("\n".join(LOG))
