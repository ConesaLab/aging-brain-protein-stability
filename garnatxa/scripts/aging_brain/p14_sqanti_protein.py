#!/usr/bin/env python3
"""
Classify collapsed proteins using SQANTI-Protein categories (FPM/IPM/NPC/NPE).

Standalone reimplementation of the classification logic from sheynkman-lab/LRP2
(Long-Read Proteogenomics). Compares per-read protein CDS structures against
GENCODE reference to assign protein categories.

Steps:
  1. Parse reference CDS + exon structures from GENCODE GTF.
  2. Parse sample CDS structures from p13 isoforms.gtf.
  3. For each protein: compare CDS junctions, N-term, C-term vs reference.
  4. Apply classification rules (ported from LRP2 protein_classification.py).
  5. Map pFSM→FPM, pISM→IPM, pNIC→NPC, pNNC→NPE.

Audit fixes (2026-09-23), all relative to the 2026-09-07 version:
  * IPM requires the query start to sit IN FRAME inside a reference CDS of the gene
    (`nterm_frame`). Before, 29% of IPM were out-of-frame starts (a different protein,
    often a per-read frameshift) and 14% started outside any reference CDS (including
    N-terminal extensions). Those now fall to the NPE novel-N-term branch.
  * utr_cat is a port of LRP2 5p_utr_status/2_classify_5utr_status.py: a 5'UTR in one
    exon is "subset" if the read TSS lies in (or <10 nt outside) an exon of a
    CDS-containing reference transcript; a multi-exon 5'UTR is "subset" only if its
    junction chain is a contiguous piece of a reference transcript's chain and the TSS
    does not protrude >=10 nt. Before, any CDS start inside any gene exon was "subset".
    Deviation from LRP2: exons are taken per gene, not per chromosome.
  * Mono-exon CDS follow LRP2: FPM only on an exact match, otherwise orphan_monoexon
    (category "other"). Before, they were forced to full-splice_match and split into
    IPM/NPC/NPE on end coordinates alone.
  * FSM branch: both ends differ but both match gene-level ends -> NPC combo_nterm_cterm
    (LRP2), was NPE.
  * Proteins on the opposite strand of their assigned gene -> antisense ("other").
  * New output columns: nterm_frame, gene_type (GENCODE gene biotype, used downstream to
    restrict the AlphaFold set to protein_coding genes).

Citation: protein classification scheme from Sheynkman et al.,
sheynkman-lab/Long-Read-Proteogenomics (LRP2).
"""
import argparse
import gzip
import os
import sys
from bisect import bisect_right
from collections import Counter, defaultdict


# ---------------------------------------------------------------------------
# GTF parsing
# ---------------------------------------------------------------------------

def parse_gtf_attrs(attr_str):
    """Parse GTF attribute string → dict."""
    attrs = {}
    for tok in attr_str.strip().rstrip(";").split(";"):
        tok = tok.strip()
        if not tok:
            continue
        key, _, val = tok.partition(" ")
        attrs[key] = val.strip('"')
    return attrs


def merge_intervals(intervals):
    """Merge overlapping/adjacent intervals. Input sorted by start."""
    if not intervals:
        return []
    merged = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [tuple(m) for m in merged]


def point_in_intervals(pos, merged):
    """Check if a 0-based position falls within any merged interval."""
    idx = bisect_right(merged, (pos, float("inf"))) - 1
    if 0 <= idx < len(merged) and merged[idx][0] <= pos < merged[idx][1]:
        return True
    return False


# ---------------------------------------------------------------------------
# Reference parsing
# ---------------------------------------------------------------------------

def parse_reference_gtf(gtf_path):
    """Parse GENCODE GTF → per-gene CDS and exon index.

    Returns dict: gene_id → {
        'strand', 'chrom',
        'transcripts': { tx_id → { 'cds': [(s,e)...], 'junc': [(d,a)...],
                                     'cds5': int, 'cds3': int } },
        'merged_exons': [(s,e)...],
        'all_donors': set, 'all_acceptors': set,
        'all_cds5': set, 'all_cds3': set,
    }
    """
    print("  parsing reference GTF ...", flush=True)

    tx_cds = defaultdict(list)    # tx_id → [(start, end)]
    tx_stop = defaultdict(list)   # tx_id → [(start, end)] for stop_codon
    tx_meta = {}                  # tx_id → (gene_id, chrom, strand)
    tx_exons = defaultdict(list)  # tx_id → [(start, end)] exons
    gene_types = {}               # gene_id → gene_type (all genes, incl. non-coding)

    opener = gzip.open if gtf_path.endswith(".gz") else open
    with opener(gtf_path, "rt") as fh:
        for line in fh:
            if line[0] == "#":
                continue
            f = line.split("\t")
            if len(f) < 9:
                continue
            feat = f[2]
            if feat not in ("CDS", "exon", "stop_codon", "gene"):
                continue
            chrom, start, end, strand = f[0], int(f[3]) - 1, int(f[4]), f[6]
            attrs = parse_gtf_attrs(f[8])
            gid = attrs.get("gene_id", "")
            tid = attrs.get("transcript_id", "")
            if feat == "gene":
                gene_types[gid] = attrs.get("gene_type", "NA")
            elif feat == "CDS":
                tx_cds[tid].append((start, end))
                if tid not in tx_meta:
                    tx_meta[tid] = (gid, chrom, strand)
            elif feat == "stop_codon":
                tx_stop[tid].append((start, end))
                if tid not in tx_meta:
                    tx_meta[tid] = (gid, chrom, strand)
            else:
                tx_exons[tid].append((start, end))

    # Merge stop_codon intervals into CDS so reference boundaries include
    # the stop codon (matching the convention used by p13/TransDecoder).
    n_stop_merged = 0
    for tid, stops in tx_stop.items():
        if tid in tx_cds:
            tx_cds[tid].extend(stops)
            n_stop_merged += 1
    print(f"    merged stop_codon into CDS for {n_stop_merged:,} transcripts",
          flush=True)

    # Build per-gene index
    gene_txs = defaultdict(list)
    for tid, (gid, _, _) in tx_meta.items():
        gene_txs[gid].append(tid)

    ref = {}
    for gid, tids in gene_txs.items():
        _, chrom, strand = tx_meta[tids[0]]
        txs = {}
        donors, acceptors, cds5s, cds3s = set(), set(), set(), set()

        for tid in tids:
            ivs = merge_intervals(sorted(tx_cds[tid]))
            if not ivs:
                continue
            juncs = [(ivs[i][1], ivs[i + 1][0]) for i in range(len(ivs) - 1)]
            for d, a in juncs:
                donors.add(d)
                acceptors.add(a)
            c5 = ivs[0][0] if strand == "+" else ivs[-1][1]
            c3 = ivs[-1][1] if strand == "+" else ivs[0][0]
            cds5s.add(c5)
            cds3s.add(c3)
            # Full exon chain of this CDS-containing transcript, for the LRP2 5'UTR test
            exs = sorted(tx_exons.get(tid, []))
            ejunc = [(exs[i][1], exs[i + 1][0]) for i in range(len(exs) - 1)]
            txs[tid] = {"cds": ivs, "junc": juncs, "cds5": c5, "cds3": c3,
                        "exons": exs, "ejunc": ejunc,
                        "ejunc_idx": {j: i for i, j in enumerate(ejunc)}}

        if not txs:
            continue

        # LRP2 merges exons of CDS-containing transcripts only
        exons = sorted(e for t in txs.values() for e in t["exons"])
        ref[gid] = {
            "chrom": chrom, "strand": strand,
            "transcripts": txs,
            "merged_exons": merge_intervals(exons),
            "all_donors": donors, "all_acceptors": acceptors,
            "all_cds5": cds5s, "all_cds3": cds3s,
        }

    n_txs = sum(len(g["transcripts"]) for g in ref.values())
    print(f"    {len(ref):,} genes with CDS, {n_txs:,} reference transcripts",
          flush=True)
    return ref, gene_types


# Sample CDS parsing is done inline in main() via streaming (memory efficiency).
# With 6.3M proteins, loading all CDS structures at once takes >8 GB.


# ---------------------------------------------------------------------------
# CDS junction comparison
# ---------------------------------------------------------------------------

def compare_cds_junctions(q_juncs, r_juncs):
    """Compare query vs reference CDS junctions.

    Returns 'exact', 'subset', 'super', 'partial', 'nomatch'.
    """
    if not q_juncs and not r_juncs:
        return "exact"
    if not q_juncs or not r_juncs:
        return "nomatch"
    qs, rs = set(q_juncs), set(r_juncs)
    if qs == rs:
        return "exact"
    if qs.issubset(rs):
        return "subset"
    if qs.issuperset(rs):
        return "super"
    if qs & rs:
        return "partial"
    return "nomatch"


def compute_nhang(q_cds, r_cds, strand):
    """Compute N-terminal overhang (pr_nhang) following LRP2 logic.

    Find the first common CDS splice site from the 5' coding end, then measure
    the overhang at that exon boundary. Positive = protein extends beyond ref.
    """
    if strand == "+":
        # Scan left→right: match on exon END (donor site)
        r_ends = {iv[1]: iv[0] for iv in r_cds}
        for iv in q_cds:
            if iv[1] in r_ends:
                return r_ends[iv[1]] - iv[0]
    else:
        # Scan right→left: match on exon START (acceptor site on − strand)
        r_starts = {iv[0]: iv[1] for iv in r_cds}
        for iv in reversed(q_cds):
            if iv[0] in r_starts:
                return iv[1] - r_starts[iv[0]]
    return None


# ---------------------------------------------------------------------------
# Per-protein comparison
# ---------------------------------------------------------------------------

def _tss_within_exons(tss, strand, merged):
    """LRP2 get_5utr_mono_exon_status: TSS inside an exon, or protruding < 10 nt."""
    first_base = tss if strand == "+" else tss - 1
    if point_in_intervals(first_base, merged):
        return True
    if strand == "+":
        dists = [s - tss for s, _ in merged if s > tss]
    else:
        dists = [tss - e for _, e in merged if e < tss]
    return bool(dists) and min(dists) < 10


def utr_category(prot, ref_gene):
    """Port of LRP2 2_classify_5utr_status.py → 'subset' | 'unique' | 'na'.

    'subset' means the read's 5' end is contained in a known transcript structure, so a
    downstream start is an N-terminal truncation; 'unique' means a novel 5' end/5'UTR.
    """
    exons, cds, strand = prot["exons"], prot["cds"], prot["strand"]
    if not exons:
        return "na"
    if strand == "+":
        tss, first = exons[0][0], cds[0][0]
        k = next((i for i, (s, e) in enumerate(exons) if s <= first < e), None)
        if k is None:
            return "na"
        utr_juncs = [(exons[i][1], exons[i + 1][0]) for i in range(k)]
    else:
        tss, first = exons[-1][1], cds[-1][1] - 1
        k = next((i for i, (s, e) in enumerate(exons) if s <= first < e), None)
        if k is None:
            return "na"
        utr_juncs = [(exons[i][1], exons[i + 1][0]) for i in range(k, len(exons) - 1)]

    if not utr_juncs:   # monoexonic 5'UTR
        return ("subset" if _tss_within_exons(tss, strand, ref_gene["merged_exons"])
                else "unique")

    n = len(utr_juncs)
    for rtx in ref_gene["transcripts"].values():
        j = rtx["ejunc_idx"].get(utr_juncs[0])
        if j is None or rtx["ejunc"][j:j + n] != utr_juncs:
            continue
        if strand == "+":
            gc_5end = rtx["exons"][j][0]
            protruding = (tss + 9) < gc_5end
        else:
            gc_5end = rtx["exons"][j + n][1]
            protruding = (tss - 9) > gc_5end
        if not protruding:
            return "subset"
    return "unique"


def _cds_offset(pos, ivs, strand):
    """CDS-space offset of genomic base `pos` from the CDS start, or None."""
    off = 0
    if strand == "+":
        for s, e in ivs:
            if s <= pos < e:
                return off + (pos - s)
            off += e - s
    else:
        for s, e in reversed(ivs):
            if s <= pos < e:
                return off + (e - 1 - pos)
            off += e - s
    return None


def nterm_frame_status(prot, ref_gene):
    """Is the query start an in-frame position inside some reference CDS of the gene?

    'in_frame' | 'out_of_frame' (inside a CDS, wrong frame) | 'outside_ref_cds'.
    Only an in-frame start can be an N-terminal truncation of a known protein.
    """
    strand = prot["strand"]
    first = prot["cds"][0][0] if strand == "+" else prot["cds"][-1][1] - 1
    status = "outside_ref_cds"
    for rtx in ref_gene["transcripts"].values():
        off = _cds_offset(first, rtx["cds"], strand)
        if off is None:
            continue
        if off % 3 == 0:
            return "in_frame"
        status = "out_of_frame"
    return status


CAT_RANK = {
    "full-splice_match": 5,
    "incomplete-splice_match": 4,
    "novel_in_catalog": 3,
    "novel_not_in_catalog": 2,
    "genic": 1,
    "": 0,
}


def classify_cds_vs_ref(prot, ref_gene):
    """Compare one protein's CDS against all reference CDS in its gene.

    Returns a dict of raw metrics used by the classification rules.
    """
    strand = prot["strand"]
    q_juncs = prot["junc"]
    q5, q3 = prot["cds5"], prot["cds3"]

    if strand != ref_gene["strand"]:
        return {"pr_splice_cat": "antisense",
                "pr_splice_subcat": "multi-exon" if q_juncs else "mono-exon",
                "pr_nterm_diff": "NA", "pr_cterm_diff": "NA",
                "pr_nterm_gene_diff": "NA", "pr_cterm_gene_diff": "NA",
                "pr_nhang": 0, "utr_cat": "na", "nterm_frame": "na",
                "best_ref_tx": "NA"}

    best_cat = ""
    best_tx = None
    best_nd = best_cd = None
    best_score = -1e18
    best_nhang = None

    for tid, rtx in ref_gene["transcripts"].items():
        r_juncs = rtx["junc"]
        r5, r3 = rtx["cds5"], rtx["cds3"]

        match = compare_cds_junctions(q_juncs, r_juncs)

        # N-term / C-term diff (positive = protein shorter on that end)
        if strand == "+":
            nd = q5 - r5        # >0 = truncated
            cd = r3 - q3        # >0 = protein shorter at 3'
        else:
            nd = r5 - q5        # >0 = truncated
            cd = q3 - r3        # >0 = protein shorter at 3'

        if match == "exact":
            cat = "full-splice_match"
        elif match == "subset":
            cat = "incomplete-splice_match"
        elif match in ("partial", "super"):
            cat = ""  # resolved below via donor/acceptor pool
        else:
            cat = ""

        score = CAT_RANK.get(cat, 0) * 1e9 - (abs(nd) + abs(cd))
        if score > best_score:
            best_cat = cat
            best_tx = tid
            best_nd = nd
            best_cd = cd
            best_score = score
            best_nhang = compute_nhang(prot["cds"], rtx["cds"], strand)

    # If no FSM/ISM, check NIC/NNC from donor/acceptor pools
    if best_cat not in ("full-splice_match", "incomplete-splice_match"):
        if q_juncs:
            all_known = all(
                d in ref_gene["all_donors"] and a in ref_gene["all_acceptors"]
                for d, a in q_juncs
            )
            best_cat = "novel_in_catalog" if all_known else "novel_not_in_catalog"
        else:
            # Mono-exon CDS with no exact mono-exon reference: LRP2 calls these
            # orphan_monoexon regardless of end coordinates.
            best_cat = "incomplete-splice_match" if best_tx is not None else "genic"

    # Gene-level diffs: closest CDS start / stop across all ref transcripts
    cds5s = ref_gene["all_cds5"]
    cds3s = ref_gene["all_cds3"]

    if cds5s:
        closest_5 = min(cds5s, key=lambda x: abs(q5 - x))
        ngd = (q5 - closest_5) if strand == "+" else (closest_5 - q5)
    else:
        ngd = None

    if cds3s:
        closest_3 = min(cds3s, key=lambda x: abs(q3 - x))
        cgd = (closest_3 - q3) if strand == "+" else (q3 - closest_3)
    else:
        cgd = None

    # nhang fallback: use nterm_diff if splice-based nhang unavailable
    if best_nhang is None and best_nd is not None:
        best_nhang = -best_nd

    # utr_cat / nterm_frame: only needed when nterm doesn't match any ref start
    if best_nd is not None and best_nd != 0 and ngd is not None and ngd != 0:
        utr_cat = utr_category(prot, ref_gene)
        nterm_frame = nterm_frame_status(prot, ref_gene)
    else:
        utr_cat = "na"
        nterm_frame = "na"

    subcat = "mono-exon" if not q_juncs else "multi-exon"

    return {
        "pr_splice_cat": best_cat,
        "pr_splice_subcat": subcat,
        "pr_nterm_diff": best_nd if best_nd is not None else "NA",
        "pr_cterm_diff": best_cd if best_cd is not None else "NA",
        "pr_nterm_gene_diff": ngd if ngd is not None else "NA",
        "pr_cterm_gene_diff": cgd if cgd is not None else "NA",
        "pr_nhang": best_nhang if best_nhang is not None else 0,
        "utr_cat": utr_cat,
        "nterm_frame": nterm_frame,
        "best_ref_tx": best_tx if best_tx else "NA",
    }


# ---------------------------------------------------------------------------
# Classification rules — ported from LRP2 protein_classification.py
# ---------------------------------------------------------------------------
# Map: pFSM→FPM  pISM→IPM  pNIC→NPC  pNNC→NPE

def _ntrunc(m):
    """IPM gate: 5' end within a known structure (LRP2 utr_cat) AND start in frame."""
    return m["utr_cat"] == "subset" and m["nterm_frame"] == "in_frame"


def _classify_fsm(m):
    """CDS-level full-splice_match (LRP2 classify_protein_splice_fsm)."""
    if m["pr_splice_cat"] != "full-splice_match" or m["pr_splice_subcat"] == "mono-exon":
        return ""
    nd, cd = m["pr_nterm_diff"], m["pr_cterm_diff"]
    ngd, cgd = m["pr_nterm_gene_diff"], m["pr_cterm_gene_diff"]
    if nd == 0 and cd == 0:
        return "FPM,known_nterm_known_splice_known_cterm"
    if ngd == 0 and cgd == 0:
        return "NPC,combo_nterm_cterm"
    if nd == 0:
        return "NPE,known_nterm_known_splice_novel_cterm"
    if cd == 0:
        if m["pr_nhang"] > 0 or not _ntrunc(m):
            return "NPE,novel_nterm_known_splice_known_cterm"
        return "IPM,ntrunc"
    # both ends differ
    if ngd == 0:
        return "NPE,known_nterm_known_splice_novel_cterm"
    if _ntrunc(m):
        return "IPM,ntrunc"
    if cgd == 0:
        return "NPE,novel_nterm_known_splice_known_cterm"
    return "NPE,novel_nterm_known_splice_novel_cterm"


def _classify_ism(m):
    """CDS-level incomplete-splice_match (LRP2 classify_protein_splice_ism)."""
    if (m["pr_splice_cat"] != "incomplete-splice_match"
            or m["pr_splice_subcat"] == "mono-exon"):
        return ""
    nd, cd = m["pr_nterm_diff"], m["pr_cterm_diff"]
    ngd, cgd = m["pr_nterm_gene_diff"], m["pr_cterm_gene_diff"]
    if nd == 0 and cd != 0:
        if cgd == 0:
            return "NPC,combo_nterm_cterm"
        return "NPE,known_nterm_known_splice_novel_cterm"
    if nd == 0 and cd == 0:
        return "NPC,known_nterm_combo_splice_known_cterm"
    if cd == 0:
        if ngd == 0:
            return "NPC,combo_nterm_cterm"
        if m["pr_nhang"] > 0 or not _ntrunc(m):
            return "NPE,novel_nterm_known_splice_known_cterm"
        return "IPM,ntrunc"
    # both ends differ
    if ngd == 0 and cgd == 0:
        return "NPC,combo_nterm_cterm"
    if ngd == 0:
        return "NPE,known_nterm_known_splice_novel_cterm"
    if _ntrunc(m):
        return "IPM,ntrunc"
    if cgd == 0:
        return "NPE,novel_nterm_known_splice_known_cterm"
    return "NPE,novel_nterm_known_splice_novel_cterm"


def _classify_nic(m):
    """CDS-level novel_in_catalog (LRP2 classify_protein_splice_nic)."""
    if m["pr_splice_cat"] != "novel_in_catalog" or m["pr_splice_subcat"] == "mono-exon":
        return ""
    ngd, cgd = m["pr_nterm_gene_diff"], m["pr_cterm_gene_diff"]
    if ngd == 0 and cgd == 0:
        return "NPC,known_nterm_combo_splice_known_cterm"
    if ngd == 0:
        return "NPE,known_nterm_combo_splice_novel_cterm"
    if _ntrunc(m):
        return "IPM,ntrunc"
    if cgd == 0:
        return "NPE,novel_nterm_combo_splice_known_cterm"
    return "NPE,novel_nterm_combo_splice_novel_cterm"


def _classify_nnc(m):
    """CDS-level novel_not_in_catalog (LRP2 classify_protein_splice_nnc)."""
    if m["pr_splice_cat"] != "novel_not_in_catalog":
        return ""
    ngd, cgd = m["pr_nterm_gene_diff"], m["pr_cterm_gene_diff"]
    if ngd == 0 and cgd == 0:
        return "NPE,known_nterm_novel_splice_known_cterm"
    if ngd == 0:
        return "NPE,known_nterm_novel_splice_novel_cterm"
    if _ntrunc(m):
        return "IPM,ntrunc"
    if cgd == 0:
        return "NPE,novel_nterm_novel_splice_known_cterm"
    return "NPE,novel_nterm_novel_splice_novel_cterm"


def _classify_monoexon(m):
    """Mono-exon CDS (LRP2 classify_protein_splice_monoexon)."""
    if m["pr_splice_subcat"] != "mono-exon":
        return ""
    if (m["pr_splice_cat"] == "full-splice_match"
            and m["pr_nterm_diff"] == 0 and m["pr_cterm_diff"] == 0):
        return "FPM,mono-exon"
    if m["pr_splice_cat"] == "intergenic":
        return "intergenic,mono-exon"
    return "orphan_monoexon,mono-exon"


def _classify_misc(m):
    """Intergenic, genic, antisense, fusion."""
    if m["pr_splice_cat"] in ("intergenic", "genic", "antisense", "fusion"):
        return f'{m["pr_splice_cat"]},{m["pr_splice_subcat"]}'
    return ""


def assign_category(metrics):
    """Apply all classification rules, return (base_cat, subtype)."""
    # misc first so antisense mono-exon proteins are not called orphan_monoexon
    for fn in (_classify_misc, _classify_fsm, _classify_ism, _classify_nic,
               _classify_nnc, _classify_monoexon):
        result = fn(metrics)
        if result:
            parts = result.split(",", 1)
            return parts[0], (parts[1] if len(parts) > 1 else "")
    return "unclassified", ""


# Simplified category name
SIMPLE = {"FPM": "FPM", "IPM": "IPM", "NPC": "NPC", "NPE": "NPE",
          "intergenic": "other", "genic": "other", "antisense": "other",
          "fusion": "other", "unclassified": "other", "orphan_monoexon": "other"}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gtf", required=True,
                    help="isoforms.gtf from p13 (sample CDS GTF)")
    ap.add_argument("--ref-gtf", required=True,
                    help="GENCODE reference GTF (may be gzipped)")
    ap.add_argument("--collapsed", required=True,
                    help="collapsed_proteins.tsv.gz from p12")
    ap.add_argument("--out-dir", required=True,
                    help="Output directory")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ---- Load reference (moderate: ~22K genes) ----
    ref_genes, gene_types = parse_reference_gtf(args.ref_gtf)

    # ---- Load collapsed protein metadata as compact tuples ----
    # Avoids 6.3M dicts — tuples use ~50% less memory.
    print("  loading collapsed proteins ...", flush=True)
    prot_meta = {}   # pid → (gene_id, gene_name, n_reads, category, aa_len)
    with gzip.open(args.collapsed, "rt") as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        I = {c: i for i, c in enumerate(hdr)}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            pid = f[I["protein_id"]]
            prot_meta[pid] = (
                f[I["gene_id"]], f[I["gene_name"]],
                int(f[I["n_reads"]]), f[I["category"]], f[I["aa_len"]],
            )
    print(f"    {len(prot_meta):,} proteins in collapsed table", flush=True)

    # ---- Stream GTF → classify → write (one protein at a time) ----
    # This replaces the old load-all-into-memory approach that OOM-killed at 16G.
    # Only the current protein's CDS intervals are held; results written immediately.
    print("  streaming classification from GTF ...", flush=True)

    cols = ["protein_id", "gene_id", "gene_name", "n_reads", "tx_category",
            "aa_len", "pr_splice_cat", "pr_nterm_diff", "pr_cterm_diff",
            "pr_nterm_gene_diff", "pr_cterm_gene_diff", "pr_nhang", "utr_cat",
            "best_ref_tx", "protein_classification", "protein_subtype", "category",
            "nterm_frame", "gene_type"]

    out_path = os.path.join(args.out_dir, "protein_categories.tsv")

    cat_stats = Counter()       # simple category counts
    detail_stats = Counter()    # full classification counts
    read_stats = Counter()      # read-weighted simple category counts
    n_no_ref = 0
    n_classified = 0

    # State for streaming: accumulate CDS intervals per protein
    cur_pid = None
    cur_cds = []        # [(start, end), ...]
    cur_exons = []      # read exon blocks, for the LRP2 5'UTR test
    cur_strand = None

    with open(out_path, "w") as fh_out:
        fh_out.write("\t".join(cols) + "\n")

        def flush_protein():
            """Classify the current protein and write one output row."""
            nonlocal n_classified, n_no_ref
            if cur_pid is None or not cur_cds:
                return
            if cur_pid not in prot_meta:
                return

            gene_id, gene_name, n_reads, category, aa_len = prot_meta[cur_pid]

            # Build CDS structure (same logic as the old parse_sample_gtf)
            ivs = sorted(cur_cds)
            juncs = [(ivs[i][1], ivs[i + 1][0]) for i in range(len(ivs) - 1)]
            c5 = ivs[0][0] if cur_strand == "+" else ivs[-1][1]
            c3 = ivs[-1][1] if cur_strand == "+" else ivs[0][0]
            prot = {"strand": cur_strand, "cds": ivs, "junc": juncs,
                    "cds5": c5, "cds3": c3, "exons": sorted(cur_exons)}

            if gene_id not in ref_genes:
                cat, subtype = "no_reference_cds", ""
                metrics = {}
                n_no_ref += 1
            else:
                metrics = classify_cds_vs_ref(prot, ref_genes[gene_id])
                cat, subtype = assign_category(metrics)

            simple = SIMPLE.get(cat, "other")
            cat_stats[simple] += 1
            detail_stats[f"{cat},{subtype}" if subtype else cat] += 1
            read_stats[simple] += n_reads
            n_classified += 1

            vals = [
                cur_pid, gene_id, gene_name, str(n_reads), category, str(aa_len),
                str(metrics.get("pr_splice_cat", "NA")),
                str(metrics.get("pr_nterm_diff", "NA")),
                str(metrics.get("pr_cterm_diff", "NA")),
                str(metrics.get("pr_nterm_gene_diff", "NA")),
                str(metrics.get("pr_cterm_gene_diff", "NA")),
                str(metrics.get("pr_nhang", "NA")),
                str(metrics.get("utr_cat", "NA")),
                str(metrics.get("best_ref_tx", "NA")),
                cat, subtype, simple,
                str(metrics.get("nterm_frame", "NA")),
                gene_types.get(gene_id, "NA"),
            ]
            fh_out.write("\t".join(vals) + "\n")

            if n_classified % 500_000 == 0:
                print(f"    {n_classified:,} classified ...", flush=True)

        # Stream through sample GTF (CDS lines are grouped by protein_id)
        with open(args.gtf, "r") as fh_in:
            for line in fh_in:
                if line[0] == "#":
                    continue
                f = line.split("\t")
                if len(f) < 9 or f[2] not in ("CDS", "exon"):
                    continue
                attrs = parse_gtf_attrs(f[8])
                pid = attrs.get("transcript_id", "")

                if pid != cur_pid:
                    flush_protein()
                    cur_pid = pid
                    cur_cds = []
                    cur_exons = []
                    cur_strand = f[6]

                iv = (int(f[3]) - 1, int(f[4]))
                if f[2] == "CDS":
                    cur_cds.append(iv)
                else:
                    cur_exons.append(iv)

        flush_protein()  # last protein

    # ---- Summary ----
    n_skip = len(prot_meta) - n_classified

    print(f"\n=== p14 SQANTI-Protein classification summary ===")
    print(f"  proteins classified     {n_classified:,}")
    if n_skip:
        print(f"  skipped (no GTF entry)  {n_skip:,}")
    if n_no_ref:
        print(f"  no reference CDS        {n_no_ref:,}")

    print(f"\n  protein category distribution:")
    for cat in ["FPM", "IPM", "NPC", "NPE", "other"]:
        cnt = cat_stats.get(cat, 0)
        print(f"    {cat:>5s}: {cnt:>10,} ({100 * cnt / max(n_classified, 1):5.1f}%)")

    print(f"\n  detailed classification:")
    for cls, cnt in detail_stats.most_common():
        print(f"    {cls:>50s}: {cnt:>10,} ({100 * cnt / max(n_classified, 1):5.1f}%)")

    total_reads = sum(read_stats.values())
    print(f"\n  read-weighted category distribution ({total_reads:,} total reads):")
    for cat in ["FPM", "IPM", "NPC", "NPE", "other"]:
        cnt = read_stats.get(cat, 0)
        print(f"    {cat:>5s}: {cnt:>10,} ({100 * cnt / max(total_reads, 1):5.1f}%)")

    print(f"\n  output: {out_path}")
    print("  done.", flush=True)


if __name__ == "__main__":
    sys.exit(main())
