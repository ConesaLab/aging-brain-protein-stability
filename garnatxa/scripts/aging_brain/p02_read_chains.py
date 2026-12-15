#!/usr/bin/env python3
"""
Per-read junction chains, structural classification on the chain alone, and a
strand-oriented FASTA for the per-read CDS step.

Classification is deliberately end-free. See the header of p01_ref_index.py for why:
requiring reference-matched ends on single reads would import the read-length/age confound
straight into the label.

Categories (multi-exon reads):
  FSM_chain  the read's full junction chain is exactly some transcript's full chain.
             THIS IS THE POSITIVE CLASS. No end-matching requirement.
  ISM_chain  the chain is a contiguous sub-chain of some transcript's chain. On reads this
             is mostly 5' truncation, i.e. a technical artifact, not a distinct isoform --
             which is exactly why it must not be pooled with FSM.
  NIC        every junction is annotated, but no transcript carries this combination; or a
             junction is novel while both its donor and acceptor are annotated sites.
  NNC        at least one junction uses a donor or acceptor that is not annotated.
Mono-exon reads get `mono_exon`: a read with no junctions carries no chain evidence at all,
so it cannot be placed on the same scale and is kept separate rather than called FSM.

Three things are computed here rather than in p04, because they need the alignment and
doing them here means p04 is a pure join on read_id:
  * junction positions in READ coordinates -- p04's PTC rule needs the last junction.
  * the read coordinate of the reference start and stop codon of the matched transcript,
    which is what p04 compares TD2's ORF against to detect a frameshift.
  * retained introns: an annotated intron lying entirely inside one read block, i.e. the
    read simply reads through it. Two counts are written (fix 2026-09-23):
      n_retained_intron  the burden measure. For a read matched to reference transcripts
                         (FSM_chain, ISM_chain, NIC with candidate transcripts) only the
                         introns of that transcript (ref_tx) are tested; otherwise every
                         annotated intron of the gene. Before the fix every read was tested
                         against all introns of the gene, so an FSM read was flagged
                         whenever ANOTHER isoform spliced an intron inside one of its exons
                         (42% of all RI calls). An FSM read now has 0 by construction.
      n_ri_any_isoform   the pre-fix gene-wide count, kept as the CLASSIFIER feature. It is
                         computed identically for every read, whereas n_retained_intron
                         depends on the chain match -- the label of the FSM-vs-NNC
                         classifier -- and would leak it (RI > 0 => not FSM).
    ri_cds_bases is the total length of retained ref_tx introns inside the ref_tx CDS span,
    so p04 can take them out of the read-space CDS length before its frame test.

Read coordinates are given in the ORIENTED sequence -- the same sequence written to the
FASTA and handed to TD2 -- so p04 can compare TD2 ORF offsets against them directly.

Strand: these are raw CCS aligned with `minimap2 -ub`, so neither the read's orientation nor
the alignment strand gives the transcript strand. minimap2's ts:A: tag does, but the
mapping from (ts, alignment strand) to genomic transcript strand is a convention that is
easy to get backwards and silently produces reverse-complemented ORFs. So it is not
assumed: reads whose chain matches an unambiguous-strand transcript have a KNOWN strand,
and those are used to measure both candidate conventions and adopt whichever agrees. The
agreement rate is printed, and a rate near 50% would mean the tag is uninformative.
"""
import argparse
import gzip
import pickle
import sys
import time
from bisect import bisect_left
from collections import Counter

import pysam

MIN_RETAINED_INTRON = 25   # ignore tiny annotated introns; indel noise looks like these
RETAIN_MARGIN = 10         # read must cover this much either side to call a read-through
CALIB_TARGET = 20_000      # known-strand reads to collect before fixing the ts convention

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(s):
    return s.translate(COMP)[::-1]


def parse_alignment(rec):
    """Exon blocks, ungapped segments and junctions from the CIGAR.

    Coordinates are relative to query_alignment_start, so they index into
    query_alignment_sequence (soft-clipped bases excluded).

    Two different structures come out of the same walk because they answer different
    questions and must not be conflated:

      blocks    split at N only. A deletion is not an exon boundary, so D stays inside a
                block. This is the read's exon structure, used for retained introns.
      segments  split at N, I and D -- runs where genome and read advance together, so the
                correspondence is exactly 1:1. Genomic->read mapping MUST use these. Using
                blocks instead assumes a block is gap-free, and every position downstream of
                an indel comes out shifted by the net indel length. These are HiFi reads at
                ~1 indel per kb, so that silently misplaces the start codon in roughly a
                quarter of reads, which then reads out as a spurious frameshift.

    Also returns each indel as (read_offset, signed_length): +n for an insertion, -n for a
    deletion. Positions matter, not just counts: p04 has to ask whether a frame shift falls
    INSIDE a particular ORF, and a whole-read indel count cannot answer that. An indel
    downstream of the stop codon is harmless; the same indel one codon into the CDS
    truncates the protein.

    `indel_gpos` carries the GENOMIC position of each indel, in the same order as `indels`.
    Read offsets are not comparable between molecules, so recurrence -- asking whether the
    same disruption appears in independent reads -- needs the genomic coordinate. p07 uses
    these as the known-technical event class.

    Returns (blocks, segments, junctions, indels, indel_gpos, qlen).
    """
    blocks, segments, junctions, indels, indel_gpos = [], [], [], [], []
    rpos = rec.reference_start
    qpos = 0
    blk_gstart, blk_qstart = rpos, qpos

    for op, ln in rec.cigartuples:
        if op in (0, 7, 8):        # M / = / X -- genome and read advance together
            segments.append((rpos, rpos + ln, qpos))
            rpos += ln
            qpos += ln
        elif op == 1:              # I -- read only
            indels.append((qpos, ln))
            indel_gpos.append(rpos)
            qpos += ln
        elif op == 2:              # D -- genome only
            indels.append((qpos, -ln))
            indel_gpos.append(rpos)
            rpos += ln
        elif op == 3:              # N -- exon boundary
            blocks.append((blk_gstart, rpos, blk_qstart))
            junctions.append((rpos, rpos + ln, qpos))
            rpos += ln
            blk_gstart, blk_qstart = rpos, qpos
        # 4 (S) and 5 (H) are outside query_alignment_sequence: no coordinate advance.
    blocks.append((blk_gstart, rpos, blk_qstart))
    return blocks, segments, junctions, indels, indel_gpos, qpos


def genomic_to_read(pos, segments):
    """Genomic coordinate -> aligned-read offset, exactly.

    Returns -1 if the read does not cover the position, which includes the case where the
    position falls inside a deletion -- there is genuinely no read base there, and inventing
    the nearest one would fabricate the very coordinate the caller is trying to check.
    """
    lo, hi = 0, len(segments) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        gs, ge, qs = segments[mid]
        if pos < gs:
            hi = mid - 1
        elif pos >= ge:
            lo = mid + 1
        else:
            return qs + (pos - gs)
    return -1


def orient_pos(p, qlen, minus):
    """A base offset in forward coordinates -> the same base in oriented coordinates."""
    if p < 0:
        return -1
    return (qlen - 1 - p) if minus else p


def orient_boundary(p, qlen, minus):
    """A junction BOUNDARY (between bases) flips differently from a base position."""
    return (qlen - p) if minus else p


class Classifier:
    def __init__(self, idx):
        self.idx = idx
        self.chain2tx = idx["chain2tx"]
        self.jxn2tx = idx["jxn2tx"]
        self.known_jxn = idx["known_jxn"]
        self.donors = idx["donors"]
        self.acceptors = idx["acceptors"]
        self.tx_chain = idx["tx_chain"]
        self.tx_gene = idx["tx_gene"]
        self.tx_strand = idx["tx_strand"]
        self.tx_cds = idx["tx_cds"]
        self.gene_bins = idx["gene_bins"]
        self.gene_span = idx["gene_span"]
        self.bin_size = idx["bin_size"]

    def chain_match(self, chrom, chain):
        """(category, matching transcript list) using coordinates only -- no strand needed."""
        key = chrom + ":" + ",".join(f"{s}-{e}" for s, e in chain)
        tis = self.chain2tx.get(key)
        if tis:
            return "FSM_chain", tis

        # A contiguous sub-chain must have every one of its junctions in the transcript, so
        # intersecting the per-junction transcript lists bounds the candidates tightly.
        per_jxn = []
        for s, e in chain:
            t = self.jxn2tx.get((chrom, s, e))
            if t is None:
                return None, None          # a novel junction: caller resolves NIC vs NNC
            per_jxn.append(t)
        per_jxn.sort(key=len)
        cand = set(per_jxn[0])
        for other in per_jxn[1:]:
            cand &= set(other)
            if not cand:
                break

        n = len(chain)
        ism = [ti for ti in cand
               if any(self.tx_chain[ti][k:k + n] == chain
                      for k in range(len(self.tx_chain[ti]) - n + 1))]
        if ism:
            return "ISM_chain", ism
        return "NIC", sorted(cand) if cand else None

    def novel_split(self, chrom, chain, strand):
        """NIC vs NNC for a chain containing at least one unannotated junction."""
        for s, e in chain:
            if (chrom, s, e) in self.known_jxn:
                continue
            if strand == "+":
                d, a = (chrom, s, "+"), (chrom, e, "+")
            else:
                d, a = (chrom, e, "-"), (chrom, s, "-")
            if d not in self.donors or a not in self.acceptors:
                return "NNC"
        return "NIC"

    def best_tx(self, tis):
        """Representative transcript: prefer one with an annotated CDS, then longest CDS."""
        with_cds = [ti for ti in tis if ti in self.tx_cds]
        if not with_cds:
            return tis[0]
        return max(with_cds, key=lambda ti: sum(e - s for s, e in self.tx_cds[ti]))

    def locus(self, chrom, start, end, strand):
        """Assign a gene by span overlap. Returns (gene_id, locus_class, n_overlapping).

        strand=None means "any strand", used to recover an orientation for reads that have
        no chain match and no ts tag (in practice, mono-exon reads).
        """
        hits = set()
        for b in range(start // self.bin_size, end // self.bin_size + 1):
            hits.update(self.gene_bins.get((chrom, b), ()))
        same, anti = [], []
        for g in hits:
            gc, gstr, gs, ge = self.gene_span[g]
            ov = min(end, ge) - max(start, gs)
            if ov <= 0:
                continue
            (same if (strand is None or gstr == strand) else anti).append((ov, g))
        if same:
            return max(same)[1], "genic", len(same)
        if anti:
            return max(anti)[1], "antisense", len(anti)
        return None, "intergenic", 0


def retained_in_blocks(blocks, introns, starts):
    """Introns (sorted, with their start list) lying inside one read block with margin.

    Bisect limits each block to the introns that could start inside it, so the per-read
    cost stays small even for genes with hundreds of introns.
    """
    hits = []
    if not introns:
        return hits
    for gs, ge, _ in blocks:
        if ge - gs < MIN_RETAINED_INTRON + 2 * RETAIN_MARGIN:
            continue
        lo = bisect_left(starts, gs + RETAIN_MARGIN)
        hi_bound = ge - RETAIN_MARGIN
        for k in range(lo, len(introns)):
            i_s, i_e = introns[k]
            if i_s > hi_bound:
                break
            if i_e <= hi_bound:
                hits.append((i_s, i_e))
    return hits


def calibrate_strand(bam_path, clf, target):
    """Fix the (ts tag, alignment strand) -> genomic transcript strand convention.

    Uses reads whose chain matches transcripts of a single known strand as ground truth,
    and scores both candidate conventions against it.
    """
    agree_xor = agree_plain = n = 0
    with pysam.AlignmentFile(bam_path, "rb") as bam:
        for rec in bam.fetch(until_eof=True):
            if rec.flag & 2308 or not rec.has_tag("ts"):
                continue
            _, _, junctions, _, _, _ = parse_alignment(rec)
            if not junctions:
                continue
            chain = tuple((s, e) for s, e, _ in junctions)
            cat, tis = clf.chain_match(rec.reference_name, chain)
            if cat != "FSM_chain":
                continue
            strands = {clf.tx_strand[ti] for ti in tis}
            if len(strands) != 1:
                continue
            truth = strands.pop()
            ts = rec.get_tag("ts")
            # Convention A: ts is relative to the read, so flip it when the read aligned
            # reverse. Convention B: ts already refers to the genome.
            a = "+" if ((ts == "+") != rec.is_reverse) else "-"
            b = ts
            agree_xor += (a == truth)
            agree_plain += (b == truth)
            n += 1
            if n >= target:
                break
    if n == 0:
        return "xor", 0.0, 0
    fx, fp = agree_xor / n, agree_plain / n
    return ("xor", fx, n) if fx >= fp else ("plain", fp, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True)
    ap.add_argument("--bam", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--no-fasta", action="store_true",
                    help="skip the oriented FASTA (only p03/TD2 needs it)")
    args = ap.parse_args()

    t0 = time.time()
    with open(args.index, "rb") as fh:
        idx = pickle.load(fh)
    clf = Classifier(idx)
    gene_introns = idx["gene_introns"]
    gene_name = idx["gene_name"]
    tx_ids, tx_cds, tx_strand = idx["tx_ids"], idx["tx_cds"], idx["tx_strand"]
    tx_stop = idx["tx_stop"]
    print(f"[{args.sample}] index loaded [{time.time()-t0:.0f}s]", flush=True)

    conv, agree, n_cal = calibrate_strand(args.bam, clf, CALIB_TARGET)
    print(f"[{args.sample}] strand convention '{conv}' agrees with chain-derived truth on "
          f"{agree*100:.2f}% of {n_cal:,} known-strand reads", flush=True)
    if agree < 0.90:
        print(f"[{args.sample}] WARNING: ts tag is weakly informative ({agree*100:.1f}%); "
              f"orientation of unmatched reads is unreliable", file=sys.stderr, flush=True)

    chain_path = f"{args.outdir}/{args.sample}.chains.tsv.gz"
    fasta_path = f"{args.outdir}/{args.sample}.oriented.fasta"
    cols = ["read_id", "chrom", "strand", "strand_src", "aln_start", "aln_end", "aln_len",
            "n_blocks", "n_jxn", "category", "gene_id", "gene_name", "locus_class",
            "n_genes", "ref_tx", "n_retained_intron", "jxn_readpos",
            "ref_cds_start_readpos", "ref_cds_end_readpos", "ref_cds_len",
            "n_ins", "n_del", "indel_bases", "indel_readpos",
            # Genomic-coordinate keys for p07's recurrence check. Everything above is in
            # READ space, which is not comparable between molecules; recurrence needs
            # coordinates that mean the same thing in every read.
            "chain_key", "ri_introns", "indel_gpos",
            # 2026-09-23 retained-intron fix (see module docstring). Appended so every
            # column above keeps its position.
            "n_ri_any_isoform", "ri_cds_bases"]

    cats = Counter()
    n_reads = n_written = 0
    strand_src_counts = Counter()
    intron_cache, intron_starts = {}, {}
    tx_intron_cache = {}
    n_cds_mapped = n_frame_clean = 0
    indel_events = aligned_bases = 0

    if args.no_fasta:
        fasta_path = "/dev/null"
    with gzip.open(chain_path, "wt") as out, open(fasta_path, "w") as fa, \
            pysam.AlignmentFile(args.bam, "rb") as bam:
        out.write("\t".join(cols) + "\n")
        for rec in bam.fetch(until_eof=True):
            if rec.flag & 2308:
                continue
            seq = rec.query_alignment_sequence
            if not seq:
                continue
            n_reads += 1
            chrom = rec.reference_name
            blocks, segments, junctions, indels, indel_gpos, qlen = parse_alignment(rec)
            chain = tuple((s, e) for s, e, _ in junctions)

            # --- strand, preferring chain evidence over the ts tag --------------------
            ts = rec.get_tag("ts") if rec.has_tag("ts") else None
            if ts is None:
                ts_strand = None
            elif conv == "xor":
                ts_strand = "+" if ((ts == "+") != rec.is_reverse) else "-"
            else:
                ts_strand = ts

            cat, tis = (None, None)
            if chain:
                cat, tis = clf.chain_match(chrom, chain)

            aln_start, aln_end = rec.reference_start, rec.reference_end

            strand, strand_src = None, "none"
            if tis:
                strands = {tx_strand[ti] for ti in tis}
                if len(strands) == 1:
                    strand, strand_src = strands.pop(), "chain"
            if strand is None and ts_strand is not None:
                strand, strand_src = ts_strand, "ts"
            if strand is None:
                # minimap2 emits ts: only for spliced alignments, so mono-exon reads arrive
                # here with no orientation evidence of their own -- about a fifth of all
                # reads. Getting this wrong hands TD2 a reverse-complemented sequence and it
                # finds an ORF in the wrong frame, so falling back to an arbitrary '+' would
                # quietly corrupt the CDS call for that whole fifth. The overlapping gene's
                # strand is weaker evidence than a junction but far better than a coin flip.
                g_any, _, _ = clf.locus(chrom, aln_start, aln_end, None)
                if g_any is not None:
                    strand, strand_src = clf.gene_span[g_any][1], "locus"
                else:
                    strand, strand_src = "+", "default"   # intergenic mono-exon: arbitrary
            strand_src_counts[strand_src] += 1

            if not chain:
                cat = "mono_exon"
            elif cat is None:
                cat = clf.novel_split(chrom, chain, strand)

            # --- gene assignment ------------------------------------------------------
            ref_tx, gid = "", None
            if tis:
                ti = clf.best_tx(tis)
                ref_tx = tx_ids[ti]
                gid = clf.tx_gene[ti]
                locus_class, n_genes = "genic", 1
            else:
                gid, locus_class, n_genes = clf.locus(chrom, aln_start, aln_end, strand)

            # --- retained introns -----------------------------------------------------
            # Scanning every intron of the gene against every block is ~300 comparisons per
            # read, which at 1.2M reads dominates the runtime. The gene's introns are sorted
            # once and cached, then bisect limits each block to the introns that could
            # possibly start inside it.
            # Collected, not just counted: p07 keys recurrence on WHICH intron is retained,
            # since a retained intron is only evidence of a real event if independent reads
            # retain the SAME one.
            ri_any = []
            if gid is not None:
                introns = intron_cache.get(gid)
                if introns is None:
                    raw = gene_introns.get(gid)
                    introns = sorted(iv for iv in raw if iv[1] - iv[0] >= MIN_RETAINED_INTRON) if raw else []
                    intron_cache[gid] = introns
                    intron_starts[gid] = [iv[0] for iv in introns]
                ri_any = retained_in_blocks(blocks, introns, intron_starts[gid])
            if tis:
                # Retention relative to the transcript the read matches: only ITS introns.
                # For FSM this is empty by construction; for ISM/NIC it catches the read
                # running through an intron of the matched transcript.
                ti_ri = clf.best_tx(tis)
                tx_introns = tx_intron_cache.get(ti_ri)
                if tx_introns is None:
                    tx_introns = sorted(iv for iv in clf.tx_chain[ti_ri]
                                        if iv[1] - iv[0] >= MIN_RETAINED_INTRON)
                    tx_intron_cache[ti_ri] = tx_introns
                ri_list = retained_in_blocks(blocks, tx_introns,
                                             [iv[0] for iv in tx_introns])
            else:
                ri_list = ri_any
            n_ri = len(ri_list)

            # --- coordinates in the ORIENTED sequence handed to TD2 -------------------
            minus = (strand == "-")
            jpos = [orient_boundary(q, qlen, minus) for _, _, q in junctions]
            if minus:
                jpos.reverse()

            # Per-read indel load. Carried because it is the direct technical competitor to
            # every internal aberrance feature: an indel inside the CDS shifts the frame and
            # TD2 then terminates the ORF early, which is indistinguishable from a genuine
            # PTC unless the indel is known about. p04 uses these to separate the two, and
            # p05 checks the per-sample indel rate for the same confounding behaviour read
            # length has already shown four times.
            n_ins = sum(1 for _, d in indels if d > 0)
            n_del = len(indels) - n_ins
            indel_bases = sum(abs(d) for _, d in indels)
            # Oriented so the positions index the same sequence TD2 is given. An insertion
            # occupies read bases, so its position flips like a base; the ordering reverses
            # with the sequence.
            if minus:
                ind_or = [(qlen - q - (d if d > 0 else 0), d) for q, d in indels][::-1]
            else:
                ind_or = indels
            indel_str = ",".join(f"{q}:{d:+d}" for q, d in ind_or)
            # Genomic keys, deliberately NOT oriented: a genomic coordinate means the same
            # thing regardless of which strand the read was sequenced from, which is the
            # whole point of using it to match events across independent molecules.
            chain_key = f"{chrom}:" + ",".join(f"{s}-{e}" for s, e in chain) if chain else ""
            ri_str = ",".join(f"{s}-{e}" for s, e in ri_list)
            indel_gpos_str = ",".join(f"{g}:{d:+d}"
                                      for g, (_, d) in zip(indel_gpos, indels))

            cds_s = cds_e = -1
            ref_cds_len = -1
            ri_cds_bases = 0
            if ref_tx:
                ti = clf.best_tx(tis)
                cds = tx_cds.get(ti)
                if cds:
                    plus = tx_strand[ti] == "+"
                    # The start codon is at the low genomic end on +, the high end on -.
                    g_start = cds[0][0] if plus else cds[-1][1] - 1
                    # GENCODE's CDS blocks stop before the terminator, so the last coding
                    # base is the last sense codon, not the stop. Prefer the stop_codon
                    # feature; fall back to the CDS end for transcripts annotated without
                    # one (3'-incomplete models), where no terminator is known to exist.
                    stop = tx_stop.get(ti)
                    if stop:
                        g_end = stop[-1][1] - 1 if plus else stop[0][0]
                    else:
                        g_end = cds[-1][1] - 1 if plus else cds[0][0]
                    cds_s = orient_pos(genomic_to_read(g_start, segments), qlen, minus)
                    cds_e = orient_pos(genomic_to_read(g_end, segments), qlen, minus)
                    # Annotated CDS length including the terminator. For an FSM read the
                    # read shares the transcript's introns, so the read-space distance
                    # between the two mapped codons should equal this; any difference is
                    # net indel inside the CDS.
                    ref_cds_len = sum(e - s for s, e in cds) + (3 if stop else 0)
                    # Retained ref_tx introns inside the CDS span add their full length to
                    # the read-space distance between the start and stop codons.
                    lo = min([cds[0][0]] + ([stop[0][0]] if stop else []))
                    hi = max([cds[-1][1]] + ([stop[-1][1]] if stop else []))
                    ri_cds_bases = sum(e - s for s, e in ri_list if s >= lo and e <= hi)

            indel_events += n_ins + n_del
            aligned_bases += qlen
            if cds_s >= 0 and cds_e >= 0 and ref_cds_len > 0:
                n_cds_mapped += 1
                if (abs(cds_e - cds_s) + 1 - ref_cds_len) % 3 == 0:
                    n_frame_clean += 1

            cats[cat] += 1
            out.write("\t".join(map(str, [
                rec.query_name, chrom, strand, strand_src, aln_start, aln_end, qlen,
                len(blocks), len(chain), cat,
                gid or "", gene_name.get(gid, "") if gid else "", locus_class, n_genes,
                ref_tx, n_ri, ",".join(map(str, jpos)), cds_s, cds_e, ref_cds_len,
                n_ins, n_del, indel_bases, indel_str,
                chain_key, ri_str, indel_gpos_str,
                len(ri_any), ri_cds_bases,
            ])) + "\n")

            fa.write(f">{rec.query_name}\n{revcomp(seq) if minus else seq}\n")
            n_written += 1

    tot = max(n_reads, 1)
    print(f"""
=== [{args.sample}] junction-chain classification ===
  primary alignments     {n_reads:,}
  written to FASTA       {n_written:,}
  elapsed                {time.time()-t0:.0f}s

  category            reads      pct
  ---------------------------------------""", flush=True)
    for c in ("FSM_chain", "ISM_chain", "NIC", "NNC", "mono_exon"):
        print(f"  {c:<16} {cats.get(c,0):>10,}  {100*cats.get(c,0)/tot:6.2f}%")
    multi = tot - cats.get("mono_exon", 0)
    if multi:
        print(f"\n  FSM_chain as pct of MULTI-EXON reads (the positive class rate): "
              f"{100*cats.get('FSM_chain',0)/multi:.2f}%")
    print(f"  strand source: " + ", ".join(f"{k}={v:,}" for k, v in strand_src_counts.most_common()))

    # The indel load is the technical competitor to every CDS-based feature downstream: an
    # indel inside the CDS breaks the frame, TD2 terminates the ORF early, and the read
    # looks non-productive when nothing is wrong with it. Reported per sample because if
    # this rate tracks age it is a confound of exactly the kind read length has already
    # produced four times, and p05 tests it as one.
    if n_cds_mapped:
        print(f"""
  indel load (the competitor to the internal features)
    indel events per kb aligned    {1000*indel_events/max(aligned_bases,1):.2f}
    reads with reference CDS mapped {n_cds_mapped:,}
    frame preserved across the CDS  {100*n_frame_clean/n_cds_mapped:.2f}%
    frame BROKEN by indels          {100*(1-n_frame_clean/n_cds_mapped):.2f}%  <- these would
      read out as spurious PTCs if the CDS call is made without accounting for them""")
    print(f"\n  -> {chain_path}\n  -> {fasta_path}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
