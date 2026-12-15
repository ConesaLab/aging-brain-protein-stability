#!/usr/bin/env python3
"""
Build a CDS GTF from collapsed per-read proteins.

For each unique protein (from p12), maps the representative read's ORF from oriented-read
space to genomic coordinates and emits a proper GTF with transcript, exon, and CDS features.
Also extracts the representative CDS DNA sequence from the .TD2.cds FASTA files.

Coordinate mapping uses indel_gpos (genomic positions of indels from the chain table) to
reconstruct gapless alignment segments, avoiding the complex oriented-read strand handling.
The ORF positions are un-oriented to forward-read space, then mapped through segments.

See p02_read_chains.py for the coordinate conventions:
  - segments: gapless runs where genome and read advance 1:1
  - indels: insertions add read bases (+n), deletions add genome bases (-n)
  - junctions (N in CIGAR): genome skips the intron, read is continuous
  - forward read space: read position 0 = leftmost aligned base on genome
  - oriented read space: 5'→3' of transcript (= forward for +, reverse for -)
"""
import argparse
import gzip
import os
import sys
from collections import Counter


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def parse_chain_key(s):
    """chain_key → list of (intron_start, intron_end) in genomic order."""
    if not s:
        return []
    # "chr1:100-200,300-400" → take everything after the first ':'
    _, spans = s.split(":", 1)
    introns = []
    for tok in spans.split(","):
        a, b = tok.split("-")
        introns.append((int(a), int(b)))
    return introns


def parse_indel_gpos(s):
    """indel_gpos → list of (genomic_pos, signed_size) in genomic left-to-right order."""
    if not s:
        return []
    out = []
    for tok in s.split(","):
        p, d = tok.split(":")
        out.append((int(p), int(d)))
    return out


# ---------------------------------------------------------------------------
# Segment reconstruction and coordinate mapping
# ---------------------------------------------------------------------------

def build_segments(aln_start, aln_end, chain_key, indel_gpos_str):
    """Reconstruct gapless alignment segments from chain table data.

    Uses genomic positions of indels (indel_gpos) so this works identically for
    both strands — genomic coordinates are strand-independent.

    Returns (segments, total_read_len) where segments is a list of
    (gen_start, gen_end, forward_read_start), sorted by gen_start.
    Each segment represents a run where genome and read advance together 1:1.
    """
    introns = parse_chain_key(chain_key)

    # Derive exon blocks in genomic order (0-based half-open)
    exon_blocks = []
    prev = aln_start
    for istart, iend in introns:
        exon_blocks.append((prev, istart))
        prev = iend
    exon_blocks.append((prev, aln_end))

    # Parse indels by genomic position
    indels = parse_indel_gpos(indel_gpos_str)
    indels.sort(key=lambda x: x[0])

    segments = []
    fwd_rpos = 0   # running forward-read position
    indel_idx = 0

    for gen_start, gen_end in exon_blocks:
        gpos = gen_start

        # Process indels within this exon
        while indel_idx < len(indels) and indels[indel_idx][0] < gen_end:
            igpos, isize = indels[indel_idx]
            if igpos < gpos:
                # Indel before current position (shouldn't happen if sorted correctly)
                indel_idx += 1
                continue

            # Gapless segment before this indel
            seg_len = igpos - gpos
            if seg_len > 0:
                segments.append((gpos, gpos + seg_len, fwd_rpos))
                fwd_rpos += seg_len
                gpos += seg_len

            if isize > 0:    # insertion: extra read bases, no genome advance
                fwd_rpos += isize
            else:            # deletion: extra genome bases, no read advance
                gpos += abs(isize)

            indel_idx += 1

        # Gapless segment after last indel in this exon
        seg_len = gen_end - gpos
        if seg_len > 0:
            segments.append((gpos, gpos + seg_len, fwd_rpos))
            fwd_rpos += seg_len

        # At the junction: genome jumps to next exon, read is continuous

    return segments, fwd_rpos


def forward_to_genomic(rpos, segments):
    """Map a forward-read position (0-based) to a genomic position.

    Returns -1 if the position falls inside an insertion (no genome base) or
    outside the alignment.
    """
    lo, hi = 0, len(segments) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        gs, ge, qs = segments[mid]
        seg_len = ge - gs
        if rpos < qs:
            hi = mid - 1
        elif rpos >= qs + seg_len:
            lo = mid + 1
        else:
            return gs + (rpos - qs)
    return -1


def unorient_pos(oriented_pos_1based, qlen, minus):
    """Convert a 1-based oriented-read position to a 0-based forward-read position."""
    p = oriented_pos_1based - 1   # to 0-based
    if minus:
        return qlen - 1 - p
    return p


def map_orf_to_genomic(orf_start, orf_end, strand, aln_len, segments):
    """Map ORF positions from oriented-read space to genomic coordinates.

    orf_start, orf_end: 1-based inclusive in oriented-read space (from TD2).
    Returns (cds_gen_left, cds_gen_right) in 0-based inclusive genomic coordinates,
    where left < right regardless of strand. Returns (None, None) on failure.
    """
    minus = (strand == "-")
    fwd_s = unorient_pos(orf_start, aln_len, minus)
    fwd_e = unorient_pos(orf_end, aln_len, minus)

    # For - strand, fwd_s > fwd_e after un-orientation; swap so left < right
    if fwd_s > fwd_e:
        fwd_s, fwd_e = fwd_e, fwd_s

    gen_s = forward_to_genomic(fwd_s, segments)
    gen_e = forward_to_genomic(fwd_e, segments)

    if gen_s < 0 or gen_e < 0:
        return None, None

    return min(gen_s, gen_e), max(gen_s, gen_e)


# ---------------------------------------------------------------------------
# GTF writing
# ---------------------------------------------------------------------------

def cds_phase(cds_intervals, strand):
    """Compute GTF phase (frame) for each CDS interval.

    cds_intervals: list of (start, end) in 0-based half-open, in genomic order.
    strand: '+' or '-'.

    Phase = number of bases to skip at the start of this CDS piece to reach
    the first base of the next complete codon.

    For + strand: process left-to-right (coding direction).
    For - strand: process right-to-left (coding direction).
    """
    # Order CDS intervals in coding direction
    if strand == "-":
        ordered = list(reversed(cds_intervals))
    else:
        ordered = list(cds_intervals)

    phases = []
    cumulative = 0
    for start, end in ordered:
        phase = (3 - (cumulative % 3)) % 3
        phases.append(phase)
        cumulative += end - start

    # Reverse back to genomic order for - strand
    if strand == "-":
        phases.reverse()

    return phases


def write_gtf_entry(fh, chrom, feature, start_1based, end_1based, strand,
                    frame, gene_id, transcript_id, extra_attrs=""):
    """Write one GTF line. Coordinates are 1-based inclusive."""
    attrs = f'gene_id "{gene_id}"; transcript_id "{transcript_id}";'
    if extra_attrs:
        attrs += " " + extra_attrs
    fh.write(f"{chrom}\tper_read\t{feature}\t{start_1based}\t{end_1based}\t"
             f".\t{strand}\t{frame}\t{attrs}\n")


# ---------------------------------------------------------------------------
# CDS FASTA extraction
# ---------------------------------------------------------------------------

def extract_cds_sequences(cds_dir, samples, read_ids):
    """Extract CDS DNA sequences for specific reads from .TD2.cds files.

    Returns dict of read_id → cds_sequence.
    """
    needed = set(read_ids)
    seqs = {}
    for sample in samples:
        if not needed:
            break
        cds_path = os.path.join(cds_dir, sample,
                                f"{sample}.oriented.fasta.TD2.cds")
        if not os.path.exists(cds_path):
            continue
        cur_id = None
        cur_seq = []
        with open(cds_path, "r") as fh:
            for line in fh:
                if line[0] == ">":
                    if cur_id is not None and cur_id in needed:
                        seqs[cur_id] = "".join(cur_seq)
                        needed.discard(cur_id)
                    head = line[1:].rstrip("\n")
                    # Extract read_id from header (same format as .TD2.pep)
                    orf_id = head.split(None, 1)[0]
                    # Read id is everything before the last .pN
                    parts = head.split()
                    # The coordinate part at the end has the read_id
                    for part in parts:
                        if ":" in part and "-" in part and "(" in part:
                            cur_id = part.rsplit(":", 1)[0]
                            break
                    else:
                        cur_id = orf_id.rsplit(".", 1)[0]
                    cur_seq = []
                else:
                    cur_seq.append(line.strip())
        if cur_id is not None and cur_id in needed:
            seqs[cur_id] = "".join(cur_seq)
            needed.discard(cur_id)
    return seqs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collapsed", required=True,
                    help="collapsed_proteins.tsv.gz from p12")
    ap.add_argument("--cds-dir", required=True,
                    help="Directory with {sample}/*.TD2.cds files")
    ap.add_argument("--samples", nargs="+", required=True,
                    help="Sample names")
    ap.add_argument("--out-dir", required=True,
                    help="Output directory")
    ap.add_argument("--genepred-bin", default="",
                    help="Path to gtfToGenePred binary for validation")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ---- Stream collapsed proteins: map coordinates and write GTF ----
    # Streaming approach avoids loading 6.3M dicts into memory.
    # Collect only (rep_read_id → protein_id, sample) for CDS extraction pass.
    gtf_path = os.path.join(args.out_dir, "isoforms.gtf")
    orfs_path = os.path.join(args.out_dir, "mapped_orfs.tsv")

    n_ok = n_fail = n_total = 0
    n_plus = n_minus = n_mono = 0
    len_diffs = []
    stats = Counter()
    rep_reads = {}   # read_id → protein_id  (for CDS DNA extraction)

    print(f"  streaming collapsed proteins → {gtf_path}", flush=True)

    with gzip.open(args.collapsed, "rt") as fh_in, \
         open(gtf_path, "w") as gtf, \
         open(orfs_path, "w") as orf_out:

        hdr = fh_in.readline().rstrip("\n").split("\t")
        I = {c: i for i, c in enumerate(hdr)}
        orf_out.write("isoform_id\tORF_start\tORF_end\torf_quality\n")

        for line in fh_in:
            f = line.rstrip("\n").split("\t")
            n_total += 1

            pid = f[I["protein_id"]]
            gene_id = f[I["gene_id"]]
            chrom = f[I["chrom"]]
            strand = f[I["strand"]]
            aln_start = int(f[I["aln_start"]])
            aln_end = int(f[I["aln_end"]])
            chain_key = f[I["chain_key"]]
            indel_gpos = f[I["indel_gpos"]]
            orf_start = int(f[I["orf_start"]])
            orf_end = int(f[I["orf_end"]])
            orf_type = f[I["orf_type"]]
            aa_len = int(f[I["aa_len"]])

            # Collect representative reads for CDS extraction
            rep_reads[f[I["representative_read_id"]]] = pid

            # Reconstruct gapless segments (also computes read-space aln_len)
            segments, aln_len = build_segments(aln_start, aln_end, chain_key,
                                               indel_gpos)
            if not segments or aln_len <= 0:
                stats["skip_no_segments"] += 1
                n_fail += 1
                continue

            # Map ORF to genomic
            cds_left, cds_right = map_orf_to_genomic(
                orf_start, orf_end, strand, aln_len, segments)

            if cds_left is None:
                stats["skip_unmapped_orf"] += 1
                n_fail += 1
                continue

            # Derive exon blocks
            introns = parse_chain_key(chain_key)
            exon_blocks = []
            prev = aln_start
            for istart, iend in introns:
                exon_blocks.append((prev, istart))
                prev = iend
            exon_blocks.append((prev, aln_end))

            if len(introns) == 0:
                n_mono += 1
            elif strand == "+":
                n_plus += 1
            else:
                n_minus += 1

            # Intersect CDS with exon blocks → per-exon CDS intervals
            # CDS: [cds_left, cds_right] inclusive → [cds_left, cds_right+1) half-open
            cds_intervals = []
            for ex_s, ex_e in exon_blocks:
                ov_s = max(cds_left, ex_s)
                ov_e = min(cds_right + 1, ex_e)
                if ov_s < ov_e:
                    cds_intervals.append((ov_s, ov_e))

            if not cds_intervals:
                stats["skip_no_cds_exon_overlap"] += 1
                n_fail += 1
                continue

            # Length check: sum of CDS intervals should be close to aa_len*3 + 3 (stop)
            cds_total_len = sum(e - s for s, e in cds_intervals)
            # The CDS length in read space is orf_end - orf_start + 1 (1-based inclusive)
            read_cds_len = orf_end - orf_start + 1
            # In genomic space, indels shift the length. The difference should be small.
            expected_nt = aa_len * 3 + (3 if orf_type == "complete" else 0)
            # Track for summary
            len_diffs.append(abs(cds_total_len - read_cds_len))

            # Compute CDS phases
            phases = cds_phase(cds_intervals, strand)

            # ---- Write GTF ----
            tx_start = aln_start + 1   # 1-based
            tx_end = aln_end           # GTF end is inclusive

            # Transcript line
            write_gtf_entry(gtf, chrom, "transcript", tx_start, tx_end, strand,
                            ".", gene_id, pid)

            # Exon lines
            for ex_s, ex_e in exon_blocks:
                write_gtf_entry(gtf, chrom, "exon", ex_s + 1, ex_e, strand,
                                ".", gene_id, pid)

            # CDS lines
            for (cds_s, cds_e), phase in zip(cds_intervals, phases):
                write_gtf_entry(gtf, chrom, "CDS", cds_s + 1, cds_e, strand,
                                str(phase), gene_id, pid)

            # ---- Write mapped_orfs entry ----
            orf_out.write(f"{pid}\t{cds_left + 1}\t{cds_right + 1}\tClear Best ORF\n")

            n_ok += 1

    print(f"  {n_total:,} proteins streamed", flush=True)

    # ---- Extract representative CDS DNA sequences ----
    cds_fa_path = os.path.join(args.out_dir, "representative_cds.fasta")
    print(f"  extracting CDS DNA sequences → {cds_fa_path}", flush=True)

    cds_seqs = extract_cds_sequences(args.cds_dir, args.samples, list(rep_reads.keys()))

    with open(cds_fa_path, "w") as fh:
        for read_id, protein_id in sorted(rep_reads.items(), key=lambda x: x[1]):
            seq = cds_seqs.get(read_id, "")
            if seq:
                fh.write(f">{protein_id}\n")
                for i in range(0, len(seq), 60):
                    fh.write(seq[i:i+60] + "\n")

    n_cds_found = sum(1 for r in rep_reads if r in cds_seqs)

    # ---- Validation with gtfToGenePred ----
    if args.genepred_bin and os.path.isfile(args.genepred_bin):
        import subprocess
        gp_path = os.path.join(args.out_dir, "isoforms.genePred")
        print(f"  validating GTF with gtfToGenePred ...", flush=True)
        result = subprocess.run(
            [args.genepred_bin, gtf_path, gp_path],
            capture_output=True, text=True)
        if result.returncode == 0:
            n_gp = sum(1 for _ in open(gp_path))
            print(f"    OK: {n_gp:,} genePred entries", flush=True)
        else:
            print(f"    FAILED: {result.stderr[:500]}", file=sys.stderr, flush=True)

    # ---- Summary ----
    print(f"\n=== p13 CDS GTF summary ===")
    print(f"  proteins mapped        {n_ok:,}")
    print(f"  proteins failed        {n_fail:,}")
    if stats:
        for reason, cnt in stats.most_common():
            print(f"    {reason}: {cnt:,}")
    print(f"  multi-exon (+ strand)  {n_plus:,}")
    print(f"  multi-exon (- strand)  {n_minus:,}")
    print(f"  mono-exon              {n_mono:,}")
    if len_diffs:
        len_diffs.sort()
        n = len(len_diffs)
        print(f"  CDS len diff (genomic vs read-space):")
        print(f"    median={len_diffs[n//2]}, mean={sum(len_diffs)/n:.1f}, "
              f"max={len_diffs[-1]}, zero={sum(1 for d in len_diffs if d == 0):,}")
    print(f"  CDS DNA sequences found  {n_cds_found:,} / {len(rep_reads):,}")
    print(f"\n  output: {args.out_dir}")
    print("  done.", flush=True)


if __name__ == "__main__":
    sys.exit(main())
