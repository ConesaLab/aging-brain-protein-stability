#!/usr/bin/env python3
"""
TD2 peptide FASTA -> a per-read ORF table.

TD2 writes one FASTA record per predicted ORF, with everything needed in the header:

  >READ.p2 GENE.READ~~READ.p2  ORF type:complete (+),psauron_score=0.996 len:116 READ:69-416(+)

Every ORF is kept, not just the top-scoring one. TD2 ranks by coding potential, but the
question downstream is not "which ORF is most protein-like" -- it is "what happens to the
ORF this transcript is actually annotated to make". Those differ precisely on the reads
that matter: a read carrying a genuine disruption often scores best on some other reading
frame, and keeping only the winner would silently discard the disrupted call. p04 picks the
ORF anchored at the annotated start codon where one exists, and falls back to the
top-scoring ORF only where it does not.

Coordinates are 1-based inclusive in the coordinates of the sequence TD2 was given, which
is the strand-oriented read from p02, so they line up with that file's *_readpos columns
after converting to 0-based.
"""
import argparse
import gzip
import re
import sys
from collections import Counter

# `type:complete (+),psauron_score=0.996 len:116 READ:69-416(+)`
HDR = re.compile(
    r"ORF type:(?P<type>\S+)\s+\((?P<ostrand>[+-])\),psauron_score=(?P<ps>[\d.]+)\s+"
    r"len:(?P<aa>\d+)\s+(?P<coords>\S+)$"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True)
    ap.add_argument("--pep", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    types = Counter()
    n_orf = 0
    per_read = Counter()

    opener = gzip.open if args.pep.endswith(".gz") else open
    with opener(args.pep, "rt") as fh, gzip.open(args.out, "wt") as out:
        out.write("read_id\torf_id\torf_type\tpsauron\taa_len\torf_start\torf_end\torf_strand\n")
        for line in fh:
            if line[0] != ">":
                continue
            head = line[1:].rstrip("\n")
            orf_id = head.split(None, 1)[0]
            m = HDR.search(head)
            if not m:
                print(f"unparsed header: {head[:120]}", file=sys.stderr)
                continue
            # The read id itself contains '/' but never ':', so the last ':' splits the
            # coordinate suffix off cleanly.
            coords = m.group("coords")
            read_id, span = coords.rsplit(":", 1)
            span = span.split("(")[0]
            start, end = span.split("-")

            n_orf += 1
            per_read[read_id] += 1
            types[m.group("type")] += 1
            out.write(f"{read_id}\t{orf_id}\t{m.group('type')}\t{m.group('ps')}\t"
                      f"{m.group('aa')}\t{start}\t{end}\t{m.group('ostrand')}\n")

    n_reads = len(per_read)
    print(f"""
=== [{args.sample}] per-read ORFs ===
  reads with >=1 ORF     {n_reads:,}
  ORFs total             {n_orf:,}   ({n_orf/max(n_reads,1):.2f} per read)

  ORF type              count      pct""", flush=True)
    for t, k in types.most_common():
        print(f"  {t:<16} {k:>10,}  {100*k/max(n_orf,1):6.2f}%")

    multi = sum(1 for v in per_read.values() if v > 1)
    print(f"\n  reads with >1 ORF: {multi:,} ({100*multi/max(n_reads,1):.2f}%) "
          f"-- all kept; p04 chooses by annotated start codon, not by score")
    # 5prime_partial means TD2 found no start codon before running off the read. On reads
    # that is the signature of 5' truncation, which is the hazard the whole no-collapse
    # design is built around, so its rate is worth seeing per sample.
    p5 = types.get("5prime_partial", 0) + types.get("internal", 0)
    print(f"  ORFs with no start codon (5prime_partial/internal): {p5:,} "
          f"({100*p5/max(n_orf,1):.2f}%)")
    print(f"  -> {args.out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
