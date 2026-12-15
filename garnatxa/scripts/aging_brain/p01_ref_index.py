#!/usr/bin/env python3
"""
Parse GENCODE vM36 once into a pickled index for the per-read pipeline.

The GTF is 1.08 GB and every per-sample array task needs the same structures out of it.
Parsing it 16 times in parallel would cost ~30 CPU-minutes and 16x the peak memory for
identical output, so it is parsed once here and the array tasks unpickle.

What the index has to support, and why each piece exists:

  chain2tx     junction-chain -> transcripts.  This is the positive-class lookup. Keyed on
               the junction chain ALONE, with no requirement on where the transcript ends,
               which is the whole point (see the note on end-matching below).
  jxn2tx       single junction -> transcripts. Used to find ISM candidates cheaply: a read
               whose chain is a contiguous sub-chain of some transcript must have ALL of its
               junctions in that transcript, so intersecting the per-junction transcript sets
               gives a small candidate list to verify.
  known_jxn    every annotated junction, for the NIC/NNC split.
  donors /     every annotated splice donor and acceptor site. A junction absent from
  acceptors    known_jxn but whose two sites are both annotated is a novel COMBINATION of
               known sites (NIC), not a novel site (NNC).
  gene_introns per-gene intron set, for retained-intron detection in p02.
  tx_cds       per-transcript CDS blocks in genomic coordinates, for the frameshift test in
               p04. Blocks, not just start/end, because frame has to be computed across
               splices.
  gene bins    coarse interval index for assigning a locus to reads that match no chain.

Why the chain keys carry no strand: these are raw CCS reads aligned with `minimap2 -ub`,
so the read's own orientation is unknown and the alignment strand is not the transcript
strand. Junction coordinates, on the other hand, are unambiguous. So matching is done on
coordinates and the STRAND IS READ BACK OFF the matched transcript. p02 uses that to fix
the orientation convention empirically rather than assuming one.

A note on the end-matching that is deliberately absent. SQANTI3's positive class is
reference_match: FSM plus both transcript ends within 50 bp of the reference. That is
reasonable for assembled transcripts, whose ends are consensus estimates over many reads.
On single reads it is not: the u03 measurement puts only 39.9-50.7% of reads within 50 bp
at the 5' end, and that fraction tracks read length N50, which tracks age group. Requiring
end-matching on reads would therefore build the age confound into the label itself, where
no downstream covariate can remove it. Junction chains are robust to 5' noise, so the
positive class is defined on the chain and the ends are dropped.
"""
import gzip
import os
import pickle
import sys
import time
from collections import defaultdict

GTF = "/storage/gge/Igor/aging_brain/ref/gencode.vM36.primary_assembly.annotation.gtf"
OUT = "/storage/gge/Igor/per_read/ref/vM36_index.pkl"
BIN = 100_000  # gene-locus bin width, bp


def attr(field, key):
    """Pull one GTF attribute without parsing the whole attribute string.

    GENCODE writes `key "value";`. Called ~4M times, so it avoids split()/regex.
    """
    i = field.find(key + ' "')
    if i < 0:
        return None
    i += len(key) + 2
    j = field.find('"', i)
    return field[i:j]


def main():
    t0 = time.time()
    opener = gzip.open if GTF.endswith(".gz") else open

    tx_index = {}          # transcript_id -> int
    tx_ids, tx_chrom, tx_strand, tx_gene, tx_type = [], [], [], [], []
    tx_exons = defaultdict(list)   # int -> [(start, end), ...]  0-based half-open
    tx_cds = defaultdict(list)
    # GENCODE's CDS feature STOPS BEFORE the stop codon, which is carried as its own
    # feature. Without this the "end of the CDS" is the last sense codon, and anything
    # downstream that expects a terminator there is silently wrong.
    tx_stop = defaultdict(list)
    gene_span = {}         # gene_id -> [chrom, strand, start, end]
    gene_name = {}

    n_lines = 0
    with opener(GTF, "rt") as fh:
        for line in fh:
            if line[0] == "#":
                continue
            n_lines += 1
            f = line.rstrip("\n").split("\t")
            feat = f[2]
            if feat not in ("exon", "CDS", "gene", "stop_codon"):
                continue
            chrom, start, end, strand, a = f[0], int(f[3]) - 1, int(f[4]), f[6], f[8]

            if feat == "gene":
                g = attr(a, "gene_id")
                gene_span[g] = [chrom, strand, start, end]
                gene_name[g] = attr(a, "gene_name") or g
                continue

            t = attr(a, "transcript_id")
            ti = tx_index.get(t)
            if ti is None:
                ti = len(tx_ids)
                tx_index[t] = ti
                tx_ids.append(t)
                tx_chrom.append(chrom)
                tx_strand.append(strand)
                tx_gene.append(attr(a, "gene_id"))
                tx_type.append(attr(a, "transcript_type") or "NA")
            if feat == "exon":
                tx_exons[ti].append((start, end))
            elif feat == "CDS":
                tx_cds[ti].append((start, end))
            else:
                tx_stop[ti].append((start, end))

    n_tx = len(tx_ids)
    print(f"parsed {n_lines:,} feature lines -> {n_tx:,} transcripts, "
          f"{len(gene_span):,} genes  [{time.time()-t0:.0f}s]", flush=True)

    # --- derive junction chains -------------------------------------------------------
    chain2tx = defaultdict(list)
    jxn2tx = defaultdict(list)
    known_jxn = set()
    donors, acceptors = set(), set()
    gene_introns = defaultdict(set)
    tx_chain = [()] * n_tx

    for ti in range(n_tx):
        ex = sorted(tx_exons[ti])
        tx_exons[ti] = ex
        if len(ex) < 2:
            continue
        chrom, strand, gid = tx_chrom[ti], tx_strand[ti], tx_gene[ti]
        chain = tuple((ex[k][1], ex[k + 1][0]) for k in range(len(ex) - 1))
        tx_chain[ti] = chain
        chain2tx[chrom + ":" + ",".join(f"{s}-{e}" for s, e in chain)].append(ti)
        for s, e in chain:
            jxn2tx[(chrom, s, e)].append(ti)
            known_jxn.add((chrom, s, e))
            gene_introns[gid].add((s, e))
            # On the minus strand the downstream end of the intron is the donor.
            if strand == "+":
                donors.add((chrom, s, strand))
                acceptors.add((chrom, e, strand))
            else:
                donors.add((chrom, e, strand))
                acceptors.add((chrom, s, strand))

    # --- coarse gene-locus index ------------------------------------------------------
    gene_bins = defaultdict(list)
    for gid, (chrom, strand, gs, ge) in gene_span.items():
        for b in range(gs // BIN, ge // BIN + 1):
            gene_bins[(chrom, b)].append(gid)

    # CDS blocks only matter for transcripts that have them; drop the empty defaults so the
    # pickle does not carry 90k empty lists.
    cds_out = {ti: sorted(v) for ti, v in tx_cds.items() if v}
    stop_out = {ti: sorted(v) for ti, v in tx_stop.items() if v}

    idx = dict(
        tx_ids=tx_ids, tx_chrom=tx_chrom, tx_strand=tx_strand, tx_gene=tx_gene,
        tx_type=tx_type, tx_chain=tx_chain,
        tx_exons={ti: v for ti, v in tx_exons.items() if len(v) > 0},
        tx_cds=cds_out, tx_stop=stop_out,
        chain2tx=dict(chain2tx), jxn2tx=dict(jxn2tx), known_jxn=known_jxn,
        donors=donors, acceptors=acceptors,
        gene_introns={g: v for g, v in gene_introns.items()},
        gene_span=gene_span, gene_name=gene_name, gene_bins=dict(gene_bins), bin_size=BIN,
    )

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "wb") as fh:
        pickle.dump(idx, fh, protocol=5)

    multi = sum(1 for c in tx_chain if c)
    print(f"""
=== reference index -> {OUT} ===
  transcripts            {n_tx:,}   ({multi:,} multi-exon, {n_tx-multi:,} mono-exon)
  with CDS               {len(cds_out):,}
  distinct chains        {len(chain2tx):,}
  distinct junctions     {len(known_jxn):,}
  donor sites            {len(donors):,}
  acceptor sites         {len(acceptors):,}
  genes                  {len(gene_span):,}
  pickle size            {os.path.getsize(OUT)/1e9:.2f} GB
  elapsed                {time.time()-t0:.0f}s

  Chains are keyed WITHOUT strand and WITHOUT transcript ends. Strand is recovered from the
  matched transcript in p02; ends are deliberately not part of the match.""", flush=True)

    # A chain shared by transcripts on both strands would make strand recovery ambiguous.
    # Expected to be a handful of loci; worth knowing the size before relying on it.
    amb = sum(1 for tis in chain2tx.values() if len({tx_strand[t] for t in tis}) > 1)
    print(f"  chains ambiguous by strand: {amb:,} "
          f"({100*amb/max(len(chain2tx),1):.3f}% — these fall back to the ts: tag in p02)")


if __name__ == "__main__":
    sys.exit(main())
