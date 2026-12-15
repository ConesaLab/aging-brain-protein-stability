#!/usr/bin/env python3
"""
Collapse per-read proteins by identical amino-acid sequence within each gene.

Reads the TD2 protein FASTA (.TD2.pep), joins with chain table (for gene_id, category,
and alignment coordinates) and ORF table (for coordinates and metadata), then groups
reads that encode the same protein in the same gene. For each unique protein a
representative read is chosen (prefer FSM_chain, then highest psauron, then longest
alignment) and its full chain + ORF metadata is stored for downstream CDS GTF
construction (p13).

Outputs:
  collapsed_proteins.tsv.gz  -- one row per unique protein with representative metadata
  collapsed_proteins.fasta   -- protein FASTA keyed by protein_id
  protein_expression.tsv     -- protein × sample count matrix with CPM
  read_to_protein.tsv.gz     -- read_id → protein_id for all input reads
"""
import argparse
import gzip
import hashlib
import os
import re
import sys
from collections import Counter, defaultdict

HDR = re.compile(
    r"ORF type:(?P<type>\S+)\s+\((?P<ostrand>[+-])\),psauron_score=(?P<ps>[\d.]+)\s+"
    r"len:(?P<aa>\d+)\s+(?P<coords>\S+)$"
)

# chain table columns needed for p13 coordinate mapping
CHAIN_COLS = [
    "read_id", "chrom", "strand", "aln_start", "aln_end", "aln_len",
    "n_blocks", "n_jxn", "category", "gene_id", "gene_name",
    "chain_key", "jxn_readpos", "indel_readpos", "indel_gpos",
]


def parse_pep_fasta(path):
    """Parse TD2 .pep FASTA → dict of read_id → aa_sequence (stop codon stripped)."""
    seqs = {}
    cur_id = None
    cur_seq = []
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fh:
        for line in fh:
            if line[0] == ">":
                if cur_id is not None:
                    s = "".join(cur_seq)
                    seqs[cur_id] = s.rstrip("*")
                head = line[1:].rstrip("\n")
                orf_id = head.split(None, 1)[0]
                m = HDR.search(head)
                if m:
                    coords = m.group("coords")
                    read_id = coords.rsplit(":", 1)[0]
                else:
                    read_id = orf_id.rsplit(".", 1)[0]
                cur_id = read_id
                cur_seq = []
            else:
                cur_seq.append(line.strip())
    if cur_id is not None:
        s = "".join(cur_seq)
        seqs[cur_id] = s.rstrip("*")
    return seqs


def load_chain_table(path, needed_cols):
    """Streaming load of chain table → dict of read_id → dict of column values."""
    rows = {}
    with gzip.open(path, "rt") as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        idx = {}
        for c in needed_cols:
            if c in hdr:
                idx[c] = hdr.index(c)
        for line in fh:
            f = line.rstrip("\n").split("\t")
            rid = f[idx["read_id"]]
            rows[rid] = {c: f[idx[c]] for c in needed_cols if c in idx}
    return rows


def load_orfs(path):
    """read_id → dict with orf metadata."""
    orfs = {}
    with gzip.open(path, "rt") as fh:
        fh.readline()
        for line in fh:
            f = line.rstrip("\n").split("\t")
            orfs[f[0]] = {
                "orf_id": f[1], "orf_type": f[2], "psauron": f[3],
                "aa_len": f[4], "orf_start": f[5], "orf_end": f[6],
            }
    return orfs


def rep_sort_key(info):
    """Sort key for picking the representative read: FSM_chain first, then psauron desc,
    then alignment length desc."""
    cat_priority = 0 if info.get("category", "") == "FSM_chain" else 1
    psauron = -float(info.get("psauron", "0"))
    aln_len = -int(info.get("aln_len", "0"))
    return (cat_priority, psauron, aln_len)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chains-dir", required=True,
                    help="Directory with *.chains.tsv.gz files")
    ap.add_argument("--cds-dir", required=True,
                    help="Directory with *.orfs.tsv.gz and {sample}/*.TD2.pep")
    ap.add_argument("--out-dir", required=True,
                    help="Output directory")
    ap.add_argument("--samples", nargs="+", required=True,
                    help="Sample names (e.g. cortex_old_PB392)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ---- Phase 1: load all reads and assign to (gene_id, aa_sequence) groups ----
    # Key: (gene_id, aa_hash) → list of (read_id, sample, info_dict)
    # Also keep aa_sequence separately keyed by aa_hash to avoid storing giant dicts
    aa_by_hash = {}            # md5 → aa_sequence
    groups = defaultdict(list) # (gene_id, md5) → [(read_id, sample, info), ...]

    total_reads = 0
    total_with_protein = 0
    total_no_gene = 0

    for sample in args.samples:
        print(f"  loading {sample} ...", flush=True)

        pep_path = os.path.join(args.cds_dir, sample,
                                f"{sample}.oriented.fasta.TD2.pep")
        chain_path = os.path.join(args.chains_dir, f"{sample}.chains.tsv.gz")
        orf_path = os.path.join(args.cds_dir, f"{sample}.orfs.tsv.gz")

        seqs = parse_pep_fasta(pep_path)
        chains = load_chain_table(chain_path, CHAIN_COLS)
        orfs = load_orfs(orf_path)

        n_sample = len(chains)
        n_prot = 0
        n_nogene = 0

        for read_id, aa_seq in seqs.items():
            chain = chains.get(read_id)
            orf = orfs.get(read_id)
            if chain is None or orf is None:
                continue

            gene_id = chain.get("gene_id", "")
            if not gene_id:
                n_nogene += 1
                continue

            # Hash the aa sequence for grouping (avoids keeping full sequence as dict key)
            h = hashlib.md5(aa_seq.encode()).hexdigest()
            if h not in aa_by_hash:
                aa_by_hash[h] = aa_seq

            # Merge chain + orf metadata
            info = dict(chain)
            info.update(orf)
            groups[(gene_id, h)].append((read_id, sample, info))
            n_prot += 1

        total_reads += n_sample
        total_with_protein += n_prot
        total_no_gene += n_nogene

        # Free memory
        del seqs, chains, orfs
        print(f"    {n_sample:,} reads, {n_prot:,} with protein+gene, "
              f"{n_nogene:,} no gene", flush=True)

    n_unique = len(groups)
    print(f"\n=== collapse summary ===")
    print(f"  total reads (chain table)  {total_reads:,}")
    print(f"  reads with protein+gene    {total_with_protein:,}")
    print(f"  reads without gene_id      {total_no_gene:,}")
    print(f"  unique proteins (gene,seq) {n_unique:,}")
    print(f"  collapse ratio             {n_unique/max(total_with_protein,1):.4f}")

    # ---- Phase 2: assign protein IDs and pick representatives ----
    print("\n  assigning protein IDs and picking representatives ...", flush=True)

    # Sort unique proteins by gene name for stable IDs
    gene_counters = Counter()
    proteins = []  # list of (protein_id, gene_id, gene_name, aa_hash, rep_info, members)

    for (gene_id, aa_hash), members in groups.items():
        # Gene name from the first member
        gene_name = members[0][2].get("gene_name", "")
        gene_counters[gene_name] += 1
        seq_num = gene_counters[gene_name]
        protein_id = f"PROT_{gene_name}_{seq_num}"

        # Pick representative: best by (FSM_chain, psauron desc, aln_len desc)
        best_idx = min(range(len(members)), key=lambda i: rep_sort_key(members[i][2]))
        rep_read, rep_sample, rep_info = members[best_idx]

        proteins.append((protein_id, gene_id, gene_name, aa_hash,
                          rep_read, rep_sample, rep_info, members))

    # ---- Phase 3: write outputs ----
    samples_ordered = list(args.samples)

    # 3a. collapsed_proteins.tsv.gz
    prot_path = os.path.join(args.out_dir, "collapsed_proteins.tsv.gz")
    print(f"  writing {prot_path} ...", flush=True)

    chain_meta_cols = ["chrom", "strand", "aln_start", "aln_end", "n_blocks", "n_jxn",
                       "category", "chain_key", "jxn_readpos", "indel_readpos", "indel_gpos"]
    orf_meta_cols = ["orf_type", "psauron", "aa_len", "orf_start", "orf_end"]

    with gzip.open(prot_path, "wt") as fh:
        header = (["protein_id", "gene_id", "gene_name", "representative_read_id",
                    "representative_sample", "n_reads"]
                  + [f"n_{s}" for s in samples_ordered]
                  + chain_meta_cols + orf_meta_cols)
        fh.write("\t".join(header) + "\n")

        for (pid, gid, gname, aa_hash, rep_read, rep_sample, rep_info, members) in proteins:
            # Per-sample counts
            sample_counts = Counter(s for _, s, _ in members)
            per_sample = [str(sample_counts.get(s, 0)) for s in samples_ordered]

            row = ([pid, gid, gname, rep_read, rep_sample, str(len(members))]
                   + per_sample
                   + [rep_info.get(c, "") for c in chain_meta_cols]
                   + [rep_info.get(c, "") for c in orf_meta_cols])
            fh.write("\t".join(row) + "\n")

    # 3b. collapsed_proteins.fasta
    fa_path = os.path.join(args.out_dir, "collapsed_proteins.fasta")
    print(f"  writing {fa_path} ...", flush=True)

    with open(fa_path, "w") as fh:
        for (pid, gid, gname, aa_hash, rep_read, rep_sample, rep_info, members) in proteins:
            aa_seq = aa_by_hash[aa_hash]
            fh.write(f">{pid} gene={gname} gene_id={gid} n_reads={len(members)} "
                     f"aa_len={len(aa_seq)} rep_read={rep_read}\n")
            # Wrap at 60 chars
            for i in range(0, len(aa_seq), 60):
                fh.write(aa_seq[i:i+60] + "\n")

    # 3c. protein_expression.tsv (count matrix + CPM)
    expr_path = os.path.join(args.out_dir, "protein_expression.tsv")
    print(f"  writing {expr_path} ...", flush=True)

    # Compute total reads per sample for CPM
    sample_totals = Counter()
    for (_, _, _, _, _, _, _, members) in proteins:
        for _, s, _ in members:
            sample_totals[s] += 1

    with open(expr_path, "w") as fh:
        hdr = ["protein_id", "gene_id", "gene_name"] + samples_ordered
        fh.write("\t".join(hdr) + "\n")
        for (pid, gid, gname, aa_hash, rep_read, rep_sample, rep_info, members) in proteins:
            sample_counts = Counter(s for _, s, _ in members)
            # CPM-normalized (reads per million)
            vals = []
            for s in samples_ordered:
                cnt = sample_counts.get(s, 0)
                total = sample_totals.get(s, 1)
                cpm = cnt / total * 1e6
                vals.append(f"{cpm:.2f}")
            fh.write("\t".join([pid, gid, gname] + vals) + "\n")

    # 3d. read_to_protein.tsv.gz
    r2p_path = os.path.join(args.out_dir, "read_to_protein.tsv.gz")
    print(f"  writing {r2p_path} ...", flush=True)

    with gzip.open(r2p_path, "wt") as fh:
        fh.write("read_id\tprotein_id\tsample\n")
        for (pid, _, _, _, _, _, _, members) in proteins:
            for read_id, sample, _ in members:
                fh.write(f"{read_id}\t{pid}\t{sample}\n")

    # ---- Phase 4: summary stats ----
    reads_per_prot = [len(m) for (_, _, _, _, _, _, _, m) in proteins]
    reads_per_prot.sort()
    n = len(reads_per_prot)
    singletons = sum(1 for x in reads_per_prot if x == 1)

    print(f"\n=== protein statistics ===")
    print(f"  unique proteins        {n:,}")
    print(f"  singletons (1 read)    {singletons:,} ({100*singletons/max(n,1):.1f}%)")
    print(f"  reads per protein      median={reads_per_prot[n//2]}, "
          f"mean={sum(reads_per_prot)/max(n,1):.1f}, "
          f"max={reads_per_prot[-1] if reads_per_prot else 0}")

    # Distribution of reads per protein (histogram buckets)
    buckets = [(1, 1), (2, 5), (6, 10), (11, 50), (51, 100), (101, 500), (501, None)]
    print(f"\n  reads/protein distribution:")
    for lo, hi in buckets:
        if hi is None:
            cnt = sum(1 for x in reads_per_prot if x >= lo)
            label = f"  {lo}+"
        else:
            cnt = sum(1 for x in reads_per_prot if lo <= x <= hi)
            label = f"  {lo}-{hi}"
        print(f"    {label:>10s}: {cnt:>10,} ({100*cnt/max(n,1):5.1f}%)")

    # Per-gene unique protein count distribution
    gene_nprot = Counter()
    for (_, gid, _, _, _, _, _, _) in proteins:
        gene_nprot[gid] += 1
    gvals = sorted(gene_nprot.values())
    gn = len(gvals)
    print(f"\n  genes with proteins    {gn:,}")
    print(f"  proteins per gene      median={gvals[gn//2]}, "
          f"mean={sum(gvals)/max(gn,1):.1f}, max={gvals[-1] if gvals else 0}")

    print(f"\n  output directory: {args.out_dir}")
    print("  done.", flush=True)


if __name__ == "__main__":
    sys.exit(main())
