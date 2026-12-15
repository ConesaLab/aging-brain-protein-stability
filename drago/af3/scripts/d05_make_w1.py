#!/usr/bin/env python3
"""W1 manifest + MSA chunk inputs for the production MSA run.

Fold set = in_af_set & starts_M & has_stop (no-Met dropped 2026-10-07, 3'-partial ORFs
dropped 2026-10-14) = 98,461. Waves (pairing = transcript level, ref_struct_id):
  W1  every fold-set FPM + 1 seeded-random novel (IPM/NPE/NPC) per gene x category,
      drawn among novel structures whose ref_struct_id is a fold-set FPM
  W2  remaining paired novel
  W3  unpaired novel (empty ref_struct_id, or partner FPM not in the fold set) + other
Never selected by reads. n_cand (pool size of the gene x category draw) is kept so the
W1 inclusion probability (1 / n_cand) is available to the classifier.

W1 is shuffled (seeded) and split into 4 MSA chunks of equal size, so every chunk has the
fold-set length mix (chunk 1 doubles as the scaling check). Each chunk is split into
template-search tasks of <= 1,000 structures.

Writes into --out_dir:
  w1_manifest.tsv          struct_id, af3_name, category, gene_id, ref_struct_id, aa_len,
                           len_bin, read_bin, n_cand, chunk, task
  waves.tsv                struct_id, wave for the whole fold set
  c<k>/queries.fasta       chunk sequences
  c<k>/task_<t>.txt        struct_ids of template task t
  summary.txt
"""

import argparse
import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20261014
N_CHUNKS = 4
TASK_SIZE = 1000
NOVEL = ("IPM", "NPE", "NPC")


def af3_name(sid):
    # alphafold3 folding_input.Input.sanitised_name(): output dir + <name>_data.json
    return re.sub(r"[^a-z0-9_\-.]", "", sid.lower().replace(" ", "_"))


def read_fasta(path):
    seqs, name = {}, None
    with open(path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith(">"):
                name = line[1:].split()[0]
                seqs[name] = []
            elif name:
                seqs[name].append(line)
    return {k: "".join(v) for k, v in seqs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures_tsv", required=True)
    ap.add_argument("--structures_fasta", required=True)
    ap.add_argument("--out_dir", required=True, type=Path)
    args = ap.parse_args()
    rng = random.Random(SEED)

    rows = {}
    with open(args.structures_tsv) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["in_af_set"] == "True" and r["starts_M"] == "True" and r["has_stop"] == "True":
                r["cat"] = r["category_cds"] if r["category_cds"] in ("FPM",) + NOVEL else "other"
                rows[r["struct_id"]] = r
    assert len(rows) == 98461, len(rows)
    names = Counter(af3_name(k) for k in rows)
    assert max(names.values()) == 1, "AF3 name collision"

    fpm = {k for k, r in rows.items() if r["cat"] == "FPM"}
    pools = defaultdict(list)
    wave = {}
    for k, r in rows.items():
        if r["cat"] == "FPM":
            wave[k] = "W1"
        elif r["cat"] in NOVEL and r["ref_struct_id"] in fpm:
            pools[(r["gene_id"], r["cat"])].append(k)
            wave[k] = "W2"
        else:
            wave[k] = "W3"
    n_cand = {}
    for key in sorted(pools):
        pool = sorted(pools[key])
        wave[rng.choice(pool)] = "W1"
        for k in pool:
            n_cand[k] = len(pool)

    w1 = sorted(k for k in rows if wave[k] == "W1")
    rng.shuffle(w1)
    chunk_of, task_of = {}, {}
    bounds = [round(i * len(w1) / N_CHUNKS) for i in range(N_CHUNKS + 1)]
    for c in range(N_CHUNKS):
        for i, k in enumerate(w1[bounds[c]:bounds[c + 1]]):
            chunk_of[k], task_of[k] = c + 1, i // TASK_SIZE

    seqs = read_fasta(args.structures_fasta)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "waves.tsv", "w") as f:
        f.write("struct_id\twave\n")
        for k in sorted(rows):
            f.write("{}\t{}\n".format(k, wave[k]))
    cols = ["struct_id", "af3_name", "category", "gene_id", "ref_struct_id", "aa_len",
            "len_bin", "read_bin", "n_cand", "chunk", "task"]
    with open(out / "w1_manifest.tsv", "w") as f:
        f.write("\t".join(cols) + "\n")
        for k in w1:
            r = rows[k]
            f.write("\t".join(map(str, [k, af3_name(k), r["cat"], r["gene_id"], r["ref_struct_id"],
                                        r["aa_len"], r["len_bin"], r["read_bin"], n_cand.get(k, 1),
                                        chunk_of[k], task_of[k]])) + "\n")
    for c in range(1, N_CHUNKS + 1):
        d = out / "c{}".format(c)
        d.mkdir(exist_ok=True)
        ks = [k for k in w1 if chunk_of[k] == c]
        with open(d / "queries.fasta", "w") as f:
            for k in ks:
                assert len(seqs[k]) == int(rows[k]["aa_len"]), k
                f.write(">{}\n{}\n".format(k, seqs[k]))
        for t in sorted({task_of[k] for k in ks}):
            (d / "task_{}.txt".format(t)).write_text(
                "".join(k + "\n" for k in ks if task_of[k] == t))

    tab = Counter((wave[k], rows[k]["cat"]) for k in rows)
    cats = ["FPM", "IPM", "NPE", "NPC", "other"]
    lines = ["Fold set (in_af_set & starts_M & has_stop): {:,}".format(len(rows)),
             "seed {}; W1 pick = 1 random paired novel per gene x category".format(SEED), "",
             "wave\t" + "\t".join(cats) + "\ttotal"]
    for w in ("W1", "W2", "W3"):
        n = [tab[(w, c)] for c in cats]
        lines.append(w + "\t" + "\t".join(map(str, n)) + "\t" + str(sum(n)))
    lines += ["", "W1 genes: {:,}".format(len({rows[k]["gene_id"] for k in w1})),
              "W1 chunks: " + ", ".join("c{} {:,}".format(c, sum(v == c for v in chunk_of.values()))
                                        for c in range(1, N_CHUNKS + 1)),
              "W1 template tasks per chunk: " + ", ".join(
                  str(len({task_of[k] for k in w1 if chunk_of[k] == c})) for c in range(1, N_CHUNKS + 1)),
              "W1 len_bin: " + ", ".join("{} {:,}".format(b, n) for b, n in
                                         sorted(Counter(rows[k]["len_bin"] for k in w1).items()))]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
