#!/usr/bin/env python3
"""B2 sample: ~60 AF-set structures + the 10 pilot proteins for the MSA-route benchmark.

Draw (seeded, never by reads):
  - 20 gene pairs: 7 IPM, 7 NPE, 6 NPC. Genes are drawn at random among genes that
    carry an FPM and a structure of that category; distinct genes across all pairs.
    Within a gene, the novel structure is random; its FPM partner is the novel's
    ref_struct_id when that is an AF-set FPM of the same gene, else a random FPM.
  - 20 singles: 4 random per category_cds (FPM, IPM, NPE, NPC, other) from the rest.
  - The 10 pilot proteins (stock-AF3 MSAs and folds already exist for them).
Length cap: aa_len <= 1500 (keeps B2 GPU time small; production has no cap).

Writes into --out_dir:
  sample.tsv       struct_id, role, pair_id, gene, category, aa_len, len_bin, read_bin
  queries.fasta    all 70 sequences
  json_J/<id>.json plain AF3 input JSONs (seed 1) for the stock jackhmmer arm
"""

import argparse
import csv
import json
import random
from pathlib import Path

PAIRS = {"IPM": 7, "NPE": 7, "NPC": 6}
SINGLES_PER_CAT = 4
CATS = ["FPM", "IPM", "NPE", "NPC", "other"]
MAX_AA = 1500
SEED = 20261005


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


def af3_json(name, seq):
    return {"name": name, "modelSeeds": [1], "dialect": "alphafold3", "version": 1,
            "sequences": [{"protein": {"id": ["A"], "sequence": seq}}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures_tsv", required=True)
    ap.add_argument("--structures_fasta", required=True)
    ap.add_argument("--pilot_inputs", required=True, help="dir with the 10 pilot input JSONs")
    ap.add_argument("--out_dir", required=True, type=Path)
    args = ap.parse_args()
    rng = random.Random(SEED)

    seqs = read_fasta(args.structures_fasta)
    rows = {}
    with open(args.structures_tsv) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["in_af_set"] == "True":
                rows[r["struct_id"]] = r
    assert len(rows) == len(seqs) == 113090, (len(rows), len(seqs))
    assert set(rows) == set(seqs)

    def cat(r):
        c = r["category_cds"]
        return c if c in ("FPM", "IPM", "NPE", "NPC") else "other"

    ok = {k: r for k, r in rows.items() if int(r["aa_len"]) <= MAX_AA}
    by_gene = {}
    for k, r in ok.items():
        by_gene.setdefault(r["gene_id"], {}).setdefault(cat(r), []).append(k)

    picked = []  # (struct_id, role, pair_id)
    used_genes = set()
    for c, n in PAIRS.items():
        genes = sorted(g for g, d in by_gene.items() if "FPM" in d and c in d and g not in used_genes)
        for i, g in enumerate(rng.sample(genes, n)):
            used_genes.add(g)
            novel = rng.choice(sorted(by_gene[g][c]))
            ref = ok[novel]["ref_struct_id"]
            fpm = ref if ref in by_gene[g]["FPM"] else rng.choice(sorted(by_gene[g]["FPM"]))
            pid = "{}_{:02d}".format(c, i + 1)
            picked += [(fpm, "pair_fpm", pid), (novel, "pair_novel", pid)]

    taken = {p[0] for p in picked}
    for c in CATS:
        pool = sorted(k for k, r in ok.items() if cat(r) == c and k not in taken)
        picked += [(k, "single", "") for k in rng.sample(pool, SINGLES_PER_CAT)]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jdir = args.out_dir / "json_J"
    jdir.mkdir(exist_ok=True)
    with open(args.out_dir / "sample.tsv", "w") as st, open(args.out_dir / "queries.fasta", "w") as fa:
        st.write("struct_id\trole\tpair_id\tgene\tcategory\taa_len\tlen_bin\tread_bin\tref_rule\n")
        for k, role, pid in picked:
            r = ok[k]
            rule = ""
            if role == "pair_fpm":
                novel = [p[0] for p in picked if p[2] == pid and p[1] == "pair_novel"][0]
                rule = "ref_struct_id" if ok[novel]["ref_struct_id"] == k else "random_fpm"
            st.write("\t".join([k, role, pid, r["gene_name"], cat(r), r["aa_len"],
                                r["len_bin"], r["read_bin"], rule]) + "\n")
            fa.write(">{}\n{}\n".format(k, seqs[k]))
            json.dump(af3_json(k, seqs[k]), open(jdir / (k + ".json"), "w"))
        for p in sorted(Path(args.pilot_inputs).glob("*.json")):
            d = json.load(open(p))
            name, seq = d["name"], d["sequences"][0]["protein"]["sequence"]
            st.write("\t".join([name, "pilot", "", name.split("_")[1], "unknown",
                                str(len(seq)), "", "", ""]) + "\n")
            fa.write(">{}\n{}\n".format(name, seq))
            json.dump(af3_json(name, seq), open(jdir / (name + ".json"), "w"))

    n = len(picked) + len(list(Path(args.pilot_inputs).glob("*.json")))
    print("Wrote {} queries ({} AF-set) to {}".format(n, len(picked), args.out_dir))
    print("Pair partner rule:", sum(1 for k, role, pid in picked if role == "pair_fpm"
                                    and ok[[p[0] for p in picked if p[2] == pid and p[1] == "pair_novel"][0]]["ref_struct_id"] == k),
          "of", sum(PAIRS.values()), "pairs use ref_struct_id")


if __name__ == "__main__":
    main()
