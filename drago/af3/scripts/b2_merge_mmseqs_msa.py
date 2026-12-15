#!/usr/bin/env python3
"""Merge per-database MMseqs2 a3m files into AF3 input JSONs (arm M).

Mirrors AF3 3.0.1 `_get_protein_msa_and_templates`: each database's a3m is cropped
to AF3's jackhmmer cap (uniref90 10,000; small_bfd 5,000; mgnify 5,000), then
merged in AF3's order (uniref90, small_bfd, mgnify) with AF3's own deduplication
(`msa.Msa.from_multiple_msas`). The JSON gets unpairedMsa = merged a3m,
pairedMsa = "" and no templates key, so AF3 runs the template search only.

Run inside the AF3 venv (needs alphafold3 importable).
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.environ["AF3_ROOT"], "src"))
from alphafold3.constants import mmcif_names  # noqa: E402
from alphafold3.data import msa  # noqa: E402

DBS = [("uniref90", 10_000), ("small_bfd", 5_000), ("mgnify", 5_000)]  # AF3 merge order


def read_fasta(path):
    seqs, name = {}, None
    for line in open(path):
        line = line.rstrip()
        if line.startswith(">"):
            name = line[1:].split()[0]
            seqs[name] = []
        elif name:
            seqs[name].append(line)
    return {k: "".join(v) for k, v in seqs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)
    ap.add_argument("--a3m_dir", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--depth_tsv", type=Path, help="default: <out_dir>/../M_timing/msa_depth.tsv")
    args = ap.parse_args()

    seqs = read_fasta(args.queries)
    key2id = {}
    for line in open(args.a3m_dir / "queries.lookup"):
        key, name = line.rstrip("\n").split("\t")[:2]
        key2id[key] = name
    assert set(key2id.values()) == set(seqs), "lookup does not match queries.fasta"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    depth_rows = ["struct_id\t" + "\t".join(d for d, _ in DBS) + "\tmerged"]
    for key, sid in sorted(key2id.items(), key=lambda kv: kv[1]):
        query = seqs[sid]
        per_db, depths = [], []
        for db, cap in DBS:
            path = args.a3m_dir / db / (key + ".a3m")
            text = path.read_text().replace("\x00", "") if path.exists() else ""
            if text.strip():
                first = text.split("\n", 2)[1].strip()
                if first != query:
                    raise ValueError("{} {}: first a3m entry is not the query".format(sid, db))
                m = msa.Msa.from_a3m(query_sequence=query,
                                     chain_poly_type=mmcif_names.PROTEIN_CHAIN,
                                     a3m=text, max_depth=cap, deduplicate=False)
            else:
                m = msa.Msa.from_empty(query_sequence=query,
                                       chain_poly_type=mmcif_names.PROTEIN_CHAIN)
            per_db.append(m)
            depths.append(m.depth)
        merged = msa.Msa.from_multiple_msas(msas=per_db, deduplicate=True)
        depth_rows.append("\t".join([sid] + [str(d) for d in depths] + [str(merged.depth)]))
        doc = {"name": sid, "modelSeeds": [1], "dialect": "alphafold3", "version": 2,
               "sequences": [{"protein": {"id": ["A"], "sequence": query,
                                          "unpairedMsa": merged.to_a3m(),
                                          "pairedMsa": ""}}]}
        with open(args.out_dir / (sid + ".json"), "w") as f:
            json.dump(doc, f)

    depth_tsv = args.depth_tsv or args.out_dir.parent / "M_timing" / "msa_depth.tsv"
    depth_tsv.parent.mkdir(exist_ok=True)
    depth_tsv.write_text("\n".join(depth_rows) + "\n")
    print("Wrote {} JSONs to {}".format(len(key2id), args.out_dir))


if __name__ == "__main__":
    main()
