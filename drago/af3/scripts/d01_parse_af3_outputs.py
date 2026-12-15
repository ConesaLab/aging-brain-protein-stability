#!/usr/bin/env python3
"""Parse AF3 output directories and produce a summary TSV.

AF3 3.0.1 layout (see run_alphafold.py / post_processing.py): for an input
named "PROT_Foo_1" run with --output_dir=outputs/PROT_Foo_1, the top-ranked
prediction is written to

  outputs/PROT_Foo_1/prot_foo_1/prot_foo_1_summary_confidences.json
  outputs/PROT_Foo_1/prot_foo_1/prot_foo_1_confidences.json
  outputs/PROT_Foo_1/prot_foo_1/prot_foo_1_model.cif

(name lowercased/sanitised, prefixed files) plus unprefixed per-sample copies
in seed-*_sample-*/ subdirs, which are ignored here.

Extracts per protein (top-ranked sample):
  - mean_plddt: mean of per-residue pLDDT (from model.cif _ma_qa_metric_local)
  - mean_plddt_atom: mean of per-atom pLDDT (AF3's global pLDDT)
  - disorder_frac: fraction of residues with pLDDT < 50
  - ptm, ranking_score, fraction_disordered, has_clash (summary_confidences.json)
  - n_residues, n_atoms

Optionally writes per-residue pLDDT (comma-separated, 2 dp) to a second TSV.

Written for Python >= 3.6 (system python on Drago login nodes).

Usage:
  python d01_parse_af3_outputs.py outputs/ results/af3_summary.tsv \
      [--per-residue results/af3_per_residue.tsv.gz]
"""

import argparse
import csv
import gzip
import json
import string
import sys
from pathlib import Path

SUMMARY_SUFFIX = "_summary_confidences.json"
DISORDER_CUTOFF = 50.0

FIELDS = [
    "protein_id", "n_residues", "mean_plddt", "mean_plddt_atom",
    "disorder_frac", "ptm", "ranking_score", "fraction_disordered",
    "has_clash", "n_atoms",
]


def sanitise(name):
    """Mirror folding_input.Input.sanitised_name() from AF3."""
    allowed = set(string.ascii_lowercase + string.digits + "_-.")
    return "".join(c for c in name.lower().replace(" ", "_") if c in allowed)


def read_cif_loop(cif_path, category):
    """Return rows of an mmCIF loop as a list of dicts (simple tokens only)."""
    prefix = "_" + category + "."
    columns = []
    rows = []
    in_loop = False
    with open(cif_path) as f:
        for line in f:
            s = line.strip()
            if not in_loop:
                if s.startswith(prefix):
                    columns.append(s[len(prefix):].split()[0])
                    in_loop = True
                continue
            if s.startswith(prefix):
                columns.append(s[len(prefix):].split()[0])
            elif not s or s == "#" or s.startswith("_") or s.startswith("loop_"):
                break
            else:
                rows.append(dict(zip(columns, s.split())))
    return rows


def residue_plddts(cif_path):
    """Per-residue pLDDT for the (single) chain, in sequence order."""
    rows = read_cif_loop(cif_path, "ma_qa_metric_local")
    return [float(r["metric_value"]) for r in rows]


def parse_one(summary_path):
    """Parse one top-level AF3 prediction given its *_summary_confidences.json."""
    job_dir = summary_path.parent
    prefix = summary_path.name[:-len(SUMMARY_SUFFIX)]

    # Recover the original-case ID from our wrapper dir (outputs/PROT_X/prot_x/)
    parent = job_dir.parent.name
    protein_id = parent if sanitise(parent) == job_dir.name else prefix

    with open(summary_path) as f:
        summary = json.load(f)

    result = {
        "protein_id": protein_id,
        "ptm": summary.get("ptm"),
        "ranking_score": summary.get("ranking_score"),
        "fraction_disordered": summary.get("fraction_disordered"),
        "has_clash": summary.get("has_clash"),
    }

    atom_path = job_dir / (prefix + "_confidences.json")
    atoms = []
    if atom_path.exists():
        with open(atom_path) as f:
            atoms = [v for v in json.load(f).get("atom_plddts", []) if v is not None]
    result["n_atoms"] = len(atoms)
    result["mean_plddt_atom"] = sum(atoms) / len(atoms) if atoms else None

    cif_path = job_dir / (prefix + "_model.cif")
    res = residue_plddts(cif_path) if cif_path.exists() else []
    result["n_residues"] = len(res)
    if res:
        result["mean_plddt"] = sum(res) / len(res)
        result["disorder_frac"] = sum(1 for v in res if v < DISORDER_CUTOFF) / len(res)
    else:
        result["mean_plddt"] = None
        result["disorder_frac"] = None

    return result, res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("outputs_dir", type=Path)
    ap.add_argument("output_tsv", type=Path)
    ap.add_argument("--per-residue", type=Path, default=None,
                    help="also write per-residue pLDDT TSV (.gz ok)")
    args = ap.parse_args()

    if not args.outputs_dir.is_dir():
        sys.exit("Error: {} is not a directory".format(args.outputs_dir))

    # Top-level results only: per-sample files in seed-*_sample-*/ are unprefixed
    summaries = sorted(args.outputs_dir.rglob("*" + SUMMARY_SUFFIX))
    if not summaries:
        sys.exit("Error: no *{} files under {}".format(SUMMARY_SUFFIX, args.outputs_dir))

    args.output_tsv.parent.mkdir(parents=True, exist_ok=True)
    per_res_f = None
    if args.per_residue:
        args.per_residue.parent.mkdir(parents=True, exist_ok=True)
        opener = gzip.open if args.per_residue.suffix == ".gz" else open
        per_res_f = opener(str(args.per_residue), "wt")
        per_res_f.write("protein_id\tplddt_per_residue\n")

    n_missing_cif = 0
    with open(str(args.output_tsv), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, delimiter="\t")
        writer.writeheader()
        for summary_path in summaries:
            row, res = parse_one(summary_path)
            if not res:
                n_missing_cif += 1
            if per_res_f is not None:
                per_res_f.write("{}\t{}\n".format(
                    row["protein_id"], ",".join("{:.2f}".format(v) for v in res)))
            for k in FIELDS:
                if isinstance(row.get(k), float):
                    row[k] = "{:.4f}".format(row[k])
            writer.writerow(row)

    if per_res_f is not None:
        per_res_f.close()

    print("Parsed {} predictions -> {}".format(len(summaries), args.output_tsv))
    if n_missing_cif:
        print("Warning: {} predictions had no per-residue pLDDT (missing model.cif)"
              .format(n_missing_cif), file=sys.stderr)


if __name__ == "__main__":
    main()
