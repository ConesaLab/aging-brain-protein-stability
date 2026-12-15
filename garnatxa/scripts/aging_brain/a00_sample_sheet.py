#!/usr/bin/env python3
"""
Build the application-arm sample sheet from cached ENCODE metadata.

The classifier is trained on 16 brain samples; this sheet covers the
gastrocnemius + heart samples it will be applied to (same 4v4 age design).

Reads cached experiment JSONs — run AFTER e00 has fetched them (or after
the metadata dir has been populated by a00_fetch_metadata, see below).

Usage (login node):
  python a00_sample_sheet.py \
    --meta-dir  /storage/gge/Igor/encode4_brain/metadata \
    --fastq-dir /storage/gge/Igor/training_data/encode4_mouse_lr \
    --out       /storage/gge/Igor/per_read_apply/samples.tsv
"""
import argparse
import json
import os
import subprocess
import sys


TISSUES = {"gastrocnemius": "gastro", "heart": "heart"}
AGES = {"2": "young", "18-20": "old"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-dir", required=True)
    ap.add_argument("--fastq-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fetch", action="store_true",
                    help="fetch missing experiment JSONs from ENCODE API")
    args = ap.parse_args()

    have = {f[:-len(".fastq.gz")]
            for f in os.listdir(args.fastq_dir) if f.endswith(".fastq.gz")}

    search = json.load(open(os.path.join(args.meta_dir, "experiments.json")))
    experiments = [
        (e["accession"], e["biosample_ontology"]["term_name"])
        for e in search["@graph"]
        if e.get("biosample_ontology", {}).get("term_name") in TISSUES
    ]
    print(f"{len(experiments)} candidate experiments")

    for acc, _ in experiments:
        path = os.path.join(args.meta_dir, f"{acc}.json")
        if not os.path.exists(path):
            if not args.fetch:
                sys.exit(f"Missing {path} — rerun with --fetch on a login node")
            url = f"https://www.encodeproject.org/experiments/{acc}/?format=json"
            subprocess.run(["curl", "-sSf", url, "-o", path], check=True)
            print(f"  fetched {acc}")

    rows = []
    for acc, tissue_full in sorted(experiments):
        tissue = TISSUES[tissue_full]
        d = json.load(open(os.path.join(args.meta_dir, f"{acc}.json")))
        reps = {r["@id"]: r for r in d.get("replicates", [])}

        for f in d.get("files", []):
            if f.get("file_format") != "fastq":
                continue
            if f.get("output_type") != "reads":
                continue
            encff = f["accession"]
            if encff not in have:
                continue

            rep_ref = f.get("replicate")
            rep = {}
            if isinstance(rep_ref, dict):
                rep = reps.get(rep_ref.get("@id", ""), rep_ref)
            elif isinstance(rep_ref, str):
                rep = reps.get(rep_ref, {})

            lib = rep.get("library", {})
            if isinstance(lib, str):
                lib = {}
            bio = lib.get("biosample", {})
            if isinstance(bio, str):
                bio = {}

            age_str = bio.get("age", "?")
            age_group = AGES.get(age_str)
            if age_group is None:
                continue

            sex = bio.get("sex", "?")
            biosample = bio.get("accession", "?")
            aliases = lib.get("aliases", [])
            lib_alias = aliases[0] if aliases else ""

            pb_num = ""
            for part in lib_alias.replace(":", "_").split("_"):
                if part.startswith("PB") and part[2:].isdigit():
                    pb_num = part
                    break

            sample_id = f"{tissue}_{age_group}_{pb_num}" if pb_num else f"{tissue}_{age_group}_{encff}"
            fastq_path = os.path.join(args.fastq_dir, f"{encff}.fastq.gz")

            rows.append((sample_id, encff, tissue, age_group, sex,
                         biosample, lib_alias, fastq_path))

    rows.sort()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write("sample_id\tencff\ttissue\tage_group\tsex\tbiosample\tlib_alias\tfastq_path\n")
        for r in rows:
            fh.write("\t".join(r) + "\n")

    print(f"\nWrote {len(rows)} samples to {args.out}")
    for r in rows:
        print(f"  {r[0]:<24s} {r[2]:<8s} {r[3]:<6s} {r[4]:<7s} {r[1]}")


if __name__ == "__main__":
    main()
