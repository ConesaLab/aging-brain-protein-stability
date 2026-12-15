#!/usr/bin/env python3
"""
One metadata row per sample for the pooled model (p11): all 41 samples, 3 studies.

Adds the two things p11 needs that the per-arm sample sheets do not carry:

  harvest_group  the unit of statistical independence. ENCODE4 records no animal ID (every
                 biosample points to the strain-level donor ENCDO509HIY, and NCBI BioSample
                 adds nothing), but cortex, gastrocnemius and heart share collection dates
                 exactly: each date x sex group gives two samples to each of the three
                 tissues, which is the signature of two animals dissected for three tissues.
                 The individual pairing is unknown, so the group (date x sex) is the
                 finest cluster that is safe. Hippocampus is a separate cohort (2021 dates).
                 Alejandro's samples are 9 distinct animals, one cluster each.
  n50_aln        N50 of PRIMARY aligned length from the chain tables, for every sample. The
                 brain arm previously used NanoStats raw-read N50 (p00) and the other arms
                 aligned length (a07); one definition is needed for one N50 slope.

ENCODE collection dates come from encode_biosample_dates.tsv (fetched from the ENCODE API
on 2026-09-23, frozen so this script runs on compute nodes without internet).
"""
import argparse
import os

import numpy as np
import pandas as pd

ARMS = [
    # study label, sample sheet, chains dir
    ("encode4_brain", "/storage/gge/Igor/encode4_brain/samples.tsv",
     "/storage/gge/Igor/per_read/chains"),
    ("encode4_apply", "/storage/gge/Igor/per_read_apply/samples.tsv",
     "/storage/gge/Igor/per_read_apply/chains"),
    ("alejandro", "/storage/gge/Igor/per_read_alejandro/samples.tsv",
     "/storage/gge/Igor/per_read_alejandro/chains"),
]
MULTI_TISSUE = {"cortex", "gastro", "heart"}   # same animals (shared collection dates)


def compute_n50(lengths):
    s = np.sort(lengths)[::-1]
    cumsum = np.cumsum(s)
    return int(s[np.searchsorted(cumsum, cumsum[-1] / 2)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encode-dates",
                    default="/storage/gge/Igor/per_read/encode_biosample_dates.tsv")
    ap.add_argument("--out", default="/storage/gge/Igor/per_read/sample_metadata.tsv")
    args = ap.parse_args()

    dates = pd.read_csv(args.encode_dates, sep="\t").set_index("sample_id")
    rows = []
    for study, sheet, chains_dir in ARMS:
        for _, r in pd.read_csv(sheet, sep="\t").iterrows():
            sid = r["sample_id"]
            path = os.path.join(chains_dir, f"{sid}.chains.tsv.gz")
            aln = pd.read_csv(path, sep="\t", usecols=["aln_len"])["aln_len"].to_numpy()
            row = {"sample_id": sid, "study": study, "tissue": r["tissue"],
                   "age_group": r["age_group"], "sex": r["sex"],
                   "n_primary": len(aln), "n50_aln": compute_n50(aln),
                   "pool": r.get("pool", "") if study == "alejandro" else ""}
            if study == "alejandro":
                row["tissue"] = "alej_brain"
                row["date_obtained"] = ""
                row["harvest_group"] = f"alej_{sid}"
            else:
                d = dates.loc[sid]
                if d["encode_sex"] != r["sex"]:
                    raise SystemExit(f"{sid}: sheet sex {r['sex']} != ENCODE {d['encode_sex']}")
                cohort = "mt" if r["tissue"] in MULTI_TISSUE else r["tissue"]
                row["date_obtained"] = d["date_obtained"]
                row["harvest_group"] = f"{cohort}_{d['date_obtained']}_{r['sex']}"
            rows.append(row)
            print(f"  {sid:<22} {row['harvest_group']:<28} N50={row['n50_aln']:,}",
                  flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(args.out, sep="\t", index=False)
    print(f"\n{len(out)} samples, {out.harvest_group.nunique()} harvest groups")
    print(out.groupby("harvest_group").tissue.apply(lambda t: ",".join(sorted(t))).to_string())
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
