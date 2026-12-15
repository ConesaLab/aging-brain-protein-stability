#!/bin/bash
# e00_sample_sheet.sh — build the ENCODE4 brain 4v4 sample sheet. RUN ON LOGIN/TRANSFER NODE.
# The 157 downloaded ENCFF fastqs carry NO metadata on disk (manifests are bare URL lists), so the
# tissue/age/sex/animal assignment has to come from the ENCODE portal API. Compute nodes have no
# internet — this is why the sheet is written to disk once here and every later stage just reads it.
#
# Writes /storage/gge/Igor/encode4_brain/samples.tsv (16 rows: cortex+hippocampus, 2mo vs 18-20mo,
# 4 animals per tissue x age) and caches the raw JSON under metadata/ so it is rebuildable offline.
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate thesis

ROOT=/storage/gge/Igor/encode4_brain
FASTQ_DIR=/storage/gge/Igor/training_data/encode4_mouse_lr
mkdir -p "$ROOT"/{reads,qc,align,isoquant,flair,sqanti3,compare,logs,metadata}

SEARCH="https://www.encodeproject.org/search/?type=Experiment&assay_title=long+read+RNA-seq&replicates.library.biosample.donor.organism.scientific_name=Mus+musculus&limit=all&format=json"

# 1) experiment-level search (cached)
if [[ ! -s "$ROOT/metadata/experiments.json" ]]; then
  echo "fetching experiment list..."
  curl -sSf "$SEARCH" -o "$ROOT/metadata/experiments.json"
else
  echo "skip: metadata/experiments.json exists"
fi

# 2) per-experiment records for the brain tissues, then emit the sheet
python3 - "$ROOT" "$FASTQ_DIR" <<'PY'
import json, os, subprocess, sys

ROOT, FASTQ_DIR = sys.argv[1], sys.argv[2]
META = os.path.join(ROOT, "metadata")

# ENCODE term_name -> our short tissue label. Only these two tissues are in scope.
TISSUES = {"left cerebral cortex": "cortex", "layer of hippocampus": "hippo"}
# biosample.age values -> our age_group. 6mo/8mo are a different strain + 5xFAD transgenics
# and are deliberately EXCLUDED: strain and lab are confounded with age at those points.
AGES = {"2": "young", "18-20": "old"}

have = {f[:-len(".fastq.gz")] for f in os.listdir(FASTQ_DIR) if f.endswith(".fastq.gz")}

search = json.load(open(os.path.join(META, "experiments.json")))["@graph"]
# The search result embeds only shallow biosample info, so shortlist by tissue here and
# fetch the full record (which carries age/sex/accession) per experiment below.
shortlist = [e["accession"] for e in search
             if e.get("biosample_ontology", {}).get("term_name") in TISSUES]
print(f"{len(shortlist)} candidate brain experiments")

rows = []
for acc in sorted(shortlist):
    path = os.path.join(META, f"{acc}.json")
    if not os.path.exists(path):
        subprocess.run(["curl", "-sSf",
                        f"https://www.encodeproject.org/experiments/{acc}/?format=json",
                        "-o", path], check=True)
    d = json.load(open(path))
    tissue = TISSUES[d["biosample_ontology"]["term_name"]]
    # file.replicate is sometimes a dict and sometimes an @id string -> resolve against the
    # experiment's own replicates list rather than assuming either shape.
    reps = {r["@id"]: r for r in d.get("replicates", [])}
    for f in d.get("files", []):
        if f.get("file_type") != "fastq" or f["accession"] not in have:
            continue
        rid = f.get("replicate")
        rid = rid if isinstance(rid, str) else (rid or {}).get("@id")
        rep = reps.get(rid, {})
        lib = rep.get("library", {})
        bio = lib.get("biosample", {}) if isinstance(lib, dict) else {}
        age = str(bio.get("age"))
        if age not in AGES:
            continue
        alias = next((a.split(":", 1)[-1] for a in lib.get("aliases", [])), "")
        # PB388_m_p2mo_cortex -> PB388; a stable per-animal tag for the sample_id.
        pb = alias.split("_")[0] if alias else f["accession"]
        rows.append({
            "sample_id": f"{tissue}_{AGES[age]}_{pb}",
            "encff": f["accession"],
            "tissue": tissue,
            "age_group": AGES[age],
            "sex": bio.get("sex", "unknown"),
            "biosample": bio.get("accession", "NA"),
            "lib_alias": alias,
            "fastq_path": os.path.join(FASTQ_DIR, f"{f['accession']}.fastq.gz"),
        })

rows.sort(key=lambda r: (r["tissue"], r["age_group"], r["sample_id"]))
cols = ["sample_id", "encff", "tissue", "age_group", "sex", "biosample", "lib_alias", "fastq_path"]
out = os.path.join(ROOT, "samples.tsv")
with open(out, "w") as fh:
    fh.write("\t".join(cols) + "\n")
    for r in rows:
        fh.write("\t".join(str(r[c]) for c in cols) + "\n")

print(f"\nwrote {out}: {len(rows)} samples, {len({r['biosample'] for r in rows})} distinct biosamples")
for r in rows:
    print(f"  {r['sample_id']:<22} {r['encff']} {r['sex']:<7} {r['biosample']} {r['lib_alias']}")
PY

echo
echo "--- design check (expect 4 per tissue x age) ---"
awk -F'\t' 'NR>1{print $3"\t"$4}' "$ROOT/samples.tsv" | sort | uniq -c
