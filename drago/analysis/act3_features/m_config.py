"""Act 3 feature table: shared config (DATASET=brain | ale_ext).

~/docs/act3_features_and_ale_ext_proposal_2026-10-21.md (approved 2026-10-21, ESM-2 deferred).
brain   = brain eligible set (fold set minus ~/af3/drops), training rows.
ale_ext = Alejandro external-fold novel structures (~/af3/ale_ext/w1_manifest.tsv, ALE_ ids) + their partners.
ale_app = Alejandro APPLICATION set (2026-11-10): every eligible paired novel (IPM/NPE/NPC whose ref_struct_id is an
          eligible FPM; 76,146 = d11 definition) + its partner, all ALE_ ids from the Alejandro fasta. Sequence
          features only; no AF3 output is read (ale_ext rows are included but their AF3 results stay closed).
"""
import os
from pathlib import Path

import pandas as pd

HOME = Path.home()
DATASET = os.environ.get("DATASET", "brain")
BASE = HOME / "analysis/act3_features"

BRAIN_INP = HOME / "af3/inputs"
BRAIN_COLLAPSED = HOME / "analysis/p23c_ipm_reads/data/collapsed_proteins.tsv.gz"
BRAIN_DROPS = HOME / "af3/drops"
ALE = HOME / "alejandro_protein/alejandro_protein_2026-10-15"
ALE_ELIG = HOME / "alejandro_protein/eligible_set.tsv"
ALE_EXT = HOME / "af3/ale_ext/w1_manifest.tsv"
PFAM = HOME / "ref/pfam/Pfam-A.hmm"
MMSEQS = HOME / "tools/mmseqs/bin/mmseqs"

if DATASET not in ("brain", "ale_ext", "ale_app"):
    raise SystemExit(f"unknown DATASET {DATASET}")
OUT = BASE / DATASET
OUT.mkdir(parents=True, exist_ok=True)

NOVEL = ("IPM", "NPE", "NPC")
BOOL = ["in_af_set", "starts_M", "has_stop"]


def load_structures(path, usecols):
    st = pd.read_csv(path, sep="\t", usecols=usecols, dtype={"ref_struct_id": str})
    for c in BOOL:
        if c in st.columns and st[c].dtype != bool:
            st[c] = st[c].astype(str) == "True"
    return st


def read_fasta(path):
    seqs, name, buf = {}, None, []
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if name:
                    seqs[name] = "".join(buf)
                name, buf = line[1:].split()[0], []
            else:
                buf.append(line.strip())
    if name:
        seqs[name] = "".join(buf)
    return {k: v.rstrip("*") for k, v in seqs.items()}
