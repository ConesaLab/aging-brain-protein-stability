"""b23c shared config: paths per dataset (DATASET=alejandro | brain) and a structures loader with real booleans.

DATASET=brain is the regression run: the b23c copies of p23c must reproduce ~/af3/drops/*.tsv exactly.
"""
import os
from pathlib import Path

import pandas as pd

HOME = Path.home()
DATASET = os.environ.get("DATASET", "alejandro")
ALE = HOME / "alejandro_protein/alejandro_protein_2026-10-15"
BASE = HOME / "analysis/b23c_alejandro_ipm"
GTF = HOME / "ref/gencode.vM36.primary_assembly.annotation.gtf.gz"
TRANSL = HOME / "ref/gencode.vM36.pc_translations.fa.gz"
BRAIN_INP = HOME / "af3/inputs"
BRAIN_P23C = HOME / "analysis/p23c_ipm_reads"
BRAIN_DROPS = HOME / "af3/drops"

if DATASET == "alejandro":
    INP = ALE / "af_set_cds"
    COLLAPSED = ALE / "protein/collapsed_proteins.tsv.gz"
    OUT = BASE / "alejandro"
    DROPS = HOME / "alejandro_protein/drops"
elif DATASET == "brain":
    INP = BRAIN_INP
    COLLAPSED = BRAIN_P23C / "data/collapsed_proteins.tsv.gz"
    OUT = BASE / "brain_regression"
    DROPS = OUT / "drops"
else:
    raise SystemExit(f"unknown DATASET {DATASET}")
OUT.mkdir(parents=True, exist_ok=True)
# Alejandro struct_ids collide with brain ones: never write this run's drops where the GPU filters look
assert BRAIN_DROPS not in DROPS.parents and DROPS != BRAIN_DROPS

BOOL = ["in_af_set", "starts_M", "has_stop", "rep_equals_genome", "clean"]


def load_structures(path, usecols):
    st = pd.read_csv(path, sep="\t", usecols=usecols, dtype={"ref_struct_id": str})
    for c in BOOL:
        if c in st.columns and st[c].dtype != bool:
            st[c] = st[c].astype(str) == "True"
    return st
