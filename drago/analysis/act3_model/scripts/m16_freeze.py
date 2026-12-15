#!/usr/bin/env python3
"""m16: freeze the Act 3 model (approved by Igor 2026-11-10 after the ESM ablation adopted v1_esm).

Fits the chosen model (m4_hgb, feature set v1_esm) on ALL 17,601 brain paired rows with exactly the per-fold procedure
of m11 (fit_calibrated: inner StratifiedGroupKFold(5) over homology groups picks the HGB config by average precision,
isotonic map on the inner out-of-fold scores, refit on all rows). No outer CV here: CV performance is already in
out_abl/v1_esm. Saves a joblib bundle (model, isotonic map, feature list, params, versions, input MD5s) and its MD5.
The ESM PCA (out_esm/esm_pca.npz) is part of the frozen model: apply it unchanged to any new dataset.
Must run with ACT3_FEATURE_SET=v1_esm.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m_model_config import ALL_FEATURES, BASE, FEATURE_SET, LABEL, check_columns  # noqa: E402
import m11_cv  # noqa: E402

assert FEATURE_SET == "v1_esm", "run with ACT3_FEATURE_SET=v1_esm"
SEED = 20261110
OUT = BASE / "frozen"
OUT.mkdir(exist_ok=True)
INPUTS = {"dataset": BASE / "out/dataset.tsv.gz", "esm_features": BASE / "out_esm/esm_features.tsv.gz",
          "esm_pca": BASE / "out_esm/esm_pca.npz"}


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


L = []


def say(*x):
    s = " ".join(str(v) for v in x); L.append(s); print(s, flush=True)


d = pd.read_csv(INPUTS["dataset"], sep="\t", index_col="struct_id", low_memory=False)
e = pd.read_csv(INPUTS["esm_features"], sep="\t", index_col="struct_id", low_memory=False)
assert e.index.equals(d.index)
d = d.join(e)
check_columns(ALL_FEATURES)
X = d[ALL_FEATURES].to_numpy(float)
y = d[LABEL].to_numpy(int)
g = pd.factorize(d["group"])[0]
sp = m11_cv.SPECS["m4_hgb"]
assert sp["cols"] == ALL_FEATURES
model, iso, params = m11_cv.fit_calibrated(sp["kind"], sp["grid"], X, y, g, SEED)
p = iso.predict(m11_cv.score(model, X))
say(f"m16 freeze: rows {len(y):,}, positives {y.sum():,}, features {len(ALL_FEATURES)} (feature set {FEATURE_SET})")
say(f"chosen HGB params (inner grouped CV on all rows): {json.dumps(params)}")
cv = pd.read_csv(BASE / "out_abl/v1_esm/params_chosen.tsv", sep="\t")
say("outer-fold choices in the ablation CV: " + str(cv[cv.model == "m4_hgb"].params.value_counts().to_dict()))
say(f"in-sample (optimistic, record only): mean P {p.mean():.4f} vs prior {y.mean():.4f}")

bundle = dict(model=model, isotonic=iso, features=ALL_FEATURES, params=params, label=LABEL, feature_set=FEATURE_SET,
              seed=SEED, n_rows=int(len(y)), n_pos=int(y.sum()),
              versions=dict(sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__,
                            python=sys.version.split()[0]),
              input_md5={k: md5(v) for k, v in INPUTS.items()},
              cv_reference=dict(auprc=0.8546, auprc_ci=[0.8407, 0.8677], source="out_abl/v1_esm/metrics.tsv"),
              usage="P(destab10) = isotonic.predict(model.predict_proba(X[features])[:, 1]); NaN allowed (HGB native)")
joblib.dump(bundle, OUT / "act3_model_v1_esm.joblib")
m = md5(OUT / "act3_model_v1_esm.joblib")
(OUT / "act3_model_v1_esm.joblib.md5").write_text(f"{m}  act3_model_v1_esm.joblib\n")
# reload check
b2 = joblib.load(OUT / "act3_model_v1_esm.joblib")
p2 = b2["isotonic"].predict(b2["model"].predict_proba(X)[:, 1])
assert np.array_equal(p, p2), "reloaded model gives different predictions"
say(f"bundle {OUT / 'act3_model_v1_esm.joblib'} md5 {m}; reload check identical")
for k, v in bundle["input_md5"].items():
    say(f"input {k}: {v}")
say(f"versions: {bundle['versions']}")
(OUT / "summary_m16.txt").write_text("\n".join(L) + "\n")
