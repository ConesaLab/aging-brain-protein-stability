#!/usr/bin/env python3
"""AF3 inference driver: load the model once, fold many *_data.json, parse inline.

Replaces `run_alphafold.py --input_dir --run_data_pipeline=false` for batch work:
  - model params loaded and JAX compiled once per bucket per process
    (plus a persistent --jax_cache shared across processes);
  - one failing structure is logged and skipped instead of aborting the batch;
  - restart-safe: structures already 'ok' in the manifest are skipped;
  - raw AF3 output is written to a scratch dir, parsed, and deleted, keeping only
    the top-ranked model (.cif.gz) and its summary_confidences.json;
  - --prefetch: featurise (CPU) the next structure in a thread while the GPU runs the
    current one. t_featurise is then the thread's time, t_wait the main thread's wait.

Inputs must already contain MSAs and templates (output of the data pipeline,
i.e. AF3 *_data.json). Uses AF3 3.0.1 internals from run_alphafold.py
(ModelRunner, make_model_config, write_outputs).

Outputs (in --out_dir):
  manifest.tsv           one row per attempt: timings, MSA depth, metrics, status
  per_residue.tsv        struct_id, comma-separated per-residue pLDDT (top model)
  models/<id>.cif.gz     top-ranked model
  models/<id>_summary_confidences.json

Usage (inside the AF3 venv, on a GPU node):
  python d03_infer_driver.py --inputs list.txt --out_dir DIR \
      --model_dir $AF3_MODELS_DIR --jax_cache DIR [--scratch $TMPDIR]
"""

import argparse
import concurrent.futures
import gzip
import json
import os
import pathlib
import shutil
import sys
import tempfile
import time
import traceback

AF3_SRC = os.path.join(os.environ["AF3_ROOT"], "src")
sys.path.insert(0, AF3_SRC)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import jax  # noqa: E402
import run_alphafold as ra  # noqa: E402  (defines absl flags; never parsed here)
from alphafold3.common import folding_input  # noqa: E402
from alphafold3.constants import chemical_components  # noqa: E402
from alphafold3.data import featurisation  # noqa: E402

import d01_parse_af3_outputs as d01  # noqa: E402

BUCKETS = (256, 512, 768, 1024, 1280, 1536, 2048, 2560, 3072, 3584, 4096, 4608, 5120)

MANIFEST_FIELDS = [
    "struct_id", "status", "n_res", "bucket", "msa_depth", "n_templates",
    "t_load", "t_featurise", "t_infer", "t_extract", "t_write_parse", "t_total",
    "mean_plddt", "mean_plddt_atom", "disorder_frac", "ptm", "ranking_score",
    "fraction_disordered", "has_clash", "host", "gpu", "pass_tag", "error", "t_wait",
]


def bucket_for(n_tokens):
    for b in BUCKETS:
        if n_tokens <= b:
            return b
    return n_tokens


def a3m_depth(a3m):
    """Number of sequences in an a3m string, query included."""
    return sum(1 for line in (a3m or "").splitlines() if line.startswith(">"))


def done_ids(manifest):
    done = set()
    if manifest.exists():
        with open(manifest) as f:
            header = f.readline().rstrip("\n").split("\t")
            i_id, i_st = header.index("struct_id"), header.index("status")
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) > i_st and parts[i_st] == "ok":
                    done.add(parts[i_id])
    return done


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return "{:.4f}".format(v)
    return str(v).replace("\t", " ").replace("\n", " | ")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inputs", required=True, type=pathlib.Path,
                    help="text file, one *_data.json path per line")
    ap.add_argument("--out_dir", required=True, type=pathlib.Path)
    ap.add_argument("--model_dir", required=True, type=pathlib.Path)
    ap.add_argument("--jax_cache", required=True)
    ap.add_argument("--scratch", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--pass_tag", default="", help="label written to the manifest")
    ap.add_argument("--num_diffusion_samples", type=int, default=5)
    ap.add_argument("--num_recycles", type=int, default=10)
    ap.add_argument("--rerun", action="store_true",
                    help="ignore manifest and fold everything again")
    ap.add_argument("--prefetch", action="store_true",
                    help="featurise the next structure while the current one folds")
    args = ap.parse_args()

    jax.config.update("jax_compilation_cache_dir", args.jax_cache)
    # Cache every compiled program, however fast it compiled.
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = args.out_dir / "models"
    models_dir.mkdir(exist_ok=True)
    manifest = args.out_dir / "manifest.tsv"
    new_manifest = not manifest.exists()
    skip = set() if args.rerun else done_ids(manifest)

    paths = [pathlib.Path(p.strip()) for p in args.inputs.read_text().splitlines() if p.strip()]
    host = os.uname().nodename
    devices = jax.local_devices(backend="gpu")
    device = devices[0]
    gpu = getattr(device, "device_kind", str(device))
    print("Device: {} | inputs: {} | already done: {}".format(gpu, len(paths), len(skip)), flush=True)

    t0 = time.time()
    runner = ra.ModelRunner(
        config=ra.make_model_config(
            flash_attention_implementation="triton",
            num_diffusion_samples=args.num_diffusion_samples,
            num_recycles=args.num_recycles,
        ),
        device=device,
        model_dir=args.model_dir,
    )
    _ = runner.model_params
    t_load = time.time() - t0
    print("Model params loaded in {:.1f} s".format(t_load), flush=True)

    ccd = chemical_components.cached_ccd(user_ccd=None)

    mf = open(manifest, "a")
    if new_manifest:
        mf.write("\t".join(MANIFEST_FIELDS) + "\n")
    prf = open(args.out_dir / "per_residue.tsv", "a")

    def prepare(path):
        """Read + featurise one input. Returns (row, fold_input, examples, error)."""
        row = {k: None for k in MANIFEST_FIELDS}
        row.update(host=host, gpu=gpu, pass_tag=args.pass_tag, t_load=t_load)
        try:
            fold_input = folding_input.Input.from_json(path.read_text())
            row["struct_id"] = fold_input.name
            if fold_input.name in skip:
                return row, None, None, None
            chain = fold_input.protein_chains[0]
            n_res = len(chain.sequence)
            row.update(n_res=n_res, bucket=bucket_for(n_res),
                       msa_depth=a3m_depth(chain.unpaired_msa),
                       n_templates=len(chain.templates or []))
            t = time.time()
            examples = featurisation.featurise_input(
                fold_input=fold_input, buckets=BUCKETS, ccd=ccd, verbose=False)
            row["t_featurise"] = time.time() - t
            return row, fold_input, examples, None
        except Exception as e:  # reported by the main loop
            if row["struct_id"] is None:
                row["struct_id"] = path.name
            return row, None, None, (e, traceback.format_exc())

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1) if args.prefetch else None
    pending = pool.submit(prepare, paths[0]) if (pool and paths) else None

    n_ok = n_fail = n_skip = 0
    for i, path in enumerate(paths):
        t_start = time.time()
        if pool:
            row, fold_input, examples, err = pending.result()
            row["t_wait"] = time.time() - t_start
            pending = pool.submit(prepare, paths[i + 1]) if i + 1 < len(paths) else None
        else:
            row, fold_input, examples, err = prepare(path)
        if err is None and fold_input is None:
            n_skip += 1
            continue
        work = None
        try:
            if err is not None:
                print(err[1], end="", flush=True)
                raise err[0]
            sid = fold_input.name

            results = []
            t_inf = t_ext = 0.0
            for seed, example in zip(fold_input.rng_seeds, examples):
                t = time.time()
                result = runner.run_inference(example, jax.random.PRNGKey(seed))
                t_inf += time.time() - t
                t = time.time()
                inf = runner.extract_structures(batch=example, result=result,
                                                target_name=fold_input.name)
                t_ext += time.time() - t
                results.append(ra.ResultsForSeed(seed=seed, inference_results=inf,
                                                 full_fold_input=fold_input))
            row.update(t_infer=t_inf, t_extract=t_ext)

            t = time.time()
            work = pathlib.Path(tempfile.mkdtemp(prefix="af3_", dir=args.scratch))
            job = fold_input.sanitised_name()
            ra.write_outputs(all_inference_results=results, output_dir=work, job_name=job)
            parsed, res = d01.parse_one(work / (job + d01.SUMMARY_SUFFIX))
            for k in ("mean_plddt", "mean_plddt_atom", "disorder_frac", "ptm",
                      "ranking_score", "fraction_disordered", "has_clash"):
                row[k] = parsed.get(k)
            with open(work / (job + "_model.cif"), "rb") as src, \
                    gzip.open(models_dir / (sid + ".cif.gz"), "wb") as dst:
                shutil.copyfileobj(src, dst)
            shutil.copy(work / (job + d01.SUMMARY_SUFFIX),
                        models_dir / (sid + d01.SUMMARY_SUFFIX))
            prf.write("{}\t{}\n".format(sid, ",".join("{:.2f}".format(v) for v in res)))
            prf.flush()
            row["t_write_parse"] = time.time() - t
            row["status"] = "ok"
            n_ok += 1
        except Exception as e:  # one bad structure must not kill the batch
            row["status"] = "fail"
            row["error"] = "{}: {}".format(type(e).__name__, e)
            if row["struct_id"] is None:
                row["struct_id"] = path.name
            if err is None:
                traceback.print_exc()
            n_fail += 1
        finally:
            if work is not None:
                shutil.rmtree(work, ignore_errors=True)
        row["t_total"] = time.time() - t_start
        mf.write("\t".join(fmt(row[k]) for k in MANIFEST_FIELDS) + "\n")
        mf.flush()
        print("{} {} n_res={} bucket={} infer={:.1f}s total={:.1f}s".format(
            row["status"], row["struct_id"], row["n_res"], row["bucket"],
            row["t_infer"] or 0, row["t_total"]), flush=True)

    if pool:
        pool.shutdown()
    mf.close()
    prf.close()
    print("Done: {} ok, {} failed, {} skipped".format(n_ok, n_fail, n_skip), flush=True)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
