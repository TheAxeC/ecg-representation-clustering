"""Deployment cost of each representation: time, memory, size, dimensionality.

The paper argues that 16 hand-crafted features are the more deployable choice, so the
cost of getting from a raw 10 s strip to a clustered point has to be on the table. This
driver measures it on the published inference path (CPU, the same preprocessing and
batch sizes the benchmark arms use), not on an idealised one.

Reported per representation:
  dim                    embedding dimensionality
  params                 encoder parameters (0 where there is no model)
  fit_s                  one-off cost of TRAINING the extractor. Non-zero only for the
                         conv-AE; the foundation models were pretrained by their authors
                         and raw flattening and the hand-crafted features are not trained.
  load_s                 cost of loading the trained extractor into memory
  infer_ms_per_record    raw strip to representation, extractor already in hand, including
                         that representation's own preprocessing. Median of REPEATS timed
                         passes; infer_ms_sd is the spread across them. Wall-clock on a
                         laptop moves by tens of percent between runs, so a single pass is
                         not a number to put in a table.
  peak_rss_mb            peak resident memory of the process that did the INFERENCE. The
                         conv-AE is trained in a separate preparation process and its
                         encoder saved, so training memory never enters this column.
  cluster_s              k-means over the full 2542-record cohort at that dimensionality

Each representation is measured in its OWN subprocess, so peak memory is that
representation's alone and one arm's allocator cannot inflate another's. The parent
collects the JSON lines, adds the clustering timings, and writes results/compute_cost.csv.

Run from code/:
    python3 -m experiments.compute_cost              # all representations
    python3 -m experiments.compute_cost --rep hubert_ecg --n 200   # one, child mode
"""
from __future__ import annotations

import argparse
import json
import pickle
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from core import config

RES = config.RESULTS_DIR
REPS = ["raw_flatten", "deep_ae", "rhythm_morph", "hubert_ecg", "ecgfounder"]
N_TIMED = 100            # records used for the per-record timing
REPEATS = 3              # timed passes per representation; the median is reported
N_CLUSTER_REPEAT = 3     # k-means timing repeats
AE_ENC_CACHE = config.PTBXL_DIR / "_deep_ae_encoder.pt"
AE_FIT_CACHE = config.PTBXL_DIR / "_deep_ae_fit.json"


def peak_rss_mb():
    """ru_maxrss is bytes on macOS and kilobytes on Linux."""
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024 ** 2) if sys.platform == "darwin" else raw / 1024


def load_cohort(n=None):
    recs = pickle.load(open(config.PTBXL_DIR / "_cohort_0_lr.pkl", "rb"))
    return recs[:n] if n else recs


def n_params(model):
    return int(sum(p.numel() for p in model.parameters()))


# --------------------------------------------------------------------------- #
# Child mode: measure one representation                                       #
# --------------------------------------------------------------------------- #
def prepare_deep_ae():
    """Train the conv-AE once, in its own process, and save the encoder. Keeps training
    memory and training time out of the inference measurement."""
    import torch
    from core.deep_repr import deep_ae_embedding
    t0 = time.perf_counter()
    _, model = deep_ae_embedding(load_cohort(), return_model=True)
    fit_s = time.perf_counter() - t0
    torch.save(model.enc, AE_ENC_CACHE)
    AE_FIT_CACHE.write_text(json.dumps({"fit_s": round(fit_s, 3)}))
    print(f"RESULT {json.dumps({'fit_s': round(fit_s, 3)})}")


def measure(rep: str, n: int) -> dict:
    recs = load_cohort(n)
    params, load_s, fit_s = 0, 0.0, 0.0

    def timed(fn):
        """Run fn REPEATS times, keep the last output and every duration."""
        durations = []
        out = None
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            out = fn()
            durations.append(time.perf_counter() - t0)
        return out, durations

    if rep == "raw_flatten":
        from core.features import raw_flatten
        X, infer_s = timed(lambda: raw_flatten(recs))

    elif rep == "rhythm_morph":
        from core.features import rhythm_morph
        X, infer_s = timed(lambda: rhythm_morph(recs))

    elif rep == "deep_ae":
        import torch
        from core.deep_repr import _resample_stack
        t0 = time.perf_counter()
        enc = torch.load(AE_ENC_CACHE, weights_only=False)               # trained in prepare_deep_ae
        enc.eval()
        load_s = time.perf_counter() - t0
        fit_s = json.loads(AE_FIT_CACHE.read_text())["fit_s"]
        params = n_params(enc)

        def ae_forward():
            S = _resample_stack(recs)
            S = (S - S.mean(axis=2, keepdims=True)) / (S.std(axis=2, keepdims=True) + 1e-6)
            with torch.no_grad():
                return enc(torch.tensor(S)).numpy()

        X, infer_s = timed(ae_forward)

    elif rep == "hubert_ecg":
        from experiments import arm_foundation as af
        t0 = time.perf_counter(); model = af.load_frozen_hubert(); load_s = time.perf_counter() - t0
        params = n_params(model)
        X, infer_s = timed(lambda: af.embed(model, af.preprocess(recs)))

    elif rep == "ecgfounder":
        from experiments import arm_ecgfounder as ae
        t0 = time.perf_counter(); model = ae.load_ecgfounder(); load_s = time.perf_counter() - t0
        params = n_params(model)
        X, infer_s = timed(lambda: ae.embed(model, ae.preprocess_upsampled(recs)))

    else:
        raise ValueError(rep)

    per_record = np.array(infer_s) * 1000 / len(recs)
    return {"representation": rep, "dim": int(X.shape[1]), "params": params,
            "fit_s": round(fit_s, 3), "load_s": round(load_s, 3),
            "n_timed": len(recs), "repeats": REPEATS,
            "infer_ms_per_record": round(float(np.median(per_record)), 3),
            "infer_ms_sd": round(float(per_record.std(ddof=1)), 3),
            "peak_rss_mb": round(peak_rss_mb(), 1),
            "device": "cpu", "machine": f"{platform.system()}-{platform.machine()}"}


# --------------------------------------------------------------------------- #
# Parent mode                                                                  #
# --------------------------------------------------------------------------- #
def cluster_timings():
    """k-means on the full cohort at each representation's dimensionality."""
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import PowerTransformer
    f = np.load(config.PTBXL_DIR / "_feats_2542_lr.npz")
    mats = {"raw_flatten": f["raw"], "rhythm_morph": f["rhythm"],
            "hubert_ecg": np.load(config.PTBXL_DIR / "_hubert_emb.npy"),
            "ecgfounder": np.load(config.PTBXL_DIR / "_ecgfounder_emb_up100.npy")}
    ae_cache = config.PTBXL_DIR / "_deep_ae_emb.npy"
    if ae_cache.exists():
        mats["deep_ae"] = np.load(ae_cache)
    out = {}
    for rep, X in mats.items():
        Xs = PowerTransformer(method="yeo-johnson").fit_transform(X)
        ts = []
        for r in range(N_CLUSTER_REPEAT):
            t0 = time.perf_counter()
            KMeans(2, n_init=10, random_state=r).fit_predict(Xs)
            ts.append(time.perf_counter() - t0)
        out[rep] = round(float(np.median(ts)), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", default=None, help="child mode: measure this representation only")
    ap.add_argument("--prepare-deep-ae", action="store_true",
                    help="child mode: train the conv-AE and save its encoder")
    ap.add_argument("--n", type=int, default=N_TIMED)
    args = ap.parse_args()

    if args.prepare_deep_ae:
        prepare_deep_ae()
        return
    if args.rep:
        print("RESULT " + json.dumps(measure(args.rep, args.n)))
        return

    print("[deep_ae] training the conv-AE in a separate process, so its training memory "
          "stays out of the inference column ...", flush=True)
    prep = subprocess.run([sys.executable, "-u", "-m", "experiments.compute_cost",
                           "--prepare-deep-ae"], capture_output=True, text=True)
    if not AE_ENC_CACHE.exists():
        print(prep.stdout[-2000:]); print(prep.stderr[-2000:])
        raise RuntimeError("conv-AE preparation failed")

    rows = []
    for rep in REPS:
        print(f"[{rep}] measuring in a fresh process ...", flush=True)
        proc = subprocess.run([sys.executable, "-u", "-m", "experiments.compute_cost",
                               "--rep", rep, "--n", str(args.n)],
                              capture_output=True, text=True)
        line = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
        if not line:
            print(proc.stdout[-2000:]); print(proc.stderr[-2000:])
            raise RuntimeError(f"{rep}: no result line")
        rows.append(json.loads(line[-1][len("RESULT "):]))

    clus = cluster_timings()
    for r in rows:
        r["cluster_s_full_cohort"] = clus.get(r["representation"], np.nan)
    df = pd.DataFrame(rows)[["representation", "dim", "params", "fit_s", "load_s",
                             "n_timed", "repeats", "infer_ms_per_record", "infer_ms_sd",
                             "peak_rss_mb", "cluster_s_full_cohort", "device", "machine"]]
    df.to_csv(RES / "compute_cost.csv", index=False)
    print(f"\n-> compute_cost.csv ({args.n} records timed per representation, CPU)\n")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
