"""Uncertainty intervals and effect sizes for the clustering benchmark.

Answers the referee asks for intervals instead of bare seed SDs and for effect sizes
beside the Wilcoxon p-values. Three products, three different questions:

  seed intervals   : how much does the result move when only the random seed moves?
                     Percentile bootstrap over the ten per-seed values already committed
                     in results_*.csv. No clustering is re-run. For the partitional
                     solutions these intervals are very narrow, which is the honest answer
                     to "the SDs are suspiciously small": the solutions are near-deterministic.
  cohort intervals : how much would the result move on another sample of patients?
                     The partitions are held fixed (the deployed clusterings) and the
                     EVALUATION cohort is resampled, patient-grouped and with replacement,
                     so a patient's records travel together. This is the interval a reader
                     wants when comparing 0.885 against 0.711, and it is the wider one.
                     The quantity is the SAME one Table 1 reports, the mean ARI over the ten
                     seeds, so the interval always contains its own point estimate. ARI is
                     recomputed from patient-level contingency counts by matrix product
                     rather than by rescoring every resample, which is what makes averaging
                     over ten partitions per cell affordable.
  effect sizes     : Cliff's delta and the matched-pairs rank-biserial correlation beside
                     every paired Wilcoxon, plus the paired difference with a cohort
                     bootstrap interval. With ten seeds the Wilcoxon p-value is pinned at
                     its floor of 0.002, so the p-value carries no magnitude information
                     and the effect size has to.

The imbalance contrast is also repeated over ten seeds here. In run_analyses.py it is a
single draw of the 9:1 subsample at one k-means seed, so the co-headline "hand-crafted
overtakes ECGFounder under imbalance" had no spread attached to it.

Reads the committed per-seed CSVs and the cached representations; writes
uncertainty_seed_ci.csv, uncertainty_cohort_ci.csv, uncertainty_effects.csv,
uncertainty_imbalance.csv. Run from code/:  python3 -m experiments.uncertainty
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from sklearn.preprocessing import PowerTransformer

from core import config
from core import cluster_eval as ce

RES = config.RESULTS_DIR

N_BOOT_SEED = 10000      # bootstrap resamples over the ten seeds (cheap, values are scalars)
N_BOOT_COHORT = 5000     # bootstrap resamples over patients (each one scores ~2.5k records)
ALPHA = 0.05
BOOT_SEED = 0            # fixed, so every interval in the paper is reproducible

PTBXL_SEED_CSVS = ["results_raw", "results_learned", "results_foundation",
                   "results_compare_strong"]
CLUSTERERS = ["kmeans", "agglomerative", "spectral", "gmm", "hdbscan"]
METRICS = ["ARI", "AMI"]


# --------------------------------------------------------------------------- #
# Statistics                                                                   #
# --------------------------------------------------------------------------- #
def bootstrap_ci(values, n_boot, rng, alpha=ALPHA):
    """Percentile bootstrap interval of the mean. Returns (lo, hi)."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return (np.nan, np.nan)
    draws = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return tuple(np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def cliffs_delta(a, b):
    """(#a>b - #a<b) / (n*m) over all cross pairs. Range [-1, 1]; 1 = complete dominance."""
    a = np.asarray(a, float)[:, None]
    b = np.asarray(b, float)[None, :]
    return float(((a > b).sum() - (a < b).sum()) / (a.size * b.size))


def rank_biserial(a, b):
    """Matched-pairs rank-biserial correlation, the effect size that matches a paired
    Wilcoxon signed-rank test: (sum positive ranks - sum negative ranks) / total ranks.
    Zero differences are dropped, as the test drops them."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[d != 0]
    if len(d) == 0:
        return np.nan
    ranks = pd.Series(np.abs(d)).rank().to_numpy()
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum())


# --------------------------------------------------------------------------- #
# Data                                                                         #
# --------------------------------------------------------------------------- #
def load_ptbxl_seed_frame():
    df = pd.concat([pd.read_csv(RES / f"{f}.csv") for f in PTBXL_SEED_CSVS], ignore_index=True)
    # results_compare_strong re-runs rhythm_morph and hubert_ecg on the same cohort as its
    # ECGFounder head-to-head; keep one row per (rep, scaler, clusterer, seed).
    return df.drop_duplicates(["representation", "scaler", "clusterer", "seed"], keep="first")


DEEP_AE_CACHE = config.PTBXL_DIR / "_deep_ae_emb.npy"


def deep_ae_representation(recs):
    """The conv-AE embedding is trained, not cached like the others. Train once at the
    seed arm_learned.py uses and keep it, so the interval is computed on the same
    embedding the committed results_learned.csv rows come from."""
    if DEEP_AE_CACHE.exists():
        return np.load(DEEP_AE_CACHE)
    from core.deep_repr import deep_ae_embedding
    X = deep_ae_embedding(recs)
    np.save(DEEP_AE_CACHE, X)
    return X


def load_reps():
    f = np.load(config.PTBXL_DIR / "_feats_2542_lr.npz")
    recs = pickle.load(open(config.PTBXL_DIR / "_cohort_0_lr.pkl", "rb"))
    y = np.array([r.label for r in recs])
    groups = np.array([r.patient_id for r in recs])
    reps = {"raw_flatten": f["raw"],
            "deep_ae": deep_ae_representation(recs),
            "rhythm_morph": f["rhythm"],
            "hubert_ecg": np.load(config.PTBXL_DIR / "_hubert_emb.npy"),
            "ecgfounder": np.load(config.PTBXL_DIR / "_ecgfounder_emb_up100.npy")}
    return reps, y, groups


def patient_draw_counts(groups, n_boot, rng):
    """One row per bootstrap resample, holding how many times each patient was drawn.
    Patient-grouped: drawing a patient brings every one of its records."""
    uniq, inverse = np.unique(groups, return_inverse=True)
    n_pat = len(uniq)
    draws = rng.integers(0, n_pat, size=(n_boot, n_pat))
    counts = np.zeros((n_boot, n_pat), dtype=np.int32)
    for b in range(n_boot):
        counts[b] = np.bincount(draws[b], minlength=n_pat)
    return counts, inverse, n_pat


def patient_pair_counts(y, yp, inverse, n_pat):
    """Per patient, how many of its records fall in each (true class, cluster) cell.
    Summing these over a resample gives that resample's contingency table."""
    lab, yp_idx = np.unique(yp, return_inverse=True)
    n_clu = len(lab)
    n_cls = int(y.max()) + 1
    cell = y.astype(np.int64) * n_clu + yp_idx
    P = np.zeros((n_pat, n_cls * n_clu), dtype=np.int32)
    np.add.at(P, (inverse, cell), 1)
    return P, n_cls, n_clu


def _comb2(x):
    return x * (x - 1.0) / 2.0


def ari_from_tables(T, n_cls, n_clu):
    """Adjusted Rand index for a stack of contingency tables, T of shape (n_boot, n_cls*n_clu).
    Same definition as sklearn.metrics.adjusted_rand_score, evaluated in closed form."""
    C = T.reshape(len(T), n_cls, n_clu).astype(np.float64)
    n = C.sum(axis=(1, 2))
    a = C.sum(axis=2)
    b = C.sum(axis=1)
    index = _comb2(C).sum(axis=(1, 2))
    sum_a = _comb2(a).sum(axis=1)
    sum_b = _comb2(b).sum(axis=1)
    expected = sum_a * sum_b / _comb2(n)
    maximum = 0.5 * (sum_a + sum_b)
    denom = maximum - expected
    out = np.zeros_like(index)
    ok = denom != 0
    out[ok] = (index[ok] - expected[ok]) / denom[ok]
    return out


# --------------------------------------------------------------------------- #
# Products                                                                     #
# --------------------------------------------------------------------------- #
def seed_intervals():
    """Percentile bootstrap over seeds, for every cell of every per-seed CSV."""
    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    sources = [("ptbxl", load_ptbxl_seed_frame()),
               ("mitbih", pd.read_csv(RES / "results_mitbih.csv"))]
    for dataset, df in sources:
        keys = ["representation", "scaler", "clusterer"]
        for (rep, scaler, clu), grp in df.groupby(keys, sort=True):
            for metric in METRICS:
                v = grp.sort_values("seed")[metric].to_numpy(float)
                lo, hi = bootstrap_ci(v, N_BOOT_SEED, rng)
                # agglomerative and hdbscan are deterministic, so the sweep runs them at one
                # seed: no seed interval exists for those cells, only a cohort interval.
                rows.append({"dataset": dataset, "representation": rep, "scaler": scaler,
                             "clusterer": clu, "metric": metric, "n_seeds": len(v),
                             "mean": v.mean(), "sd": v.std(ddof=1) if len(v) > 1 else np.nan,
                             "ci_lo": lo, "ci_hi": hi})
    fed = pd.read_csv(RES / "results_federated_seeds.csv")
    for (rep, setting), grp in fed.groupby(["representation", "setting"], sort=True):
        v = grp.sort_values("seed").ARI.to_numpy(float)
        lo, hi = bootstrap_ci(v, N_BOOT_SEED, rng)
        rows.append({"dataset": "ptbxl-federated", "representation": rep, "scaler": "power",
                     "clusterer": setting, "metric": "ARI", "n_seeds": len(v),
                     "mean": v.mean(), "sd": v.std(ddof=1) if len(v) > 1 else np.nan,
                     "ci_lo": lo, "ci_hi": hi})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "uncertainty_seed_ci.csv", index=False)
    print(f"[seed] {len(out)} cells -> uncertainty_seed_ci.csv "
          f"({N_BOOT_SEED} resamples over seeds)")
    head = out[(out.dataset == "ptbxl") & (out.scaler == "power")
               & (out.clusterer == "kmeans") & (out.metric == "ARI")]
    print("\n  PTB-XL k-means ARI, power scaling (seed interval):")
    for _, r in head.sort_values("mean", ascending=False).iterrows():
        print(f"    {r.representation:13s} {r['mean']:.3f}  sd={r.sd:.4f}  "
              f"95% CI [{r.ci_lo:.3f}, {r.ci_hi:.3f}]")
    return out


SEED_DEPENDENT = {"kmeans", "spectral", "gmm"}   # agglomerative and Ward-HDBSCAN are deterministic
PARTITION_CACHE = config.PTBXL_DIR / "_partitions_power.npz"


def all_partitions(reps):
    """Cluster labels for every (representation, clusterer, seed) at power scaling. Cached,
    because spectral clustering over ten seeds and five representations is the slow part."""
    cache = dict(np.load(PARTITION_CACHE)) if PARTITION_CACHE.exists() else {}
    out, fresh = {}, False
    for rep, X in reps.items():
        Xs = None
        for clu in CLUSTERERS:
            seeds = config.SEEDS if clu in SEED_DEPENDENT else [0]
            labels = []
            for seed in seeds:
                key = f"{rep}|{clu}|{seed}"
                if key not in cache:
                    if Xs is None:
                        Xs = PowerTransformer(method="yeo-johnson").fit_transform(X)
                    try:
                        cache[key] = ce.fit_clusterer(clu, Xs, 2, seed=seed)
                    except Exception as e:
                        print(f"    !! {rep}/{clu}/s{seed}: {e}")
                        continue
                    fresh = True
                    print(f"    clustered {key}", flush=True)
                labels.append(np.asarray(cache[key]))
            if labels:
                out[(rep, clu)] = labels
    if fresh:
        np.savez_compressed(PARTITION_CACHE, **cache)
    return out


def cohort_intervals(reps, y, groups):
    """Resample the evaluation cohort patient-grouped, holding the partitions fixed.

    The statistic is the mean ARI over the ten seeds, the same quantity Table 1 reports, so a
    cell's interval always contains its own point estimate. Deterministic clusterers contribute
    a single partition. ARI comes from patient-level contingency counts by matrix product,
    which is what makes ten partitions per cell affordable."""
    rng = np.random.default_rng(BOOT_SEED)
    counts, inverse, n_pat = patient_draw_counts(groups, N_BOOT_COHORT, rng)
    full = np.ones((1, n_pat), dtype=np.int32)      # the unresampled cohort
    parts = all_partitions(reps)

    rows, pair_counts = [], {}
    for (rep, clu), labels in parts.items():
        per_seed_draws, per_seed_point = [], []
        pcs = []
        for yp in labels:
            P, n_cls, n_clu = patient_pair_counts(y, yp, inverse, n_pat)
            pcs.append((P, n_cls, n_clu))
            per_seed_draws.append(ari_from_tables(counts @ P, n_cls, n_clu))
            per_seed_point.append(ari_from_tables(full @ P, n_cls, n_clu)[0])
        pair_counts[(rep, clu)] = pcs
        draws = np.mean(per_seed_draws, axis=0)
        point = float(np.mean(per_seed_point))
        lo, hi = np.percentile(draws, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
        rows.append({"dataset": "ptbxl", "representation": rep, "clusterer": clu,
                     "metric": "ARI", "n_partitions": len(labels), "point": point,
                     "boot_mean": float(draws.mean()), "ci_lo": lo, "ci_hi": hi,
                     "n_boot": N_BOOT_COHORT})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "uncertainty_cohort_ci.csv", index=False)
    print(f"\n[cohort] {len(out)} cells -> uncertainty_cohort_ci.csv "
          f"({N_BOOT_COHORT} patient-grouped resamples, mean over each cell's partitions)")
    km = out[out.clusterer == "kmeans"].sort_values("point", ascending=False)
    print("\n  PTB-XL k-means ARI, power scaling (cohort interval):")
    for _, r in km.iterrows():
        print(f"    {r.representation:13s} {r.point:.3f}  95% CI [{r.ci_lo:.3f}, {r.ci_hi:.3f}]"
              f"  width={r.ci_hi - r.ci_lo:.3f}")
    return out, pair_counts, counts


PTBXL_CONTRASTS = [("ecgfounder", "rhythm_morph"), ("rhythm_morph", "hubert_ecg"),
                   ("hubert_ecg", "raw_flatten"), ("rhythm_morph", "deep_ae"),
                   ("ecgfounder", "hubert_ecg")]
MITBIH_CONTRASTS = [("beat_morph", "deep_ae"), ("beat_morph", "raw_beat"),
                    ("deep_ae", "raw_beat")]


def effect_sizes(pair_counts, counts):
    """Paired Wilcoxon + Cliff's delta + rank-biserial over seeds, and the paired
    difference with a cohort bootstrap interval."""
    rows = []

    def seed_block(dataset, df, contrasts, clusterer="kmeans", scaler="power"):
        d = df[(df.scaler == scaler) & (df.clusterer == clusterer)]
        per_rep = {r: d[d.representation == r].sort_values("seed").ARI.to_numpy(float)
                   for r in d.representation.unique()}
        for a, b in contrasts:
            if a not in per_rep or b not in per_rep:
                continue
            va, vb = per_rep[a], per_rep[b]
            n = min(len(va), len(vb))
            va, vb = va[:n], vb[:n]
            if np.allclose(va, vb):
                W, p = np.nan, np.nan
            else:
                W, p = wilcoxon(va, vb)
            row = {"dataset": dataset, "clusterer": clusterer, "scaler": scaler,
                   "rep_a": a, "rep_b": b, "n_seeds": n,
                   "mean_a": va.mean(), "mean_b": vb.mean(), "mean_diff": va.mean() - vb.mean(),
                   "wilcoxon_W": W, "wilcoxon_p": p,
                   "cliffs_delta": cliffs_delta(va, vb),
                   "rank_biserial": rank_biserial(va, vb)}
            if dataset == "ptbxl" and (a, clusterer) in pair_counts and (b, clusterer) in pair_counts:
                da = np.mean([ari_from_tables(counts @ P, ncls, nclu)
                              for P, ncls, nclu in pair_counts[(a, clusterer)]], axis=0)
                db = np.mean([ari_from_tables(counts @ P, ncls, nclu)
                              for P, ncls, nclu in pair_counts[(b, clusterer)]], axis=0)
                row["diff_ci_lo"], row["diff_ci_hi"] = np.percentile(
                    da - db, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
            rows.append(row)

    seed_block("ptbxl", load_ptbxl_seed_frame(), PTBXL_CONTRASTS)
    seed_block("mitbih", pd.read_csv(RES / "results_mitbih.csv"), MITBIH_CONTRASTS)

    fed = pd.read_csv(RES / "results_federated_seeds.csv")
    for rep in sorted(fed.representation.unique()):
        d = fed[fed.representation == rep]
        va = d[d.setting == "centralized"].sort_values("seed").ARI.to_numpy(float)
        vb = d[d.setting == "federated_noniid"].sort_values("seed").ARI.to_numpy(float)
        if np.allclose(va, vb):
            W, p = np.nan, np.nan
        else:
            W, p = wilcoxon(va, vb)
        rows.append({"dataset": "ptbxl-federated", "clusterer": "fedkmeans", "scaler": "power",
                     "rep_a": f"{rep}:centralized", "rep_b": f"{rep}:noniid", "n_seeds": len(va),
                     "mean_a": va.mean(), "mean_b": vb.mean(), "mean_diff": va.mean() - vb.mean(),
                     "wilcoxon_W": W, "wilcoxon_p": p,
                     "cliffs_delta": cliffs_delta(va, vb),
                     "rank_biserial": rank_biserial(va, vb)})

    out = pd.DataFrame(rows)
    out.to_csv(RES / "uncertainty_effects.csv", index=False)
    print(f"\n[effects] {len(out)} contrasts -> uncertainty_effects.csv")
    for _, r in out.iterrows():
        ci = (f"  diff 95% CI [{r.diff_ci_lo:+.3f}, {r.diff_ci_hi:+.3f}]"
              if "diff_ci_lo" in out.columns and pd.notna(r.get("diff_ci_lo")) else "")
        print(f"    {r.dataset:16s} {r.rep_a:22s} vs {r.rep_b:22s} "
              f"d={r.mean_diff:+.3f}  p={r.wilcoxon_p:.4g}  "
              f"cliff={r.cliffs_delta:+.2f}  rb={r.rank_biserial:+.2f}{ci}")
    return out


def imbalance_over_seeds(reps, y, groups):
    """The 9:1 SR:AF contrast repeated over ten seeds (subsample draw and k-means seed
    both move), so the co-headline claim carries a spread instead of a single draw."""
    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    for seed in config.SEEDS:
        sub_rng = np.random.default_rng(seed)
        sr = np.where(y == 0)[0]
        af = np.where(y == 1)[0]
        af_keep = sub_rng.permutation(af)[:len(sr) // 9]
        idx = np.sort(np.concatenate([sr, af_keep]))
        yi = y[idx]
        for rep, X in reps.items():
            Xs = PowerTransformer(method="yeo-johnson").fit_transform(X[idx])
            yp = KMeans(2, n_init=10, random_state=seed).fit_predict(Xs)
            rows.append({"representation": rep, "seed": seed,
                         "majority": np.bincount(yi).max() / len(yi),
                         "ARI": adjusted_rand_score(yi, yp),
                         "AMI": adjusted_mutual_info_score(yi, yp)})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "uncertainty_imbalance.csv", index=False)
    print(f"\n[imbalance] 9:1 SR:AF over {len(config.SEEDS)} seeds -> uncertainty_imbalance.csv")
    for rep, grp in out.groupby("representation", sort=True):
        for metric in METRICS:
            v = grp.sort_values("seed")[metric].to_numpy(float)
            lo, hi = bootstrap_ci(v, N_BOOT_SEED, rng)
            print(f"    {rep:13s} {metric} {v.mean():.3f}  sd={v.std(ddof=1):.3f}  "
                  f"95% CI [{lo:.3f}, {hi:.3f}]")
    return out


def main():
    seed_intervals()
    reps, y, groups = load_reps()
    _, pair_counts, counts = cohort_intervals(reps, y, groups)
    effect_sizes(pair_counts, counts)
    imbalance_over_seeds(reps, y, groups)


if __name__ == "__main__":
    main()
