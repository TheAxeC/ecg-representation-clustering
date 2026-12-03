"""Is the label information off the dominant axes, or absent? An out-of-fold test.

The supervised ceiling says how much of the label a probe recovers; the ARI says how much an
unsupervised partition recovers. When the first is high and the second is low, the usual reading is
that the discriminative direction exists but lies away from the axes that dominate the variance.
This driver tests that reading directly instead of asserting it.

Projecting on a discriminant fitted with every label and then clustering the projection would
recover the labels by construction and would show nothing. So the discriminant is fitted on the
training patients of a patient-grouped split and the HELD-OUT patients are projected onto it, then
clustered without labels. The comparison is k-means on the same held-out records in their native
representation. The gap between the two is the part of the failure that is geometry rather than
missing information.

Writes results/supervised_axis.csv. Run from code/:  python3 -m experiments.supervised_axis
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import PowerTransformer

from core import config

RES = config.RESULTS_DIR
N_FOLDS = 5


def load_reps():
    f = np.load(config.PTBXL_DIR / "_feats_2542_lr.npz")
    recs = pickle.load(open(config.PTBXL_DIR / "_cohort_0_lr.pkl", "rb"))
    y = np.array([r.label for r in recs])
    groups = np.array([r.patient_id for r in recs])
    reps = {"raw_flatten": f["raw"], "rhythm_morph": f["rhythm"],
            "hubert_ecg": np.load(config.PTBXL_DIR / "_hubert_emb.npy"),
            "ecgfounder": np.load(config.PTBXL_DIR / "_ecgfounder_emb_up100.npy")}
    ae = config.PTBXL_DIR / "_deep_ae_emb.npy"
    if ae.exists():
        reps["deep_ae"] = np.load(ae)
    return reps, y, groups


def main():
    reps, y, groups = load_reps()
    rows = []
    for rep, X in reps.items():
        Xs = PowerTransformer(method="yeo-johnson").fit_transform(X)
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=0)
        for fold, (tr, te) in enumerate(cv.split(Xs, y, groups)):
            lda = LinearDiscriminantAnalysis(n_components=1).fit(Xs[tr], y[tr])
            Z = lda.transform(Xs[te])
            for seed in config.SEEDS:
                proj = adjusted_rand_score(y[te], KMeans(2, n_init=10, random_state=seed)
                                           .fit_predict(Z))
                native = adjusted_rand_score(y[te], KMeans(2, n_init=10, random_state=seed)
                                             .fit_predict(Xs[te]))
                rows.append({"representation": rep, "fold": fold, "seed": seed,
                             "n_test": len(te),
                             "ARI_supervised_axis": proj, "ARI_native": native})
        print(f"  {rep} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "supervised_axis.csv", index=False)
    summ = df.groupby("representation")[["ARI_native", "ARI_supervised_axis"]].agg(["mean", "std"])
    print("\nOut-of-fold ARI on held-out patients, k-means, power scaling "
          f"({N_FOLDS} folds x {len(config.SEEDS)} seeds):\n")
    print(summ.round(3).to_string())
    print("\nThe gap is the part of the failure that is geometry rather than missing information.")


if __name__ == "__main__":
    main()
