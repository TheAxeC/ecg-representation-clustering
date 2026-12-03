"""Consolidate result CSVs -> publication figures (code/figures/*.pdf) + printed tables.

The figures are written to code/figures/ (regenerable, deposit-excluded); copy the four PDFs into
the manuscript's figures dir before rebuilding the PDF (the paper includes figures/figN_*.pdf).

File name to manuscript number, they are NOT the same order (floats sit inline, so they renumber
into reading order):
  fig1_ari_heatmap.pdf     -> manuscript Figure 1, PTB-XL ARI, representation x clusterer
  fig3_sep_vs_clust.pdf    -> manuscript Figure 2, supervised ceiling vs clustering ARI
  fig2_silhouette_trap.pdf -> manuscript Figure 3, ARI vs silhouette, sized by largest cluster
  fig4_federated.pdf       -> manuscript Figure 4, centralized / IID / non-IID

Every figure carries the intervals from uncertainty.py. Figure 1 annotates each cell with the
half-width of its patient-bootstrap interval; Figure 2 shows all five clusterers per representation
instead of the best one alone, with the interval on the best; Figure 4 has seed-interval error bars,
which is where the non-IID variability of the foundation embedding becomes visible. Colorblind-safe,
vector PDF, serif to match the elsarticle body text.

Also prints Table 1 (main benchmark) and the MIT-BIH / federated numbers for the manuscript, and the
sample sizes each caption has to state.
"""
from __future__ import annotations
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).resolve().parents[1] / "results"   # code/results
FIG = Path(__file__).resolve().parents[1] / "figures"   # code/figures (copy the 4 PDFs into the manuscript figures dir before rebuilding)
FIG.mkdir(parents=True, exist_ok=True)

# Referees asked for larger type and more contrast. The figures are included at 0.60 to 0.78
# linewidth, so type set here is reduced by that factor on the page: 11 pt here lands near 8 pt
# in print, which is the floor for a readable label.
plt.rcParams.update({"font.size": 11, "font.family": "serif", "axes.grid": False,
                     "axes.labelsize": 11, "axes.titlesize": 12,
                     "xtick.labelsize": 10, "ytick.labelsize": 10,
                     "legend.fontsize": 9, "axes.linewidth": 0.9,
                     "figure.dpi": 200, "savefig.bbox": "tight"})
CB = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
      "red": "#D55E00", "purple": "#CC79A7", "grey": "#666666"}

REPS = ["raw_flatten", "deep_ae", "rhythm_morph", "hubert_ecg", "ecgfounder"]
REP_LABEL = {"raw_flatten": "raw-flatten", "deep_ae": "conv-AE",
             "rhythm_morph": "hand-crafted", "hubert_ecg": "HuBERT-ECG",
             "ecgfounder": "ECGFounder"}
REP_COLOR = {"raw_flatten": CB["red"], "deep_ae": CB["orange"], "rhythm_morph": CB["green"],
             "hubert_ecg": CB["purple"], "ecgfounder": CB["blue"]}
REP_MARKER = {"raw_flatten": "o", "deep_ae": "s", "rhythm_morph": "^",
              "hubert_ecg": "D", "ecgfounder": "v"}
CLU = ["kmeans", "agglomerative", "spectral", "gmm", "hdbscan"]
CLU_LABEL = {"kmeans": "k-means", "agglomerative": "Ward", "spectral": "spectral",
             "gmm": "GMM", "hdbscan": "HDBSCAN"}
def load_ceilings():
    """Linear supervised ceilings, read from the baselines CSVs rather than held here. They used
    to be hard-coded, which left ECGFounder's the one number in the paper with no committed
    source; compare_strong.py now writes it like the others."""
    vals = {}
    for f in ("baselines", "baselines_learned", "baselines_foundation", "baselines_compare_strong"):
        path = RES / f"{f}.csv"
        if not path.exists():
            continue
        for _, r in pd.read_csv(path).iterrows():
            m = re.fullmatch(r"supervised_acc\[(\w+)\]", str(r["metric"]))
            if m:
                vals[m.group(1)] = float(r["value"])
    missing = [r for r in REPS if r not in vals]
    if missing:
        raise KeyError(f"no supervised ceiling for {missing}; run benchmark, arm_learned, "
                       "arm_foundation and compare_strong first")
    return {r: vals[r] for r in REPS}


CEILING = load_ceilings()

N_PTBXL = 2542           # records in the PTB-XL SR-vs-AF cohort
N_MITBIH = 3000          # beats in the MIT-BIH N-vs-V task
N_SEEDS = 10


def load_ptbxl_power():
    """One long df of PTB-XL rows at scaler=power, all 5 reps."""
    raw = pd.read_csv(RES / "results_raw.csv")
    learned = pd.read_csv(RES / "results_learned.csv")
    strong = pd.read_csv(RES / "results_compare_strong.csv")
    df = pd.concat([raw[raw.representation == "raw_flatten"],
                    learned[learned.representation == "deep_ae"],
                    strong[strong.representation.isin(["rhythm_morph", "hubert_ecg", "ecgfounder"])]],
                   ignore_index=True)
    return df[df.scaler == "power"]


def load_cohort_ci():
    """Patient-bootstrap intervals from uncertainty.py, keyed (representation, clusterer)."""
    path = RES / "uncertainty_cohort_ci.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Run `python -m experiments.uncertainty` first; the figures "
            "carry its intervals.")
    d = pd.read_csv(path)
    return {(r.representation, r.clusterer): (r.point, r.ci_lo, r.ci_hi) for _, r in d.iterrows()}


def load_seed_ci():
    """Seed intervals, keyed (dataset, representation, clusterer-or-setting)."""
    d = pd.read_csv(RES / "uncertainty_seed_ci.csv")
    d = d[d.metric == "ARI"]
    return {(r.dataset, r.representation, r.clusterer): (r["mean"], r.ci_lo, r.ci_hi)
            for _, r in d.iterrows()}


def fig1_heatmap(df, coh):
    """Manuscript Figure 1. Each cell states the ARI and the half-width of its interval."""
    M = np.full((len(REPS), len(CLU)), np.nan)
    for i, r in enumerate(REPS):
        for j, c in enumerate(CLU):
            v = df[(df.representation == r) & (df.clusterer == c)].ARI
            if len(v):
                M[i, j] = v.mean()
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(CLU)))
    ax.set_xticklabels([CLU_LABEL[c] for c in CLU])
    ax.set_yticks(range(len(REPS)))
    ax.set_yticklabels([REP_LABEL[r] for r in REPS])
    for i, r in enumerate(REPS):
        for j, c in enumerate(CLU):
            if np.isnan(M[i, j]):
                continue
            colour = "white" if M[i, j] < 0.55 else "black"
            ax.text(j, i - 0.12, f"{M[i, j]:.3f}", ha="center", va="center",
                    color=colour, fontsize=10)
            if (r, c) in coh:
                _, lo, hi = coh[(r, c)]
                ax.text(j, i + 0.22, f"$\\pm${(hi - lo) / 2:.3f}", ha="center", va="center",
                        color=colour, fontsize=8.5)
    cbar = fig.colorbar(im, ax=ax, label="ARI", fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=9)
    ax.set_title(f"PTB-XL SR-vs-AF clustering ARI ($n={N_PTBXL}$ records)")
    fig.savefig(FIG / "fig1_ari_heatmap.pdf")
    plt.close(fig)
    return M


def fig3_sep_vs_clust(df, coh):
    """Manuscript Figure 2. Referee 1 asked for more than five points: every clusterer is
    plotted per representation, so the within-representation spread is visible, and the best
    clusterer carries its patient-bootstrap interval."""
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    for r in REPS:
        per_clu = df[df.representation == r].groupby("clusterer").ARI.mean()
        x = CEILING[r]
        # Open circles are the other clusterers, offset a little in x so they do not sit on the
        # interval bar. Both they and the filled marker are the mean ARI over seeds, the same
        # quantity Table 1 reports and the same one uncertainty.py puts the interval on.
        ax.scatter([x - 0.011] * len(per_clu), per_clu.values, s=28, facecolors="none",
                   edgecolors=REP_COLOR[r], lw=1.1, zorder=2)
        best_clu = per_clu.idxmax()
        best, lo, hi = coh[(r, best_clu)]
        ax.errorbar(x, best, yerr=[[best - lo], [hi - best]], fmt="none",
                    ecolor=REP_COLOR[r], elinewidth=1.6, capsize=4, zorder=3)
        ax.scatter(x, best, s=95, color=REP_COLOR[r], marker=REP_MARKER[r],
                   edgecolors="black", linewidths=0.6, zorder=4, label=REP_LABEL[r])
        ax.annotate(REP_LABEL[r], (x, best), textcoords="offset points",
                    xytext=(8, 6), fontsize=10)
    ax.plot([0.5, 1], [0.5, 1], ls="--", color=CB["grey"], lw=0.9, zorder=0,
            label="parity (ceiling = ARI)")
    ax.set_xlabel("supervised ceiling (patient-grouped accuracy)")
    ax.set_ylabel("clustering ARI")
    ax.set_xlim(0.45, 1.04)
    ax.set_ylim(-0.08, 1.02)
    ax.set_title("Separability is not clusterability\n"
                 "filled = best clusterer, 95% patient-bootstrap interval; open = the other four")
    handles, labs = ax.get_legend_handles_labels()
    parity = [(h, l) for h, l in zip(handles, labs) if l.startswith("parity")]
    if parity:
        ax.legend([parity[0][0]], [parity[0][1]], loc="upper left", framealpha=0.95)
    fig.savefig(FIG / "fig3_sep_vs_clust.pdf")
    plt.close(fig)


def fig2_silhouette_trap(df):
    """Manuscript Figure 3."""
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    for r in REPS:
        d = df[df.representation == r]
        ax.scatter(d.silhouette, d.ARI, s=26 + 150 * d.largest_cluster_frac,
                   alpha=0.6, label=REP_LABEL[r], color=REP_COLOR[r],
                   marker=REP_MARKER[r], edgecolors="black", linewidths=0.5)
    ax.set_xlabel("silhouette (internal index)")
    ax.set_ylabel("ARI (external, chance-corrected)")
    ax.axhline(0, color=CB["grey"], lw=0.8)
    ax.set_title("The silhouette trap\nmarker size = largest-cluster fraction")
    ax.legend(loc="center right", framealpha=0.95, markerscale=0.6)
    fig.savefig(FIG / "fig2_silhouette_trap.pdf")
    plt.close(fig)


def fig4_federated(seed_ci):
    """Manuscript Figure 4, with seed-interval error bars across the ten client partitions."""
    fed = pd.read_csv(RES / "results_federated.csv")
    piv = fed.pivot(index="representation", columns="setting", values="ARI_mean")
    order = ["ecgfounder", "rhythm_morph", "hubert_ecg", "raw_flatten"]
    cols = ["centralized", "federated_iid", "federated_noniid"]
    labels = ["centralized", "federated IID", "federated non-IID"]
    x = np.arange(len(order))
    w = 0.26
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for k, (c, lab) in enumerate(zip(cols, labels)):
        heights = [piv.loc[r, c] for r in order]
        err = [[0.0] * len(order), [0.0] * len(order)]
        for i, r in enumerate(order):
            key = ("ptbxl-federated", r, c)
            if key in seed_ci:
                mean, lo, hi = seed_ci[key]
                err[0][i] = max(0.0, mean - lo)
                err[1][i] = max(0.0, hi - mean)
        ax.bar(x + (k - 1) * w, heights, w, label=lab,
               color=[CB["blue"], CB["green"], CB["orange"]][k],
               edgecolor="black", linewidth=0.5,
               yerr=err, capsize=3.5, error_kw={"elinewidth": 1.2, "ecolor": "black"})
    ax.set_xticks(x)
    ax.set_xticklabels([REP_LABEL[r] for r in order])
    ax.set_ylabel("ARI")
    ax.set_title(f"Federated robustness, 10 clients, {N_SEEDS} seeds\n"
                 "error bars are 95% bootstrap intervals over seeds")
    ax.legend(loc="upper right")
    ax.set_ylim(0, 1)
    fig.savefig(FIG / "fig4_federated.pdf")
    plt.close(fig)
    return piv


def print_caption_facts(coh, seed_ci):
    """Referee 3 asked for sample sizes in the captions. These are the numbers each one states."""
    print("\n=== caption facts (sample sizes and intervals the captions must state) ===")
    print(f"  Figure 1 (fig1_ari_heatmap)     : n = {N_PTBXL} records, {N_SEEDS} seeds, power scaling;"
          " cell annotation is the mean ARI over the half-width of its 95% patient-bootstrap interval")
    print(f"  Figure 2 (fig3_sep_vs_clust)    : n = {N_PTBXL} records; five clusterers per"
          " representation, interval on the best clusterer")
    print(f"  Figure 3 (fig2_silhouette_trap) : n = {N_PTBXL} records, all"
          f" {len(REPS) * len(CLU)} representation-by-clusterer cells")
    print(f"  Figure 4 (fig4_federated)       : n = {N_PTBXL} records over 10 simulated sites,"
          f" {N_SEEDS} seeds; error bars are 95% bootstrap intervals over seeds")
    print(f"  Table 3 (MIT-BIH)               : n = {N_MITBIH} beats from 47 records")
    print("\n  non-IID intervals, the reason Figure 4 needs error bars:")
    for r in ["ecgfounder", "rhythm_morph"]:
        mean, lo, hi = seed_ci[("ptbxl-federated", r, "federated_noniid")]
        print(f"    {REP_LABEL[r]:13s} {mean:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  width={hi - lo:.3f}")


def main():
    df = load_ptbxl_power()
    coh = load_cohort_ci()
    seed_ci = load_seed_ci()
    M = fig1_heatmap(df, coh)
    fig2_silhouette_trap(df)
    fig3_sep_vs_clust(df, coh)
    fed = fig4_federated(seed_ci)

    print("\n=== TABLE 1  PTB-XL mean ARI (power) + supervised ceiling ===")
    t1 = pd.DataFrame(M, index=[REP_LABEL[r] for r in REPS], columns=CLU).round(3)
    t1["sup_ceiling"] = [CEILING[r] for r in REPS]
    print(t1.to_string())

    print("\n=== TABLE 1 headline cells with the patient-bootstrap interval ===")
    for r in REPS:
        per_clu = df[df.representation == r].groupby("clusterer").ARI.mean()
        best_clu = per_clu.idxmax()
        point, lo, hi = coh[(r, best_clu)]
        print(f"  {REP_LABEL[r]:12s} {CLU_LABEL[best_clu]:9s} ARI={point:.3f} "
              f"95% CI [{lo:.3f}, {hi:.3f}]")

    print("\n=== silhouette trap exemplars (power) ===")
    for r in ["raw_flatten", "rhythm_morph"]:
        for c in ["agglomerative", "kmeans"]:
            d = df[(df.representation == r) & (df.clusterer == c)]
            print(f"  {REP_LABEL[r]:11s}/{c:13s} ARI={d.ARI.mean():.3f} "
                  f"sil={d.silhouette.mean():.3f} largest={d.largest_cluster_frac.mean():.2f}")

    print("\n=== scaler sensitivity (rhythm_morph & ecgfounder, mean ARI over clusterers) ===")
    raw = pd.read_csv(RES / "results_raw.csv"); strong = pd.read_csv(RES / "results_compare_strong.csv")
    print("  rhythm_morph:", raw[raw.representation == "rhythm_morph"].groupby("scaler").ARI.mean().round(3).to_dict())
    print("  ecgfounder  :", strong[strong.representation == "ecgfounder"].groupby("scaler").ARI.mean().round(3).to_dict())

    print("\n=== TABLE 2 federated ARI ===")
    print(fed.round(3).to_string())

    print("\n=== MIT-BIH (power, mean ARI) ===")
    mit = pd.read_csv(RES / "results_mitbih.csv")
    mp = mit[mit.scaler == "power"].pivot_table(index="clusterer", columns="representation", values="ARI", aggfunc="mean")
    print(mp.round(3).to_string())

    print_caption_facts(coh, seed_ci)
    print(f"\nwrote figures to {FIG}")


if __name__ == "__main__":
    main()
