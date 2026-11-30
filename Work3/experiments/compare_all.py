"""
Cross-algorithm clustering comparison — Section 1.1.2.

Auto-discovers every `results/<algo>/<dataset>/summary.csv` (works right now on
DBSCAN + BIRCH and automatically includes K-Means, G-Means, K-Prototypes, FCM
once teammates merge their branches).

Outputs → results/comparison/
  - best_per_dataset.csv
  - best_tables.md
  - metric_agreement.csv
  - plots/comparison_external_<dataset>.png
  - plots/comparison_internal_<dataset>.png
  - plots/runtime_memory_scaling.png
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.plotting import SAVE_KWARGS  # also applies shared rcParams

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
OUT_DIR = RESULTS_DIR / "comparison"
PLOT_DIR = OUT_DIR / "plots"

SKIP_DIRS = {"pca", "isomap", "comparison", "reduced"}
DATASET_ORDER = ["glass", "soybean", "hypothyroid"]  # sorted by N (214, 683, 3772)
ALGO_ORDER = ["dbscan", "birch", "kmeans", "ikmeans", "clarans", "fcm"]

METRICS_INFO = [
    ("silhouette", "Silhouette (↑)", True),
    ("davies_bouldin", "Davies–Bouldin (↓)", False),
    ("calinski_harabasz", "Calinski–Harabasz (↑)", True),
    ("ari", "ARI (↑)", True),
    ("nmi", "NMI (↑)", True),
    ("purity", "Purity (↑)", True),
    ("f1_macro", "F1-macro (↑)", True),
]


def _parse_is_best(series: pd.Series) -> pd.Series:
    """Strictly parse boolean `is_best` flags (handles bools and strings safely)."""
    def _to_bool(val):
        if pd.isna(val):
            return False
        if isinstance(val, (bool, np.bool_)):
            return bool(val)
        s = str(val).strip().lower()
        if s in {"true", "1", "yes"}:
            return True
        if s in {"false", "0", "no"}:
            return False
        raise ValueError(f"Unrecognized is_best value: {val!r}")
    return series.map(_to_bool)


def load_best_results() -> pd.DataFrame:
    frames = []
    for path in sorted(RESULTS_DIR.glob("*/*/summary.csv")):
        if path.parent.parent.name in SKIP_DIRS:
            continue
        df = pd.read_csv(path)
        if "is_best" not in df.columns:
            raise ValueError(f"Missing 'is_best' column in {path}")
        best = df[_parse_is_best(df["is_best"])]
        if len(best) != 1:
            raise ValueError(f"Expected exactly 1 is_best==True row in {path}, found {len(best)}")
        frames.append(best)
    if not frames:
        raise FileNotFoundError(f"No summary.csv files found under {RESULTS_DIR}")

    combined = pd.concat(frames, ignore_index=True)
    algos = [a for a in ALGO_ORDER if a in combined["algorithm"].values]
    algos += sorted(set(combined["algorithm"]) - set(algos))
    combined["dataset"] = pd.Categorical(combined["dataset"], categories=DATASET_ORDER, ordered=True)
    combined["algorithm"] = pd.Categorical(combined["algorithm"], categories=algos, ordered=True)
    return combined.sort_values(["dataset", "algorithm"]).reset_index(drop=True)


def _fmt(row: pd.Series, col: str, decimals: int = 3) -> str:
    mean, std = row.get(f"{col}_mean", np.nan), row.get(f"{col}_std", np.nan)
    if pd.isna(mean):
        return "—"
    if pd.isna(std) or std == 0:
        return f"{mean:.{decimals}f}"
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def write_markdown_tables(best_df: pd.DataFrame, path: Path) -> None:
    lines = [
        "# Cross-Algorithm Comparison (Best Config per Dataset)\n",
        "> Internal metrics are Euclidean on non-noise samples; external metrics compare against `y_true` post-hoc "
        "(Macro-F1 after maximum-overlap Hungarian alignment).\n",
    ]
    cols = [
        ("Algorithm", lambda r: f"`{r['algorithm']}`"),
        ("k", lambda r: _fmt(r, "n_clusters_found", 1)),
        ("Noise%", lambda r: _fmt(r, "noise_pct", 1)),
        ("Silhouette", lambda r: _fmt(r, "silhouette")),
        ("DBI", lambda r: _fmt(r, "davies_bouldin")),
        ("CH", lambda r: _fmt(r, "calinski_harabasz", 1)),
        ("ARI", lambda r: _fmt(r, "ari")),
        ("NMI", lambda r: _fmt(r, "nmi")),
        ("Purity", lambda r: _fmt(r, "purity")),
        ("F1-macro", lambda r: _fmt(r, "f1_macro")),
        ("Fit Time (s)", lambda r: _fmt(r, "runtime_sec", 4)),
        ("Mem (MiB)", lambda r: _fmt(r, "peak_memory_mb", 2)),
    ]
    for ds, grp in best_df.groupby("dataset", observed=True):
        lines.append(f"## {ds}\n")
        lines.append("| " + " | ".join(h for h, _ in cols) + " |")
        lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for _, row in grp.iterrows():
            lines.append("| " + " | ".join(fn(row) for _, fn in cols) + " |")
        lines.append("")
    path.write_text("\n".join(lines))


def build_metric_agreement(best_df: pd.DataFrame) -> pd.DataFrame:
    """Winning algorithm per metric across each sweep's selected best configuration."""
    rows = []
    for ds, grp in best_df.groupby("dataset", observed=True):
        row = {"dataset": ds, "scope": "selected_best_configs"}
        for key, _, higher_better in METRICS_INFO:
            valid = grp.dropna(subset=[f"{key}_mean"])
            if valid.empty:
                row[key] = "—"
            else:
                idx = valid[f"{key}_mean"].idxmax() if higher_better else valid[f"{key}_mean"].idxmin()
                winner = valid.loc[idx]
                row[key] = f"{winner['algorithm']} ({winner[f'{key}_mean']:.3f})"
        rows.append(row)
    return pd.DataFrame(rows)


def plot_external_bars(best_df: pd.DataFrame) -> None:
    ext_metrics = [("ari", "ARI"), ("nmi", "NMI"), ("purity", "Purity"), ("f1_macro", "F1-macro")]
    for ds, grp in best_df.groupby("dataset", observed=True):
        algos = grp["algorithm"].astype(str).tolist()
        x = np.arange(len(ext_metrics))
        width = 0.75 / max(len(algos), 1)

        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        for i, (_, row) in enumerate(grp.iterrows()):
            vals = [row[f"{m}_mean"] for m, _ in ext_metrics]
            errs = [0.0 if pd.isna(row[f"{m}_std"]) else row[f"{m}_std"] for m, _ in ext_metrics]
            offset = (i - (len(algos) - 1) / 2) * width
            ax.bar(x + offset, vals, width, yerr=errs, capsize=3, label=str(row["algorithm"]).upper())

        ax.set_xticks(x)
        ax.set_xticklabels([label for _, label in ext_metrics])
        ax.set_ylabel("Score")
        ax.set_ylim(min(0.0, ax.get_ylim()[0]), 1.05)
        ax.set_title(f"External Clustering Metrics — {ds}")
        ax.legend()
        plt.tight_layout()
        plt.savefig(PLOT_DIR / f"comparison_external_{ds}.png", **SAVE_KWARGS)
        plt.close(fig)


def plot_internal_bars(best_df: pd.DataFrame) -> None:
    int_metrics = [
        ("silhouette", "Silhouette (↑)"),
        ("davies_bouldin", "Davies–Bouldin (↓)"),
        ("calinski_harabasz", "Calinski–Harabasz (↑)"),
    ]
    for ds, grp in best_df.groupby("dataset", observed=True):
        algos = [a.upper() for a in grp["algorithm"].astype(str)]
        x = np.arange(len(algos))
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, (m, label) in zip(axes, int_metrics):
            vals = grp[f"{m}_mean"].to_numpy(dtype=float)
            errs = grp[f"{m}_std"].fillna(0.0).to_numpy(dtype=float)
            finite = np.isfinite(vals)
            if finite.any():
                ax.bar(x[finite], vals[finite], yerr=errs[finite], capsize=3,
                       color="steelblue", edgecolor="white")
            for idx in np.where(~finite)[0]:
                ax.text(idx, 0.02, "N/A", ha="center", va="bottom", fontsize=9, color="gray")
            ax.set_xticks(x)
            ax.set_xticklabels(algos, rotation=30, ha="right")
            ax.set_title(label)
        fig.suptitle(f"Internal Clustering Metrics — {ds}", fontsize=13)
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig(PLOT_DIR / f"comparison_internal_{ds}.png", **SAVE_KWARGS)
        plt.close(fig)


def plot_resource_scaling(best_df: pd.DataFrame) -> None:
    ds_labels = {"glass": "glass\n(214×9)", "soybean": "soybean\n(683×99)", "hypothyroid": "hypothyroid\n(3772×51)"}
    present_ds = [d for d in DATASET_ORDER if d in best_df["dataset"].astype(str).values]
    algos = best_df["algorithm"].cat.categories.tolist()
    x = np.arange(len(present_ds))
    width = 0.75 / max(len(algos), 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, algo in enumerate(algos):
        sub = best_df[best_df["algorithm"] == algo].set_index("dataset")
        times = [sub.loc[d, "runtime_sec_mean"] if d in sub.index else np.nan for d in present_ds]
        t_err = [0.0 if (d not in sub.index or pd.isna(sub.loc[d, "runtime_sec_std"]))
                 else sub.loc[d, "runtime_sec_std"] for d in present_ds]
        mems = [sub.loc[d, "peak_memory_mb_mean"] if d in sub.index else np.nan for d in present_ds]
        m_err = [0.0 if (d not in sub.index or pd.isna(sub.loc[d, "peak_memory_mb_std"]))
                 else sub.loc[d, "peak_memory_mb_std"] for d in present_ds]
        offset = (i - (len(algos) - 1) / 2) * width
        ax1.bar(x + offset, times, width, yerr=t_err, capsize=2, label=algo.upper())
        ax2.bar(x + offset, mems, width, yerr=m_err, capsize=2, label=algo.upper())

    for ax, ylabel, title in [
        (ax1, "Fit Time (sec)", "Across-Dataset Fit Time"),
        (ax2, "Peak Traced Memory (MiB)", "Across-Dataset Peak Traced Memory"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels([ds_labels.get(d, d) for d in present_ds])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()

    plt.tight_layout()
    plt.savefig(PLOT_DIR / "runtime_memory_scaling.png", **SAVE_KWARGS)
    plt.close(fig)


def main():
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    best_df = load_best_results()
    best_df.to_csv(OUT_DIR / "best_per_dataset.csv", index=False)
    write_markdown_tables(best_df, OUT_DIR / "best_tables.md")

    agreement_df = build_metric_agreement(best_df)
    agreement_df.to_csv(OUT_DIR / "metric_agreement.csv", index=False)

    plot_external_bars(best_df)
    plot_internal_bars(best_df)
    plot_resource_scaling(best_df)

    algos = best_df["algorithm"].cat.categories.tolist()
    print(f"Compared {len(algos)} algorithm(s): {algos}")
    print("\nMetric agreement (winner per metric across selected best configs):")
    print(agreement_df.to_string(index=False))
    print(f"\nSaved tables & plots → {OUT_DIR}")


if __name__ == "__main__":
    main()
