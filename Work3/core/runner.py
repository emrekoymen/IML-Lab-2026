"""
The experiment loop shared by all experiments/run_<algo>.py scripts.

For one algorithm and one dataset it runs every config in the grid with every seed, saves all runs
to runs.csv and their averages to summary.csv, and marks the best config (is_best) using internal
metrics only.
"""

import json
import sys
import time
import tracemalloc
from operator import itemgetter
from pathlib import Path

import numpy as np
import pandas as pd

from core.metrics import build_confusion_matrix, evaluate_clustering
from core.plotting import plot_confusion_matrix
from core.preprocessing import load_preprocessed

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
DATASETS = ["glass", "hypothyroid", "soybean"]
METRICS = ["n_clusters_found", "noise_count", "noise_pct", "silhouette", "davies_bouldin",
           "calinski_harabasz", "ari", "nmi", "purity", "f1_macro"]


def measure(fn):
    """Runs fn() and returns its result, how long it took and its peak memory in MiB."""
    tracemalloc.start()
    start = time.perf_counter()
    result = fn()
    seconds = time.perf_counter() - start
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return result, seconds, peak / 1024 ** 2


def build_model(model_cls, params, seed):
    #deterministic algorithms (DBSCAN, BIRCH) run once with seed=None and take no random_state
    if seed is None:
        return model_cls(**params)
    return model_cls(**params, random_state=seed)


def results_dir(algo, dataset):
    path = RESULTS_DIR / algo / dataset
    (path / "plots").mkdir(parents=True, exist_ok=True)
    return path


def run_experiment_suite(algo, model_cls, dataset, grid, seeds=None):
    X, y_true, _ = load_preprocessed(dataset)
    out_dir = results_dir(algo, dataset)

    rows = []
    for config_id, params in enumerate(grid):
        for seed in seeds or [None]:
            model = build_model(model_cls, params, seed)
            labels, seconds, memory = measure(lambda: model.fit_predict(X))
            rows.append({
                "dataset": dataset,
                "algorithm": algo,
                "config_id": config_id,
                "params_json": json.dumps(params, sort_keys=True),
                "seed": seed,
                "runtime_sec": round(seconds, 4),
                "peak_memory_mb": round(memory, 3),
                "extra_json": json.dumps(getattr(model, "extra_info_", {})),
                **evaluate_clustering(X, labels, y_true),
            })
    runs = pd.DataFrame(rows)
    runs.to_csv(out_dir / "runs.csv", index=False)

    stats = {f"{m}_{s}": (m, s) for m in METRICS + ["runtime_sec", "peak_memory_mb"] for s in ("mean", "std")}
    summary = (runs.groupby(["dataset", "algorithm", "config_id", "params_json"], as_index=False)
                   .agg(**stats, n_runs=("config_id", "count")))

    # best config = highest silhouette among configs with >= 2 clusters and <= 30% noise
    valid = summary[(summary["n_clusters_found_mean"] >= 2) & (summary["noise_pct_mean"] <= 30.0)
                    & summary["silhouette_mean"].notna()]
    best_idx = valid["silhouette_mean"].idxmax() if len(valid) else summary["ari_mean"].idxmax()
    summary["is_best"] = summary.index == best_idx
    summary.to_csv(out_dir / "summary.csv", index=False)

    best = summary.loc[best_idx]
    best_model = build_model(model_cls, json.loads(best["params_json"]), seeds[0] if seeds else None)
    best_labels = best_model.fit_predict(X)
    np.save(out_dir / "best_labels.npy", best_labels)
    plot_confusion_matrix(build_confusion_matrix(y_true, best_labels),
                          f"{algo.upper()} - {dataset} (best config)", out_dir / "plots" / "cm.png")
    print(f"[{algo}/{dataset}] Done. Best config_id={best['config_id']}  "
          f"silhouette={best['silhouette_mean']:.3f}  ari={best['ari_mean']:.3f}")
    return summary


def run_sweeps(algo, model_cls, build_grid, seeds=None, after=None):
    """The main of every run_<algo>.py. You can pass dataset names on the command line, otherwise
    it runs all three. `after(dataset)` draws the algorithm's own plots once the sweep is saved.
    """
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    for dataset in sys.argv[1:] or DATASETS:
        grid = build_grid(dataset)
        n_seeds = len(seeds) if seeds else 1
        print(f"\n{'=' * 60}\n{algo.upper()} - {dataset}: {len(grid)} configs x {n_seeds} seeds\n{'=' * 60}")
        run_experiment_suite(algo, model_cls, dataset, grid, seeds)
        if after:
            after(dataset)


def unique(configs):
    return list({json.dumps(c, sort_keys=True): c for c in configs}.values())


def load_results(algo, dataset):
    path = RESULTS_DIR / algo / dataset
    return pd.read_csv(path / "summary.csv"), pd.read_csv(path / "runs.csv")


def add_json_columns(df, json_col, keys):
    """Pulls the given keys out of a JSON column (params_json or extra_json) into their own columns."""
    parsed = df[json_col].map(json.loads)
    for key in keys:
        df[key] = parsed.map(itemgetter(key))
    return df


def mean_std(row, col, decimals=3):
    """Formats a 'mean ± std' cell for the markdown tables."""
    mean, std = row.get(f"{col}_mean", np.nan), row.get(f"{col}_std", np.nan)
    if pd.isna(mean):
        return "n/a"
    if pd.isna(std) or std == 0:
        return f"{mean:.{decimals}f}"
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"
