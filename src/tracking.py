"""
Etapa 3 — MLflow experiment tracking with SQLite backend.

Logs hyperparameters, metrics, and artifacts for each
KNN configuration to enable comparison in MLflow UI.
"""
import json
import logging
import os
from functools import lru_cache
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.preprocessing import normalize

from src.model import train_knn, hit_rate_at_k

log = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent


@lru_cache(maxsize=1)
def _tracking_uri() -> str:
    return os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{BASE_DIR / 'mlflow.db'}"


def run_tracked_experiment(pivot: pd.DataFrame, n_neighbors: int, k: int):
    mlflow.set_tracking_uri(_tracking_uri())
    mlflow.set_experiment("playcatch-recsys")

    knn, normalized = train_knn(pivot, n_neighbors=n_neighbors)
    hr = hit_rate_at_k(pivot, knn, normalized, k=k)

    with mlflow.start_run(run_name=f"knn_n{n_neighbors}_k{k}"):
        mlflow.log_params({
            "n_neighbors": n_neighbors,
            "k": k,
            "norm": "l2",
            "n_users": pivot.shape[0],
            "n_songs": pivot.shape[1],
        })
        mlflow.log_metric("hit_rate_at_k", hr)

        idx_path = BASE_DIR / "song_to_idx.json"
        if idx_path.exists():
            mlflow.log_artifact(str(idx_path))

        mlflow.sklearn.log_model(knn, "model")

    log.info("Tracked: n_neighbors=%d k=%d hit_rate=%.4f", n_neighbors, k, hr)
    return hr


def main():
    logging.basicConfig(
        level=logging.INFO,
        format='{"time":"%(asctime)s","level":"%(levelname)s","msg":"%(message)s"}',
    )

    pivot_path = BASE_DIR / "data" / "pivot_matrix.csv"
    if not pivot_path.exists():
        log.warning("Run eda.py first")
        return

    pivot = pd.read_csv(pivot_path, index_col=0)
    pivot.columns = pivot.columns.astype(int)

    configs = [
        (3, 5), (5, 5), (5, 10), (10, 10),
    ]

    results = []
    for n, k in configs:
        hr = run_tracked_experiment(pivot, n, k)
        results.append({"n_neighbors": n, "k": k, "hit_rate": hr})

    best = max(results, key=lambda r: r["hit_rate"])
    log.info("Best: n_neighbors=%d k=%d hit_rate=%.4f", best["n_neighbors"], best["k"], best["hit_rate"])


if __name__ == "__main__":
    main()
