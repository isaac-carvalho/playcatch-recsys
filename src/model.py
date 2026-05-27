"""
Etapa 2 — KNN item-based recommendation model.

Trains NearestNeighbors with cosine similarity on the
user-song interaction matrix. Includes leave-one-out
validation computing hit_rate@k.
"""
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

log = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
ALLOWED_MODEL_DIR = BASE_DIR / "models"


def train_knn(pivot: pd.DataFrame, n_neighbors: int = 5) -> tuple[NearestNeighbors, np.ndarray]:
    normalized = normalize(pivot.values, norm="l2", axis=0)
    knn = NearestNeighbors(metric="cosine", n_neighbors=min(n_neighbors, normalized.shape[1] - 1))
    knn.fit(normalized.T)
    return knn, normalized


def recomendar_para_usuario(
    user_id: int,
    pivot: pd.DataFrame,
    knn: NearestNeighbors,
    normalized: np.ndarray,
    k: int = 5,
) -> list[int]:
    if user_id not in pivot.index:
        return []

    user_row = pivot.loc[user_id]
    heard = set(user_row[user_row > 0].index)
    scores: dict[int, float] = {}

    for song_id in heard:
        idx = list(pivot.columns).index(song_id)
        distances, indices = knn.kneighbors(normalized[:, idx].reshape(1, -1))
        for dist, neighbor_idx in zip(distances[0], indices[0]):
            neighbor_song = pivot.columns[neighbor_idx]
            if neighbor_song in heard:
                continue
            scores[neighbor_song] = scores.get(neighbor_song, 0) + (1 - dist)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [song_id for song_id, _ in ranked[:k]]


def hit_rate_at_k(pivot: pd.DataFrame, knn: NearestNeighbors, normalized: np.ndarray, k: int = 10) -> float:
    hits = 0
    total = 0

    for user_id in pivot.index:
        user_row = pivot.loc[user_id]
        heard = user_row[user_row > 0]
        if len(heard) < 2:
            continue

        hidden = heard.idxmax()
        masked = pivot.copy()
        masked.loc[user_id, hidden] = 0

        recs = recomendar_para_usuario(user_id, masked, knn, normalized, k=k)
        if hidden in recs:
            hits += 1
        total += 1

    return hits / total if total > 0 else 0.0


def save_model(knn: NearestNeighbors, path: Path):
    # R6: only save to validated path within allowed directory
    resolved = path.resolve()
    if not str(resolved).startswith(str(ALLOWED_MODEL_DIR.resolve())):
        raise ValueError(f"Model path {resolved} outside allowed directory")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(knn, resolved)
    log.info("Model saved to %s", resolved)


def load_model(path: Path) -> NearestNeighbors:
    resolved = path.resolve()
    if not str(resolved).startswith(str(ALLOWED_MODEL_DIR.resolve())):
        raise ValueError(f"Model path {resolved} outside allowed directory")
    return joblib.load(resolved)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format='{"time":"%(asctime)s","level":"%(levelname)s","msg":"%(message)s"}',
    )

    pivot_path = BASE_DIR / "data" / "pivot_matrix.csv"
    if not pivot_path.exists():
        log.warning("Run eda.py first to generate pivot matrix")
        return

    pivot = pd.read_csv(pivot_path, index_col=0)
    pivot.columns = pivot.columns.astype(int)

    for n in [3, 5, 10]:
        knn, normalized = train_knn(pivot, n_neighbors=n)
        hr = hit_rate_at_k(pivot, knn, normalized, k=10)
        log.info("n_neighbors=%d hit_rate@10=%.4f", n, hr)

    # Save best (n=5 as default)
    knn, normalized = train_knn(pivot, n_neighbors=5)
    ALLOWED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    save_model(knn, ALLOWED_MODEL_DIR / "knn_model.joblib")

    song_to_idx = {str(col): idx for idx, col in enumerate(pivot.columns)}
    with open(BASE_DIR / "song_to_idx.json", "w") as f:
        json.dump(song_to_idx, f)
    log.info("song_to_idx.json saved")


if __name__ == "__main__":
    main()
