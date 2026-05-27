import pandas as pd
import numpy as np
import pytest
from pathlib import Path
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "data" / "user_data.csv"


@pytest.fixture
def interactions():
    return pd.read_csv(CSV_PATH)


@pytest.fixture
def pivot(interactions):
    return interactions.pivot_table(
        index="user_id", columns="song_id", values="play_count", fill_value=0,
    )


def test_csv_structure(interactions):
    assert {"user_id", "song_id", "play_count", "last_played"} <= set(interactions.columns)


def test_pivot_no_nulls(pivot):
    assert pivot.isna().sum().sum() == 0


def test_knn_fit(pivot):
    normalized = normalize(pivot.values, norm="l2", axis=0)
    knn = NearestNeighbors(metric="cosine", n_neighbors=3)
    knn.fit(normalized.T)
    assert knn.n_samples_fit_ > 0


def test_recommend_valid_user(pivot):
    from src.model import train_knn, recomendar_para_usuario
    knn, norm = train_knn(pivot, n_neighbors=5)
    uid = pivot.index[0]
    recs = recomendar_para_usuario(uid, pivot, knn, norm, k=5)
    assert isinstance(recs, list)


def test_recommend_invalid_user(pivot):
    from src.model import train_knn, recomendar_para_usuario
    knn, norm = train_knn(pivot, n_neighbors=5)
    recs = recomendar_para_usuario(999999, pivot, knn, norm, k=5)
    assert recs == []


def test_hit_rate_nonnegative(pivot):
    from src.model import train_knn, hit_rate_at_k
    knn, norm = train_knn(pivot, n_neighbors=5)
    hr = hit_rate_at_k(pivot, knn, norm, k=10)
    assert 0.0 <= hr <= 1.0
