"""
Etapa 1 — Exploratory data analysis on music streaming interactions.

Loads CSV, cleans data, computes descriptive statistics,
and builds the user-song interaction pivot matrix.
"""
import json
import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "data" / "user_data.csv"


def load_and_clean(csv_path: Path) -> pd.DataFrame:
    interactions = pd.read_csv(csv_path)
    interactions["last_played"] = pd.to_datetime(interactions["last_played"])
    interactions = interactions.drop_duplicates(subset=["user_id", "song_id"], keep="last")
    interactions = interactions.dropna(subset=["user_id", "song_id", "play_count"])
    log.info("Loaded %d interactions after cleaning", len(interactions))
    return interactions


def descriptive_stats(interactions: pd.DataFrame) -> dict:
    stats = interactions["play_count"].describe().to_dict()
    log.info("play_count stats: mean=%.1f, median=%.1f, max=%d",
             stats["mean"], stats["50%"], stats["max"])
    return stats


def top_songs(interactions: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    top = interactions.groupby("song_id")["play_count"].sum().nlargest(n).reset_index()
    top.columns = ["song_id", "total_plays"]
    log.info("Top %d songs: %s", n, top["song_id"].tolist())
    return top


def top_users(interactions: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    top = interactions.groupby("user_id")["play_count"].sum().nlargest(n).reset_index()
    top.columns = ["user_id", "total_plays"]
    log.info("Top %d users: %s", n, top["user_id"].tolist())
    return top


def build_pivot_matrix(interactions: pd.DataFrame) -> pd.DataFrame:
    pivot = interactions.pivot_table(
        index="user_id", columns="song_id", values="play_count", fill_value=0,
    )
    log.info("Pivot matrix: %d users x %d songs", pivot.shape[0], pivot.shape[1])
    return pivot


def main():
    logging.basicConfig(
        level=logging.INFO,
        format='{"time":"%(asctime)s","level":"%(levelname)s","msg":"%(message)s"}',
    )

    interactions = load_and_clean(CSV_PATH)
    descriptive_stats(interactions)
    top_songs(interactions)
    top_users(interactions)

    pivot = build_pivot_matrix(interactions)
    pivot.to_csv(BASE_DIR / "data" / "pivot_matrix.csv")
    log.info("Pivot matrix saved to data/pivot_matrix.csv")


if __name__ == "__main__":
    main()
