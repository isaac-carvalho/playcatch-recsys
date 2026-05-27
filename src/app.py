"""
Etapa 4 — Gradio interface for music recommendations.

Loads trained KNN model, accepts user_id and k as input,
displays recommended songs and dataset statistics.
"""
import json
import logging
import os
from functools import lru_cache
from pathlib import Path

import gradio as gr
import joblib
import pandas as pd
from sklearn.preprocessing import normalize

log = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
ALLOWED_MODEL_DIR = BASE_DIR / "models"


@lru_cache(maxsize=1)
def _load_artifacts():
    pivot_path = BASE_DIR / "data" / "pivot_matrix.csv"
    model_path = ALLOWED_MODEL_DIR / "knn_model.joblib"

    if not pivot_path.exists() or not model_path.exists():
        raise FileNotFoundError("Run eda.py and model.py first")

    # R6: validate model path
    resolved = model_path.resolve()
    if not str(resolved).startswith(str(ALLOWED_MODEL_DIR.resolve())):
        raise ValueError("Model path outside allowed directory")

    pivot = pd.read_csv(pivot_path, index_col=0)
    pivot.columns = pivot.columns.astype(int)
    knn = joblib.load(resolved)
    normalized = normalize(pivot.values, norm="l2", axis=0)
    return pivot, knn, normalized


def recommend(user_id: int, k: int) -> str:
    try:
        pivot, knn, normalized = _load_artifacts()
    except FileNotFoundError as exc:
        return str(exc)

    uid = int(user_id)
    if uid not in pivot.index:
        return f"User {uid} nao encontrado. Users validos: {sorted(pivot.index.tolist()[:10])}..."

    user_row = pivot.loc[uid]
    heard = set(user_row[user_row > 0].index)
    scores: dict[int, float] = {}

    for song_id in heard:
        idx = list(pivot.columns).index(song_id)
        distances, indices = knn.kneighbors(normalized[:, idx].reshape(1, -1))
        for dist, neighbor_idx in zip(distances[0], indices[0]):
            neighbor = pivot.columns[neighbor_idx]
            if neighbor in heard:
                continue
            scores[neighbor] = scores.get(neighbor, 0) + (1 - dist)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:int(k)]

    if not ranked:
        return "Sem recomendacoes disponiveis para este usuario."

    lines = [f"Recomendacoes para user {uid}:\n"]
    for i, (sid, score) in enumerate(ranked, 1):
        lines.append(f"  {i}. Song #{sid} (score: {score:.3f})")
    return "\n".join(lines)


def get_stats() -> str:
    try:
        pivot, _, _ = _load_artifacts()
    except FileNotFoundError as exc:
        return str(exc)

    lines = [
        f"Users: {pivot.shape[0]}",
        f"Songs: {pivot.shape[1]}",
        f"Density: {(pivot > 0).sum().sum() / (pivot.shape[0] * pivot.shape[1]) * 100:.1f}%",
        f"Total plays: {int(pivot.sum().sum())}",
    ]
    return "\n".join(lines)


def build_interface() -> gr.Blocks:
    with gr.Blocks(title="Playcatch Recsys") as app:
        gr.Markdown("# Playcatch Recsys — Recomendacao Musical com KNN")

        with gr.Tab("Recomendacoes"):
            with gr.Row():
                uid = gr.Number(label="User ID", value=1, precision=0)
                k = gr.Slider(minimum=1, maximum=20, value=5, step=1, label="Quantidade")
            btn = gr.Button("Recomendar", variant="primary")
            output = gr.Textbox(label="Resultado", lines=12)
            btn.click(recommend, [uid, k], [output])

        with gr.Tab("Estatisticas"):
            stats = gr.Textbox(label="Dataset", lines=6, value=get_stats())
            refresh = gr.Button("Atualizar")
            refresh.click(get_stats, [], [stats])

    return app


def main():
    logging.basicConfig(
        level=logging.INFO,
        format='{"time":"%(asctime)s","level":"%(levelname)s","msg":"%(message)s"}',
    )
    port = int(os.getenv("GRADIO_PORT") or "7860")
    app = build_interface()
    app.launch(server_name="0.0.0.0", server_port=port, share=False)


if __name__ == "__main__":
    main()
