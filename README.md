# Playcatch Recsys

Sistema de recomendacao musical usando KNN item-based com similaridade coseno, tracking de experimentos com MLflow e interface Gradio.

## Como rodar

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

python -m src.eda          # gera pivot matrix
python -m src.model        # treina KNN e valida
python -m src.tracking     # loga no MLflow
python -m src.app          # interface Gradio :7860
```

## MLflow UI (opcional)

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

## Testes

```bash
pytest tests/ -v
```

## Stack

pandas, scikit-learn, MLflow, Gradio, joblib, matplotlib, pytest
