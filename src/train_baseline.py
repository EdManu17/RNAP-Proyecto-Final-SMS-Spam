"""Entrenamiento y evaluación de la línea base: TF-IDF + Regresión Logística.

Protocolo experimental (criterios R1, R2, R5, P2, P3 y P5):
- Carga las particiones fijas generadas por src/preprocess.py (train/val/test).
- Ajusta TfidfVectorizer y LogisticRegression exclusivamente con train.csv
  dentro de un sklearn.pipeline.Pipeline (cero fuga de vocabulario o IDF).
- Selecciona hiperparámetros únicamente con val.csv maximizando PR-AUC
  (desempate por F1 macro).
- Evalúa el modelo ganador una sola vez sobre test.csv y guarda las métricas
  en results/baseline_metrics.json.

Uso:
    python src/train_baseline.py
    python src/train_baseline.py --seed 42
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
DEFAULT_OUTPUT_JSON = PROJECT_ROOT / "results" / "baseline_metrics.json"
DEFAULT_SEED = 42


def load_split(path: Path) -> tuple[list[str], np.ndarray]:
    """Carga un archivo CSV de partición y devuelve textos y etiquetas binarias."""
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró la partición {path}. "
            "Ejecuta primero: python src/preprocess.py"
        )
    df = pd.read_csv(path, dtype={"label": str, "text": str}, keep_default_na=False)
    texts = df["text"].tolist()
    labels = df["label_id"].astype(int).to_numpy()
    return texts, labels


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> dict[str, Any]:
    """Calcula métricas de clasificación binaria apropiadas para clases desbalanceadas."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 6),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "f1_spam": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "precision_macro": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 6
        ),
        "recall_macro": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 6
        ),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 6),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def build_pipeline(
    ngram_range: tuple[int, int],
    min_df: int,
    c_value: float,
    class_weight: str | None,
    seed: int,
) -> Pipeline:
    """Construye el Pipeline TF-IDF + Regresión Logística."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=ngram_range,
                    min_df=min_df,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=c_value,
                    class_weight=class_weight,
                    solver="liblinear",
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Entrena y evalúa la línea base TF-IDF + Regresión Logística."
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=DEFAULT_SPLITS_DIR,
        help=f"Directorio con train.csv, val.csv y test.csv (por defecto: {DEFAULT_SPLITS_DIR}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
        help=f"Ruta del archivo JSON de métricas (por defecto: {DEFAULT_OUTPUT_JSON}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Semilla fija para reproducibilidad (por defecto: {DEFAULT_SEED}).",
    )
    args = parser.parse_args(argv)

    x_train, y_train = load_split(args.splits_dir / "train.csv")
    x_val, y_val = load_split(args.splits_dir / "val.csv")
    x_test, y_test = load_split(args.splits_dir / "test.csv")

    param_grid = {
        "ngram_range": [(1, 1), (1, 2)],
        "min_df": [1, 2],
        "C": [0.1, 1.0, 5.0, 10.0],
        "class_weight": [None, "balanced"],
    }

    combinations = list(
        itertools.product(
            param_grid["ngram_range"],
            param_grid["min_df"],
            param_grid["C"],
            param_grid["class_weight"],
        )
    )

    best_score: tuple[float, float] = (-1.0, -1.0)
    best_pipeline: Pipeline | None = None
    best_params: dict[str, Any] = {}
    best_val_metrics: dict[str, Any] = {}
    best_fit_seconds = 0.0
    validation_trials: list[dict[str, Any]] = []

    search_start = time.perf_counter()
    for ngram_range, min_df, c_value, class_weight in combinations:
        pipeline = build_pipeline(
            ngram_range=ngram_range,
            min_df=min_df,
            c_value=c_value,
            class_weight=class_weight,
            seed=args.seed,
        )
        t0 = time.perf_counter()
        pipeline.fit(x_train, y_train)
        fit_elapsed = time.perf_counter() - t0

        val_prob = pipeline.predict_proba(x_val)[:, 1]
        val_pred = pipeline.predict(x_val)
        val_metrics = compute_metrics(y_val, val_pred, val_prob)

        trial_params = {
            "ngram_range": list(ngram_range),
            "min_df": min_df,
            "sublinear_tf": True,
            "C": c_value,
            "class_weight": class_weight,
            "solver": "liblinear",
        }
        validation_trials.append(
            {
                "params": trial_params,
                "val_pr_auc": val_metrics["pr_auc"],
                "val_f1_macro": val_metrics["f1_macro"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
            }
        )

        candidate_score = (val_metrics["pr_auc"], val_metrics["f1_macro"])
        if candidate_score > best_score:
            best_score = candidate_score
            best_pipeline = pipeline
            best_params = trial_params
            best_val_metrics = val_metrics
            best_fit_seconds = fit_elapsed

    search_elapsed = time.perf_counter() - search_start
    assert best_pipeline is not None, "No se pudo ajustar ningún modelo candidato."

    # Evaluación única sobre el conjunto de prueba usando el modelo ajustado solo en train
    test_prob = best_pipeline.predict_proba(x_test)[:, 1]
    test_pred = best_pipeline.predict(x_test)
    test_metrics = compute_metrics(y_test, test_pred, test_prob)

    tfidf_step: TfidfVectorizer = best_pipeline.named_steps["tfidf"]
    clf_step: LogisticRegression = best_pipeline.named_steps["clf"]
    vocab_size = int(len(tfidf_step.vocabulary_))
    num_parameters = int(clf_step.coef_.size + clf_step.intercept_.size)

    # Ordenar los mejores 5 candidatos en validación para trazabilidad
    top_val_trials = sorted(
        validation_trials,
        key=lambda item: (item["val_pr_auc"], item["val_f1_macro"]),
        reverse=True,
    )[:5]

    results = {
        "model": "TF-IDF + LogisticRegression",
        "selection_metric": "pr_auc",
        "seed": args.seed,
        "dataset_splits": {
            "train_size": len(x_train),
            "val_size": len(x_val),
            "test_size": len(x_test),
        },
        "model_details": {
            "vocabulary_size_train": vocab_size,
            "num_parameters": num_parameters,
            "fit_time_seconds": round(best_fit_seconds, 4),
            "grid_search_candidates": len(combinations),
            "grid_search_total_seconds": round(search_elapsed, 4),
        },
        "best_hyperparameters": best_params,
        "validation_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "top_5_validation_trials": top_val_trials,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"[train_baseline] Búsqueda completada ({len(combinations)} configuraciones "
        f"en {search_elapsed:.2f}s)."
    )
    print(f"[train_baseline] Mejores hiperparámetros (val): {best_params}")
    print(
        f"[train_baseline] Vocabulario (train): {vocab_size:,} | "
        f"Parámetros lineales: {num_parameters:,}"
    )
    print(
        f"[train_baseline] Validación -> PR-AUC={best_val_metrics['pr_auc']:.4f} | "
        f"F1 macro={best_val_metrics['f1_macro']:.4f} | "
        f"Precisión={best_val_metrics['precision']:.4f} | "
        f"Recall={best_val_metrics['recall']:.4f}"
    )
    print(
        f"[train_baseline] Prueba     -> PR-AUC={test_metrics['pr_auc']:.4f} | "
        f"F1 macro={test_metrics['f1_macro']:.4f} | "
        f"Precisión={test_metrics['precision']:.4f} | "
        f"Recall={test_metrics['recall']:.4f}"
    )
    print(f"[train_baseline] Métricas guardadas en: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
