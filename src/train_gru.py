"""Entrenamiento controlado, prueba de sanidad y ablación de la red GRU en PyTorch.

Protocolo experimental (criterios R1, R3, R4, R5, P2, P4, P5, P6 y P7):
- Construye el vocabulario exclusivamente con `data/splits/train.csv` (cero fuga).
- Ejecuta una prueba de sanidad verificando sobreajuste en un lote pequeño (Revisión 3).
- Selecciona hiperparámetros y umbral de decisión únicamente con `data/splits/val.csv`
  empleando `model.eval()` y `torch.no_grad()`.
- Entrena el modelo propuesto con 3 semillas fijas (`42, 123, 2026`), midiendo el tiempo
  de entrenamiento por corrida y evaluando una sola vez sobre `data/splits/test.csv`.
- Ejecuta 1 experimento de ablación controlado bajo las mismas 3 semillas
  (GRU propuesta con Dropout vs. GRU sin Dropout).
- Exporta `results/best_gru_model.pt` (< 100 MB), `results/gru_results.json`,
  `results/gru_architecture.csv` y `results/comparison_table.csv`.

Uso:
    python src/train_gru.py
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import platform
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

# Permitir ejecución tanto desde la raíz (`python src/train_gru.py`) como módulo
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model_gru import SMSGRUClassifier, export_architecture_table  # noqa: E402

PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_SEEDS = (42, 123, 2026)

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_IDX = 0
UNK_IDX = 1

# Expresiones regulares deterministas a nivel de fila (sin estadísticas del corpus)
URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", re.IGNORECASE)
MONEY_RE = re.compile(r"(?:£|\$|€)\s*\d+(?:[,\.]\d+)?")
PHONE_RE = re.compile(r"(?:\+?\d[\d\-\s]{6,}\d|\b\d{4,}\b)")
NUM_RE = re.compile(r"\b\d+(?:[,\.]\d+)?\b")
TOKEN_RE = re.compile(r"<[A-Z]+>|[a-z]+(?:'[a-z]+)?|[!?£$€%+]")


def set_seed(seed: int) -> None:
    """Fija semillas aleatorias en Python, NumPy y PyTorch para reproducibilidad."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tokenize_sms(text: str) -> list[str]:
    """Tokenizador determinista y sin estado específico para mensajes SMS.

    Normaliza entidades de alta cardinalidad (URLs, correos, montos monetarios,
    teléfonos/códigos cortos y números) mediante reglas fijas fila por fila,
    sin ajustar ningún estadístico sobre el corpus.
    """
    cleaned = text.lower()
    cleaned = URL_RE.sub(" <URL> ", cleaned)
    cleaned = EMAIL_RE.sub(" <EMAIL> ", cleaned)
    cleaned = MONEY_RE.sub(" <MONEY> ", cleaned)
    cleaned = PHONE_RE.sub(" <PHONE> ", cleaned)
    cleaned = NUM_RE.sub(" <NUM> ", cleaned)
    tokens = TOKEN_RE.findall(cleaned)
    return tokens if tokens else [UNK_TOKEN]


class Vocabulary:
    """Vocabulario discreto ajustado exclusivamente sobre la partición de entrenamiento."""

    def __init__(self, token_to_id: dict[str, int] | None = None, min_freq: int = 2) -> None:
        self.min_freq = int(min_freq)
        if token_to_id is not None:
            self.token_to_id = dict(token_to_id)
        else:
            self.token_to_id = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
        self.id_to_token = {idx: tok for tok, idx in self.token_to_id.items()}

    def __len__(self) -> int:
        return len(self.token_to_id)

    @classmethod
    def fit_on_train(
        cls,
        train_texts: list[str],
        min_freq: int = 2,
        max_vocab_size: int | None = None,
    ) -> "Vocabulary":
        """Construye el vocabulario usando únicamente los textos de entrenamiento."""
        counter: Counter[str] = Counter()
        for text in train_texts:
            counter.update(tokenize_sms(text))

        # Orden determinista: mayor frecuencia primero y luego orden lexicográfico
        sorted_tokens = sorted(
            (
                (tok, freq)
                for tok, freq in counter.items()
                if freq >= min_freq and tok not in {PAD_TOKEN, UNK_TOKEN}
            ),
            key=lambda item: (-item[1], item[0]),
        )
        if max_vocab_size is not None:
            sorted_tokens = sorted_tokens[: max(0, max_vocab_size - 2)]

        token_to_id = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
        for tok, _ in sorted_tokens:
            token_to_id[tok] = len(token_to_id)

        return cls(token_to_id=token_to_id, min_freq=min_freq)

    def encode(self, text: str, max_len: int = 80) -> tuple[list[int], int]:
        """Codifica un mensaje en índices enteros truncados a `max_len`."""
        tokens = tokenize_sms(text)[:max_len]
        ids = [self.token_to_id.get(tok, UNK_IDX) for tok in tokens]
        if not ids:
            ids = [UNK_IDX]
        return ids, len(ids)

    def oov_rate(self, texts: list[str], max_len: int = 80) -> float:
        """Calcula la proporción de tokens fuera de vocabulario (`<UNK>`) en una partición."""
        total_tokens = 0
        unk_tokens = 0
        for text in texts:
            ids, _ = self.encode(text, max_len=max_len)
            total_tokens += len(ids)
            unk_tokens += sum(1 for i in ids if i == UNK_IDX)
        return round(unk_tokens / total_tokens, 6) if total_tokens > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serializa el vocabulario para guardarlo junto con los pesos del modelo."""
        return {
            "min_freq": self.min_freq,
            "pad_token": PAD_TOKEN,
            "unk_token": UNK_TOKEN,
            "pad_idx": PAD_IDX,
            "unk_idx": UNK_IDX,
            "token_to_id": self.token_to_id,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Vocabulary":
        """Reconstruye el vocabulario desde un diccionario serializado."""
        return cls(
            token_to_id=payload["token_to_id"],
            min_freq=int(payload.get("min_freq", 2)),
        )


class SMSDataset(Dataset):
    """Dataset PyTorch que almacena secuencias codificadas y etiquetas binarias."""

    def __init__(
        self,
        texts: list[str],
        labels: np.ndarray,
        vocab: Vocabulary,
        max_len: int = 80,
    ) -> None:
        self.encoded: list[list[int]] = []
        self.lengths: list[int] = []
        for text in texts:
            ids, length = vocab.encode(text, max_len=max_len)
            self.encoded.append(ids)
            self.lengths.append(length)
        self.labels = labels.astype(np.float32)

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> tuple[list[int], int, float]:
        return self.encoded[idx], self.lengths[idx], float(self.labels[idx])


def collate_batch(
    batch: list[tuple[list[int], int, float]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Aplica padding dinámico al lote usando `PAD_IDX`."""
    sequences, lengths, labels = zip(*batch)
    max_seq = max(lengths)
    padded = torch.full((len(sequences), max_seq), PAD_IDX, dtype=torch.long)
    for i, seq in enumerate(sequences):
        padded[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    lengths_t = torch.tensor(lengths, dtype=torch.long)
    labels_t = torch.tensor(labels, dtype=torch.float32)
    return padded, lengths_t, labels_t


def load_split(path: Path) -> tuple[list[str], np.ndarray]:
    """Carga un CSV de partición y devuelve textos y etiquetas binarias."""
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró la partición {path}. Ejecuta primero: python src/preprocess.py"
        )
    df = pd.read_csv(path, dtype={"label": str, "text": str}, keep_default_na=False)
    return df["text"].tolist(), df["label_id"].astype(int).to_numpy()


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> dict[str, Any]:
    """Calcula las métricas de clasificación binaria desbalanceada."""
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


def select_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Selecciona el umbral de decisión óptimo únicamente sobre validación (maximiza F1 macro)."""
    best_thresh = 0.5
    best_key = (-1.0, -1.0, -1.0)
    for thresh in np.linspace(0.10, 0.90, 81):
        preds = (y_prob >= thresh).astype(int)
        f1_m = float(f1_score(y_true, preds, average="macro", zero_division=0))
        f1_s = float(f1_score(y_true, preds, pos_label=1, zero_division=0))
        # Desempate: mayor F1 macro, luego mayor F1 spam, luego cercanía a 0.5
        key = (round(f1_m, 6), round(f1_s, 6), -abs(float(thresh) - 0.5))
        if key > best_key:
            best_key = key
            best_thresh = float(thresh)
    return round(best_thresh, 4)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Evalúa un DataLoader en modo `model.eval()` y `torch.no_grad()`."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for input_ids, lengths, labels in loader:
        input_ids = input_ids.to(device)
        lengths = lengths.to(device)
        labels = labels.to(device)

        logits = model(input_ids, lengths)
        loss = criterion(logits, labels)

        batch_n = labels.size(0)
        total_loss += float(loss.item()) * batch_n
        total_samples += batch_n

        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.cpu().numpy().astype(int))

    avg_loss = total_loss / max(1, total_samples)
    return avg_loss, np.concatenate(all_labels), np.concatenate(all_probs)


def run_overfit_sanity_check(
    train_texts: list[str],
    train_labels: np.ndarray,
    vocab: Vocabulary,
    max_len: int,
    device: torch.device,
    seed: int = 42,
) -> dict[str, Any]:
    """Prueba de sanidad (Revisión 3): verifica que la GRU sobreajusta un lote pequeño."""
    set_seed(seed)
    ham_indices = np.where(train_labels == 0)[0][:16]
    spam_indices = np.where(train_labels == 1)[0][:16]
    subset_idx = np.concatenate([ham_indices, spam_indices])

    sub_texts = [train_texts[i] for i in subset_idx]
    sub_labels = train_labels[subset_idx]
    sub_dataset = SMSDataset(sub_texts, sub_labels, vocab=vocab, max_len=max_len)
    sub_loader = DataLoader(
        sub_dataset,
        batch_size=len(sub_dataset),
        shuffle=False,
        collate_fn=collate_batch,
    )
    input_ids, lengths, labels = next(iter(sub_loader))
    input_ids, lengths, labels = input_ids.to(device), lengths.to(device), labels.to(device)

    model = SMSGRUClassifier(
        vocab_size=len(vocab),
        embedding_dim=64,
        hidden_dim=64,
        num_layers=1,
        bidirectional=True,
        dropout=0.0,
        pooling="mean_max",
        pad_idx=PAD_IDX,
    ).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)

    initial_loss = 0.0
    final_loss = 0.0
    steps = 80
    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(input_ids, lengths)
        loss = criterion(logits, labels)
        if step == 1:
            initial_loss = float(loss.item())
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        final_loss = float(loss.item())

    model.eval()
    with torch.no_grad():
        logits = model(input_ids, lengths)
        probs = torch.sigmoid(logits).cpu().numpy()
        preds = (probs >= 0.5).astype(int)
        y_true = labels.cpu().numpy().astype(int)
        acc = float(accuracy_score(y_true, preds))
        pr_auc = float(average_precision_score(y_true, probs))

    passed = final_loss < 0.05 and acc >= 0.99
    if not passed:
        raise RuntimeError(
            f"Fallo en la prueba de sanidad: final_loss={final_loss:.4f}, acc={acc:.4f}"
        )

    return {
        "passed": passed,
        "batch_size": int(len(subset_idx)),
        "class_balance": {"ham": int(len(ham_indices)), "spam": int(len(spam_indices))},
        "steps": steps,
        "initial_loss": round(initial_loss, 6),
        "final_loss": round(final_loss, 6),
        "final_accuracy": round(acc, 6),
        "final_pr_auc": round(pr_auc, 6),
    }


def train_single_run(
    config: dict[str, Any],
    train_dataset: SMSDataset,
    val_dataset: SMSDataset,
    vocab_size: int,
    pos_weight_value: float,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Entrena un modelo GRU con una semilla fija y selecciona el mejor checkpoint en val."""
    set_seed(seed)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        collate_fn=collate_batch,
        generator=generator,
    )
    train_eval_loader = DataLoader(
        train_dataset,
        batch_size=128,
        shuffle=False,
        collate_fn=collate_batch,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=128,
        shuffle=False,
        collate_fn=collate_batch,
    )

    model = SMSGRUClassifier(
        vocab_size=vocab_size,
        embedding_dim=int(config["embedding_dim"]),
        hidden_dim=int(config["hidden_dim"]),
        num_layers=int(config["num_layers"]),
        bidirectional=bool(config["bidirectional"]),
        dropout=float(config["dropout"]),
        pooling=str(config["pooling"]),
        pad_idx=PAD_IDX,
    ).to(device)

    pos_weight_tensor = (
        torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
        if config.get("use_pos_weight", True)
        else None
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    max_epochs = int(config["epochs"])
    patience = int(config["patience"])
    best_val_pr_auc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    no_improve_epochs = 0

    history: dict[str, list[float]] = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_pr_auc": [],
        "val_pr_auc": [],
        "val_f1_macro_at_05": [],
    }

    t_start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for input_ids, lengths, labels in train_loader:
            input_ids = input_ids.to(device)
            lengths = lengths.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(input_ids, lengths)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            batch_n = labels.size(0)
            running_loss += float(loss.item()) * batch_n
            seen += batch_n

        # Evaluación limpia en modo eval() + no_grad() para curvas consistentes
        train_eval_loss, y_tr, p_tr = evaluate_loader(model, train_eval_loader, criterion, device)
        val_loss, y_va, p_va = evaluate_loader(model, val_loader, criterion, device)

        train_pr = float(average_precision_score(y_tr, p_tr))
        val_pr = float(average_precision_score(y_va, p_va))
        val_f1_05 = float(
            f1_score(y_va, (p_va >= 0.5).astype(int), average="macro", zero_division=0)
        )

        scheduler.step(val_pr)

        history["epoch"].append(epoch)
        history["train_loss"].append(round(train_eval_loss, 6))
        history["val_loss"].append(round(val_loss, 6))
        history["train_pr_auc"].append(round(train_pr, 6))
        history["val_pr_auc"].append(round(val_pr, 6))
        history["val_f1_macro_at_05"].append(round(val_f1_05, 6))

        improved = (val_pr > best_val_pr_auc + 1e-5) or (
            abs(val_pr - best_val_pr_auc) <= 1e-5 and val_loss < best_val_loss
        )
        if improved:
            best_val_pr_auc = val_pr
            best_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        if no_improve_epochs >= patience:
            break

    train_elapsed = time.perf_counter() - t_start
    assert best_state_dict is not None, "No se guardó ningún estado del modelo."
    model.load_state_dict(best_state_dict)

    # Selección del umbral óptimo exclusivamente sobre validación
    val_loss_best, y_va_best, p_va_best = evaluate_loader(model, val_loader, criterion, device)
    threshold = select_best_threshold(y_va_best, p_va_best)
    val_preds = (p_va_best >= threshold).astype(int)
    val_metrics = compute_metrics(y_va_best, val_preds, p_va_best)

    best_idx = best_epoch - 1
    generalization_loss_gap = round(
        history["val_loss"][best_idx] - history["train_loss"][best_idx], 6
    )

    return {
        "seed": seed,
        "model": model,
        "criterion": criterion,
        "best_epoch": best_epoch,
        "epochs_trained": len(history["epoch"]),
        "train_time_seconds": round(train_elapsed, 4),
        "threshold": threshold,
        "best_val_loss": round(val_loss_best, 6),
        "generalization_loss_gap": generalization_loss_gap,
        "val_metrics": val_metrics,
        "history": history,
    }


def summarize_runs(runs: list[dict[str, Any]], split_key: str) -> dict[str, Any]:
    """Agrega media y desviación estándar muestral (ddof=1) sobre las semillas."""
    metric_names = ["pr_auc", "f1_macro", "precision", "recall", "roc_auc", "f1_spam", "accuracy"]
    summary: dict[str, Any] = {}
    for metric in metric_names:
        values = [float(run[split_key][metric]) for run in runs]
        mean_val = float(np.mean(values))
        std_val = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        summary[metric] = {
            "mean": round(mean_val, 6),
            "std": round(std_val, 6),
            "formatted": f"{mean_val:.4f} ± {std_val:.4f}",
        }

    times = [float(run["train_time_seconds"]) for run in runs]
    gaps = [float(run["generalization_loss_gap"]) for run in runs]
    time_mean = float(np.mean(times))
    time_std = float(np.std(times, ddof=1)) if len(times) > 1 else 0.0
    summary["train_time_seconds"] = {
        "mean": round(time_mean, 4),
        "std": round(time_std, 4),
        "total": round(float(np.sum(times)), 4),
        "formatted": f"{time_mean:.2f} ± {time_std:.2f} s",
    }
    summary["generalization_loss_gap"] = {
        "mean": round(float(np.mean(gaps)), 6),
        "std": round(float(np.std(gaps, ddof=1)) if len(gaps) > 1 else 0.0, 6),
    }
    return summary


def run_multi_seed_experiment(
    name: str,
    config: dict[str, Any],
    seeds: tuple[int, ...],
    train_dataset: SMSDataset,
    val_dataset: SMSDataset,
    test_dataset: SMSDataset,
    vocab_size: int,
    pos_weight_value: float,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Entrena con las 3 semillas y evalúa una sola vez en prueba por semilla."""
    test_loader = DataLoader(
        test_dataset,
        batch_size=128,
        shuffle=False,
        collate_fn=collate_batch,
    )

    runs_serialized: list[dict[str, Any]] = []
    best_run_bundle: dict[str, Any] | None = None
    best_val_key = (-1.0, -1.0)

    print(f"\n[train_gru] === Experimento: {name} ===")
    for seed in seeds:
        run = train_single_run(
            config=config,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            vocab_size=vocab_size,
            pos_weight_value=pos_weight_value,
            seed=seed,
            device=device,
        )

        # Evaluación única sobre el conjunto de prueba (model.eval() + torch.no_grad())
        test_loss, y_te, p_te = evaluate_loader(
            run["model"], test_loader, run["criterion"], device
        )
        test_preds = (p_te >= run["threshold"]).astype(int)
        test_metrics = compute_metrics(y_te, test_preds, p_te)

        run_record = {
            "seed": seed,
            "best_epoch": run["best_epoch"],
            "epochs_trained": run["epochs_trained"],
            "train_time_seconds": run["train_time_seconds"],
            "threshold": run["threshold"],
            "best_val_loss": run["best_val_loss"],
            "test_loss": round(test_loss, 6),
            "generalization_loss_gap": run["generalization_loss_gap"],
            "val_metrics": run["val_metrics"],
            "test_metrics": test_metrics,
            "history": run["history"],
        }
        runs_serialized.append(run_record)

        print(
            f"[train_gru]   seed={seed:4d} | época={run['best_epoch']:2d}/{run['epochs_trained']:2d} | "
            f"tiempo={run['train_time_seconds']:5.2f}s | umbral(val)={run['threshold']:.2f} | "
            f"val PR-AUC={run['val_metrics']['pr_auc']:.4f} | "
            f"test PR-AUC={test_metrics['pr_auc']:.4f} | "
            f"test F1m={test_metrics['f1_macro']:.4f} | "
            f"test P={test_metrics['precision']:.4f} | "
            f"test R={test_metrics['recall']:.4f} | "
            f"test AUROC={test_metrics['roc_auc']:.4f}"
        )

        # Selección del mejor checkpoint según validación (sin mirar prueba)
        val_key = (run["val_metrics"]["pr_auc"], run["val_metrics"]["f1_macro"])
        if val_key > best_val_key:
            best_val_key = val_key
            best_run_bundle = {
                "seed": seed,
                "model": run["model"],
                "threshold": run["threshold"],
                "val_metrics": run["val_metrics"],
                "test_metrics": test_metrics,
                "best_epoch": run["best_epoch"],
                "train_time_seconds": run["train_time_seconds"],
            }

    assert best_run_bundle is not None
    experiment_payload = {
        "name": name,
        "config": config,
        "seeds": list(seeds),
        "best_seed_by_val": best_run_bundle["seed"],
        "val_summary": summarize_runs(runs_serialized, "val_metrics"),
        "test_summary": summarize_runs(runs_serialized, "test_metrics"),
        "runs": runs_serialized,
    }
    return experiment_payload, best_run_bundle


def write_comparison_csv(
    csv_path: Path,
    baseline_data: dict[str, Any] | None,
    proposed: dict[str, Any],
    ablation: dict[str, Any],
    gru_params: int,
) -> None:
    """Genera results/comparison_table.csv con línea base, GRU propuesta y ablación."""
    rows: list[dict[str, Any]] = []

    if baseline_data is not None:
        bm = baseline_data["test_metrics"]
        bd = baseline_data["model_details"]
        rows.append(
            {
                "model": "TF-IDF + LogisticRegression (Línea base)",
                "seeds": str(baseline_data.get("seed", 42)),
                "num_parameters": int(bd["num_parameters"]),
                "train_time_seconds": f"{float(bd['fit_time_seconds']):.4f}",
                "pr_auc": f"{bm['pr_auc']:.4f}",
                "f1_macro": f"{bm['f1_macro']:.4f}",
                "precision": f"{bm['precision']:.4f}",
                "recall": f"{bm['recall']:.4f}",
                "roc_auc": f"{bm['roc_auc']:.4f}",
                "pr_auc_mean": bm["pr_auc"],
                "pr_auc_std": 0.0,
                "f1_macro_mean": bm["f1_macro"],
                "f1_macro_std": 0.0,
                "precision_mean": bm["precision"],
                "precision_std": 0.0,
                "recall_mean": bm["recall"],
                "recall_std": 0.0,
                "roc_auc_mean": bm["roc_auc"],
                "roc_auc_std": 0.0,
            }
        )

    for label, exp in (
        ("GRU propuesta (Embedding + BiGRU + Dropout)", proposed),
        ("GRU ablación (sin Dropout)", ablation),
    ):
        ts = exp["test_summary"]
        rows.append(
            {
                "model": label,
                "seeds": ",".join(str(s) for s in exp["seeds"]),
                "num_parameters": int(gru_params),
                "train_time_seconds": ts["train_time_seconds"]["formatted"],
                "pr_auc": ts["pr_auc"]["formatted"],
                "f1_macro": ts["f1_macro"]["formatted"],
                "precision": ts["precision"]["formatted"],
                "recall": ts["recall"]["formatted"],
                "roc_auc": ts["roc_auc"]["formatted"],
                "pr_auc_mean": ts["pr_auc"]["mean"],
                "pr_auc_std": ts["pr_auc"]["std"],
                "f1_macro_mean": ts["f1_macro"]["mean"],
                "f1_macro_std": ts["f1_macro"]["std"],
                "precision_mean": ts["precision"]["mean"],
                "precision_std": ts["precision"]["std"],
                "recall_mean": ts["recall"]["mean"],
                "recall_std": ts["recall"]["std"],
                "roc_auc_mean": ts["roc_auc"]["mean"],
                "roc_auc_std": ts["roc_auc"]["std"],
            }
        )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Entrenamiento controlado y ablación de SMSGRUClassifier en PyTorch."
    )
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--max-len", type=int, default=80)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="Semillas fijas para entrenamiento y ablación (por defecto: 42 123 2026).",
    )
    args = parser.parse_args(argv)

    seeds = tuple(int(s) for s in args.seeds)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_gru] Dispositivo: {device} | PyTorch: {torch.__version__} | Semillas: {seeds}")

    # 1. Cargar particiones fijas y verificar cero traslape
    train_texts, y_train = load_split(args.splits_dir / "train.csv")
    val_texts, y_val = load_split(args.splits_dir / "val.csv")
    test_texts, y_test = load_split(args.splits_dir / "test.csv")

    norm_train = {re.sub(r"\s+", " ", t.strip()).lower() for t in train_texts}
    norm_val = {re.sub(r"\s+", " ", t.strip()).lower() for t in val_texts}
    norm_test = {re.sub(r"\s+", " ", t.strip()).lower() for t in test_texts}
    assert len(norm_train & norm_val) == 0, "Fuga detectada entre train y val."
    assert len(norm_train & norm_test) == 0, "Fuga detectada entre train y test."
    assert len(norm_val & norm_test) == 0, "Fuga detectada entre val y test."

    # 2. Construir vocabulario EXCLUSIVAMENTE con train.csv (criterio P2)
    vocab = Vocabulary.fit_on_train(train_texts, min_freq=args.min_freq)
    vocab_stats = {
        "fit_split": "train_only",
        "min_freq": args.min_freq,
        "max_len": args.max_len,
        "vocab_size": len(vocab),
        "train_oov_rate": vocab.oov_rate(train_texts, max_len=args.max_len),
        "val_oov_rate": vocab.oov_rate(val_texts, max_len=args.max_len),
        "test_oov_rate": vocab.oov_rate(test_texts, max_len=args.max_len),
    }
    print(
        f"[train_gru] Vocabulario (solo train): {len(vocab):,} tokens "
        f"(min_freq={args.min_freq}, max_len={args.max_len}) | "
        f"OOV train={vocab_stats['train_oov_rate']:.2%}, "
        f"val={vocab_stats['val_oov_rate']:.2%}"
    )

    n_ham_train = int((y_train == 0).sum())
    n_spam_train = int((y_train == 1).sum())
    pos_weight_value = n_ham_train / max(1, n_spam_train)
    print(
        f"[train_gru] Balance train: ham={n_ham_train:,}, spam={n_spam_train:,} -> "
        f"pos_weight={pos_weight_value:.4f}"
    )

    # 3. Prueba de sanidad: sobreajuste de un lote pequeño (Revisión 3)
    sanity = run_overfit_sanity_check(
        train_texts=train_texts,
        train_labels=y_train,
        vocab=vocab,
        max_len=args.max_len,
        device=device,
        seed=seeds[0],
    )
    print(
        f"[train_gru] Prueba de sanidad (sobreajuste lote n={sanity['batch_size']}): "
        f"APROBADA | loss {sanity['initial_loss']:.4f} -> {sanity['final_loss']:.6f} | "
        f"acc={sanity['final_accuracy']:.4f} | PR-AUC={sanity['final_pr_auc']:.4f}"
    )

    # Preparar datasets codificados con el vocabulario de train
    train_dataset = SMSDataset(train_texts, y_train, vocab=vocab, max_len=args.max_len)
    val_dataset = SMSDataset(val_texts, y_val, vocab=vocab, max_len=args.max_len)
    test_dataset = SMSDataset(test_texts, y_test, vocab=vocab, max_len=args.max_len)

    # 4. Selección controlada de hiperparámetros EXCLUSIVAMENTE con val.csv (criterio P5)
    search_space = [
        {"embedding_dim": 64, "hidden_dim": 64, "dropout": 0.3, "lr": 2e-3},
        {"embedding_dim": 64, "hidden_dim": 64, "dropout": 0.5, "lr": 2e-3},
        {"embedding_dim": 128, "hidden_dim": 64, "dropout": 0.3, "lr": 2e-3},
        {"embedding_dim": 128, "hidden_dim": 64, "dropout": 0.5, "lr": 2e-3},
        {"embedding_dim": 128, "hidden_dim": 64, "dropout": 0.4, "lr": 1e-3},
        {"embedding_dim": 128, "hidden_dim": 96, "dropout": 0.4, "lr": 1.5e-3},
    ]

    print("\n[train_gru] === Búsqueda de hiperparámetros (solo validación, seed=42) ===")
    search_trials: list[dict[str, Any]] = []
    best_search_key = (-1.0, -1.0)
    best_config: dict[str, Any] | None = None
    search_start = time.perf_counter()

    for idx, hp in enumerate(search_space, start=1):
        cand_config = {
            "embedding_dim": hp["embedding_dim"],
            "hidden_dim": hp["hidden_dim"],
            "num_layers": 1,
            "bidirectional": True,
            "dropout": hp["dropout"],
            "pooling": "mean_max",
            "lr": hp["lr"],
            "weight_decay": 1e-4,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "patience": args.patience,
            "use_pos_weight": True,
            "pos_weight_value": round(pos_weight_value, 6),
            "max_len": args.max_len,
            "min_freq": args.min_freq,
        }
        run = train_single_run(
            config=cand_config,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            vocab_size=len(vocab),
            pos_weight_value=pos_weight_value,
            seed=seeds[0],
            device=device,
        )
        vm = run["val_metrics"]
        trial_info = {
            "trial": idx,
            "hyperparameters": hp,
            "best_epoch": run["best_epoch"],
            "train_time_seconds": run["train_time_seconds"],
            "threshold": run["threshold"],
            "val_pr_auc": vm["pr_auc"],
            "val_f1_macro": vm["f1_macro"],
            "val_precision": vm["precision"],
            "val_recall": vm["recall"],
            "val_roc_auc": vm["roc_auc"],
        }
        search_trials.append(trial_info)
        print(
            f"[train_gru]   Trial {idx}/{len(search_space)}: emb={hp['embedding_dim']:3d}, "
            f"hid={hp['hidden_dim']:2d}, drop={hp['dropout']:.1f}, lr={hp['lr']:.4f} -> "
            f"val PR-AUC={vm['pr_auc']:.4f} | val F1m={vm['f1_macro']:.4f} | "
            f"t={run['train_time_seconds']:.2f}s"
        )
        key = (vm["pr_auc"], vm["f1_macro"])
        if key > best_search_key:
            best_search_key = key
            best_config = cand_config

    search_elapsed = time.perf_counter() - search_start
    assert best_config is not None
    print(
        f"[train_gru] Configuración ganadora en validación ({search_elapsed:.1f}s): "
        f"emb={best_config['embedding_dim']}, hid={best_config['hidden_dim']}, "
        f"dropout={best_config['dropout']}, lr={best_config['lr']}"
    )

    # 5. Exportar tabla exacta de capas y parámetros de la arquitectura seleccionada (R3 / P4)
    arch_model = SMSGRUClassifier(
        vocab_size=len(vocab),
        embedding_dim=best_config["embedding_dim"],
        hidden_dim=best_config["hidden_dim"],
        num_layers=best_config["num_layers"],
        bidirectional=best_config["bidirectional"],
        dropout=best_config["dropout"],
        pooling=best_config["pooling"],
        pad_idx=PAD_IDX,
    )
    print("\n[train_gru] === Tabla de arquitectura del modelo propuesto ===")
    architecture_summary = export_architecture_table(
        arch_model,
        json_path=None,
        csv_path=args.results_dir / "gru_architecture.csv",
        seq_len=args.max_len,
        verbose=True,
    )

    # 6. Entrenamiento del modelo propuesto con 3 semillas y evaluación única en prueba
    proposed_exp, best_proposed_bundle = run_multi_seed_experiment(
        name="GRU propuesta (Embedding + BiGRU + Dropout + pos_weight)",
        config=best_config,
        seeds=seeds,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        vocab_size=len(vocab),
        pos_weight_value=pos_weight_value,
        device=device,
    )

    # 7. Experimento de ablación controlado bajo las mismas 3 semillas: sin Dropout (dropout=0.0)
    ablation_config = copy.deepcopy(best_config)
    ablation_config["dropout"] = 0.0
    ablation_exp, _ = run_multi_seed_experiment(
        name="GRU ablación (sin Dropout, dropout=0.0)",
        config=ablation_config,
        seeds=seeds,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        vocab_size=len(vocab),
        pos_weight_value=pos_weight_value,
        device=device,
    )

    # 8. Guardar el mejor modelo entrenado (< 100 MB, Sección 8)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.results_dir / "best_gru_model.pt"
    checkpoint_payload = {
        "model_class": "SMSGRUClassifier",
        "model_config": best_proposed_bundle["model"].get_config(),
        "model_state_dict": best_proposed_bundle["model"].state_dict(),
        "vocab": vocab.to_dict(),
        "max_len": args.max_len,
        "threshold": best_proposed_bundle["threshold"],
        "seed": best_proposed_bundle["seed"],
        "best_epoch": best_proposed_bundle["best_epoch"],
        "val_metrics": best_proposed_bundle["val_metrics"],
        "test_metrics": best_proposed_bundle["test_metrics"],
        "architecture_summary": architecture_summary,
    }
    torch.save(checkpoint_payload, checkpoint_path)
    checkpoint_size_mb = checkpoint_path.stat().st_size / (1024 * 1024)
    assert checkpoint_size_mb < 100.0, (
        f"El checkpoint supera 100 MB: {checkpoint_size_mb:.2f} MB"
    )
    print(
        f"\n[train_gru] Mejor modelo guardado en {checkpoint_path} "
        f"(seed={best_proposed_bundle['seed']}, peso={checkpoint_size_mb:.3f} MB < 100 MB)"
    )

    # 9. Resumen comparativo contra ablación y línea base
    prop_ts = proposed_exp["test_summary"]
    abl_ts = ablation_exp["test_summary"]
    delta_pr_auc = round(prop_ts["pr_auc"]["mean"] - abl_ts["pr_auc"]["mean"], 6)
    delta_f1 = round(prop_ts["f1_macro"]["mean"] - abl_ts["f1_macro"]["mean"], 6)
    delta_roc = round(prop_ts["roc_auc"]["mean"] - abl_ts["roc_auc"]["mean"], 6)
    delta_gap = round(
        prop_ts["generalization_loss_gap"]["mean"] - abl_ts["generalization_loss_gap"]["mean"],
        6,
    )

    if delta_pr_auc >= 0 and delta_f1 >= 0:
        ablation_verdict = (
            f"Mantener Dropout (p={best_config['dropout']}) mejora el desempeño en prueba "
            f"(ΔPR-AUC={delta_pr_auc:+.4f}, ΔF1 macro={delta_f1:+.4f}) y reduce la brecha "
            f"de pérdida train-val en {delta_gap:+.4f}."
        )
    elif delta_pr_auc >= 0:
        ablation_verdict = (
            f"Mantener Dropout (p={best_config['dropout']}) mejora la métrica primaria "
            f"PR-AUC en prueba (ΔPR-AUC={delta_pr_auc:+.4f}, ΔF1 macro={delta_f1:+.4f}) "
            f"con cambio en brecha de pérdida train-val de {delta_gap:+.4f}."
        )
    else:
        ablation_verdict = (
            f"Bajo este corpus compacto (3,611 SMS de entrenamiento), eliminar Dropout "
            f"produjo ΔPR-AUC={delta_pr_auc:+.4f} y ΔF1 macro={delta_f1:+.4f} respecto al "
            f"modelo con Dropout (cambio en brecha de pérdida train-val: {delta_gap:+.4f}), "
            f"evidenciando el compromiso entre regularización y capacidad efectiva."
        )

    baseline_path = args.results_dir / "baseline_metrics.json"
    baseline_data: dict[str, Any] | None = None
    baseline_comparison: dict[str, Any] | None = None
    if baseline_path.exists():
        baseline_data = json.loads(baseline_path.read_text(encoding="utf-8"))
        bt = baseline_data["test_metrics"]
        baseline_comparison = {
            "baseline_model": baseline_data["model"],
            "baseline_test_metrics": {
                "pr_auc": bt["pr_auc"],
                "f1_macro": bt["f1_macro"],
                "precision": bt["precision"],
                "recall": bt["recall"],
                "roc_auc": bt["roc_auc"],
            },
            "delta_proposed_minus_baseline": {
                "pr_auc": round(prop_ts["pr_auc"]["mean"] - bt["pr_auc"], 6),
                "f1_macro": round(prop_ts["f1_macro"]["mean"] - bt["f1_macro"], 6),
                "precision": round(prop_ts["precision"]["mean"] - bt["precision"], 6),
                "recall": round(prop_ts["recall"]["mean"] - bt["recall"], 6),
                "roc_auc": round(prop_ts["roc_auc"]["mean"] - bt["roc_auc"], 6),
            },
        }

    # 10. Exportar JSON consolidado y CSV comparativo
    results_payload = {
        "experiment_metadata": {
            "project": "Filtrado de SMS no deseados (UCI SMS Spam Collection)",
            "model_family": "Embedding + BiGRU + Masked Mean/Max Pooling + Dropout + Linear",
            "selection_metric": "pr_auc",
            "threshold_selection_metric": "f1_macro (validation_only)",
            "std_ddof": 1,
            "seeds": list(seeds),
            "hardware": {
                "device": str(device),
                "cuda_available": torch.cuda.is_available(),
                "device_name": (
                    torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
                ),
                "os": platform.platform(),
                "processor": platform.processor(),
                "cpu_count": os.cpu_count(),
                "torch_num_threads": torch.get_num_threads(),
                "python_version": platform.python_version(),
                "torch_version": torch.__version__,
            },
            "dataset_splits": {
                "train_size": len(train_texts),
                "val_size": len(val_texts),
                "test_size": len(test_texts),
                "train_ham": n_ham_train,
                "train_spam": n_spam_train,
                "pos_weight_train": round(pos_weight_value, 6),
                "zero_leakage_verified": True,
            },
        },
        "vocabulary_stats": vocab_stats,
        "sanity_check": sanity,
        "hyperparameter_search": {
            "seed": seeds[0],
            "selection_split": "val",
            "total_seconds": round(search_elapsed, 4),
            "trials": search_trials,
            "selected_config": best_config,
        },
        "architecture": architecture_summary,
        "proposed_gru": proposed_exp,
        "ablation_no_dropout": ablation_exp,
        "best_checkpoint": {
            "path": str(checkpoint_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "seed": best_proposed_bundle["seed"],
            "best_epoch": best_proposed_bundle["best_epoch"],
            "threshold": best_proposed_bundle["threshold"],
            "size_mb": round(checkpoint_size_mb, 4),
            "under_100mb": checkpoint_size_mb < 100.0,
            "val_metrics": best_proposed_bundle["val_metrics"],
            "test_metrics": best_proposed_bundle["test_metrics"],
        },
        "ablation_comparison": {
            "component_ablated": "Dropout (embedding + head)",
            "proposed_dropout": best_config["dropout"],
            "ablation_dropout": 0.0,
            "delta_test_proposed_minus_ablation": {
                "pr_auc": delta_pr_auc,
                "f1_macro": delta_f1,
                "precision": round(
                    prop_ts["precision"]["mean"] - abl_ts["precision"]["mean"], 6
                ),
                "recall": round(prop_ts["recall"]["mean"] - abl_ts["recall"]["mean"], 6),
                "roc_auc": delta_roc,
                "generalization_loss_gap": delta_gap,
            },
            "conclusion": ablation_verdict,
        },
        "baseline_comparison": baseline_comparison,
    }

    results_json_path = args.results_dir / "gru_results.json"
    results_json_path.write_text(
        json.dumps(results_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    comparison_csv_path = args.results_dir / "comparison_table.csv"
    write_comparison_csv(
        csv_path=comparison_csv_path,
        baseline_data=baseline_data,
        proposed=proposed_exp,
        ablation=ablation_exp,
        gru_params=architecture_summary["trainable_params"],
    )

    print("\n[train_gru] === Resumen final en prueba (media ± DE, 3 semillas) ===")
    for title, ts in (
        ("GRU propuesta", prop_ts),
        ("GRU sin Dropout", abl_ts),
    ):
        print(
            f"[train_gru] {title:16s} -> "
            f"PR-AUC={ts['pr_auc']['formatted']} | "
            f"F1 macro={ts['f1_macro']['formatted']} | "
            f"Precisión={ts['precision']['formatted']} | "
            f"Recall={ts['recall']['formatted']} | "
            f"AUROC={ts['roc_auc']['formatted']} | "
            f"Tiempo={ts['train_time_seconds']['formatted']}"
        )
    print(f"[train_gru] Conclusión ablación: {ablation_verdict}")
    print(f"[train_gru] Resultados guardados en: {results_json_path}")
    print(f"[train_gru] Tabla comparativa guardada en: {comparison_csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
