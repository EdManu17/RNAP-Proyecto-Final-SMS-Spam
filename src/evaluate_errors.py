"""Generación de gráficas legibles en escala de grises y análisis de errores en prueba.

Cumple con los criterios R6, P9 y Sección 7 (figuras legibles en escala de grises):
- Genera en `results/figures/` tres figuras en alta resolución (PNG 300 DPI y PDF):
  (a) `learning_curves.{png,pdf}`: curvas de pérdida y PR-AUC (entrenamiento/validación).
  (b) `confusion_matrix_test.{png,pdf}`: matriz de confusión en prueba del mejor modelo GRU.
  (c) `model_comparison.{png,pdf}`: comparación de métricas (línea base vs. GRU vs. ablación)
      con barras de desviación estándar y patrones diferenciados para escala de grises.
- Extrae todos los falsos positivos y falsos negativos reales de `data/splits/test.csv`
  con su probabilidad predicha, tasa de tokens OOV y causas probables en
  `results/error_analysis.json`.

Uso:
    python src/evaluate_errors.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model_gru import SMSGRUClassifier  # noqa: E402
from train_gru import (  # noqa: E402
    SMSDataset,
    UNK_IDX,
    Vocabulary,
    collate_batch,
    compute_metrics,
    load_split,
    tokenize_sms,
)

PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"


def configure_matplotlib_grayscale_style() -> None:
    """Configura tipografía y trazos nítidos optimizados para impresión LNCS en escala de grises."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "axes.edgecolor": "#222222",
            "axes.linewidth": 0.9,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _aggregate_histories(runs: list[dict[str, Any]], key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula media y DE por época sobre las épocas completadas por las 3 semillas."""
    min_epochs = min(len(run["history"][key]) for run in runs)
    matrix = np.array([run["history"][key][:min_epochs] for run in runs], dtype=float)
    epochs = np.arange(1, min_epochs + 1)
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0, ddof=1) if matrix.shape[0] > 1 else np.zeros_like(mean)
    return epochs, mean, std


def plot_learning_curves(gru_results: dict[str, Any], figures_dir: Path) -> list[Path]:
    """Figura (a): Curvas de pérdida y PR-AUC de entrenamiento y validación en escala de grises."""
    prop_runs = gru_results["proposed_gru"]["runs"]
    abl_runs = gru_results["ablation_no_dropout"]["runs"]

    ep_tr_l, mean_tr_l, std_tr_l = _aggregate_histories(prop_runs, "train_loss")
    ep_va_l, mean_va_l, std_va_l = _aggregate_histories(prop_runs, "val_loss")
    ep_ab_l, mean_ab_l, std_ab_l = _aggregate_histories(abl_runs, "val_loss")

    ep_tr_p, mean_tr_p, std_tr_p = _aggregate_histories(prop_runs, "train_pr_auc")
    ep_va_p, mean_va_p, std_va_p = _aggregate_histories(prop_runs, "val_pr_auc")
    ep_ab_p, mean_ab_p, std_ab_p = _aggregate_histories(abl_runs, "val_pr_auc")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), constrained_layout=True)

    # Panel izquierdo: Pérdida
    ax = axes[0]
    ax.plot(
        ep_tr_l,
        mean_tr_l,
        color="#000000",
        linestyle="-",
        marker="o",
        markersize=4.5,
        linewidth=1.8,
        label="GRU propuesta — Entrenamiento",
    )
    ax.fill_between(
        ep_tr_l,
        np.maximum(0.0, mean_tr_l - std_tr_l),
        mean_tr_l + std_tr_l,
        color="#000000",
        alpha=0.12,
    )

    ax.plot(
        ep_va_l,
        mean_va_l,
        color="#404040",
        linestyle="--",
        marker="s",
        markersize=4.5,
        linewidth=1.8,
        label="GRU propuesta — Validación",
    )
    ax.fill_between(
        ep_va_l,
        np.maximum(0.0, mean_va_l - std_va_l),
        mean_va_l + std_va_l,
        color="#404040",
        alpha=0.16,
    )

    ax.plot(
        ep_ab_l,
        mean_ab_l,
        color="#7A7A7A",
        linestyle="-.",
        marker="^",
        markersize=4.5,
        linewidth=1.5,
        label="Ablación (sin Dropout) — Validación",
    )
    ax.fill_between(
        ep_ab_l,
        np.maximum(0.0, mean_ab_l - std_ab_l),
        mean_ab_l + std_ab_l,
        color="#7A7A7A",
        alpha=0.12,
    )

    max_loss = float(
        max(
            (mean_tr_l + std_tr_l).max(),
            (mean_va_l + std_va_l).max(),
            (mean_ab_l + std_ab_l).max(),
        )
    )
    ax.set_ylim(-0.02, max_loss * 1.32)
    ax.set_title("(a) Evolución de la pérdida (BCEWithLogitsLoss)")
    ax.set_xlabel("Época")
    ax.set_ylabel("Pérdida promedio (media ± DE, 3 semillas)")
    ax.set_xticks(ep_tr_l)
    ax.grid(True, linestyle=":", linewidth=0.7, color="#BDBDBD")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#999999", loc="upper left")

    # Panel derecho: PR-AUC
    ax = axes[1]
    ax.plot(
        ep_tr_p,
        mean_tr_p,
        color="#000000",
        linestyle="-",
        marker="o",
        markersize=4.5,
        linewidth=1.8,
        label="GRU propuesta — Entrenamiento",
    )
    ax.fill_between(
        ep_tr_p,
        np.maximum(0.0, mean_tr_p - std_tr_p),
        np.minimum(1.0, mean_tr_p + std_tr_p),
        color="#000000",
        alpha=0.12,
    )

    ax.plot(
        ep_va_p,
        mean_va_p,
        color="#404040",
        linestyle="--",
        marker="s",
        markersize=4.5,
        linewidth=1.8,
        label="GRU propuesta — Validación",
    )
    ax.fill_between(
        ep_va_p,
        np.maximum(0.0, mean_va_p - std_va_p),
        np.minimum(1.0, mean_va_p + std_va_p),
        color="#404040",
        alpha=0.16,
    )

    ax.plot(
        ep_ab_p,
        mean_ab_p,
        color="#7A7A7A",
        linestyle="-.",
        marker="^",
        markersize=4.5,
        linewidth=1.5,
        label="Ablación (sin Dropout) — Validación",
    )
    ax.fill_between(
        ep_ab_p,
        np.maximum(0.0, mean_ab_p - std_ab_p),
        np.minimum(1.0, mean_ab_p + std_ab_p),
        color="#7A7A7A",
        alpha=0.12,
    )

    min_pr = float(min(mean_va_p.min(), mean_ab_p.min(), mean_tr_p.min()))
    ax.set_ylim(max(0.0, min_pr - 0.04), 1.008)
    ax.set_title("(b) Evolución de PR-AUC")
    ax.set_xlabel("Época")
    ax.set_ylabel("PR-AUC (media ± DE, 3 semillas)")
    ax.set_xticks(ep_tr_p)
    ax.grid(True, linestyle=":", linewidth=0.7, color="#BDBDBD")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#999999", loc="lower right")

    out_paths = [
        figures_dir / "learning_curves.png",
        figures_dir / "learning_curves.pdf",
    ]
    for path in out_paths:
        fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return out_paths


def plot_confusion_matrix(
    test_metrics: dict[str, Any],
    seed: int,
    threshold: float,
    figures_dir: Path,
) -> list[Path]:
    """Figura (b): Matriz de confusión en prueba en alto contraste (escala de grises)."""
    cm_dict = test_metrics["confusion_matrix"]
    cm = np.array(
        [
            [cm_dict["tn"], cm_dict["fp"]],
            [cm_dict["fn"], cm_dict["tp"]],
        ],
        dtype=int,
    )
    row_sums = cm.sum(axis=1, keepdims=True)
    row_pct = cm / np.maximum(row_sums, 1) * 100.0
    total = int(cm.sum())

    fig, ax = plt.subplots(figsize=(5.4, 4.7), constrained_layout=True)
    im = ax.imshow(cm, interpolation="nearest", cmap="Greys", vmin=0, vmax=cm.max() * 1.15)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Número de mensajes SMS", rotation=90)

    classes = ["Ham (0)", "Spam (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(classes, fontweight="bold")
    ax.set_yticklabels(classes, fontweight="bold")
    ax.set_xlabel("Etiqueta predicha")
    ax.set_ylabel("Etiqueta real")

    cell_tags = [["VN", "FP"], ["FN", "VP"]]
    threshold_color = cm.max() * 0.48
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            text_color = "white" if val > threshold_color else "#111111"
            label_text = (
                f"{cell_tags[i][j]}: {val}\n"
                f"({row_pct[i, j]:.1f}% clase)\n"
                f"[{val / total * 100.0:.1f}% total]"
            )
            ax.text(
                j,
                i,
                label_text,
                ha="center",
                va="center",
                color=text_color,
                fontsize=9.5,
                fontweight="bold" if i == j else "normal",
            )

    # Bordes nítidos entre celdas
    ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax.grid(which="minor", color="#111111", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_title(
        f"Matriz de confusión en prueba — Mejor GRU (seed={seed}, umbral={threshold:.2f})\n"
        f"PR-AUC={test_metrics['pr_auc']:.4f} | F1 macro={test_metrics['f1_macro']:.4f} | "
        f"P={test_metrics['precision']:.4f} | R={test_metrics['recall']:.4f}",
        fontsize=9.5,
        pad=10,
    )

    out_paths = [
        figures_dir / "confusion_matrix_test.png",
        figures_dir / "confusion_matrix_test.pdf",
    ]
    for path in out_paths:
        fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return out_paths


def plot_model_comparison(
    baseline_data: dict[str, Any],
    gru_results: dict[str, Any],
    figures_dir: Path,
) -> list[Path]:
    """Figura (c): Comparación de métricas con barras de DE y patrones para escala de grises."""
    metrics = [
        ("pr_auc", "PR-AUC"),
        ("f1_macro", "F1 macro"),
        ("precision", "Precisión\n(spam)"),
        ("recall", "Recall\n(spam)"),
        ("roc_auc", "AUROC"),
    ]

    bt = baseline_data["test_metrics"]
    prop_ts = gru_results["proposed_gru"]["test_summary"]
    abl_ts = gru_results["ablation_no_dropout"]["test_summary"]

    base_means = [float(bt[k]) for k, _ in metrics]
    prop_means = [float(prop_ts[k]["mean"]) for k, _ in metrics]
    prop_stds = [float(prop_ts[k]["std"]) for k, _ in metrics]
    abl_means = [float(abl_ts[k]["mean"]) for k, _ in metrics]
    abl_stds = [float(abl_ts[k]["std"]) for k, _ in metrics]

    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.8, 5.4), constrained_layout=True)

    bars_base = ax.bar(
        x - width,
        base_means,
        width=width,
        color="#E0E0E0",
        edgecolor="#111111",
        linewidth=1.0,
        hatch="///",
        label="Línea base: TF-IDF + Reg. Logística (1 corrida determinista)",
    )
    bars_prop = ax.bar(
        x,
        prop_means,
        width=width,
        yerr=prop_stds,
        capsize=3.5,
        error_kw={"ecolor": "#000000", "elinewidth": 1.1, "capthick": 1.1},
        color="#2B2B2B",
        edgecolor="#000000",
        linewidth=1.0,
        label="GRU propuesta: Embedding + BiGRU + Dropout (3 semillas, media ± DE)",
    )
    bars_abl = ax.bar(
        x + width,
        abl_means,
        width=width,
        yerr=abl_stds,
        capsize=3.5,
        error_kw={"ecolor": "#000000", "elinewidth": 1.1, "capthick": 1.1},
        color="#9E9E9E",
        edgecolor="#111111",
        linewidth=1.0,
        hatch="...",
        label="Ablación: GRU sin Dropout (3 semillas, media ± DE)",
    )

    # Anotaciones numéricas sobre cada barra
    for bars, stds in ((bars_base, [0.0] * len(metrics)), (bars_prop, prop_stds), (bars_abl, abl_stds)):
        for bar, sd in zip(bars, stds):
            height = bar.get_height()
            offset = sd + 0.0045
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(1.018, height + offset),
                f"{height:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#111111",
                rotation=0,
            )

    min_val = min(
        min(base_means),
        min(m - s for m, s in zip(prop_means, prop_stds)),
        min(m - s for m, s in zip(abl_means, abl_stds)),
    )
    y_low = max(0.0, np.floor((min_val - 0.04) * 20) / 20)
    ax.set_ylim(y_low, 1.032)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics], fontweight="bold")
    ax.set_ylabel("Desempeño en conjunto de prueba (n = 774)")
    ax.set_title("Comparación en prueba: Línea base vs. GRU propuesta vs. Ablación sin Dropout")
    ax.grid(axis="y", linestyle=":", linewidth=0.75, color="#BDBDBD")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#888888",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=1,
    )

    out_paths = [
        figures_dir / "model_comparison.png",
        figures_dir / "model_comparison.pdf",
    ]
    for path in out_paths:
        fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return out_paths


def classify_error_cause(
    error_type: str,
    tokens: list[str],
    oov_ratio: float,
    prob_spam: float,
    threshold: float,
) -> tuple[str, str]:
    """Asigna una categoría y explicación probable del error para análisis cualitativo (P9)."""
    token_set = set(tokens)
    has_spam_markers = bool(token_set & {"<PHONE>", "<MONEY>", "<URL>", "<EMAIL>"})
    has_num = "<NUM>" in token_set
    near_boundary = abs(prob_spam - threshold) <= 0.15

    if error_type == "false_negative":
        if not has_spam_markers and len(tokens) <= 14:
            return (
                "spam_corto_sin_marcadores",
                "Mensaje spam breve sin marcadores explícitos (<PHONE>, <MONEY>, <URL>), con estilo similar a un SMS conversacional.",
            )
        if oov_ratio >= 0.20:
            return (
                "alto_oov_en_spam",
                f"Alta proporción de tokens fuera de vocabulario ({oov_ratio:.0%}) por abreviaturas, jerga o términos poco frecuentes en entrenamiento.",
            )
        if not has_spam_markers:
            return (
                "spam_conversacional_sin_entidades",
                "Spam redactado en tono conversacional/informativo sin teléfonos, enlaces ni montos monetarios explícitos.",
            )
        if near_boundary:
            return (
                "frontera_de_decision",
                "Probabilidad predicha cercana al umbral de decisión seleccionado en validación.",
            )
        return (
            "patron_spam_atipico",
            "Estructura léxica poco representada entre los 449 mensajes spam de entrenamiento.",
        )

    # false_positive
    if has_spam_markers or has_num:
        return (
            "ham_con_marcadores_numericos_o_enlaces",
            "Mensaje legítimo (ham) que contiene números, códigos, enlaces o símbolos frecuentes en spam (<PHONE>/<NUM>/<URL>/<MONEY>).",
        )
    if oov_ratio >= 0.25:
        return (
            "alto_oov_en_ham",
            f"Mensaje legítimo con alta proporción de tokens <UNK> ({oov_ratio:.0%}), dificultando su desambiguación semántica.",
        )
    if near_boundary:
        return (
            "frontera_de_decision",
            "Mensaje ham con vocabulario promocional o urgente cuya probabilidad superó ligeramente el umbral.",
        )
    return (
        "ham_con_vocabulario_promocional_o_urgente",
        "Mensaje legítimo que emplea palabras asociadas al spam (p. ej., llamadas, premios, texto o signos de exclamación).",
    )


@torch.no_grad()
def run_error_analysis(
    checkpoint_path: Path,
    splits_dir: Path,
    output_json: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Carga el mejor modelo GRU, verifica métricas en prueba y extrae FP/FN reales."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    vocab = Vocabulary.from_dict(checkpoint["vocab"])
    max_len = int(checkpoint["max_len"])
    threshold = float(checkpoint["threshold"])
    seed = int(checkpoint["seed"])

    model = SMSGRUClassifier(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    test_texts, y_test = load_split(splits_dir / "test.csv")
    test_dataset = SMSDataset(test_texts, y_test, vocab=vocab, max_len=max_len)
    test_loader = DataLoader(
        test_dataset,
        batch_size=128,
        shuffle=False,
        collate_fn=collate_batch,
    )

    all_probs: list[np.ndarray] = []
    for input_ids, lengths, _ in test_loader:
        input_ids = input_ids.to(device)
        lengths = lengths.to(device)
        logits = model(input_ids, lengths)
        all_probs.append(torch.sigmoid(logits).cpu().numpy())

    probs = np.concatenate(all_probs)
    preds = (probs >= threshold).astype(int)
    recomputed_metrics = compute_metrics(y_test, preds, probs)

    # Verificar coherencia exacta con las métricas guardadas al entrenar
    saved_pr = float(checkpoint["test_metrics"]["pr_auc"])
    assert abs(recomputed_metrics["pr_auc"] - saved_pr) < 1e-4, (
        f"Desajuste al recargar checkpoint: {recomputed_metrics['pr_auc']} vs {saved_pr}"
    )

    false_positives: list[dict[str, Any]] = []
    false_negatives: list[dict[str, Any]] = []
    correct_oov: list[float] = []
    error_oov: list[float] = []
    correct_lens: list[int] = []
    error_lens: list[int] = []
    cause_counter: Counter[str] = Counter()

    for idx, (text, true_id, pred_id, prob) in enumerate(zip(test_texts, y_test, preds, probs)):
        tokens = tokenize_sms(text)[:max_len]
        ids = [vocab.token_to_id.get(tok, UNK_IDX) for tok in tokens]
        oov_tokens = [tok for tok, tid in zip(tokens, ids) if tid == UNK_IDX]
        oov_ratio = len(oov_tokens) / max(1, len(tokens))

        if int(true_id) == int(pred_id):
            correct_oov.append(oov_ratio)
            correct_lens.append(len(tokens))
            continue

        error_oov.append(oov_ratio)
        error_lens.append(len(tokens))
        error_type = "false_positive" if int(true_id) == 0 else "false_negative"
        cause_code, cause_explanation = classify_error_cause(
            error_type=error_type,
            tokens=tokens,
            oov_ratio=oov_ratio,
            prob_spam=float(prob),
            threshold=threshold,
        )
        cause_counter[cause_code] += 1

        record = {
            "test_index": int(idx),
            "error_type": error_type,
            "true_label": "spam" if int(true_id) == 1 else "ham",
            "pred_label": "spam" if int(pred_id) == 1 else "ham",
            "prob_spam": round(float(prob), 6),
            "threshold": threshold,
            "text": text,
            "num_tokens": len(tokens),
            "oov_count": len(oov_tokens),
            "oov_ratio": round(oov_ratio, 4),
            "oov_tokens": oov_tokens,
            "special_signals": sorted(
                tok for tok in set(tokens) if tok.startswith("<") and tok.endswith(">")
            ),
            "probable_cause_category": cause_code,
            "probable_cause_explanation": cause_explanation,
        }
        if error_type == "false_positive":
            false_positives.append(record)
        else:
            false_negatives.append(record)

    # Ordenar: FP más confiados primero; FN con menor probabilidad predicha primero
    false_positives.sort(key=lambda r: r["prob_spam"], reverse=True)
    false_negatives.sort(key=lambda r: r["prob_spam"])

    total_errors = len(false_positives) + len(false_negatives)
    analysis_payload = {
        "model_evaluated": {
            "checkpoint_path": str(checkpoint_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "seed": seed,
            "threshold": threshold,
            "test_metrics": recomputed_metrics,
        },
        "summary": {
            "test_total": int(len(y_test)),
            "total_errors": total_errors,
            "error_rate": round(total_errors / max(1, len(y_test)), 6),
            "false_positives_count": len(false_positives),
            "false_negatives_count": len(false_negatives),
            "avg_oov_ratio_correct": round(float(np.mean(correct_oov)) if correct_oov else 0.0, 4),
            "avg_oov_ratio_errors": round(float(np.mean(error_oov)) if error_oov else 0.0, 4),
            "avg_tokens_correct": round(float(np.mean(correct_lens)) if correct_lens else 0.0, 2),
            "avg_tokens_errors": round(float(np.mean(error_lens)) if error_lens else 0.0, 2),
            "probable_cause_counts": dict(cause_counter),
        },
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(analysis_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return analysis_payload, recomputed_metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Genera figuras en escala de grises y análisis de errores en prueba."
    )
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args(argv)

    results_dir: Path = args.results_dir
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    baseline_path = results_dir / "baseline_metrics.json"
    gru_results_path = results_dir / "gru_results.json"
    checkpoint_path = results_dir / "best_gru_model.pt"

    for req_path in (baseline_path, gru_results_path, checkpoint_path):
        if not req_path.exists():
            raise FileNotFoundError(
                f"Falta el archivo requerido {req_path}. "
                "Ejecuta primero src/train_baseline.py y src/train_gru.py."
            )

    baseline_data = json.loads(baseline_path.read_text(encoding="utf-8"))
    gru_results = json.loads(gru_results_path.read_text(encoding="utf-8"))

    configure_matplotlib_grayscale_style()

    # Análisis de errores y verificación del mejor modelo en prueba
    error_json_path = results_dir / "error_analysis.json"
    error_analysis, test_metrics = run_error_analysis(
        checkpoint_path=checkpoint_path,
        splits_dir=args.splits_dir,
        output_json=error_json_path,
    )

    best_info = gru_results["best_checkpoint"]
    fig_a = plot_learning_curves(gru_results, figures_dir)
    fig_b = plot_confusion_matrix(
        test_metrics=test_metrics,
        seed=int(best_info["seed"]),
        threshold=float(best_info["threshold"]),
        figures_dir=figures_dir,
    )
    fig_c = plot_model_comparison(baseline_data, gru_results, figures_dir)

    print("[evaluate_errors] Figuras generadas (PNG 300 DPI + PDF, escala de grises):")
    for path in (*fig_a, *fig_b, *fig_c):
        print(f"[evaluate_errors]   - {path.relative_to(PROJECT_ROOT)}")

    s = error_analysis["summary"]
    print(
        f"[evaluate_errors] Errores en prueba (n={s['test_total']}): "
        f"total={s['total_errors']} ({s['error_rate']:.2%}) | "
        f"FP={s['false_positives_count']} | FN={s['false_negatives_count']}"
    )
    print(
        f"[evaluate_errors] OOV promedio: correctos={s['avg_oov_ratio_correct']:.2%} vs. "
        f"errores={s['avg_oov_ratio_errors']:.2%}"
    )
    print(f"[evaluate_errors] Análisis detallado guardado en: {error_json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
