"""Interfaz web moderna en Streamlit para el clasificador BiGRU de SMS spam.

Proyecto final — Redes Neuronales y Aprendizaje Profundo (UPIIT–IPN).

Características principales:
- Diseño institucional limpio con paleta IPN–UPIIT (guinda #5A1236, azul #1E508C,
  fondos suaves #F7F9FC y tarjetas con bordes redondeados y sombras sutiles).
- Carga cacheada sin fuga de datos (`@st.cache_resource`):
  * BiGRU entrenada (`results/best_gru_model.pt`) mediante `src/demo.py`
    en modo `model.eval()` + `torch.no_grad()`.
  * Línea base exacta de `src/train_baseline.py` (`TfidfVectorizer(ngram_range=(1,2),
    min_df=1, sublinear_tf=True)` + `LogisticRegression(C=10.0, class_weight="balanced",
    solver="liblinear")`) ajustada en memoria exclusivamente sobre `data/splits/train.csv`.
- Tres pestañas interactivas:
  1. Analizador interactivo, duelo en vivo BiGRU vs. TF-IDF y explicabilidad
     palabra por palabra (*leave-one-out*).
  2. Evaluación por lote sobre `data/demo_examples.csv` o cualquier CSV externo
     con columnas `mensaje,etiqueta`.
  3. Simulador en tiempo real de Bandeja Principal vs. Cuarentena Revisable
     al variar el umbral de decisión τ ∈ [0.10, 0.99].

Ejecución:
    streamlit run src/app_streamlit.py
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import html
import inspect
import io
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

# Permitir ejecución desde la raíz (`streamlit run src/app_streamlit.py`) o desde `src/`
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from demo import DEFAULT_CHECKPOINT, SPECIAL_ENTITIES, SMSDemoPredictor  # noqa: E402
from train_baseline import DEFAULT_SEED, build_pipeline, load_split  # noqa: E402
from train_gru import UNK_IDX, tokenize_sms  # noqa: E402

PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_EXAMPLES_CSV = PROJECT_ROOT / "data" / "demo_examples.csv"
DEFAULT_TRAIN_SPLIT = PROJECT_ROOT / "data" / "splits" / "train.csv"

# Paleta institucional IPN–UPIIT y colores semánticos
COLOR_GUINDA = "#5A1236"
COLOR_AZUL = "#1E508C"
COLOR_BG = "#F7F9FC"
COLOR_HAM = "#15803D"
COLOR_SPAM = "#B91C1C"

# Compatibilidad sin advertencias de deprecación entre Streamlit >= 1.32 y >= 1.49 (1.58+)
_BUTTON_SUPPORTS_WIDTH = "width" in inspect.signature(st.button).parameters
_DATAFRAME_SUPPORTS_WIDTH = "width" in inspect.signature(st.dataframe).parameters


def _stretch_button_kwargs() -> dict[str, Any]:
    return {"width": "stretch"} if _BUTTON_SUPPORTS_WIDTH else {"use_container_width": True}


def _stretch_df_kwargs() -> dict[str, Any]:
    return {"width": "stretch"} if _DATAFRAME_SUPPORTS_WIDTH else {"use_container_width": True}


# =============================================================================
# Funciones núcleo (puras e importables para pruebas automatizadas)
# =============================================================================


def normalize_sms_text(text: str) -> str:
    """Normaliza saltos de línea y espacios múltiples en un solo mensaje SMS."""
    if text is None:
        return ""
    return " ".join(str(text).replace("\r\n", " ").replace("\n", " ").replace("\r", " ").split())


def parse_examples_csv(source: Path | str | io.BytesIO | Any) -> pd.DataFrame:
    """Lee y valida un CSV con columnas exactas `mensaje` y `etiqueta` (`ham`/`spam`)."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"No se encontró el archivo CSV: {path}")
        raw_df = pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)
    else:
        raw_bytes = source.getvalue() if hasattr(source, "getvalue") else source.read()
        if isinstance(raw_bytes, str):
            raw_bytes = raw_bytes.encode("utf-8")
        decoded: str | None = None
        for enc in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                decoded = raw_bytes.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if decoded is None:
            raise ValueError("No se pudo decodificar el archivo CSV en UTF-8 ni Latin-1.")
        raw_df = pd.read_csv(io.StringIO(decoded), dtype=str, keep_default_na=False)

    # Normalizar nombres de columna eliminando BOM o espacios accidentales
    raw_df.columns = [str(col).strip().lstrip("\ufeff").lower() for col in raw_df.columns]
    required_cols = ["mensaje", "etiqueta"]
    missing = [c for c in required_cols if c not in raw_df.columns]
    if missing:
        raise ValueError(
            f"El CSV debe contener las columnas `mensaje` y `etiqueta`. Faltan: {', '.join(missing)}."
        )

    df = raw_df[required_cols].copy()
    df["mensaje"] = df["mensaje"].map(normalize_sms_text)
    df["etiqueta"] = df["etiqueta"].str.strip().str.lower()

    df = df[df["mensaje"].str.len() > 0].reset_index(drop=True)
    if df.empty:
        raise ValueError("El archivo CSV no contiene mensajes válidos.")

    invalid_labels = sorted(set(df["etiqueta"]) - {"ham", "spam"})
    if invalid_labels:
        raise ValueError(
            "La columna `etiqueta` solo admite valores `ham` o `spam`. "
            f"Valores inválidos encontrados: {invalid_labels}"
        )

    return df


def load_demo_examples(csv_path: Path = DEFAULT_EXAMPLES_CSV) -> pd.DataFrame:
    """Carga el banco curado de ejemplos etiquetados desde disco."""
    return parse_examples_csv(csv_path)


def load_gru_predictor(checkpoint_path: Path = DEFAULT_CHECKPOINT) -> SMSDemoPredictor:
    """Carga el predictor BiGRU desde `results/best_gru_model.pt` reutilizando `src/demo.py`."""
    return SMSDemoPredictor(checkpoint_path=checkpoint_path)


def load_baseline_bundle(train_csv_path: Path = DEFAULT_TRAIN_SPLIT) -> dict[str, Any]:
    """Ajusta en memoria la línea base exacta de `src/train_baseline.py` solo con `train.csv`."""
    x_train, y_train = load_split(train_csv_path)
    pipeline = build_pipeline(
        ngram_range=(1, 2),
        min_df=1,
        c_value=10.0,
        class_weight="balanced",
        seed=DEFAULT_SEED,
    )
    t0 = time.perf_counter()
    pipeline.fit(x_train, y_train)
    fit_seconds = time.perf_counter() - t0

    tfidf_step = pipeline.named_steps["tfidf"]
    clf_step = pipeline.named_steps["clf"]
    return {
        "pipeline": pipeline,
        "fit_seconds": round(fit_seconds, 4),
        "train_size": len(x_train),
        "vocab_size": int(len(tfidf_step.vocabulary_)),
        "num_parameters": int(clf_step.coef_.size + clf_step.intercept_.size),
        "threshold": 0.5,
    }


@st.cache_resource(show_spinner="Cargando modelo BiGRU (PyTorch)...")
def get_cached_gru_predictor() -> SMSDemoPredictor:
    """Carga y cachea el checkpoint BiGRU en modo evaluación (`model.eval()`)."""
    return load_gru_predictor(DEFAULT_CHECKPOINT)


@st.cache_resource(show_spinner="Ajustando línea base TF-IDF + Regresión Logística en train.csv...")
def get_cached_baseline_bundle() -> dict[str, Any]:
    """Ajusta y cachea la línea base TF-IDF + Regresión Logística sin fuga de datos."""
    return load_baseline_bundle(DEFAULT_TRAIN_SPLIT)


@st.cache_data(show_spinner=False)
def get_cached_demo_examples() -> pd.DataFrame:
    """Carga y cachea los 24 ejemplos curados de `data/demo_examples.csv`."""
    return load_demo_examples(DEFAULT_EXAMPLES_CSV)


def predict_baseline(
    baseline_pipeline: Pipeline,
    text: str,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Evalúa un SMS individual con la línea base TF-IDF + Regresión Logística."""
    normalized = normalize_sms_text(text)
    t0 = time.perf_counter()
    prob_spam = float(baseline_pipeline.predict_proba([normalized])[0, 1])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    label = "SPAM" if prob_spam >= threshold else "HAM"
    return {
        "text": normalized,
        "classification": label,
        "prob_spam": round(prob_spam, 6),
        "prob_ham": round(1.0 - prob_spam, 6),
        "threshold": float(threshold),
        "latency_ms": round(elapsed_ms, 2),
    }


def predict_dual(
    predictor: SMSDemoPredictor,
    baseline_pipeline: Pipeline,
    text: str,
) -> dict[str, Any]:
    """Ejecuta ambos modelos (BiGRU y TF-IDF) sobre el mismo SMS normalizado."""
    normalized = normalize_sms_text(text)
    gru_res = predictor.predict(normalized)
    base_res = predict_baseline(baseline_pipeline, normalized, threshold=0.5)
    return {
        "normalized_text": normalized,
        "gru": gru_res,
        "baseline": base_res,
        "models_agree": gru_res["classification"] == base_res["classification"],
    }


@torch.no_grad()
def explain_leave_one_out(predictor: SMSDemoPredictor, text: str) -> dict[str, Any]:
    """Calcula explicabilidad palabra por palabra mediante oclusión *leave-one-out* en la BiGRU.

    Oculta cada token uno por uno y mide `delta_spam = P_base(SPAM) - P_sin_token(SPAM)`:
    - `delta_spam > 0`: el token aumenta la probabilidad de SPAM (resaltado rojo).
    - `delta_spam < 0`: el token reduce la probabilidad de SPAM hacia HAM (resaltado verde).
    - Tokens fuera de vocabulario (`token_id == UNK_IDX`) se marcan con `is_oov=True`.
    """
    normalized = normalize_sms_text(text)
    t0 = time.perf_counter()

    tokens = tokenize_sms(normalized)[: predictor.max_len]
    ids, length = predictor.vocab.encode(normalized, max_len=predictor.max_len)
    if len(tokens) != len(ids):
        tokens = tokens[: len(ids)]

    # Probabilidad base sobre el mensaje completo
    base_input = torch.tensor([ids], dtype=torch.long, device=predictor.device)
    base_lengths = torch.tensor([length], dtype=torch.long, device=predictor.device)
    base_logit = float(predictor.model(base_input, base_lengths).item())
    base_prob = float(torch.sigmoid(torch.tensor(base_logit)).item())

    num_toks = len(ids)
    if num_toks == 1:
        # Si solo existe un token, se evalúa reemplazándolo por <UNK>
        loo_ids = torch.tensor([[UNK_IDX]], dtype=torch.long, device=predictor.device)
        loo_lengths = torch.tensor([1], dtype=torch.long, device=predictor.device)
    else:
        seq_len = num_toks - 1
        batch_rows = [ids[:i] + ids[i + 1 :] for i in range(num_toks)]
        loo_ids = torch.tensor(batch_rows, dtype=torch.long, device=predictor.device)
        loo_lengths = torch.full((num_toks,), seq_len, dtype=torch.long, device=predictor.device)

    loo_logits = predictor.model(loo_ids, loo_lengths)
    loo_probs = torch.sigmoid(loo_logits).detach().cpu().tolist()
    if isinstance(loo_probs, float):
        loo_probs = [loo_probs]

    token_attributions: list[dict[str, Any]] = []
    max_abs_delta = 0.0
    for idx, (tok, tid, prob_wo) in enumerate(zip(tokens, ids, loo_probs)):
        delta = base_prob - float(prob_wo)
        max_abs_delta = max(max_abs_delta, abs(delta))
        if delta > 0.002:
            direction = "spam"
        elif delta < -0.002:
            direction = "ham"
        else:
            direction = "neutral"
        token_attributions.append(
            {
                "position": idx,
                "token": tok,
                "token_id": int(tid),
                "is_oov": int(tid) == UNK_IDX,
                "is_entity": tok in SPECIAL_ENTITIES,
                "prob_without": round(float(prob_wo), 6),
                "delta_spam": round(delta, 6),
                "direction": direction,
            }
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "normalized_text": normalized,
        "base_prob_spam": round(base_prob, 6),
        "max_abs_delta": round(max_abs_delta, 6),
        "tokens": token_attributions,
        "latency_ms": round(elapsed_ms, 2),
    }


def render_heatmap_html(explanation: dict[str, Any]) -> str:
    """Genera HTML semántico para el mapa de calor *leave-one-out* palabra por palabra."""
    tokens = explanation["tokens"]
    max_abs = max(float(explanation["max_abs_delta"]), 0.05)

    chips: list[str] = []
    for item in tokens:
        tok_text = html.escape(item["token"])
        delta = float(item["delta_spam"])
        is_oov = bool(item["is_oov"])
        is_entity = bool(item["is_entity"])
        prob_wo = float(item["prob_without"])

        intensity = min(1.0, abs(delta) / max_abs)
        if delta > 0.002:
            alpha = 0.14 + 0.56 * (intensity**0.75)
            bg = f"rgba(185, 28, 28, {alpha:.2f})"
            text_color = "#FFFFFF" if alpha >= 0.48 else "#7F1D1D"
            solid_border = "1.5px solid rgba(185, 28, 28, 0.45)"
        elif delta < -0.002:
            alpha = 0.14 + 0.54 * (intensity**0.75)
            bg = f"rgba(21, 128, 61, {alpha:.2f})"
            text_color = "#FFFFFF" if alpha >= 0.48 else "#14532D"
            solid_border = "1.5px solid rgba(21, 128, 61, 0.45)"
        else:
            bg = "#F1F5F9"
            text_color = "#334155"
            solid_border = "1px solid #CBD5E1"

        border_style = "1.5px dashed #64748B" if is_oov else solid_border
        extra_weight = "700" if (abs(delta) >= 0.05 or is_entity) else "500"

        oov_tag = (
            "<span style='font-size:0.68rem;opacity:0.85;margin-left:3px;'>(UNK)</span>"
            if is_oov
            else ""
        )
        sign = "+" if delta >= 0 else ""
        tooltip = html.escape(
            f"Token: {item['token']} | ΔP(SPAM): {sign}{delta:.4f} | "
            f"P sin token: {prob_wo*100:.2f}%"
            + (" | Fuera de vocabulario (<UNK>)" if is_oov else "")
        )
        chips.append(
            f"<span class='loo-token' title='{tooltip}' style='"
            f"background:{bg};color:{text_color};border:{border_style};"
            f"font-weight:{extra_weight};'>{tok_text}{oov_tag}</span>"
        )

    legend_html = (
        "<div class='loo-legend'>"
        "<span><i class='swatch' style='background:rgba(185,28,28,0.55);border:1px solid #B91C1C;'></i>"
        "Aumenta P(SPAM)</span>"
        "<span><i class='swatch' style='background:rgba(21,128,61,0.52);border:1px solid #15803D;'></i>"
        "Reduce P(SPAM) → HAM</span>"
        "<span><i class='swatch' style='background:#F1F5F9;border:1px solid #CBD5E1;'></i>"
        "Impacto mínimo</span>"
        "<span><i class='swatch' style='background:#F8FAFC;border:1.5px dashed #64748B;'></i>"
        "Fuera de vocabulario (&lt;UNK&gt;)</span>"
        "</div>"
    )
    return f"<div class='loo-box'>{''.join(chips)}</div>{legend_html}"


def evaluate_batch(
    predictor: SMSDemoPredictor,
    baseline_pipeline: Pipeline,
    df: pd.DataFrame,
    threshold: float | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evalúa un lote de mensajes etiquetados con la BiGRU y la línea base TF-IDF."""
    active_threshold = float(predictor.calibrated_threshold if threshold is None else threshold)

    rows: list[dict[str, Any]] = []
    y_true: list[int] = []
    y_pred_gru: list[int] = []
    y_pred_base: list[int] = []
    gru_latencies: list[float] = []

    for idx, rec in df.reset_index(drop=True).iterrows():
        msg = normalize_sms_text(rec["mensaje"])
        true_label = str(rec["etiqueta"]).strip().upper()
        true_id = 1 if true_label == "SPAM" else 0

        gru_res = predictor.predict(msg)
        prob_gru = float(gru_res["prob_spam"])
        pred_gru_label = "SPAM" if prob_gru >= active_threshold else "HAM"
        pred_gru_id = 1 if pred_gru_label == "SPAM" else 0

        base_res = predict_baseline(baseline_pipeline, msg, threshold=0.5)
        pred_base_label = base_res["classification"]
        pred_base_id = 1 if pred_base_label == "SPAM" else 0

        is_correct = pred_gru_id == true_id
        y_true.append(true_id)
        y_pred_gru.append(pred_gru_id)
        y_pred_base.append(pred_base_id)
        gru_latencies.append(float(gru_res["latency_ms"]))

        rows.append(
            {
                "#": idx + 1,
                "Mensaje": msg,
                "Etiqueta real": true_label,
                "Predicción BiGRU": pred_gru_label,
                "Probabilidad": prob_gru,
                "Predicción TF-IDF": pred_base_label,
                "Prob. TF-IDF": float(base_res["prob_spam"]),
                "Estado": "✓ CORRECTO" if is_correct else "✗ INCORRECTO",
                "correcto": is_correct,
                "latencia_bigru_ms": float(gru_res["latency_ms"]),
                "latencia_tfidf_ms": float(base_res["latency_ms"]),
                "oov_count": int(gru_res["oov_count"]),
                "entidades": ", ".join(gru_res["entities_detected"]) if gru_res["entities_detected"] else "—",
            }
        )

    y_true_arr = np.array(y_true, dtype=int)
    y_gru_arr = np.array(y_pred_gru, dtype=int)
    y_base_arr = np.array(y_pred_base, dtype=int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_gru_arr, labels=[0, 1]).ravel()
    b_tn, b_fp, b_fn, b_tp = confusion_matrix(y_true_arr, y_base_arr, labels=[0, 1]).ravel()

    summary: dict[str, Any] = {
        "total": int(len(rows)),
        "threshold": active_threshold,
        "correct": int((y_true_arr == y_gru_arr).sum()),
        "accuracy": round(float(accuracy_score(y_true_arr, y_gru_arr)), 6),
        "precision_spam": round(
            float(precision_score(y_true_arr, y_gru_arr, pos_label=1, zero_division=0)), 6
        ),
        "recall_spam": round(
            float(recall_score(y_true_arr, y_gru_arr, pos_label=1, zero_division=0)), 6
        ),
        "f1_spam": round(float(f1_score(y_true_arr, y_gru_arr, pos_label=1, zero_division=0)), 6),
        "mean_latency_ms": round(float(np.mean(gru_latencies)) if gru_latencies else 0.0, 2),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "baseline_correct": int((y_true_arr == y_base_arr).sum()),
        "baseline_accuracy": round(float(accuracy_score(y_true_arr, y_base_arr)), 6),
        "baseline_confusion_matrix": {
            "tn": int(b_tn),
            "fp": int(b_fp),
            "fn": int(b_fn),
            "tp": int(b_tp),
        },
    }
    return pd.DataFrame(rows), summary


def simulate_inbox_quarantine(batch_df: pd.DataFrame, threshold: float) -> dict[str, Any]:
    """Recalcula Bandeja Principal vs. Cuarentena Revisable en tiempo real para un umbral τ."""
    tau = float(threshold)
    sim_df = batch_df.copy()
    sim_df["En Cuarentena"] = sim_df["Probabilidad"] >= tau
    sim_df["Predicción τ"] = np.where(sim_df["En Cuarentena"], "SPAM", "HAM")

    y_true = (sim_df["Etiqueta real"] == "SPAM").astype(int).to_numpy()
    y_pred = sim_df["En Cuarentena"].astype(int).to_numpy()
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    inbox_df = sim_df[~sim_df["En Cuarentena"]].sort_values("Probabilidad", ascending=False).reset_index(drop=True)
    quarantine_df = sim_df[sim_df["En Cuarentena"]].sort_values("Probabilidad", ascending=False).reset_index(drop=True)

    return {
        "threshold": tau,
        "total": int(len(sim_df)),
        "inbox_count": int(len(inbox_df)),
        "quarantine_count": int(len(quarantine_df)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision_spam": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "recall_spam": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "inbox_df": inbox_df,
        "quarantine_df": quarantine_df,
    }


# =============================================================================
# Estilos y componentes visuales IPN–UPIIT
# =============================================================================


def inject_custom_css() -> None:
    """Inyecta CSS institucional IPN–UPIIT sobre la interfaz Streamlit."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {COLOR_BG};
            color: #0F172A;
        }}
        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }}
        /* Encabezado institucional */
        .ipn-header {{
            background: linear-gradient(125deg, {COLOR_GUINDA} 0%, #731846 58%, {COLOR_AZUL} 100%);
            color: #FFFFFF;
            padding: 1.35rem 1.7rem;
            border-radius: 16px;
            box-shadow: 0 8px 24px rgba(90, 18, 54, 0.16);
            margin-bottom: 1.15rem;
        }}
        .ipn-eyebrow {{
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #FDE7F1;
            margin-bottom: 0.25rem;
        }}
        .ipn-title {{
            font-size: 1.65rem;
            font-weight: 800;
            margin: 0 0 0.35rem 0;
            line-height: 1.2;
            color: #FFFFFF;
        }}
        .ipn-subtitle {{
            font-size: 0.93rem;
            color: #E2E8F0;
            margin: 0 0 0.9rem 0;
        }}
        .spec-strip {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
        }}
        .spec-pill {{
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.28);
            border-radius: 999px;
            padding: 0.28rem 0.78rem;
            font-size: 0.82rem;
            font-weight: 600;
            color: #FFFFFF;
            backdrop-filter: blur(4px);
        }}
        .spec-pill span {{
            color: #FDE7F1;
            font-weight: 500;
            margin-right: 0.25rem;
        }}

        /* Pestañas */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.5rem;
            background: #FFFFFF;
            padding: 0.42rem;
            border-radius: 12px;
            border: 1px solid #E2E8F0;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: 9px;
            padding: 0.55rem 1.05rem;
            font-weight: 600;
            color: #334155;
        }}
        .stTabs [aria-selected="true"] {{
            background-color: {COLOR_GUINDA} !important;
            color: #FFFFFF !important;
        }}
        .stTabs [data-baseweb="tab-highlight"] {{
            display: none;
        }}

        /* Tarjetas limpias */
        .ui-card {{
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 3px 12px rgba(15, 23, 42, 0.05);
            margin-bottom: 0.85rem;
        }}
        .ui-card-title {{
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: {COLOR_AZUL};
            margin-bottom: 0.55rem;
        }}
        .kpi-card {{
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid {COLOR_GUINDA};
            border-radius: 14px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.045);
            height: 100%;
        }}
        .kpi-card.blue {{ border-top-color: {COLOR_AZUL}; }}
        .kpi-card.green {{ border-top-color: {COLOR_HAM}; }}
        .kpi-card.red {{ border-top-color: {COLOR_SPAM}; }}
        .kpi-label {{
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.25rem;
        }}
        .kpi-value {{
            font-size: 1.7rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.15;
        }}
        .kpi-sub {{
            font-size: 0.80rem;
            color: #64748B;
            margin-top: 0.2rem;
        }}

        /* Insignias semánticas */
        .verdict-pill {{
            display: inline-block;
            padding: 0.35rem 0.95rem;
            border-radius: 999px;
            font-size: 1.15rem;
            font-weight: 800;
            letter-spacing: 0.04em;
        }}
        .verdict-ham {{
            background: #ECFDF5;
            color: {COLOR_HAM};
            border: 1.5px solid #86EFAC;
        }}
        .verdict-spam {{
            background: #FEF2F2;
            color: {COLOR_SPAM};
            border: 1.5px solid #FCA5A5;
        }}
        .status-badge {{
            display: inline-block;
            padding: 0.38rem 0.95rem;
            border-radius: 10px;
            font-size: 0.96rem;
            font-weight: 800;
            letter-spacing: 0.03em;
        }}
        .status-ok {{
            background: #15803D;
            color: #FFFFFF;
        }}
        .status-err {{
            background: #B91C1C;
            color: #FFFFFF;
        }}
        .status-free {{
            background: #EFF6FF;
            color: {COLOR_AZUL};
            border: 1px solid #BFDBFE;
        }}

        /* Barra visual de probabilidad con marca de umbral */
        .prob-track-wrap {{
            margin-top: 34px;
            padding-top: 4px;
            margin-bottom: 0.35rem;
        }}
        .prob-track {{
            position: relative;
            height: 18px;
            background: #E2E8F0;
            border-radius: 999px;
            overflow: visible;
        }}
        .prob-fill {{
            height: 100%;
            border-radius: 999px;
            transition: width 0.25s ease;
        }}
        .prob-marker {{
            position: absolute;
            top: -5px;
            bottom: -5px;
            width: 3px;
            background: #0F172A;
            border-radius: 2px;
        }}
        .prob-marker-label {{
            position: absolute;
            top: -25px;
            left: 50%;
            transform: translateX(-50%);
            font-size: 0.73rem;
            font-weight: 700;
            line-height: 1.15;
            color: #0F172A;
            background: #F8FAFC;
            border: 1px solid #CBD5E1;
            border-radius: 6px;
            padding: 1px 6px;
            white-space: nowrap;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
        }}
        .prob-scale {{
            display: flex;
            justify-content: space-between;
            font-size: 0.75rem;
            color: #64748B;
            margin-top: 0.55rem;
        }}

        /* Mapa de calor leave-one-out */
        .loo-box {{
            background: #FAFCFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            line-height: 2.25;
            display: flex;
            flex-wrap: wrap;
            gap: 0.38rem;
            align-items: center;
        }}
        .loo-token {{
            display: inline-flex;
            align-items: baseline;
            padding: 0.16rem 0.52rem;
            border-radius: 8px;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.92rem;
            cursor: help;
        }}
        .loo-legend {{
            display: flex;
            flex-wrap: wrap;
            gap: 1.0rem;
            margin-top: 0.7rem;
            font-size: 0.82rem;
            color: #475569;
        }}
        .loo-legend .swatch {{
            display: inline-block;
            width: 13px;
            height: 13px;
            border-radius: 4px;
            vertical-align: -2px;
            margin-right: 0.35rem;
        }}

        /* Entidades y diagnóstico */
        .entity-pill {{
            display: inline-block;
            background: #EFF6FF;
            color: {COLOR_AZUL};
            border: 1px solid #BFDBFE;
            border-radius: 6px;
            padding: 0.14rem 0.48rem;
            font-size: 0.78rem;
            font-weight: 700;
            font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
            margin-right: 0.3rem;
        }}

        /* Matriz de confusión compacta */
        .cm-table {{
            width: 100%;
            border-collapse: separate;
            border-spacing: 6px;
            text-align: center;
            font-size: 0.88rem;
        }}
        .cm-table th {{
            color: #475569;
            font-weight: 700;
            padding: 0.35rem;
        }}
        .cm-cell {{
            border-radius: 10px;
            padding: 0.75rem 0.5rem;
            font-weight: 800;
            font-size: 1.15rem;
        }}
        .cm-tn, .cm-tp {{
            background: #ECFDF5;
            color: {COLOR_HAM};
            border: 1px solid #86EFAC;
        }}
        .cm-fp, .cm-fn {{
            background: #FEF2F2;
            color: {COLOR_SPAM};
            border: 1px solid #FCA5A5;
        }}
        .cm-sub {{
            display: block;
            font-size: 0.72rem;
            font-weight: 600;
            opacity: 0.85;
            margin-top: 0.12rem;
        }}

        /* Tarjetas del simulador de bandejas */
        .mail-item {{
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid {COLOR_HAM};
            border-radius: 10px;
            padding: 0.72rem 0.9rem;
            margin-bottom: 0.55rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        }}
        .mail-item.quarantine {{ border-left-color: {COLOR_SPAM}; }}
        .mail-item.alert-err {{
            background: #FFFBEB;
            border-color: #FCD34D;
            border-left: 4px solid #D97706;
        }}
        .mail-meta {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.4rem;
            font-size: 0.78rem;
            color: #475569;
            margin-bottom: 0.32rem;
        }}
        .mail-body {{
            font-size: 0.89rem;
            color: #0F172A;
            line-height: 1.38;
        }}
        .tag-mini {{
            display: inline-block;
            padding: 0.1rem 0.45rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
        }}
        .tag-ham {{ background: #ECFDF5; color: {COLOR_HAM}; }}
        .tag-spam {{ background: #FEF2F2; color: {COLOR_SPAM}; }}
        .tag-warn {{ background: #FEF3C7; color: #92400E; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(predictor: SMSDemoPredictor, baseline_bundle: dict[str, Any]) -> None:
    """Renderiza el encabezado institucional IPN–UPIIT con la ficha técnica del modelo."""
    params = predictor.param_counts["trainable_params"]
    size_mb = Decimal(f"{predictor.checkpoint_size_mb:.3f}").quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    vocab_size = len(predictor.vocab)
    tau_star = predictor.calibrated_threshold

    st.markdown(
        f"""
        <div class="ipn-header">
            <div class="ipn-eyebrow">IPN · UPIIT — Redes Neuronales y Aprendizaje Profundo</div>
            <div class="ipn-title">Filtro Inteligente de SMS Spam (BiGRU vs. Línea Base TF-IDF)</div>
            <div class="ipn-subtitle">
                Demostración interactiva en tiempo real sobre <code>results/best_gru_model.pt</code>
                con explicabilidad <em>leave-one-out</em>, evaluación por lote y simulación de cuarentena.
            </div>
            <div class="spec-strip">
                <div class="spec-pill"><span>Parámetros:</span>{params:,}</div>
                <div class="spec-pill"><span>Peso:</span>{size_mb} MB</div>
                <div class="spec-pill"><span>Vocabulario:</span>|V| = {vocab_size:,}</div>
                <div class="spec-pill"><span>Umbral validado:</span>τ* = {tau_star:.2f}</div>
                <div class="spec-pill"><span>Línea base (train):</span>TF-IDF + Reg. Logística ({baseline_bundle['fit_seconds']:.2f} s)</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_probability_bar(prob_spam: float, threshold: float) -> str:
    """Construye la barra HTML de probabilidad frente al umbral validado τ*."""
    pct = max(0.0, min(100.0, prob_spam * 100.0))
    tau_pct = max(0.0, min(100.0, threshold * 100.0))
    fill_color = COLOR_SPAM if prob_spam >= threshold else COLOR_HAM
    if tau_pct >= 92.0:
        label_shift = "left:auto;right:0;transform:none;"
    elif tau_pct <= 8.0:
        label_shift = "left:0;transform:none;"
    else:
        label_shift = "left:50%;transform:translateX(-50%);"
    return (
        f"<div class='prob-track-wrap'>"
        f"  <div class='prob-track'>"
        f"    <div class='prob-fill' style='width:{pct:.2f}%;background:{fill_color};'></div>"
        f"    <div class='prob-marker' style='left:{tau_pct:.2f}%;'>"
        f"      <div class='prob-marker-label' style='{label_shift}'>τ* = {threshold:.2f}</div>"
        f"    </div>"
        f"  </div>"
        f"  <div class='prob-scale'><span>0.00 (HAM)</span><span>0.50</span><span>1.00 (SPAM)</span></div>"
        f"</div>"
    )


def _init_tab1_state(examples_df: pd.DataFrame) -> None:
    """Inicializa el estado sincronizado del selector, botones rápidos y cuadro de texto."""
    if "example_idx" not in st.session_state:
        st.session_state["example_idx"] = 0
    if "selector_value" not in st.session_state:
        st.session_state["selector_value"] = 0
    if "sms_textarea" not in st.session_state:
        st.session_state["sms_textarea"] = str(examples_df.iloc[0]["mensaje"])


def _render_tab_analyzer(
    predictor: SMSDemoPredictor,
    baseline_bundle: dict[str, Any],
    examples_df: pd.DataFrame,
) -> None:
    """Pestaña 1: Analizador interactivo, duelo en vivo y mapa de calor leave-one-out."""
    _init_tab1_state(examples_df)
    n_examples = len(examples_df)

    def _select_index(new_idx: int) -> None:
        st.session_state["example_idx"] = new_idx
        st.session_state["selector_value"] = new_idx
        st.session_state["sms_textarea"] = str(examples_df.iloc[new_idx]["mensaje"])

    def _on_prev() -> None:
        cur = st.session_state.get("example_idx")
        next_idx = (n_examples - 1) if cur is None else (int(cur) - 1) % n_examples
        _select_index(next_idx)

    def _on_next() -> None:
        cur = st.session_state.get("example_idx")
        next_idx = 0 if cur is None else (int(cur) + 1) % n_examples
        _select_index(next_idx)

    def _on_random() -> None:
        cur = st.session_state.get("example_idx")
        candidates = [i for i in range(n_examples) if i != cur]
        _select_index(random.choice(candidates) if candidates else 0)

    def _on_clear() -> None:
        st.session_state["example_idx"] = None
        st.session_state["selector_value"] = -1
        st.session_state["sms_textarea"] = ""

    def _on_dropdown_change() -> None:
        choice = int(st.session_state["selector_value"])
        if 0 <= choice < n_examples:
            st.session_state["example_idx"] = choice
            st.session_state["sms_textarea"] = str(examples_df.iloc[choice]["mensaje"])
        else:
            st.session_state["example_idx"] = None

    option_indices = [-1] + list(range(n_examples))

    def _format_option(idx: int) -> str:
        if idx == -1:
            return "✍️ Texto libre (escribir o pegar mensaje propio)"
        row = examples_df.iloc[idx]
        lbl = str(row["etiqueta"]).upper()
        preview = str(row["mensaje"])
        if len(preview) > 78:
            preview = preview[:75] + "..."
        return f"#{idx + 1:02d} [{lbl}] {preview}"

    ctrl_col, btn_col = st.columns([3.2, 2.2], vertical_alignment="bottom")
    with ctrl_col:
        st.selectbox(
            "Banco curado de 24 SMS etiquetados (`data/demo_examples.csv`)",
            options=option_indices,
            format_func=_format_option,
            key="selector_value",
            on_change=_on_dropdown_change,
        )
    with btn_col:
        b1, b2, b3, b4 = st.columns(4)
        b1.button("◀ Anterior", on_click=_on_prev, **_stretch_button_kwargs())
        b2.button("Siguiente ▶", on_click=_on_next, **_stretch_button_kwargs())
        b3.button("🎲 Aleatorio", on_click=_on_random, **_stretch_button_kwargs())
        b4.button("🧹 Limpiar", on_click=_on_clear, **_stretch_button_kwargs())

    raw_text = st.text_area(
        "Mensaje SMS a analizar (los saltos de línea se normalizan en espacios antes de evaluar)",
        key="sms_textarea",
        height=108,
        placeholder="Escribe o pega un mensaje SMS o correo en inglés (puede tener varios párrafos)...",
    )

    action_col, hint_col = st.columns([1.2, 3.8], vertical_alignment="center")
    with action_col:
        st.button("🔍 Analizar mensaje", type="primary", **_stretch_button_kwargs())
    with hint_col:
        st.caption(
            "El clasificador fue entrenado sobre el corpus UCI SMS Spam Collection (inglés). "
            "Al pegar texto multipárrafo, los saltos de línea se unifican automáticamente en un solo mensaje."
        )

    normalized = normalize_sms_text(raw_text)
    if not normalized:
        st.info("Selecciona uno de los 24 ejemplos del banco curado o escribe un mensaje para ver la predicción y su explicabilidad.")
        return

    # Determinar Ground Truth si el texto coincide con el ejemplo seleccionado
    selected_idx = st.session_state.get("example_idx")
    ground_truth: str | None = None
    if selected_idx is not None and 0 <= int(selected_idx) < n_examples:
        expected_msg = normalize_sms_text(str(examples_df.iloc[int(selected_idx)]["mensaje"]))
        if normalized == expected_msg:
            ground_truth = str(examples_df.iloc[int(selected_idx)]["etiqueta"]).upper()

    dual = predict_dual(predictor, baseline_bundle["pipeline"], normalized)
    gru_res = dual["gru"]
    base_res = dual["baseline"]
    explanation = explain_leave_one_out(predictor, normalized)

    # --- Tarjetas principales de resultado ---
    pred_label = gru_res["classification"]
    prob_spam = float(gru_res["prob_spam"])
    tau_star = float(gru_res["threshold"])

    res_col1, res_col2 = st.columns([1.45, 1.0])
    with res_col1:
        verdict_cls = "verdict-spam" if pred_label == "SPAM" else "verdict-ham"
        prob_bar_html = _render_probability_bar(prob_spam, tau_star)
        st.markdown(
            f"""
            <div class="ui-card">
                <div class="ui-card-title">Predicción BiGRU (modelo propuesto)</div>
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.6rem;">
                    <span class="verdict-pill {verdict_cls}">{pred_label}</span>
                    <div style="text-align:right;">
                        <div style="font-size:1.55rem;font-weight:800;color:#0F172A;line-height:1.1;">
                            {prob_spam * 100:.2f}%
                        </div>
                        <div style="font-size:0.78rem;color:#64748B;">
                            P(SPAM) = {prob_spam:.4f} · Logit = {gru_res['logit']:+.2f}
                        </div>
                    </div>
                </div>
                {prob_bar_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with res_col2:
        if ground_truth is None:
            gt_display = "Texto libre"
            gt_sub = "Mensaje personalizado sin etiqueta previa."
            badge_html = "<span class='status-badge status-free'>✎ TEXTO LIBRE</span>"
        else:
            gt_cls = "tag-spam" if ground_truth == "SPAM" else "tag-ham"
            gt_display = f"<span class='tag-mini {gt_cls}' style='font-size:0.95rem;padding:0.2rem 0.65rem;'>{ground_truth}</span>"
            is_ok = pred_label == ground_truth
            if is_ok:
                badge_html = "<span class='status-badge status-ok'>✓ CORRECTO</span>"
                gt_sub = f"La BiGRU coincidió con la etiqueta real ({ground_truth}) usando τ* = {tau_star:.2f}."
            else:
                badge_html = "<span class='status-badge status-err'>✗ INCORRECTO</span>"
                err_kind = "Falso positivo (FP)" if pred_label == "SPAM" else "Falso negativo (FN)"
                gt_sub = f"Discrepancia frente a la etiqueta real ({err_kind})."

        st.markdown(
            f"""
            <div class="ui-card" style="height:calc(100% - 0.85rem);display:flex;flex-direction:column;justify-content:space-between;">
                <div class="ui-card-title">Verificación (Ground Truth)</div>
                <div style="display:flex;justify-content:space-between;align-items:center;gap:0.6rem;flex-wrap:wrap;margin:0.35rem 0 0.6rem 0;">
                    <div>
                        <div style="font-size:0.76rem;color:#64748B;text-transform:uppercase;font-weight:700;">Etiqueta real</div>
                        <div style="font-size:1.08rem;font-weight:700;color:#0F172A;margin-top:0.15rem;">{gt_display}</div>
                    </div>
                    <div>{badge_html}</div>
                </div>
                <div style="font-size:0.83rem;color:#475569;">{gt_sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --- Duelo en vivo: BiGRU vs. Línea Base ---
    agree_text = (
        "✓ Consenso: ambos modelos coinciden en la clasificación."
        if dual["models_agree"]
        else "⚡ Discrepancia: BiGRU y TF-IDF asignaron clases distintas."
    )
    agree_color = COLOR_HAM if dual["models_agree"] else "#B45309"
    gru_tag_cls = "tag-spam" if gru_res["classification"] == "SPAM" else "tag-ham"
    base_tag_cls = "tag-spam" if base_res["classification"] == "SPAM" else "tag-ham"
    entities_html = (
        "".join(f"<span class='entity-pill'>{html.escape(ent)}</span>" for ent in gru_res["entities_detected"])
        if gru_res["entities_detected"]
        else "<span style='color:#64748B;font-size:0.84rem;'>Ninguna entidad especial detectada</span>"
    )

    st.markdown(
        f"""
        <div class="ui-card">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.65rem;">
                <div class="ui-card-title" style="margin:0;">Duelo en vivo — BiGRU (PyTorch) vs. Línea Base (TF-IDF + Reg. Logística)</div>
                <span style="font-size:0.83rem;font-weight:700;color:{agree_color};">{agree_text}</span>
            </div>
            <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:0.85rem;margin-bottom:0.85rem;">
                <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-left:4px solid {COLOR_GUINDA};border-radius:10px;padding:0.8rem 1rem;">
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.45rem;">
                        <strong style="color:{COLOR_GUINDA};">BiGRU + Embeddings (PyTorch)</strong>
                        <span class="tag-mini {gru_tag_cls}">{gru_res['classification']}</span>
                    </div>
                    <div style="margin-top:0.45rem;font-size:0.88rem;color:#334155;">
                        Prob. SPAM: <strong>{gru_res['prob_spam']*100:.2f}%</strong> (umbral τ* = {gru_res['threshold']:.2f})<br/>
                        Latencia inferencia: <strong>{gru_res['latency_ms']:.2f} ms</strong>
                    </div>
                </div>
                <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-left:4px solid {COLOR_AZUL};border-radius:10px;padding:0.8rem 1rem;">
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.45rem;">
                        <strong style="color:{COLOR_AZUL};">Línea Base TF-IDF (1–2 gramas)</strong>
                        <span class="tag-mini {base_tag_cls}">{base_res['classification']}</span>
                    </div>
                    <div style="margin-top:0.45rem;font-size:0.88rem;color:#334155;">
                        Prob. SPAM: <strong>{base_res['prob_spam']*100:.2f}%</strong> (umbral 0.50)<br/>
                        Latencia inferencia: <strong>{base_res['latency_ms']:.2f} ms</strong>
                    </div>
                </div>
            </div>
            <div style="display:flex;flex-wrap:wrap;gap:1.15rem;align-items:center;padding-top:0.55rem;border-top:1px solid #E2E8F0;font-size:0.85rem;color:#334155;">
                <span><strong>Tokens:</strong> {gru_res['num_tokens']} / {predictor.max_len}</span>
                <span><strong>Tasa OOV (&lt;UNK&gt;):</strong> {gru_res['oov_count']} ({gru_res['oov_ratio']*100:.1f}%)</span>
                <span><strong>Entidades normalizadas:</strong> {entities_html}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Mapa de calor de explicabilidad leave-one-out ---
    heatmap_html = render_heatmap_html(explanation)
    top_spam = sorted(
        [t for t in explanation["tokens"] if t["delta_spam"] > 0.002],
        key=lambda t: t["delta_spam"],
        reverse=True,
    )[:4]
    top_ham = sorted(
        [t for t in explanation["tokens"] if t["delta_spam"] < -0.002],
        key=lambda t: t["delta_spam"],
    )[:4]

    spam_summary = (
        " · ".join(f"<code>{html.escape(t['token'])}</code> (+{t['delta_spam']*100:.1f} pp)" for t in top_spam)
        if top_spam
        else "Ningún token con empuje relevante hacia SPAM"
    )
    ham_summary = (
        " · ".join(f"<code>{html.escape(t['token'])}</code> ({t['delta_spam']*100:.1f} pp)" for t in top_ham)
        if top_ham
        else "Ningún token con empuje relevante hacia HAM"
    )

    st.markdown(
        f"""
        <div class="ui-card">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.55rem;">
                <div class="ui-card-title" style="margin:0;">Mapa de calor de relevancia palabra por palabra (Explicabilidad leave-one-out)</div>
                <span style="font-size:0.78rem;color:#64748B;">
                    Oclusión de {len(explanation['tokens'])} tokens en 1 lote BiGRU ({explanation['latency_ms']:.2f} ms) · Pasa el cursor sobre cada token
                </span>
            </div>
            {heatmap_html}
            <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:0.75rem;margin-top:0.8rem;padding-top:0.65rem;border-top:1px solid #E2E8F0;font-size:0.83rem;color:#334155;">
                <div><strong style="color:{COLOR_SPAM};">Top señales → SPAM:</strong> {spam_summary}</div>
                <div><strong style="color:{COLOR_HAM};">Top señales → HAM:</strong> {ham_summary}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _style_batch_dataframe(display_df: pd.DataFrame) -> Any:
    """Estiliza la tabla de evaluación por lote con estado coloreado en verde o rojo."""

    def _color_estado(val: str) -> str:
        if "CORRECTO" in str(val) and "INCORRECTO" not in str(val):
            return "background-color: #ECFDF5; color: #15803D; font-weight: 700;"
        return "background-color: #FEF2F2; color: #B91C1C; font-weight: 700;"

    def _color_clase(val: str) -> str:
        if str(val).upper() == "SPAM":
            return "color: #B91C1C; font-weight: 700;"
        return "color: #15803D; font-weight: 600;"

    styler = display_df.style.format({"Probabilidad": "{:.2%}"})
    map_fn = styler.map if hasattr(styler, "map") else styler.applymap
    styler = map_fn(_color_estado, subset=["Estado"])
    map_fn = styler.map if hasattr(styler, "map") else styler.applymap
    styler = map_fn(_color_clase, subset=["Etiqueta real", "Predicción BiGRU", "Predicción TF-IDF"])
    return styler


def _render_tab_batch(
    predictor: SMSDemoPredictor,
    baseline_bundle: dict[str, Any],
    default_examples_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any], str]:
    """Pestaña 2: Evaluación por lote (CSV curado o archivo externo) y devuelve el lote activo."""
    c_btn, c_upload = st.columns([1.4, 2.6], vertical_alignment="bottom")
    with c_btn:
        use_default_clicked = st.button(
            "▶ Evaluar 24 ejemplos (`data/demo_examples.csv`)",
            type="primary",
            **_stretch_button_kwargs(),
        )
    with c_upload:
        uploaded_file = st.file_uploader(
            "O sube un archivo `.csv` externo con columnas `mensaje,etiqueta` (`ham`/`spam`)",
            type=["csv"],
            key="batch_csv_uploader",
        )

    source_name = "data/demo_examples.csv (24 ejemplos curados)"
    active_df = default_examples_df

    if uploaded_file is not None and not use_default_clicked:
        try:
            active_df = parse_examples_csv(uploaded_file)
            source_name = f"CSV cargado: {uploaded_file.name} ({len(active_df)} mensajes)"
        except Exception as exc:
            st.error(f"Error al leer el CSV externo: {exc}")
            active_df = default_examples_df

    st.caption(f"Lote activo evaluado: **{source_name}** · Umbral BiGRU calibrado: **τ* = {predictor.calibrated_threshold:.2f}**")

    batch_df, summary = evaluate_batch(
        predictor=predictor,
        baseline_pipeline=baseline_bundle["pipeline"],
        df=active_df,
        threshold=predictor.calibrated_threshold,
    )

    # 4 tarjetas KPI
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Exactitud (BiGRU)</div>
            <div class="kpi-value">{summary['accuracy']*100:.1f}%</div>
            <div class="kpi-sub">{summary['correct']} / {summary['total']} aciertos</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    k2.markdown(
        f"""
        <div class="kpi-card blue">
            <div class="kpi-label">Precisión (SPAM)</div>
            <div class="kpi-value">{summary['precision_spam']*100:.1f}%</div>
            <div class="kpi-sub">TP={summary['confusion_matrix']['tp']} · FP={summary['confusion_matrix']['fp']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    k3.markdown(
        f"""
        <div class="kpi-card green">
            <div class="kpi-label">Cobertura (SPAM)</div>
            <div class="kpi-value">{summary['recall_spam']*100:.1f}%</div>
            <div class="kpi-sub">TP={summary['confusion_matrix']['tp']} · FN={summary['confusion_matrix']['fn']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    k4.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Latencia media (CPU)</div>
            <div class="kpi-value">{summary['mean_latency_ms']:.2f} ms</div>
            <div class="kpi-sub">Por mensaje (eval + no_grad)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Matriz de confusión compacta + comparativa rápida vs. TF-IDF
    cm = summary["confusion_matrix"]
    bcm = summary["baseline_confusion_matrix"]
    cm_col, cmp_col = st.columns([1.25, 1.0])
    with cm_col:
        st.markdown(
            f"""
            <div class="ui-card">
                <div class="ui-card-title">Matriz de confusión compacta — BiGRU (τ* = {summary['threshold']:.2f})</div>
                <table class="cm-table">
                    <thead>
                        <tr>
                            <th></th>
                            <th>Predicho HAM</th>
                            <th>Predicho SPAM</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            <th>Real HAM</th>
                            <td><div class="cm-cell cm-tn">{cm['tn']}<span class="cm-sub">Verdadero Negativo (TN)</span></div></td>
                            <td><div class="cm-cell cm-fp">{cm['fp']}<span class="cm-sub">Falso Positivo (FP)</span></div></td>
                        </tr>
                        <tr>
                            <th>Real SPAM</th>
                            <td><div class="cm-cell cm-fn">{cm['fn']}<span class="cm-sub">Falso Negativo (FN)</span></div></td>
                            <td><div class="cm-cell cm-tp">{cm['tp']}<span class="cm-sub">Verdadero Positivo (TP)</span></div></td>
                        </tr>
                    </tbody>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with cmp_col:
        st.markdown(
            f"""
            <div class="ui-card" style="height:calc(100% - 0.85rem);">
                <div class="ui-card-title">Comparativa en este lote (BiGRU vs. Línea Base)</div>
                <div style="font-size:0.9rem;color:#334155;line-height:1.75;">
                    <div><strong style="color:{COLOR_GUINDA};">BiGRU (PyTorch):</strong> {summary['correct']}/{summary['total']} aciertos ({summary['accuracy']*100:.1f}%) · FP={cm['fp']}, FN={cm['fn']}</div>
                    <div><strong style="color:{COLOR_AZUL};">TF-IDF + Reg. Logística:</strong> {summary['baseline_correct']}/{summary['total']} aciertos ({summary['baseline_accuracy']*100:.1f}%) · FP={bcm['fp']}, FN={bcm['fn']}</div>
                    <div style="margin-top:0.55rem;padding-top:0.55rem;border-top:1px solid #E2E8F0;font-size:0.83rem;color:#475569;">
                        <strong>Nota:</strong> La tabla inferior resalta en verde (<code>✓ CORRECTO</code>) y rojo (<code>✗ INCORRECTO</code>) cada evaluación de la BiGRU junto con la predicción paralela de la línea base.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    display_cols = [
        "#",
        "Mensaje",
        "Etiqueta real",
        "Predicción BiGRU",
        "Probabilidad",
        "Predicción TF-IDF",
        "Estado",
    ]
    styled_df = _style_batch_dataframe(batch_df[display_cols])
    st.dataframe(
        styled_df,
        hide_index=True,
        height=min(560, 44 + 35 * len(batch_df)),
        column_config={
            "#": st.column_config.NumberColumn("#", width="small"),
            "Mensaje": st.column_config.TextColumn("Mensaje SMS", width="large"),
            "Probabilidad": st.column_config.Column("Prob. SPAM (BiGRU)"),
        },
        **_stretch_df_kwargs(),
    )

    return batch_df, summary, source_name


def _render_mail_list(df: pd.DataFrame, is_quarantine: bool) -> None:
    """Renderiza tarjetas visuales para la Bandeja Principal o la Cuarentena Revisable."""
    if df.empty:
        msg = "No hay mensajes retenidos en cuarentena con este umbral." if is_quarantine else "No hay mensajes en la bandeja principal con este umbral."
        st.info(msg)
        return

    cards_html: list[str] = []
    for _, row in df.iterrows():
        real_lbl = str(row["Etiqueta real"])
        prob = float(row["Probabilidad"])
        msg_escaped = html.escape(str(row["Mensaje"]))
        idx_num = int(row["#"])

        is_fp = is_quarantine and real_lbl == "HAM"
        is_fn = (not is_quarantine) and real_lbl == "SPAM"

        if is_fp or is_fn:
            card_cls = "mail-item alert-err"
            alert_tag = (
                "<span class='tag-mini tag-warn'>⚠️ FP · HAM en cuarentena</span>"
                if is_fp
                else "<span class='tag-mini tag-warn'>⚠️ FN · SPAM en bandeja</span>"
            )
        else:
            card_cls = "mail-item quarantine" if is_quarantine else "mail-item"
            real_cls = "tag-spam" if real_lbl == "SPAM" else "tag-ham"
            alert_tag = f"<span class='tag-mini {real_cls}'>Real: {real_lbl}</span>"

        cards_html.append(
            f"<div class='{card_cls}'>"
            f"  <div class='mail-meta'>"
            f"    <span><strong>#{idx_num:02d}</strong> · P(SPAM) = <strong>{prob*100:.2f}%</strong></span>"
            f"    {alert_tag}"
            f"  </div>"
            f"  <div class='mail-body'>{msg_escaped}</div>"
            f"</div>"
        )

    st.markdown("".join(cards_html), unsafe_allow_html=True)


def _render_tab_simulator(
    predictor: SMSDemoPredictor,
    batch_df: pd.DataFrame,
    source_name: str,
) -> None:
    """Pestaña 3: Simulador de Bandeja de Entrada vs. Cuarentena Revisable."""
    calibrated = round(float(predictor.calibrated_threshold), 2)
    if "sim_threshold" not in st.session_state:
        st.session_state["sim_threshold"] = calibrated

    def _reset_threshold() -> None:
        st.session_state["sim_threshold"] = calibrated

    st.markdown(
        f"""
        <div class="ui-card">
            <div class="ui-card-title">Despliegue ético responsable — Bandeja Principal vs. Cuarentena Revisable</div>
            <div style="font-size:0.88rem;color:#475569;">
                En lugar de eliminar silenciosamente mensajes sospechosos, los SMS con <code>P(SPAM) ≥ τ</code> se desvían
                a una <strong>cuarentena revisable por el usuario</strong>. Ajusta el umbral τ para observar en vivo el compromiso
                entre falsos positivos (HAM legítimo retenido, como códigos 2FA o citas médicas) y falsos negativos (SPAM no bloqueado)
                sobre <strong>{html.escape(source_name)}</strong>.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    s_col, r_col = st.columns([3.5, 1.2], vertical_alignment="bottom")
    with s_col:
        tau = st.slider(
            "Umbral de decisión τ (mensajes con P(SPAM) ≥ τ se envían a Cuarentena)",
            min_value=0.10,
            max_value=0.99,
            step=0.01,
            key="sim_threshold",
        )
    with r_col:
        st.button(
            f"↺ Restablecer a {calibrated:.2f}",
            on_click=_reset_threshold,
            **_stretch_button_kwargs(),
        )

    sim = simulate_inbox_quarantine(batch_df, threshold=tau)

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(
        f"""
        <div class="kpi-card green">
            <div class="kpi-label">📥 Bandeja Principal</div>
            <div class="kpi-value">{sim['inbox_count']}</div>
            <div class="kpi-sub">Mensajes con P(SPAM) &lt; {tau:.2f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    m2.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">🛡️ Cuarentena Revisable</div>
            <div class="kpi-value">{sim['quarantine_count']}</div>
            <div class="kpi-sub">Mensajes con P(SPAM) ≥ {tau:.2f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    m3.markdown(
        f"""
        <div class="kpi-card {'red' if sim['fp'] > 0 else 'green'}">
            <div class="kpi-label">Falsos Positivos (FP)</div>
            <div class="kpi-value">{sim['fp']}</div>
            <div class="kpi-sub">HAM desviado a cuarentena</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    m4.markdown(
        f"""
        <div class="kpi-card {'red' if sim['fn'] > 0 else 'green'}">
            <div class="kpi-label">Falsos Negativos (FN)</div>
            <div class="kpi-value">{sim['fn']}</div>
            <div class="kpi-sub">SPAM que llegó a bandeja</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)
    st.caption(
        f"Métricas en vivo con τ = {tau:.2f}: "
        f"**Exactitud = {sim['accuracy']*100:.1f}%** · "
        f"**Precisión spam = {sim['precision_spam']*100:.1f}%** · "
        f"**Cobertura spam = {sim['recall_spam']*100:.1f}%** "
        f"(TN={sim['tn']}, FP={sim['fp']}, FN={sim['fn']}, TP={sim['tp']})"
    )

    col_inbox, col_quar = st.columns(2, gap="large")
    with col_inbox:
        st.markdown(f"#### 📥 Bandeja Principal ({sim['inbox_count']} mensajes)")
        _render_mail_list(sim["inbox_df"], is_quarantine=False)

    with col_quar:
        st.markdown(f"#### 🛡️ Cuarentena Revisable ({sim['quarantine_count']} mensajes)")
        _render_mail_list(sim["quarantine_df"], is_quarantine=True)


# =============================================================================
# Punto de entrada de Streamlit
# =============================================================================


def main() -> None:
    st.set_page_config(
        page_title="Filtro de SMS Spam (BiGRU) — UPIIT–IPN",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_custom_css()

    predictor = get_cached_gru_predictor()
    baseline_bundle = get_cached_baseline_bundle()
    examples_df = get_cached_demo_examples()

    render_header(predictor, baseline_bundle)

    tab1, tab2, tab3 = st.tabs(
        [
            "🔍 Analizador interactivo y explicabilidad",
            "📊 Evaluación por lote (CSV)",
            "📥 Simulador de Bandeja vs. Cuarentena",
        ]
    )

    with tab1:
        _render_tab_analyzer(predictor, baseline_bundle, examples_df)

    with tab2:
        active_batch_df, _, active_source_name = _render_tab_batch(
            predictor, baseline_bundle, examples_df
        )

    with tab3:
        _render_tab_simulator(predictor, active_batch_df, active_source_name)


if __name__ == "__main__":
    main()
