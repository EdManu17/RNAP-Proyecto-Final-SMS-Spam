"""Interfaz gráfica en Tkinter para demostración en vivo del clasificador BiGRU de SMS spam.

Reutiliza directamente la carga del checkpoint (`results/best_gru_model.pt`),
el vocabulario ajustado en entrenamiento, el umbral calibrado en validación
(`0.88`) y la rutina de inferencia de `src/demo.py`.

Uso:
    python src/gui_demo.py
    python src/gui_demo.py --evaluate-csv
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Any

# Permitir ejecución desde la raíz (`python src/gui_demo.py`) o desde `src/`
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from demo import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    PROJECT_ROOT,
    SMSDemoPredictor,
    _configure_console_encoding,
)

DEFAULT_EXAMPLES_CSV = PROJECT_ROOT / "data" / "demo_examples.csv"

# Paleta de alto contraste (tema claro limpio apto para proyección en aula)
COLORS = {
    "bg": "#F4F6F9",
    "surface": "#FFFFFF",
    "border": "#D1D9E6",
    "header_bg": "#5A1236",       # Guinda institucional IPN
    "header_fg": "#FFFFFF",
    "header_sub": "#F3DCE7",
    "text_primary": "#111827",
    "text_secondary": "#4B5563",
    "accent": "#1D4ED8",
    "accent_hover": "#1E40AF",
    "ham_bg": "#15803D",          # Verde alto contraste
    "ham_soft": "#DCFCE7",
    "ham_fg": "#14532D",
    "spam_bg": "#B91C1C",         # Rojo alto contraste
    "spam_soft": "#FEE2E2",
    "spam_fg": "#7F1D1D",
    "neutral_bg": "#475569",
    "neutral_soft": "#E2E8F0",
    "neutral_fg": "#1E293B",
    "bar_track": "#E5E7EB",
    "threshold_line": "#111827",
}


def normalize_sms_text(raw_text: str) -> str:
    """Une saltos de línea y espacios redundantes en un solo mensaje continuo."""
    return " ".join(raw_text.split())


def load_demo_examples(csv_path: Path = DEFAULT_EXAMPLES_CSV) -> list[dict[str, str]]:
    """Carga el banco curado de ejemplos etiquetados (`mensaje,etiqueta`)."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de ejemplos en '{path}'."
        )

    examples: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        expected_fields = {"mensaje", "etiqueta"}
        if not reader.fieldnames or set(reader.fieldnames) != expected_fields:
            raise ValueError(
                f"El CSV '{path}' debe tener exactamente las columnas "
                f"`mensaje,etiqueta`; se encontraron: {reader.fieldnames}"
            )
        for idx, row in enumerate(reader, start=1):
            msg = normalize_sms_text(row["mensaje"] or "")
            label = (row["etiqueta"] or "").strip().lower()
            if label not in {"ham", "spam"}:
                raise ValueError(
                    f"Etiqueta inválida en fila {idx} de '{path}': {row['etiqueta']!r}"
                )
            examples.append(
                {
                    "index": str(idx),
                    "mensaje": msg,
                    "etiqueta": label,
                    "etiqueta_upper": label.upper(),
                }
            )
    if not examples:
        raise ValueError(f"El archivo '{path}' no contiene ejemplos.")
    return examples


def evaluate_examples_batch(
    predictor: SMSDemoPredictor,
    examples: list[dict[str, str]],
) -> dict[str, Any]:
    """Evalúa todos los ejemplos del CSV y resume aciertos globales y por clase."""
    details: list[dict[str, Any]] = []
    correct_total = 0
    ham_total = 0
    ham_correct = 0
    spam_total = 0
    spam_correct = 0

    for idx, item in enumerate(examples, start=1):
        gt = item["etiqueta_upper"]
        result = predictor.predict(item["mensaje"])
        pred = result["classification"]
        is_correct = pred == gt

        if is_correct:
            correct_total += 1
        if gt == "HAM":
            ham_total += 1
            if is_correct:
                ham_correct += 1
        else:
            spam_total += 1
            if is_correct:
                spam_correct += 1

        details.append(
            {
                "index": idx,
                "mensaje": item["mensaje"],
                "ground_truth": gt,
                "prediction": pred,
                "prob_spam": result["prob_spam"],
                "correct": is_correct,
                "latency_ms": result["latency_ms"],
                "num_tokens": result["num_tokens"],
                "oov_ratio": result["oov_ratio"],
                "entities_detected": result["entities_detected"],
            }
        )

    total = len(examples)
    accuracy = correct_total / total if total else 0.0
    mismatches = [d for d in details if not d["correct"]]
    return {
        "total": total,
        "correct": correct_total,
        "incorrect": total - correct_total,
        "accuracy": accuracy,
        "ham_correct": ham_correct,
        "ham_total": ham_total,
        "spam_correct": spam_correct,
        "spam_total": spam_total,
        "mismatches": mismatches,
        "details": details,
    }


class SMSDemoGUI:
    """Aplicación de escritorio en Tkinter para demostrar el clasificador BiGRU."""

    def __init__(
        self,
        root: tk.Tk,
        predictor: SMSDemoPredictor,
        examples: list[dict[str, str]],
    ) -> None:
        self.root = root
        self.predictor = predictor
        self.examples = examples
        self.current_index: int | None = 0 if examples else None
        self.current_ground_truth: str | None = None
        self.last_result: dict[str, Any] | None = None
        self.last_batch_summary: dict[str, Any] | None = None
        self._suppress_text_change = False

        # Mapa de texto normalizado -> etiqueta real para detectar coincidencias exactas del CSV
        self._example_lookup: dict[str, tuple[int, str]] = {
            ex["mensaje"]: (idx, ex["etiqueta_upper"])
            for idx, ex in enumerate(self.examples)
        }

        self._configure_window()
        self._configure_styles()
        self._build_layout()

        if self.examples:
            self.select_example(0, analyze=True)

    def _configure_window(self) -> None:
        self.root.title("Demo en Vivo — Clasificador BiGRU de SMS Spam (UPIIT–IPN)")
        self.root.geometry("980x760")
        self.root.minsize(860, 680)
        self.root.configure(bg=COLORS["bg"])

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("App.TFrame", background=COLORS["bg"])
        style.configure("Card.TFrame", background=COLORS["surface"])
        style.configure(
            "SectionTitle.TLabel",
            background=COLORS["surface"],
            foreground=COLORS["text_primary"],
            font=("Segoe UI", 11, "bold"),
        )
        style.configure(
            "Muted.TLabel",
            background=COLORS["surface"],
            foreground=COLORS["text_secondary"],
            font=("Segoe UI", 9),
        )
        style.configure(
            "DiagKey.TLabel",
            background=COLORS["surface"],
            foreground=COLORS["text_secondary"],
            font=("Segoe UI", 9, "bold"),
        )
        style.configure(
            "DiagVal.TLabel",
            background=COLORS["surface"],
            foreground=COLORS["text_primary"],
            font=("Consolas", 10, "bold"),
        )
        style.configure(
            "Nav.TButton",
            font=("Segoe UI", 9, "bold"),
            padding=(10, 6),
        )
        style.configure(
            "Primary.TButton",
            font=("Segoe UI", 10, "bold"),
            padding=(16, 8),
            background=COLORS["accent"],
            foreground="#FFFFFF",
        )
        style.map(
            "Primary.TButton",
            background=[("active", COLORS["accent_hover"]), ("pressed", COLORS["accent_hover"])],
            foreground=[("active", "#FFFFFF"), ("pressed", "#FFFFFF")],
        )
        style.configure(
            "Batch.TButton",
            font=("Segoe UI", 9, "bold"),
            padding=(12, 6),
            background=COLORS["header_bg"],
            foreground="#FFFFFF",
        )
        style.map(
            "Batch.TButton",
            background=[("active", "#430D28"), ("pressed", "#430D28")],
            foreground=[("active", "#FFFFFF"), ("pressed", "#FFFFFF")],
        )

    def _build_layout(self) -> None:
        # Encabezado institucional
        header = tk.Frame(self.root, bg=COLORS["header_bg"], padx=20, pady=12)
        header.pack(fill="x")

        title_lbl = tk.Label(
            header,
            text="FILTRO DE SMS SPAM — DEMOSTRACIÓN EN VIVO (BiGRU, PyTorch)",
            bg=COLORS["header_bg"],
            fg=COLORS["header_fg"],
            font=("Segoe UI", 14, "bold"),
            anchor="w",
        )
        title_lbl.pack(fill="x")

        ckpt_name = self.predictor.checkpoint_path.name
        meta_text = (
            f"UPIIT–IPN | Checkpoint: {ckpt_name} ({self.predictor.checkpoint_size_mb:.2f} MB)  •  "
            f"Parámetros: {self.predictor.param_counts['trainable_params']:,}  •  "
            f"Vocabulario (train): {len(self.predictor.vocab):,}  •  "
            f"Umbral calibrado τ* = {self.predictor.threshold:.2f}  •  "
            f"Dispositivo: {str(self.predictor.device).upper()}"
        )
        sub_lbl = tk.Label(
            header,
            text=meta_text,
            bg=COLORS["header_bg"],
            fg=COLORS["header_sub"],
            font=("Segoe UI", 9),
            anchor="w",
        )
        sub_lbl.pack(fill="x", pady=(2, 0))

        # Contenedor principal
        main = tk.Frame(self.root, bg=COLORS["bg"], padx=18, pady=12)
        main.pack(fill="both", expand=True)

        # --- Tarjeta 1: Banco curado de ejemplos ---
        bank_card = self._create_card(main)
        bank_card.pack(fill="x", pady=(0, 10))

        bank_top = ttk.Frame(bank_card, style="Card.TFrame")
        bank_top.pack(fill="x")
        ttk.Label(
            bank_top,
            text=f"Banco de ejemplos etiquetados (data/demo_examples.csv — {len(self.examples)} SMS)",
            style="SectionTitle.TLabel",
        ).pack(side="left")

        self.example_counter_var = tk.StringVar(value="")
        ttk.Label(
            bank_top,
            textvariable=self.example_counter_var,
            style="Muted.TLabel",
        ).pack(side="right")

        selector_row = ttk.Frame(bank_card, style="Card.TFrame")
        selector_row.pack(fill="x", pady=(8, 8))

        self.combo_values = [
            f"#{int(ex['index']):02d} [{ex['etiqueta_upper']}] {self._truncate(ex['mensaje'], 86)}"
            for ex in self.examples
        ]
        self.combo_var = tk.StringVar()
        self.example_combo = ttk.Combobox(
            selector_row,
            textvariable=self.combo_var,
            values=self.combo_values,
            state="readonly",
            font=("Segoe UI", 10),
        )
        self.example_combo.pack(side="left", fill="x", expand=True)
        self.example_combo.bind("<<ComboboxSelected>>", self._on_combo_selected)

        nav_row = ttk.Frame(bank_card, style="Card.TFrame")
        nav_row.pack(fill="x")

        ttk.Button(
            nav_row, text="← Anterior", style="Nav.TButton", command=self.prev_example
        ).pack(side="left", padx=(0, 6))
        ttk.Button(
            nav_row, text="Siguiente →", style="Nav.TButton", command=self.next_example
        ).pack(side="left", padx=(0, 6))
        ttk.Button(
            nav_row, text="Aleatorio", style="Nav.TButton", command=self.random_example
        ).pack(side="left", padx=(0, 6))

        self.batch_btn = ttk.Button(
            nav_row,
            text=f"Evaluar todos los ejemplos ({len(self.examples)})",
            style="Batch.TButton",
            command=self.run_batch_evaluation,
        )
        self.batch_btn.pack(side="right")

        # Resumen de evaluación por lote (oculto o discreto hasta ejecutarse)
        self.batch_frame = tk.Frame(
            bank_card,
            bg=COLORS["neutral_soft"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            padx=10,
            pady=6,
        )
        self.batch_summary_var = tk.StringVar(
            value="Pulsa «Evaluar todos los ejemplos (24)» para medir el total de aciertos sobre el CSV."
        )
        self.batch_label = tk.Label(
            self.batch_frame,
            textvariable=self.batch_summary_var,
            bg=COLORS["neutral_soft"],
            fg=COLORS["neutral_fg"],
            font=("Segoe UI", 9, "bold"),
            anchor="w",
            justify="left",
        )
        self.batch_label.pack(side="left", fill="x", expand=True)

        self.batch_details_btn = ttk.Button(
            self.batch_frame,
            text="Ver detalle",
            style="Nav.TButton",
            command=self.show_batch_details_window,
            state="disabled",
        )
        self.batch_details_btn.pack(side="right", padx=(8, 0))
        self.batch_frame.pack(fill="x", pady=(8, 0))

        # --- Tarjeta 2: Entrada del mensaje SMS ---
        input_card = self._create_card(main)
        input_card.pack(fill="x", pady=(0, 10))

        input_header = ttk.Frame(input_card, style="Card.TFrame")
        input_header.pack(fill="x")
        ttk.Label(
            input_header,
            text="Mensaje SMS a analizar (en inglés — los saltos de línea se unen automáticamente)",
            style="SectionTitle.TLabel",
        ).pack(side="left")

        ttk.Label(
            input_header,
            text="Atajo: Ctrl+Enter para analizar",
            style="Muted.TLabel",
        ).pack(side="right")

        text_wrap = tk.Frame(
            input_card,
            bg=COLORS["border"],
            padx=1,
            pady=1,
        )
        text_wrap.pack(fill="x", pady=(6, 8))

        self.sms_text = tk.Text(
            text_wrap,
            height=4,
            wrap="word",
            font=("Segoe UI", 11),
            bg="#FFFFFF",
            fg=COLORS["text_primary"],
            insertbackground=COLORS["text_primary"],
            relief="flat",
            padx=10,
            pady=8,
        )
        self.sms_text.pack(fill="x")
        self.sms_text.bind("<KeyRelease>", self._on_text_edited)
        self.sms_text.bind("<Control-Return>", lambda _e: (self.analyze_current_text(), "break")[1])

        action_row = ttk.Frame(input_card, style="Card.TFrame")
        action_row.pack(fill="x")

        ttk.Button(
            action_row,
            text="Analizar SMS",
            style="Primary.TButton",
            command=self.analyze_current_text,
        ).pack(side="left")

        ttk.Button(
            action_row,
            text="Limpiar (texto libre)",
            style="Nav.TButton",
            command=self.clear_text,
        ).pack(side="left", padx=(8, 0))

        self.status_hint_var = tk.StringVar(value="")
        ttk.Label(
            action_row,
            textvariable=self.status_hint_var,
            style="Muted.TLabel",
        ).pack(side="right")

        # --- Tarjeta 3: Resultado, Ground Truth, Verificación y Barra de Probabilidad ---
        result_card = self._create_card(main)
        result_card.pack(fill="both", expand=True)

        ttk.Label(
            result_card,
            text="Resultado de la inferencia y verificación",
            style="SectionTitle.TLabel",
        ).pack(anchor="w")

        # 3 columnas de insignias de alto contraste
        badges_row = tk.Frame(result_card, bg=COLORS["surface"])
        badges_row.pack(fill="x", pady=(8, 10))
        badges_row.columnconfigure(0, weight=1, uniform="badge")
        badges_row.columnconfigure(1, weight=1, uniform="badge")
        badges_row.columnconfigure(2, weight=1, uniform="badge")

        # Columna 1: Predicción del modelo
        pred_box = tk.Frame(
            badges_row,
            bg=COLORS["bg"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            padx=12,
            pady=8,
        )
        pred_box.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        tk.Label(
            pred_box,
            text="PREDICCIÓN DEL MODELO",
            bg=COLORS["bg"],
            fg=COLORS["text_secondary"],
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w")
        self.pred_badge = tk.Label(
            pred_box,
            text="—",
            bg=COLORS["neutral_bg"],
            fg="#FFFFFF",
            font=("Segoe UI", 16, "bold"),
            padx=14,
            pady=6,
        )
        self.pred_badge.pack(fill="x", pady=(6, 4))
        self.pred_prob_var = tk.StringVar(value="Prob. SPAM: —")
        tk.Label(
            pred_box,
            textvariable=self.pred_prob_var,
            bg=COLORS["bg"],
            fg=COLORS["text_primary"],
            font=("Consolas", 10, "bold"),
        ).pack(anchor="w")

        # Columna 2: Etiqueta real (Ground Truth)
        gt_box = tk.Frame(
            badges_row,
            bg=COLORS["bg"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            padx=12,
            pady=8,
        )
        gt_box.grid(row=0, column=1, sticky="nsew", padx=4)
        tk.Label(
            gt_box,
            text="ETIQUETA REAL (GROUND TRUTH)",
            bg=COLORS["bg"],
            fg=COLORS["text_secondary"],
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w")
        self.gt_badge = tk.Label(
            gt_box,
            text="Texto libre",
            bg=COLORS["neutral_soft"],
            fg=COLORS["neutral_fg"],
            font=("Segoe UI", 15, "bold"),
            padx=14,
            pady=6,
        )
        self.gt_badge.pack(fill="x", pady=(6, 4))
        self.gt_source_var = tk.StringVar(value="Origen: —")
        tk.Label(
            gt_box,
            textvariable=self.gt_source_var,
            bg=COLORS["bg"],
            fg=COLORS["text_secondary"],
            font=("Segoe UI", 9),
        ).pack(anchor="w")

        # Columna 3: Verificación visual
        ver_box = tk.Frame(
            badges_row,
            bg=COLORS["bg"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            padx=12,
            pady=8,
        )
        ver_box.grid(row=0, column=2, sticky="nsew", padx=(8, 0))
        tk.Label(
            ver_box,
            text="VERIFICACIÓN",
            bg=COLORS["bg"],
            fg=COLORS["text_secondary"],
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w")
        self.verdict_badge = tk.Label(
            ver_box,
            text="— SIN ETIQUETA",
            bg=COLORS["neutral_soft"],
            fg=COLORS["neutral_fg"],
            font=("Segoe UI", 14, "bold"),
            padx=14,
            pady=7,
        )
        self.verdict_badge.pack(fill="x", pady=(6, 4))
        self.verdict_note_var = tk.StringVar(value="Esperando análisis")
        tk.Label(
            ver_box,
            textvariable=self.verdict_note_var,
            bg=COLORS["bg"],
            fg=COLORS["text_secondary"],
            font=("Segoe UI", 9),
        ).pack(anchor="w")

        # Barra visual de probabilidad frente al umbral 0.88
        bar_header = ttk.Frame(result_card, style="Card.TFrame")
        bar_header.pack(fill="x", pady=(2, 2))
        ttk.Label(
            bar_header,
            text=f"Probabilidad estimada de SPAM frente al umbral calibrado (τ* = {self.predictor.threshold:.2f})",
            style="DiagKey.TLabel",
        ).pack(side="left")
        self.exact_prob_var = tk.StringVar(value="P(SPAM) = —  |  P(HAM) = —  |  logit = —")
        ttk.Label(
            bar_header,
            textvariable=self.exact_prob_var,
            style="DiagVal.TLabel",
        ).pack(side="right")

        self.prob_canvas = tk.Canvas(
            result_card,
            height=64,
            bg=COLORS["surface"],
            highlightthickness=0,
        )
        self.prob_canvas.pack(fill="x", pady=(2, 10))
        self.prob_canvas.bind("<Configure>", lambda _e: self._draw_probability_bar())

        # Panel de diagnóstico
        diag_frame = tk.Frame(
            result_card,
            bg=COLORS["bg"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            padx=14,
            pady=10,
        )
        diag_frame.pack(fill="x")
        for col in range(4):
            diag_frame.columnconfigure(col, weight=1)

        self.diag_latency_var = tk.StringVar(value="—")
        self.diag_tokens_var = tk.StringVar(value="—")
        self.diag_oov_var = tk.StringVar(value="—")
        self.diag_entities_var = tk.StringVar(value="—")

        diag_items = [
            ("Latencia (CPU)", self.diag_latency_var),
            ("Tokens (max_len=80)", self.diag_tokens_var),
            ("Tasa OOV (<UNK>)", self.diag_oov_var),
            ("Entidades detectadas", self.diag_entities_var),
        ]
        for col, (label_text, var) in enumerate(diag_items):
            cell = tk.Frame(diag_frame, bg=COLORS["bg"])
            cell.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 10, 0))
            tk.Label(
                cell,
                text=label_text,
                bg=COLORS["bg"],
                fg=COLORS["text_secondary"],
                font=("Segoe UI", 8, "bold"),
                anchor="w",
            ).pack(fill="x")
            tk.Label(
                cell,
                textvariable=var,
                bg=COLORS["bg"],
                fg=COLORS["text_primary"],
                font=("Consolas", 11, "bold"),
                anchor="w",
                wraplength=220,
                justify="left",
            ).pack(fill="x", pady=(2, 0))

    @staticmethod
    def _create_card(parent: tk.Widget) -> tk.Frame:
        return tk.Frame(
            parent,
            bg=COLORS["surface"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            padx=14,
            pady=10,
        )

    @staticmethod
    def _truncate(text: str, max_chars: int = 86) -> str:
        return text if len(text) <= max_chars else text[: max_chars - 1].rstrip() + "…"

    def _set_text_content(self, message: str) -> None:
        self._suppress_text_change = True
        self.sms_text.delete("1.0", "end")
        self.sms_text.insert("1.0", message)
        self._suppress_text_change = False

    def select_example(self, index: int, analyze: bool = True) -> None:
        if not self.examples:
            return
        idx = index % len(self.examples)
        self.current_index = idx
        item = self.examples[idx]
        self.current_ground_truth = item["etiqueta_upper"]

        self.example_combo.current(idx)
        self.example_counter_var.set(f"Ejemplo {idx + 1} de {len(self.examples)}")
        self._set_text_content(item["mensaje"])
        self._update_ground_truth_display(
            self.current_ground_truth,
            source=f"CSV fila #{idx + 1}",
        )
        self.status_hint_var.set("Ejemplo cargado desde data/demo_examples.csv")
        if analyze:
            self.analyze_current_text()

    def _on_combo_selected(self, _event: Any = None) -> None:
        idx = self.example_combo.current()
        if idx >= 0:
            self.select_example(idx, analyze=True)

    def prev_example(self) -> None:
        if not self.examples:
            return
        base = 0 if self.current_index is None else self.current_index
        self.select_example((base - 1) % len(self.examples), analyze=True)

    def next_example(self) -> None:
        if not self.examples:
            return
        base = -1 if self.current_index is None else self.current_index
        self.select_example((base + 1) % len(self.examples), analyze=True)

    def random_example(self) -> None:
        if not self.examples:
            return
        candidates = [i for i in range(len(self.examples)) if i != self.current_index]
        idx = random.choice(candidates) if candidates else 0
        self.select_example(idx, analyze=True)

    def clear_text(self) -> None:
        self.current_index = None
        self.current_ground_truth = None
        self.combo_var.set("")
        self.example_counter_var.set("Modo texto libre")
        self._set_text_content("")
        self.sms_text.focus_set()
        self._update_ground_truth_display(None, source="Entrada manual del usuario")
        self._reset_result_panel()
        self.status_hint_var.set("Escribe o pega un SMS en inglés y pulsa «Analizar SMS».")

    def _on_text_edited(self, _event: Any = None) -> None:
        if self._suppress_text_change:
            return
        normalized = normalize_sms_text(self.sms_text.get("1.0", "end"))
        match = self._example_lookup.get(normalized)
        if match is not None:
            idx, gt = match
            self.current_index = idx
            self.current_ground_truth = gt
            self.example_combo.current(idx)
            self.example_counter_var.set(f"Ejemplo {idx + 1} de {len(self.examples)}")
            self._update_ground_truth_display(gt, source=f"CSV fila #{idx + 1}")
        else:
            self.current_index = None
            self.current_ground_truth = None
            self.combo_var.set("")
            self.example_counter_var.set("Modo texto libre")
            self._update_ground_truth_display(None, source="Texto editado o nuevo")
            self.status_hint_var.set("Texto modificado — pulsa «Analizar SMS» para evaluar.")

    def _update_ground_truth_display(self, gt: str | None, source: str) -> None:
        if gt == "HAM":
            self.gt_badge.configure(text="HAM", bg=COLORS["ham_soft"], fg=COLORS["ham_fg"])
        elif gt == "SPAM":
            self.gt_badge.configure(text="SPAM", bg=COLORS["spam_soft"], fg=COLORS["spam_fg"])
        else:
            self.gt_badge.configure(
                text="Texto libre",
                bg=COLORS["neutral_soft"],
                fg=COLORS["neutral_fg"],
            )
        self.gt_source_var.set(f"Origen: {source}")

    def _reset_result_panel(self) -> None:
        self.last_result = None
        self.pred_badge.configure(text="—", bg=COLORS["neutral_bg"], fg="#FFFFFF")
        self.pred_prob_var.set("Prob. SPAM: —")
        self.verdict_badge.configure(
            text="— SIN ETIQUETA",
            bg=COLORS["neutral_soft"],
            fg=COLORS["neutral_fg"],
        )
        self.verdict_note_var.set("Modo texto libre (sin ground truth)")
        self.exact_prob_var.set("P(SPAM) = —  |  P(HAM) = —  |  logit = —")
        self.diag_latency_var.set("—")
        self.diag_tokens_var.set("—")
        self.diag_oov_var.set("—")
        self.diag_entities_var.set("—")
        self._draw_probability_bar()

    def analyze_current_text(self) -> None:
        raw_text = self.sms_text.get("1.0", "end")
        normalized = normalize_sms_text(raw_text)
        if not normalized:
            self.status_hint_var.set("Ingresa un mensaje SMS antes de analizar.")
            self._reset_result_panel()
            return

        # Reconfirmar si el texto normalizado corresponde a un ejemplo del CSV
        match = self._example_lookup.get(normalized)
        if match is not None:
            idx, gt = match
            self.current_index = idx
            self.current_ground_truth = gt
            self.example_combo.current(idx)
            self.example_counter_var.set(f"Ejemplo {idx + 1} de {len(self.examples)}")
            self._update_ground_truth_display(gt, source=f"CSV fila #{idx + 1}")
        else:
            self.current_index = None
            self.current_ground_truth = None
            self._update_ground_truth_display(None, source="Entrada manual del usuario")

        result = self.predictor.predict(normalized)
        self.last_result = result

        pred = result["classification"]
        prob_spam = float(result["prob_spam"])
        prob_ham = float(result["prob_ham"])

        if pred == "SPAM":
            self.pred_badge.configure(text="SPAM", bg=COLORS["spam_bg"], fg="#FFFFFF")
        else:
            self.pred_badge.configure(text="HAM", bg=COLORS["ham_bg"], fg="#FFFFFF")

        self.pred_prob_var.set(f"Prob. SPAM: {prob_spam:.4f} ({prob_spam * 100:.2f}%)")
        self.exact_prob_var.set(
            f"P(SPAM) = {prob_spam:.6f}  |  P(HAM) = {prob_ham:.6f}  |  logit = {result['logit']:+.4f}"
        )

        # Insignia de verificación
        if self.current_ground_truth is None:
            self.verdict_badge.configure(
                text="— TEXTO LIBRE",
                bg=COLORS["neutral_soft"],
                fg=COLORS["neutral_fg"],
            )
            self.verdict_note_var.set("Sin etiqueta de referencia para comparar")
        elif pred == self.current_ground_truth:
            self.verdict_badge.configure(
                text="✓ CORRECTO",
                bg=COLORS["ham_bg"],
                fg="#FFFFFF",
            )
            self.verdict_note_var.set(
                f"Coincide con Ground Truth ({self.current_ground_truth})"
            )
        else:
            self.verdict_badge.configure(
                text="✗ INCORRECTO",
                bg=COLORS["spam_bg"],
                fg="#FFFFFF",
            )
            error_kind = (
                "Falso Positivo (HAM → SPAM)"
                if self.current_ground_truth == "HAM"
                else "Falso Negativo (SPAM → HAM)"
            )
            self.verdict_note_var.set(error_kind)

        # Diagnóstico técnico
        self.diag_latency_var.set(f"{result['latency_ms']:.2f} ms")
        self.diag_tokens_var.set(f"{result['num_tokens']} tokens")
        self.diag_oov_var.set(
            f"{result['oov_count']} / {result['num_tokens']} ({result['oov_ratio'] * 100:.1f}%)"
        )
        entities = result["entities_detected"]
        self.diag_entities_var.set(", ".join(entities) if entities else "Ninguna")

        if "\n" in raw_text.strip():
            self.status_hint_var.set(
                "Saltos de línea unidos en espacios antes de evaluar el SMS."
            )
        else:
            self.status_hint_var.set(
                f"Inferencia completada en {result['latency_ms']:.2f} ms."
            )

        self._draw_probability_bar()

    def _draw_probability_bar(self) -> None:
        canvas = self.prob_canvas
        canvas.delete("all")

        width = max(canvas.winfo_width(), 320)
        height = max(canvas.winfo_height(), 60)

        pad_x = 18
        bar_top = 18
        bar_bottom = 38
        bar_width = width - 2 * pad_x

        # Pista de fondo
        canvas.create_rectangle(
            pad_x,
            bar_top,
            pad_x + bar_width,
            bar_bottom,
            fill=COLORS["bar_track"],
            outline=COLORS["border"],
            width=1,
        )

        # Zona visual de referencia sobre el umbral
        threshold = self.predictor.threshold
        thresh_x = pad_x + threshold * bar_width
        canvas.create_rectangle(
            thresh_x,
            bar_top,
            pad_x + bar_width,
            bar_bottom,
            fill="#FCE7E7",
            outline="",
        )

        # Barra rellena con probabilidad actual
        if self.last_result is not None:
            prob = float(self.last_result["prob_spam"])
            fill_x = pad_x + max(0.0, min(1.0, prob)) * bar_width
            bar_color = COLORS["spam_bg"] if prob >= threshold else COLORS["ham_bg"]
            if fill_x > pad_x:
                canvas.create_rectangle(
                    pad_x,
                    bar_top,
                    fill_x,
                    bar_bottom,
                    fill=bar_color,
                    outline="",
                )
            # Marcador circular o etiqueta del valor actual
            canvas.create_line(fill_x, bar_top - 3, fill_x, bar_bottom + 3, fill=bar_color, width=2)
            prob_label_x = max(pad_x + 28, min(pad_x + bar_width - 28, fill_x))
            canvas.create_text(
                prob_label_x,
                bar_top - 9,
                text=f"{prob * 100:.2f}%",
                fill=bar_color,
                font=("Consolas", 9, "bold"),
            )

        # Contorno final limpio de la barra
        canvas.create_rectangle(
            pad_x,
            bar_top,
            pad_x + bar_width,
            bar_bottom,
            fill="",
            outline=COLORS["border"],
            width=1,
        )

        # Línea vertical del umbral calibrado τ* = 0.88
        canvas.create_line(
            thresh_x,
            bar_top - 6,
            thresh_x,
            bar_bottom + 6,
            fill=COLORS["threshold_line"],
            width=2,
            dash=(4, 2),
        )
        canvas.create_text(
            min(thresh_x, pad_x + bar_width - 36),
            bar_bottom + 14,
            text=f"τ* = {threshold:.2f}",
            fill=COLORS["threshold_line"],
            font=("Segoe UI", 8, "bold"),
        )

        # Marcas de escala
        for tick, anchor in ((0.0, "w"), (0.25, "center"), (0.50, "center"), (0.75, "center"), (1.0, "e")):
            tx = pad_x + tick * bar_width
            canvas.create_line(tx, bar_bottom, tx, bar_bottom + 4, fill=COLORS["text_secondary"])
            if abs(tick - threshold) > 0.08:
                canvas.create_text(
                    tx,
                    bar_bottom + 14,
                    text=f"{tick:.2f}",
                    fill=COLORS["text_secondary"],
                    font=("Segoe UI", 8),
                    anchor=anchor,
                )

    def run_batch_evaluation(self) -> None:
        if not self.examples:
            return
        summary = evaluate_examples_batch(self.predictor, self.examples)
        self.last_batch_summary = summary

        mismatch_ids = [f"#{m['index']:02d}" for m in summary["mismatches"]]
        mismatch_text = (
            f" | Casos erróneos: {', '.join(mismatch_ids)}"
            if mismatch_ids
            else " | Sin errores"
        )
        text = (
            f"Evaluación completa del CSV: {summary['correct']} / {summary['total']} aciertos "
            f"({summary['accuracy'] * 100:.1f}%)  —  "
            f"HAM: {summary['ham_correct']}/{summary['ham_total']}  |  "
            f"SPAM: {summary['spam_correct']}/{summary['spam_total']}"
            f"{mismatch_text}"
        )
        self.batch_summary_var.set(text)

        is_high = summary["accuracy"] >= 0.85
        bg = COLORS["ham_soft"] if is_high else COLORS["spam_soft"]
        fg = COLORS["ham_fg"] if is_high else COLORS["spam_fg"]
        self.batch_frame.configure(bg=bg)
        self.batch_label.configure(bg=bg, fg=fg)
        self.batch_details_btn.configure(state="normal")
        self.status_hint_var.set(
            f"Evaluación por lote terminada: {summary['correct']}/{summary['total']} aciertos."
        )

    def show_batch_details_window(self) -> None:
        if not self.last_batch_summary:
            return
        win = tk.Toplevel(self.root)
        win.title(
            f"Detalle de evaluación CSV — {self.last_batch_summary['correct']}/"
            f"{self.last_batch_summary['total']} aciertos"
        )
        win.geometry("920x520")
        win.configure(bg=COLORS["bg"])

        top = tk.Frame(win, bg=COLORS["header_bg"], padx=14, pady=10)
        top.pack(fill="x")
        tk.Label(
            top,
            text=(
                f"Resumen CSV: {self.last_batch_summary['correct']} / "
                f"{self.last_batch_summary['total']} aciertos "
                f"({self.last_batch_summary['accuracy'] * 100:.1f}%)  •  "
                f"HAM {self.last_batch_summary['ham_correct']}/{self.last_batch_summary['ham_total']}  •  "
                f"SPAM {self.last_batch_summary['spam_correct']}/{self.last_batch_summary['spam_total']}"
            ),
            bg=COLORS["header_bg"],
            fg="#FFFFFF",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w")

        body = tk.Frame(win, bg=COLORS["bg"], padx=12, pady=10)
        body.pack(fill="both", expand=True)

        columns = ("id", "gt", "pred", "prob", "status", "msg")
        tree = ttk.Treeview(body, columns=columns, show="headings", height=18)
        tree.heading("id", text="#")
        tree.heading("gt", text="Real")
        tree.heading("pred", text="Predicción")
        tree.heading("prob", text="P(SPAM)")
        tree.heading("status", text="Verificación")
        tree.heading("msg", text="Mensaje SMS (doble clic para cargar)")

        tree.column("id", width=42, anchor="center")
        tree.column("gt", width=66, anchor="center")
        tree.column("pred", width=84, anchor="center")
        tree.column("prob", width=86, anchor="e")
        tree.column("status", width=116, anchor="center")
        tree.column("msg", width=480, anchor="w")

        tree.tag_configure("ok", background="#F0FDF4", foreground="#14532D")
        tree.tag_configure("err", background="#FEF2F2", foreground="#991B1B")

        for item in self.last_batch_summary["details"]:
            status_txt = "✓ CORRECTO" if item["correct"] else "✗ INCORRECTO"
            tag = "ok" if item["correct"] else "err"
            tree.insert(
                "",
                "end",
                iid=str(item["index"] - 1),
                values=(
                    f"#{item['index']:02d}",
                    item["ground_truth"],
                    item["prediction"],
                    f"{item['prob_spam']:.4f}",
                    status_txt,
                    item["mensaje"],
                ),
                tags=(tag,),
            )

        yscroll = ttk.Scrollbar(body, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=yscroll.set)
        tree.pack(side="left", fill="both", expand=True)
        yscroll.pack(side="right", fill="y")

        def _on_double_click(_event: Any) -> None:
            sel = tree.selection()
            if sel:
                self.select_example(int(sel[0]), analyze=True)
                win.destroy()

        tree.bind("<Double-1>", _on_double_click)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Interfaz gráfica en Tkinter para demostrar el clasificador BiGRU de SMS spam "
            "con el banco curado de ejemplos etiquetados."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Ruta al checkpoint entrenado (por defecto: results/best_gru_model.pt).",
    )
    parser.add_argument(
        "--examples-csv",
        type=Path,
        default=DEFAULT_EXAMPLES_CSV,
        help="Ruta al CSV de ejemplos etiquetados (por defecto: data/demo_examples.csv).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Umbral opcional en (0, 1); por defecto usa el umbral calibrado (0.88).",
    )
    parser.add_argument(
        "--evaluate-csv",
        action="store_true",
        help="Evalúa todos los ejemplos del CSV en consola sin abrir la ventana gráfica.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _configure_console_encoding()
    args = parse_args(argv)

    if args.threshold is not None and not (0.0 < args.threshold < 1.0):
        print("[gui_demo] Error: --threshold debe estar entre 0 y 1.", file=sys.stderr)
        return 2

    predictor = SMSDemoPredictor(
        checkpoint_path=args.checkpoint,
        threshold_override=args.threshold,
    )
    examples = load_demo_examples(args.examples_csv)

    if args.evaluate_csv:
        summary = evaluate_examples_batch(predictor, examples)
        print(
            f"[gui_demo] Checkpoint: {predictor.checkpoint_path.name} | "
            f"Umbral τ*={predictor.threshold:.2f} | Ejemplos: {summary['total']}"
        )
        for item in summary["details"]:
            mark = "OK " if item["correct"] else "ERR"
            print(
                f"  #{item['index']:02d} [{mark}] real={item['ground_truth']:4s} "
                f"pred={item['prediction']:4s} p={item['prob_spam']:.4f} "
                f"({item['latency_ms']:.2f} ms) | {item['mensaje'][:65]}"
            )
        print(
            f"[gui_demo] Total aciertos: {summary['correct']}/{summary['total']} "
            f"({summary['accuracy'] * 100:.1f}%) | "
            f"HAM: {summary['ham_correct']}/{summary['ham_total']} | "
            f"SPAM: {summary['spam_correct']}/{summary['spam_total']}"
        )
        return 0

    root = tk.Tk()
    SMSDemoGUI(root=root, predictor=predictor, examples=examples)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
