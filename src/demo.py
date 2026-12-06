"""Demostración interactiva en tiempo real del clasificador BiGRU de SMS spam.

Carga el mejor checkpoint entrenado (`results/best_gru_model.pt`) junto con su
vocabulario ajustado exclusivamente en entrenamiento y el umbral calibrado en
validación, y clasifica mensajes SMS en `HAM` o `SPAM` (criterio E6).

Modos de uso:
    1) Evaluar mensajes de demostración integrados:
       python src/demo.py

    2) Evaluar uno o varios mensajes desde argumentos de línea de comandos:
       python src/demo.py "URGENT! You have won £1000. Call 09061701461 now!"
       python src/demo.py -t "Hey, are we still meeting at 6pm?" -t "Claim your free prize at http://bit.ly/win"

    3) Modo interactivo en tiempo real desde consola (ideal para demo en vivo / video):
       python src/demo.py --interactive
       python src/demo.py --examples --interactive
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

# Permitir ejecución desde la raíz del repositorio (`python src/demo.py`) o desde `src/`
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model_gru import SMSGRUClassifier, count_parameters  # noqa: E402
from train_gru import UNK_IDX, Vocabulary, tokenize_sms  # noqa: E402

PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_CHECKPOINT = PROJECT_ROOT / "results" / "best_gru_model.pt"

SPECIAL_ENTITIES = {"<URL>", "<EMAIL>", "<MONEY>", "<PHONE>", "<NUM>"}

# Mensajes de ejemplo variados (ingles, idioma del corpus UCI SMS Spam Collection)
DEMO_EXAMPLES: list[tuple[str, str]] = [
    (
        "HAM cotidiano",
        "Hey, are we still meeting at the library at 5pm to review the slides?",
    ),
    (
        "HAM con codigo/numero",
        "Reminder: your appointment at the clinic is tomorrow at 10:30am. Reply if you need to reschedule.",
    ),
    (
        "SPAM premio + telefono",
        "URGENT! You have won a £1000 cash prize! Call 09061701461 now to claim your reward before midnight.",
    ),
    (
        "SPAM enlace + oferta",
        "FREE entry into our weekly draw to win a brand new iPhone! Click www.win-prize-now.com or text WIN to 80085.",
    ),
    (
        "HAM fronterizo (palabras promocionales)",
        "Drop me a text when you are free later, I can call you on my way home.",
    ),
    (
        "SPAM suscripcion movil",
        "Congratulations! Your mobile number has been selected for a £500 gift card. Text CLAIM to 87121. T&C apply.",
    ),
]


def _configure_console_encoding() -> None:
    """Evita errores de codificación en consolas Windows con caracteres UTF-8."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


class SMSDemoPredictor:
    """Envoltorio ligero de inferencia para el checkpoint BiGRU guardado."""

    def __init__(
        self,
        checkpoint_path: Path = DEFAULT_CHECKPOINT,
        threshold_override: float | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"No se encontró el modelo entrenado en '{self.checkpoint_path}'. "
                "Ejecuta primero: python src/train_gru.py"
            )

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )

        self.vocab = Vocabulary.from_dict(checkpoint["vocab"])
        self.max_len = int(checkpoint["max_len"])
        self.calibrated_threshold = float(checkpoint["threshold"])
        self.threshold = (
            float(threshold_override)
            if threshold_override is not None
            else self.calibrated_threshold
        )
        self.seed = int(checkpoint.get("seed", 42))
        self.best_epoch = int(checkpoint.get("best_epoch", 0))
        self.checkpoint_size_mb = self.checkpoint_path.stat().st_size / (1024 * 1024)

        self.model = SMSGRUClassifier(**checkpoint["model_config"]).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.param_counts = count_parameters(self.model)

    @torch.no_grad()
    def predict(self, text: str) -> dict[str, Any]:
        """Evalúa un SMS individual en modo `eval()` + `torch.no_grad()`."""
        t0 = time.perf_counter()

        tokens = tokenize_sms(text)[: self.max_len]
        ids, length = self.vocab.encode(text, max_len=self.max_len)

        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        lengths = torch.tensor([length], dtype=torch.long, device=self.device)

        logit = float(self.model(input_ids, lengths).item())
        prob_spam = float(torch.sigmoid(torch.tensor(logit)).item())
        label = "SPAM" if prob_spam >= self.threshold else "HAM"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        oov_tokens = [tok for tok, tid in zip(tokens, ids) if tid == UNK_IDX]
        entities = sorted(tok for tok in set(tokens) if tok in SPECIAL_ENTITIES)

        return {
            "text": text,
            "classification": label,
            "prob_spam": round(prob_spam, 6),
            "prob_ham": round(1.0 - prob_spam, 6),
            "logit": round(logit, 4),
            "threshold": self.threshold,
            "calibrated_threshold": self.calibrated_threshold,
            "num_tokens": length,
            "oov_count": len(oov_tokens),
            "oov_ratio": round(len(oov_tokens) / max(1, length), 4),
            "entities_detected": entities,
            "latency_ms": round(elapsed_ms, 2),
        }


def _probability_bar(prob: float, threshold: float, width: int = 24) -> str:
    """Construye una barra ASCII proporcional con marca del umbral calibrado."""
    filled = max(0, min(width, int(round(prob * width))))
    thresh_pos = max(0, min(width - 1, int(round(threshold * width))))
    chars = ["#" if i < filled else "-" for i in range(width)]
    chars[thresh_pos] = "|" if chars[thresh_pos] == "-" else "+"
    return "[" + "".join(chars) + "]"


def print_banner(predictor: SMSDemoPredictor) -> None:
    """Muestra la ficha técnica del modelo cargado."""
    sep = "=" * 76
    print(sep)
    print("  DEMO EN VIVO — FILTRO DE SMS SPAM (BiGRU con Embeddings, PyTorch)")
    print("  UPIIT-IPN | Redes Neuronales y Aprendizaje Profundo")
    print(sep)
    try:
        ckpt_display = str(predictor.checkpoint_path.relative_to(PROJECT_ROOT))
    except ValueError:
        ckpt_display = str(predictor.checkpoint_path)
    print(
        f"  Checkpoint : {ckpt_display} ({predictor.checkpoint_size_mb:.2f} MB) | "
        f"Semilla: {predictor.seed} (época {predictor.best_epoch})"
    )
    print(
        f"  Modelo     : SMSGRUClassifier | Parámetros: {predictor.param_counts['trainable_params']:,} | "
        f"Vocabulario (train): {len(predictor.vocab):,} | max_len: {predictor.max_len}"
    )
    thresh_note = (
        f"{predictor.threshold:.2f} (calibrado en validación)"
        if abs(predictor.threshold - predictor.calibrated_threshold) < 1e-9
        else f"{predictor.threshold:.2f} (personalizado; calibrado en val={predictor.calibrated_threshold:.2f})"
    )
    print(f"  Umbral τ*  : {thresh_note} | Dispositivo: {predictor.device}")
    print(sep)


def print_prediction(
    result: dict[str, Any],
    index: int | None = None,
    tag: str | None = None,
    verbose: bool = False,
) -> None:
    """Imprime un resultado de clasificación claro y legible en terminal."""
    header_parts: list[str] = []
    if index is not None:
        header_parts.append(f"[{index}]")
    if tag:
        header_parts.append(tag)
    header = " ".join(header_parts)
    if header:
        print(f"\n{header}")
    else:
        print()

    bar = _probability_bar(result["prob_spam"], result["threshold"])
    verdict = result["classification"]
    tag_verdict = f">>> {verdict} <<<" if verdict == "SPAM" else f"[ {verdict} ]"

    print(f"  SMS           : \"{result['text']}\"")
    print(
        f"  Prob. SPAM    : {result['prob_spam']:.4f} ({result['prob_spam']*100:6.2f}%)  "
        f"{bar}  |  Umbral τ* = {result['threshold']:.2f}"
    )
    print(f"  Clasificación : {tag_verdict}  (latencia: {result['latency_ms']:.2f} ms)")

    if verbose or result["entities_detected"]:
        entities_str = ", ".join(result["entities_detected"]) if result["entities_detected"] else "ninguna"
        print(
            f"  Diagnóstico   : tokens={result['num_tokens']} | "
            f"OOV={result['oov_count']} ({result['oov_ratio']*100:.1f}%) | "
            f"entidades={entities_str}"
        )


def run_interactive_loop(predictor: SMSDemoPredictor, verbose: bool = False) -> None:
    """Bucle interactivo en consola para evaluar SMS nuevos en tiempo real."""
    print("\nModo interactivo activado. Escribe un SMS (en inglés) y presiona Enter.")
    print("Comandos: 'ejemplos' para correr los casos integrados | 'salir' para terminar.\n")

    counter = 1
    while True:
        try:
            user_input = input("SMS > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[demo] Sesión interactiva finalizada.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"salir", "exit", "quit", "q"}:
            print("[demo] Sesión interactiva finalizada.")
            break
        if user_input.lower() in {"ejemplos", "examples"}:
            for idx, (tag, msg) in enumerate(DEMO_EXAMPLES, start=1):
                print_prediction(predictor.predict(msg), index=idx, tag=tag, verbose=verbose)
            print()
            continue

        result = predictor.predict(user_input)
        print_prediction(result, index=counter, tag="Entrada en vivo", verbose=verbose)
        print()
        counter += 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Demostración interactiva del clasificador BiGRU de SMS spam "
            "(carga results/best_gru_model.pt y su vocabulario guardado)."
        )
    )
    parser.add_argument(
        "messages",
        nargs="*",
        help="Mensajes SMS opcionales a evaluar directamente desde línea de comandos.",
    )
    parser.add_argument(
        "-t",
        "--text",
        action="append",
        default=[],
        help="Mensaje SMS adicional a evaluar (puede repetirse varias veces).",
    )
    parser.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="Inicia el modo interactivo en consola para evaluar mensajes nuevos en tiempo real.",
    )
    parser.add_argument(
        "--examples",
        action="store_true",
        help="Evalúa el conjunto de mensajes SMS de ejemplo integrados.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Ruta al checkpoint .pt entrenado (por defecto: results/best_gru_model.pt).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Umbral de decisión opcional en (0, 1) (por defecto usa el umbral calibrado en val).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Muestra diagnóstico completo (tokens, tasa OOV y entidades normalizadas).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emite las predicciones en formato JSON (útil para verificación automatizada).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _configure_console_encoding()
    args = parse_args(argv)

    if args.threshold is not None and not (0.0 < args.threshold < 1.0):
        print("[demo] Error: --threshold debe estar estrictamente entre 0 y 1.", file=sys.stderr)
        return 2

    predictor = SMSDemoPredictor(
        checkpoint_path=args.checkpoint,
        threshold_override=args.threshold,
    )

    cli_messages = [*args.messages, *args.text]
    run_examples = args.examples or (not cli_messages and not args.interactive)

    results_for_json: list[dict[str, Any]] = []

    if not args.json:
        print_banner(predictor)

    if run_examples:
        if not args.json:
            print("\n--- Evaluación de mensajes SMS de ejemplo ---")
        for idx, (tag, msg) in enumerate(DEMO_EXAMPLES, start=1):
            res = predictor.predict(msg)
            results_for_json.append({"tag": tag, **res})
            if not args.json:
                print_prediction(res, index=idx, tag=tag, verbose=args.verbose)

    if cli_messages:
        if not args.json:
            print("\n--- Evaluación de mensajes proporcionados por argumento ---")
        for idx, msg in enumerate(cli_messages, start=1):
            res = predictor.predict(msg)
            results_for_json.append({"tag": "cli_input", **res})
            if not args.json:
                print_prediction(res, index=idx, tag="Argumento CLI", verbose=args.verbose)

    if args.json:
        print(json.dumps(results_for_json, indent=2, ensure_ascii=False))
        return 0

    if args.interactive:
        run_interactive_loop(predictor, verbose=args.verbose)
    else:
        print("\nTip: ejecuta `python src/demo.py --interactive` para probar mensajes nuevos en vivo.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
