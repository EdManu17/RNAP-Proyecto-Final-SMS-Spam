"""Preprocesamiento mínimo y partición estratificada fija (70/15/15) sin fuga.

Cumple con los criterios R1 y P2 del proyecto:
- La partición se fija antes de cualquier transformación estadística o de vocabulario.
- Elimina mensajes duplicados (tras normalizar espacios y mayúsculas solo para la clave
  de deduplicación) antes de dividir para impedir fuga de información entre particiones.
- Verifica mediante aserciones que existe traslape cero entre entrenamiento, validación
  y prueba.
- Conserva el texto original limpio (sin ajustar vectorizadores, vocabularios ni pesos).

Uso:
    python src/preprocess.py
    python src/preprocess.py --seed 42
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_CSV = PROJECT_ROOT / "data" / "raw" / "sms_spam_raw.csv"
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
DEFAULT_SEED = 42

LABEL_TO_ID = {"ham": 0, "spam": 1}
WHITESPACE_RE = re.compile(r"\s+")


def normalize_for_dedup(text: str) -> str:
    """Normaliza espacios y minúsculas únicamente para detectar mensajes duplicados."""
    return WHITESPACE_RE.sub(" ", text.strip()).lower()


def split_stats(df: pd.DataFrame) -> dict[str, int | float]:
    """Calcula conteos y proporción de clases para una partición."""
    total = int(len(df))
    spam = int((df["label_id"] == 1).sum())
    ham = int((df["label_id"] == 0).sum())
    return {
        "total": total,
        "ham": ham,
        "spam": spam,
        "spam_ratio": round(spam / total, 6) if total > 0 else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Genera particiones estratificadas fijas 70/15/15 sin fuga de datos."
    )
    parser.add_argument(
        "--raw-csv",
        type=Path,
        default=DEFAULT_RAW_CSV,
        help=f"Ruta al CSV crudo generado por download_data.py (por defecto: {DEFAULT_RAW_CSV}).",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=DEFAULT_SPLITS_DIR,
        help=f"Directorio destino para train/val/test (por defecto: {DEFAULT_SPLITS_DIR}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Semilla fija para la partición estratificada (por defecto: {DEFAULT_SEED}).",
    )
    args = parser.parse_args(argv)

    raw_csv: Path = args.raw_csv
    if not raw_csv.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo crudo {raw_csv}. "
            "Ejecuta primero: python src/download_data.py"
        )

    df = pd.read_csv(raw_csv, dtype={"label": str, "text": str}, keep_default_na=False)
    raw_total = int(len(df))

    # Limpieza determinista a nivel de fila (sin estadísticas del corpus)
    df["label"] = df["label"].str.strip().str.lower()
    df["text"] = df["text"].str.strip()

    invalid_labels = set(df["label"].unique()) - set(LABEL_TO_ID.keys())
    if invalid_labels:
        raise ValueError(f"Etiquetas no válidas encontradas: {invalid_labels}")

    empty_mask = df["text"] == ""
    empty_removed = int(empty_mask.sum())
    if empty_removed > 0:
        df = df.loc[~empty_mask].copy()

    df["label_id"] = df["label"].map(LABEL_TO_ID).astype(int)
    df["dedup_key"] = df["text"].map(normalize_for_dedup)

    # Verificar si existen textos duplicados con etiquetas contradictorias
    label_nunique = df.groupby("dedup_key")["label_id"].transform("nunique")
    conflicting_rows = int((label_nunique > 1).sum())
    if conflicting_rows > 0:
        df = df.loc[label_nunique == 1].copy()

    # Eliminar duplicados antes de dividir para garantizar cero fuga entre particiones
    before_dedup = int(len(df))
    df = df.drop_duplicates(subset=["dedup_key"], keep="first").reset_index(drop=True)
    duplicates_removed = before_dedup - int(len(df))

    # Partición estratificada fija: 70% entrenamiento, 15% validación, 15% prueba
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["label_id"],
        random_state=args.seed,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label_id"],
        random_state=args.seed,
    )

    # Aserciones estrictas contra fuga de datos
    train_keys = set(train_df["dedup_key"])
    val_keys = set(val_df["dedup_key"])
    test_keys = set(test_df["dedup_key"])

    overlap_train_val = len(train_keys & val_keys)
    overlap_train_test = len(train_keys & test_keys)
    overlap_val_test = len(val_keys & test_keys)

    assert overlap_train_val == 0, f"Fuga detectada train-val: {overlap_train_val}"
    assert overlap_train_test == 0, f"Fuga detectada train-test: {overlap_train_test}"
    assert overlap_val_test == 0, f"Fuga detectada val-test: {overlap_val_test}"
    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    for split_name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
        assert set(part["label_id"].unique()) == {0, 1}, (
            f"La partición {split_name} no contiene ambas clases."
        )

    splits_dir: Path = args.splits_dir
    splits_dir.mkdir(parents=True, exist_ok=True)

    output_columns = ["label", "label_id", "text"]
    train_out = splits_dir / "train.csv"
    val_out = splits_dir / "val.csv"
    test_out = splits_dir / "test.csv"

    train_df[output_columns].reset_index(drop=True).to_csv(train_out, index=False)
    val_df[output_columns].reset_index(drop=True).to_csv(val_out, index=False)
    test_df[output_columns].reset_index(drop=True).to_csv(test_out, index=False)

    summary = {
        "seed": args.seed,
        "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "raw_total": raw_total,
        "empty_removed": empty_removed,
        "conflicting_label_rows_removed": conflicting_rows,
        "duplicates_removed": duplicates_removed,
        "unique_total": int(len(df)),
        "leakage_checks": {
            "overlap_train_val": overlap_train_val,
            "overlap_train_test": overlap_train_test,
            "overlap_val_test": overlap_val_test,
            "passed": True,
        },
        "splits": {
            "train": split_stats(train_df),
            "val": split_stats(val_df),
            "test": split_stats(test_df),
        },
    }

    summary_path = splits_dir / "split_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"[preprocess] Registros crudos: {raw_total:,}")
    print(
        f"[preprocess] Duplicados eliminados antes de dividir: {duplicates_removed:,} "
        f"(conflictos de etiqueta: {conflicting_rows})"
    )
    print(f"[preprocess] Registros únicos estratificados (seed={args.seed}): {len(df):,}")
    for split_name in ("train", "val", "test"):
        st = summary["splits"][split_name]
        print(
            f"[preprocess]   {split_name:5s}: n={st['total']:,} | "
            f"ham={st['ham']:,} | spam={st['spam']:,} ({st['spam_ratio']:.2%})"
        )
    print(f"[preprocess] Verificación de traslape entre particiones: 0 (APROBADA)")
    print(f"[preprocess] Archivos guardados en: {splits_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
