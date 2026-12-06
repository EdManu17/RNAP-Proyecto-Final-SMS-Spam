"""Descarga y preparación inicial del dataset UCI SMS Spam Collection.

Fuente oficial:
    Almeida, T. & Hidalgo, J. (2011). SMS Spam Collection [Dataset].
    UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84
    Licencia: Creative Commons Attribution 4.0 International (CC BY 4.0).

Uso:
    python src/download_data.py
    python src/download_data.py --force
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DATASET_URLS = (
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip",
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_ZIP_NAME = "smsspamcollection.zip"
RAW_TSV_NAME = "SMSSpamCollection"
RAW_CSV_NAME = "sms_spam_raw.csv"


def sha256_file(path: Path) -> str:
    """Calcula el hash SHA-256 de un archivo para verificar integridad."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_zip(dest_zip: Path) -> str:
    """Descarga el archivo ZIP desde el repositorio oficial de UCI."""
    headers = {"User-Agent": "Mozilla/5.0 (compatible; UPIIT-RNAP-Project/1.0)"}
    last_error: Exception | None = None

    for url in DATASET_URLS:
        print(f"[download_data] Intentando descargar desde: {url}")
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            dest_zip.write_bytes(data)
            print(
                f"[download_data] Descarga exitosa ({len(data):,} bytes) -> {dest_zip}"
            )
            return url
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"[download_data] Falló la URL ({exc}); probando alternativa...")
            last_error = exc

    raise RuntimeError(
        "No se pudo descargar el dataset UCI SMS Spam Collection desde ninguna URL."
    ) from last_error


def extract_dataset(zip_path: Path, raw_dir: Path) -> Path:
    """Extrae SMSSpamCollection (y readme si existe) del archivo ZIP."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        target_member = next(
            (m for m in members if Path(m).name == RAW_TSV_NAME), None
        )
        if target_member is None:
            raise FileNotFoundError(
                f"No se encontró '{RAW_TSV_NAME}' dentro de {zip_path}. Contenido: {members}"
            )

        for member in members:
            member_name = Path(member).name
            if member_name in {RAW_TSV_NAME, "readme"}:
                out_path = raw_dir / member_name
                with zf.open(member) as src, out_path.open("wb") as dst:
                    dst.write(src.read())

    extracted_path = raw_dir / RAW_TSV_NAME
    if not extracted_path.exists():
        raise FileNotFoundError(f"Error al extraer {extracted_path}")
    return extracted_path


def parse_and_export_csv(tsv_path: Path, csv_path: Path) -> tuple[int, int, int]:
    """Convierte SMSSpamCollection (separado por tabulador) a un CSV limpio."""
    records: list[tuple[str, str]] = []
    ham_count = 0
    spam_count = 0

    with tsv_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t", maxsplit=1)
            if len(parts) != 2:
                raise ValueError(
                    f"Línea malformada en {tsv_path}:{line_num} (sin tabulador)."
                )
            label = parts[0].strip().lower()
            text = parts[1]
            if label not in {"ham", "spam"}:
                raise ValueError(
                    f"Etiqueta inesperada '{label}' en {tsv_path}:{line_num}."
                )
            records.append((label, text))
            if label == "ham":
                ham_count += 1
            else:
                spam_count += 1

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["label", "text"])
        writer.writerows(records)

    return len(records), ham_count, spam_count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Descarga el dataset público UCI SMS Spam Collection en data/raw/."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help=f"Directorio destino para archivos crudos (por defecto: {DEFAULT_RAW_DIR}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Fuerza la descarga aunque los archivos ya existan localmente.",
    )
    args = parser.parse_args(argv)

    raw_dir: Path = args.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)

    zip_path = raw_dir / RAW_ZIP_NAME
    tsv_path = raw_dir / RAW_TSV_NAME
    csv_path = raw_dir / RAW_CSV_NAME

    if args.force or not tsv_path.exists():
        if args.force or not zip_path.exists():
            download_zip(zip_path)
        else:
            print(f"[download_data] Usando archivo ZIP local existente: {zip_path}")
        extract_dataset(zip_path, raw_dir)
    else:
        print(f"[download_data] Dataset ya presente en: {tsv_path}")

    total, ham_count, spam_count = parse_and_export_csv(tsv_path, csv_path)
    checksum = sha256_file(tsv_path)

    print(f"[download_data] Archivo crudo TSV: {tsv_path}")
    print(f"[download_data] Archivo CSV generado: {csv_path}")
    print(f"[download_data] SHA-256 (SMSSpamCollection): {checksum}")
    print(
        f"[download_data] Total={total:,} | ham={ham_count:,} "
        f"({ham_count / total:.2%}) | spam={spam_count:,} ({spam_count / total:.2%})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
