"""Arquitectura de red neuronal recurrente GRU con embeddings en PyTorch.

Cumple con los criterios R3 y P4 del proyecto:
- Define `SMSGRUClassifier` (`Embedding` + `Dropout` + `GRU` + agregación enmascarada
  + `Dropout` + capa lineal de salida de logits sin sigmoide previa a `BCEWithLogitsLoss`).
- Utiliza `pack_padded_sequence` para evitar que los tokens de relleno (`<PAD>`)
  afecten los estados ocultos recurrentes.
- Proporciona utilidades para imprimir y exportar la tabla exacta de capas,
  dimensiones de entrada/salida y número total de parámetros entrenables.

Uso independiente (inspección de arquitectura):
    python src/model_gru.py --vocab-size 3000 --embedding-dim 128 --hidden-dim 64
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class SMSGRUClassifier(nn.Module):
    """Clasificador binario de SMS basado en Embedding + GRU + regularización Dropout."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 64,
        num_layers: int = 1,
        bidirectional: bool = True,
        dropout: float = 0.4,
        pooling: str = "mean_max",
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        if vocab_size < 2:
            raise ValueError("vocab_size debe ser al menos 2 (<PAD> y <UNK>).")
        if pooling not in {"mean_max", "last"}:
            raise ValueError(f"pooling no soportado: {pooling}. Usa 'mean_max' o 'last'.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout debe estar en [0, 1), recibido: {dropout}.")

        self.vocab_size = int(vocab_size)
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.bidirectional = bool(bidirectional)
        self.dropout_rate = float(dropout)
        self.pooling = pooling
        self.pad_idx = int(pad_idx)

        self.num_directions = 2 if self.bidirectional else 1
        self.gru_output_dim = self.hidden_dim * self.num_directions
        self.classifier_in_dim = (
            self.gru_output_dim * 2 if self.pooling == "mean_max" else self.gru_output_dim
        )

        self.embedding = nn.Embedding(
            num_embeddings=self.vocab_size,
            embedding_dim=self.embedding_dim,
            padding_idx=self.pad_idx,
        )
        self.emb_dropout = nn.Dropout(p=self.dropout_rate)
        self.gru = nn.GRU(
            input_size=self.embedding_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=self.bidirectional,
            dropout=self.dropout_rate if self.num_layers > 1 else 0.0,
        )
        self.head_dropout = nn.Dropout(p=self.dropout_rate)
        self.classifier = nn.Linear(self.classifier_in_dim, 1)

    def get_config(self) -> dict[str, Any]:
        """Devuelve la configuración serializable del modelo."""
        return {
            "vocab_size": self.vocab_size,
            "embedding_dim": self.embedding_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "bidirectional": self.bidirectional,
            "dropout": self.dropout_rate,
            "pooling": self.pooling,
            "pad_idx": self.pad_idx,
        }

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Propaga un lote de secuencias y devuelve logits crudos de forma `(B,)`.

        Nota (Revisión 3): No se aplica `sigmoid` ni `softmax` aquí; la pérdida
        `BCEWithLogitsLoss` opera directamente sobre los logits por estabilidad numérica.
        """
        batch_size, seq_len = input_ids.shape
        safe_lengths = lengths.clamp(min=1, max=seq_len)

        embedded = self.embedding(input_ids)  # (B, L, E)
        embedded = self.emb_dropout(embedded)

        packed = pack_padded_sequence(
            embedded,
            safe_lengths.to(device="cpu", dtype=torch.int64),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, hidden = self.gru(packed)

        if self.pooling == "mean_max":
            gru_out, _ = pad_packed_sequence(
                packed_out,
                batch_first=True,
                total_length=seq_len,
            )  # (B, L, H * D)

            positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
            mask = positions < safe_lengths.unsqueeze(1)  # (B, L)
            mask_expanded = mask.unsqueeze(-1)  # (B, L, 1)

            summed = (gru_out * mask_expanded.to(gru_out.dtype)).sum(dim=1)
            denom = mask.sum(dim=1, keepdim=True).clamp(min=1).to(gru_out.dtype)
            mean_pool = summed / denom

            masked_for_max = gru_out.masked_fill(~mask_expanded, -1e9)
            max_pool = masked_for_max.max(dim=1).values

            features = torch.cat([mean_pool, max_pool], dim=-1)  # (B, 2 * H * D)
        else:
            if self.bidirectional:
                features = torch.cat([hidden[-2], hidden[-1]], dim=-1)  # (B, 2 * H)
            else:
                features = hidden[-1]  # (B, H)

        if features.shape[0] != batch_size:
            raise RuntimeError("Desalineación de dimensión de lote tras el bloque GRU.")

        logits = self.classifier(self.head_dropout(features)).squeeze(-1)  # (B,)
        return logits


def _module_param_counts(module: nn.Module) -> tuple[int, int, int]:
    """Cuenta parámetros totales, entrenables y no entrenables de un módulo."""
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    non_trainable = total - trainable
    return int(total), int(trainable), int(non_trainable)


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Devuelve el conteo global de parámetros de un modelo PyTorch."""
    total, trainable, non_trainable = _module_param_counts(model)
    return {
        "total_params": total,
        "trainable_params": trainable,
        "non_trainable_params": non_trainable,
    }


def get_architecture_table(
    model: SMSGRUClassifier,
    seq_len: int = 80,
    batch_size: str | int = "B",
) -> dict[str, Any]:
    """Construye la tabla exacta de capas, dimensiones y parámetros entrenables."""
    b = str(batch_size)
    l = str(seq_len)
    emb_dim = model.embedding_dim
    gru_out = model.gru_output_dim
    cls_in = model.classifier_in_dim

    emb_tot, emb_tr, emb_ntr = _module_param_counts(model.embedding)
    drop1_tot, drop1_tr, drop1_ntr = _module_param_counts(model.emb_dropout)
    gru_tot, gru_tr, gru_ntr = _module_param_counts(model.gru)
    drop2_tot, drop2_tr, drop2_ntr = _module_param_counts(model.head_dropout)
    cls_tot, cls_tr, cls_ntr = _module_param_counts(model.classifier)

    direction_str = "bidireccional" if model.bidirectional else "unidireccional"
    pooling_desc = (
        "Concatenación de mean-pooling y max-pooling enmascarados sobre tokens válidos"
        if model.pooling == "mean_max"
        else "Estado oculto final de la última capa"
    )

    layers = [
        {
            "layer": "embedding",
            "module": f"nn.Embedding({model.vocab_size}, {emb_dim}, padding_idx={model.pad_idx})",
            "input_shape": f"({b}, {l})",
            "output_shape": f"({b}, {l}, {emb_dim})",
            "trainable_params": emb_tr,
            "non_trainable_params": emb_ntr,
            "total_params": emb_tot,
            "details": "Representación densa aprendida desde cero (vocabulario de train)",
        },
        {
            "layer": "emb_dropout",
            "module": f"nn.Dropout(p={model.dropout_rate})",
            "input_shape": f"({b}, {l}, {emb_dim})",
            "output_shape": f"({b}, {l}, {emb_dim})",
            "trainable_params": drop1_tr,
            "non_trainable_params": drop1_ntr,
            "total_params": drop1_tot,
            "details": "Regularización sobre embeddings (activo solo en train)",
        },
        {
            "layer": "gru",
            "module": (
                f"nn.GRU({emb_dim}, {model.hidden_dim}, num_layers={model.num_layers}, "
                f"bidirectional={model.bidirectional})"
            ),
            "input_shape": f"({b}, {l}, {emb_dim})",
            "output_shape": f"({b}, {l}, {gru_out})",
            "trainable_params": gru_tr,
            "non_trainable_params": gru_ntr,
            "total_params": gru_tot,
            "details": f"Recurrente {direction_str} con pack_padded_sequence",
        },
        {
            "layer": f"pooling ({model.pooling})",
            "module": "MaskedMeanMaxPool" if model.pooling == "mean_max" else "LastHiddenState",
            "input_shape": f"({b}, {l}, {gru_out})",
            "output_shape": f"({b}, {cls_in})",
            "trainable_params": 0,
            "non_trainable_params": 0,
            "total_params": 0,
            "details": pooling_desc,
        },
        {
            "layer": "head_dropout",
            "module": f"nn.Dropout(p={model.dropout_rate})",
            "input_shape": f"({b}, {cls_in})",
            "output_shape": f"({b}, {cls_in})",
            "trainable_params": drop2_tr,
            "non_trainable_params": drop2_ntr,
            "total_params": drop2_tot,
            "details": "Regularización previa a la capa lineal de clasificación",
        },
        {
            "layer": "classifier",
            "module": f"nn.Linear({cls_in}, 1)",
            "input_shape": f"({b}, {cls_in})",
            "output_shape": f"({b},)",
            "trainable_params": cls_tr,
            "non_trainable_params": cls_ntr,
            "total_params": cls_tot,
            "details": "Logit binario (entrada directa a BCEWithLogitsLoss)",
        },
    ]

    global_counts = count_parameters(model)
    assert sum(row["total_params"] for row in layers) == global_counts["total_params"]
    assert sum(row["trainable_params"] for row in layers) == global_counts["trainable_params"]

    fp32_size_mb = (global_counts["total_params"] * 4) / (1024 * 1024)

    return {
        "model_class": model.__class__.__name__,
        "config": model.get_config(),
        "reference_seq_len": seq_len,
        "layers": layers,
        "total_params": global_counts["total_params"],
        "trainable_params": global_counts["trainable_params"],
        "non_trainable_params": global_counts["non_trainable_params"],
        "estimated_fp32_size_mb": round(fp32_size_mb, 4),
    }


def format_architecture_table(summary: dict[str, Any]) -> str:
    """Formatea la tabla de arquitectura en texto legible para terminal."""
    headers = ["Capa", "Módulo", "Entrada", "Salida", "Parámetros"]
    rows = [
        [
            layer["layer"],
            layer["module"],
            layer["input_shape"],
            layer["output_shape"],
            f"{layer['trainable_params']:,}",
        ]
        for layer in summary["layers"]
    ]
    col_widths = [
        max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))
    ]

    def _fmt_row(values: list[str]) -> str:
        cells = [
            values[i].rjust(col_widths[i]) if i == 4 else values[i].ljust(col_widths[i])
            for i in range(len(values))
        ]
        return "| " + " | ".join(cells) + " |"

    sep = "+-" + "-+-".join("-" * w for w in col_widths) + "-+"
    lines = [
        sep,
        _fmt_row(headers),
        sep,
        *(_fmt_row(r) for r in rows),
        sep,
        (
            f"Total de parámetros: {summary['total_params']:,} | "
            f"Entrenables: {summary['trainable_params']:,} | "
            f"No entrenables: {summary['non_trainable_params']:,} | "
            f"Peso estimado FP32: {summary['estimated_fp32_size_mb']:.3f} MB"
        ),
    ]
    return "\n".join(lines)


def export_architecture_table(
    model: SMSGRUClassifier,
    json_path: Path | None = None,
    csv_path: Path | None = None,
    seq_len: int = 80,
    verbose: bool = True,
) -> dict[str, Any]:
    """Imprime y exporta opcionalmente la tabla de arquitectura a JSON y/o CSV."""
    summary = get_architecture_table(model, seq_len=seq_len)
    if verbose:
        print(format_architecture_table(summary))

    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "layer",
            "module",
            "input_shape",
            "output_shape",
            "trainable_params",
            "non_trainable_params",
            "total_params",
            "details",
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary["layers"])

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspecciona y exporta la arquitectura del modelo SMSGRUClassifier."
    )
    parser.add_argument("--vocab-size", type=int, default=3000)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument(
        "--unidirectional",
        action="store_true",
        help="Usa GRU unidireccional en lugar de bidireccional.",
    )
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument(
        "--pooling",
        type=str,
        choices=["mean_max", "last"],
        default="mean_max",
    )
    parser.add_argument("--seq-len", type=int, default=80)
    parser.add_argument("--export-json", type=Path, default=None)
    parser.add_argument("--export-csv", type=Path, default=None)
    args = parser.parse_args(argv)

    model = SMSGRUClassifier(
        vocab_size=args.vocab_size,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        bidirectional=not args.unidirectional,
        dropout=args.dropout,
        pooling=args.pooling,
    )
    export_architecture_table(
        model,
        json_path=args.export_json,
        csv_path=args.export_csv,
        seq_len=args.seq_len,
        verbose=True,
    )

    # Verificación rápida de dimensiones de salida
    model.eval()
    with torch.no_grad():
        dummy_ids = torch.randint(1, args.vocab_size, (4, args.seq_len), dtype=torch.long)
        dummy_lens = torch.tensor([args.seq_len, 35, 12, 5], dtype=torch.long)
        dummy_logits = model(dummy_ids, dummy_lens)
        assert dummy_logits.shape == (4,), f"Forma inesperada de logits: {dummy_logits.shape}"
    print(f"[model_gru] Prueba de propagación directa exitosa: logits shape={tuple(dummy_logits.shape)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
