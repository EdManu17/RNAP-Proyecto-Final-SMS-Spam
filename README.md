# Filtrado de SMS no deseados (UCI SMS Spam Collection)

Proyecto final para la unidad de aprendizaje **Redes Neuronales y Aprendizaje Profundo** (Ingeniería en Inteligencia Artificial, VI semestre, UPIIT–IPN).

- **Equipo:** Eduardo Manuel Padilla Niño, Eliphelet Natanael Olvera Rodriguez y Dante Molina López.
- **Repositorio:** [github.com/EdManu17/RNAP-Proyecto-Final-SMS-Spam](https://github.com/EdManu17/RNAP-Proyecto-Final-SMS-Spam)
- **Problema:** Clasificación binaria de mensajes SMS en legítimos (`ham`) y no deseados (`spam`).
- **Conjunto de datos:** [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (licencia CC BY 4.0).
- **Línea base:** TF-IDF + Regresión Logística (`scikit-learn`).
- **Modelo neuronal propuesto:** Red recurrente BiGRU con *embeddings*, *masked mean/max pooling* y regularización `Dropout` (`PyTorch`).
- **Métricas principales:** PR-AUC (métrica primaria ante desbalance de clases), F1 macro, precisión, *recall* y AUROC.

---

## Estructura del repositorio

```text
.
├── BITACORA_IA.md                # Bitácora de uso de IA generativa (Sección 6 del proyecto)
├── GUIA_EQUIPO_CUMPLIMIENTO.md   # Guía ejecutiva del equipo y mapa contra planteamiento_proyecto.pdf
├── README.md                     # Instrucciones de instalación y reproducción
├── requirements.txt              # Dependencias de Python
├── anexos/
│   ├── assets/                         # Logotipos institucionales (IPN y UPIIT) para Beamer
│   ├── declaracion_contribuciones.tex  # Fuente LaTeX de la declaración de contribuciones (media página)
│   ├── declaracion_contribuciones.pdf  # Declaración de contribuciones compilada (Sección 8)
│   ├── guion_presentacion.md           # Guion cronometrado (12 min), estructura de diapositivas y guía E8
│   ├── presentacion.tex                # Fuente LaTeX Beamer (16:9, 11 diapositivas)
│   └── presentacion.pdf                # Presentación compilada (11 diapositivas, ≤ 12 min, Sección 8)
├── data/
│   ├── demo_examples.csv      # Banco curado de 24 SMS etiquetados (12 ham, 12 spam) para demo web
│   ├── raw/                   # Datos originales descargados del repositorio UCI
│   └── splits/                # Particiones fijas estratificadas (train/val/test) y resumen
├── results/
│   ├── baseline_metrics.json  # Métricas y configuración seleccionada de la línea base
│   ├── best_gru_model.pt      # Pesos del mejor checkpoint GRU (< 100 MB, ~1.80 MB)
│   ├── comparison_table.csv   # Tabla comparativa: línea base vs. GRU propuesta vs. ablación
│   ├── error_analysis.json    # Ejemplos reales de FP y FN en prueba con probabilidades y causas
│   ├── gru_architecture.csv   # Tabla exacta de capas, dimensiones y parámetros de la GRU
│   ├── gru_results.json       # Métricas por semilla, curvas, prueba de sanidad y ablación
│   └── figures/               # Figuras PNG (300 DPI) y PDF legibles en escala de grises
├── reporte/                   # Plantilla y fuentes LaTeX (LNCS) del artículo y PDF compilado
└── src/
    ├── download_data.py       # Descarga y extracción del dataset UCI SMS Spam Collection
    ├── preprocess.py          # Deduplicación y partición estratificada 70/15/15 sin fuga
    ├── train_baseline.py      # Entrenamiento, validación y evaluación de TF-IDF + Regresión Logística
    ├── model_gru.py           # Arquitectura Embedding + BiGRU + Dropout y tabla de parámetros
    ├── train_gru.py           # Prueba de sanidad, búsqueda en val, 3 semillas y ablación controlada
    ├── evaluate_errors.py     # Figuras en escala de grises y extracción de errores reales en prueba
    ├── demo.py                # Demostración interactiva en consola (ejemplos, CLI o en vivo; criterio E6)
    └── app_streamlit.py       # Interfaz web en Streamlit (duelo BiGRU vs. TF-IDF, LOO, CSV y cuarentena)
```

---

## Requisitos previos

- **Python 3.10 o superior** (probado en Windows y compatible con Linux/macOS/Google Colab).
- Conexión a internet para descargar el conjunto de datos público de UCI en el primer paso.

---

## Instalación en un entorno limpio

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux / macOS (Bash)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Ejecución reproducible (datos, línea base, modelo GRU y análisis)

Ejecuta los comandos desde la raíz del repositorio en el siguiente orden:

### 1. Descargar el conjunto de datos

```bash
python src/download_data.py
```

Descarga `SMS Spam Collection` desde el repositorio oficial de UCI en `data/raw/SMSSpamCollection` y genera una copia estructurada en `data/raw/sms_spam_raw.csv`.

### 2. Generar las particiones estratificadas sin fuga de datos

```bash
python src/preprocess.py
```

Aplica limpieza básica de espacios, elimina mensajes duplicados exactos antes de dividir (evitando fuga de información entre particiones) y construye una partición estratificada fija con semilla `42`:

- **Entrenamiento:** 70% (`data/splits/train.csv`)
- **Validación:** 15% (`data/splits/val.csv`)
- **Prueba:** 15% (`data/splits/test.csv`)

No se ajusta ningún vocabulario, vectorizador ni estadístico sobre el conjunto completo. El detalle de conteos, proporciones por clase y verificación de traslape cero se guarda en `data/splits/split_summary.json`.

### 3. Entrenar y evaluar la línea base (TF-IDF + Regresión Logística)

```bash
python src/train_baseline.py
```

- Ajusta el `TfidfVectorizer` y el clasificador `LogisticRegression` **exclusivamente** con `data/splits/train.csv`.
- Selecciona hiperparámetros (`ngram_range`, `min_df`, `C`, `class_weight`) utilizando **únicamente** `data/splits/val.csv` maximizando **PR-AUC**.
- Evalúa el mejor modelo **una sola vez** sobre `data/splits/test.csv`.
- Guarda las métricas principales (PR-AUC, F1 macro, precisión, *recall*, matriz de confusión y metadatos) en `results/baseline_metrics.json`.

### 4. Inspeccionar la arquitectura GRU y su conteo exacto de parámetros

```bash
python src/model_gru.py
```

Imprime la tabla exacta de capas, dimensiones de entrada/salida y número de parámetros entrenables del clasificador `SMSGRUClassifier` (`Embedding` + `Dropout` + `GRU` bidireccional con `pack_padded_sequence` + *masked mean/max pooling* + `Dropout` + `Linear`) y verifica una propagación directa de prueba.

### 5. Entrenar y evaluar la GRU propuesta y la ablación controlada (3 semillas)

```bash
python src/train_gru.py
```

Ejecuta en secuencia:
1. **Vocabulario sin fuga:** construye el tokenizador determinista (normalizando URLs, correos, teléfonos, montos y números fila por fila) y el vocabulario (`min_freq=2`, `max_len=80`) **exclusivamente** sobre `data/splits/train.csv`.
2. **Prueba de sanidad (Revisión 3):** verifica que el modelo sobreajusta un lote balanceado de 32 SMS (`loss -> ~0`, `accuracy = 1.0`, `PR-AUC = 1.0`).
3. **Selección en validación:** elige hiperparámetros (`embedding_dim`, `hidden_dim`, `dropout`, `lr`) y umbral de decisión únicamente con `data/splits/val.csv`, usando `model.eval()` y `torch.no_grad()`.
4. **Evaluación con 3 semillas (`42, 123, 2026`):** entrena el modelo propuesto (`Dropout + pos_weight`) y la ablación controlada (`sin Dropout, dropout=0.0`) bajo las mismas 3 semillas, mide el tiempo de entrenamiento por corrida y evalúa **una sola vez** sobre `data/splits/test.csv`.
5. **Artefactos generados:** `results/best_gru_model.pt` (~1.80 MB < 100 MB), `results/gru_architecture.csv`, `results/gru_results.json` y `results/comparison_table.csv`.

### 6. Generar gráficas en escala de grises y análisis de errores en prueba

```bash
python src/evaluate_errors.py
```

- Genera en `results/figures/` tres figuras en alta resolución (`.png` a 300 DPI y `.pdf` vectorial) diseñadas para lectura en escala de grises:
  - `learning_curves.{png,pdf}`: curvas de pérdida y PR-AUC (entrenamiento/validación, media ± DE de 3 semillas).
  - `confusion_matrix_test.{png,pdf}`: matriz de confusión en prueba del mejor modelo GRU.
  - `model_comparison.{png,pdf}`: comparación de métricas (línea base vs. GRU propuesta vs. ablación) con barras de desviación estándar.
- Extrae y guarda en `results/error_analysis.json` todos los falsos positivos y falsos negativos reales de `test.csv` con su probabilidad predicha, tasa de tokens OOV y causas probables.

### 7. Ejecutar la demostración interactiva en tiempo real (criterio E6)

Carga `results/best_gru_model.pt` junto con el vocabulario entrenado y el umbral calibrado en validación (`0.88`) para clasificar mensajes SMS nuevos en `HAM` o `SPAM` en CPU (~1–3 ms por mensaje):

```bash
# Interfaz web moderna en Streamlit (analizador, explicabilidad, lote CSV y simulador de cuarentena)
streamlit run src/app_streamlit.py

# Evaluar los 6 mensajes SMS de ejemplo integrados en consola (con diagnóstico de entidades y OOV)
python src/demo.py -v

# Evaluar mensajes específicos desde la línea de comandos
python src/demo.py "Hi, are we still meeting at 5pm?" "URGENT! You won £1000. Call 09061701461 now!"

# Modo interactivo en consola (ideal para la demo en vivo o video de 1 minuto)
python src/demo.py --examples --interactive
```

La interfaz web (`src/app_streamlit.py`) implementa un diseño institucional **IPN–UPIIT** con carga cacheada sin fuga de datos (`@st.cache_resource`): reutiliza `SMSDemoPredictor` de `src/demo.py` (`results/best_gru_model.pt`, umbral validado `0.88`, `model.eval()` + `torch.no_grad()`) y ajusta en memoria la línea base exacta de `src/train_baseline.py` exclusivamente sobre `data/splits/train.csv`. Ofrece tres pestañas: (1) **Analizador interactivo y explicabilidad**, con selector y navegación rápida sobre `data/demo_examples.csv` (24 SMS independientes de `data/splits/test.csv`), entrada multilínea normalizada, tarjetas de predicción y *Ground Truth* (`✓ CORRECTO` / `✗ INCORRECTO`), duelo en vivo BiGRU vs. TF-IDF y mapa de calor palabra por palabra (*leave-one-out*, marcando `<UNK>` con borde punteado gris); (2) **Evaluación por lote (CSV)** sobre los 24 ejemplos curados o cualquier `.csv` externo (`mensaje,etiqueta`) con 4 tarjetas KPI, matriz de confusión compacta y tabla estilizada; y (3) **Simulador de Bandeja de Entrada vs. Cuarentena**, con deslizador interactivo $\tau \in [0.10, 0.99]$ para observar en vivo el compromiso entre falsos positivos y falsos negativos.

---

## Resumen de resultados en prueba (`n = 774`)

| Modelo | Semillas | Parámetros | Tiempo (CPU) | PR-AUC | F1 macro | Precisión (spam) | Recall (spam) | AUROC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + Reg. Logística (Línea base) | `42` | 38,325 | 0.11 s | 0.9847 | 0.9729 | 0.9677 | 0.9375 | 0.9967 |
| **GRU propuesta (Embedding + BiGRU + Dropout)** | `42, 123, 2026` | 455,297 | 47.86 ± 17.28 s | **0.9913 ± 0.0034** | **0.9792 ± 0.0059** | 0.9653 ± 0.0155 | **0.9618 ± 0.0060** | **0.9979 ± 0.0009** |
| GRU ablación (sin Dropout) | `42, 123, 2026` | 455,297 | 32.29 ± 4.12 s | 0.9851 ± 0.0016 | 0.9755 ± 0.0033 | 0.9891 ± 0.0108 | 0.9271 ± 0.0180 | 0.9952 ± 0.0013 |

---

## Protocolo de reproducibilidad y prevención de fuga

1. **Semillas fijas:** `SEED = 42` para la partición y línea base; semillas `42, 123, 2026` para el modelo GRU propuesto y la ablación controlada (desviación estándar muestral `ddof=1`).
2. **Cero fuga por duplicados:** los mensajes duplicados se eliminan antes de dividir y se verifica mediante aserciones que `train`, `val` y `test` tienen intersección de texto vacía.
3. **Preprocesamiento aislado:** tanto el vectorizador TF-IDF como el vocabulario neuronal (`2,973` tokens) y el peso de clase (`pos_weight = 7.0423`) se ajustan únicamente sobre `train.csv`.
4. **Uso único de prueba:** `test.csv` nunca participa en el ajuste, la selección de hiperparámetros ni la elección del umbral de decisión; toda evaluación en validación y prueba se realiza bajo `model.eval()` y `torch.no_grad()`.
