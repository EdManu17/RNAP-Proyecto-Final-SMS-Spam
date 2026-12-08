# Guía Final del Equipo y Mapa de Cumplimiento del Proyecto

**Dirigido a:** Eduardo Manuel Padilla Niño, Eliphelet Natanael Olvera Rodriguez y Dante Molina López  
**Unidad de aprendizaje:** Redes Neuronales y Aprendizaje Profundo (VI semestre, Ingeniería en Inteligencia Artificial, UPIIT–IPN)  
**Docente:** Dr. Ricardo Ramos Aguilar  
**Proyecto:** Detección de SMS no deseados mediante una red neuronal recurrente bidireccional GRU con *embeddings* (UCI SMS Spam Collection)  
**Repositorio oficial:** <https://github.com/EdManu17/RNAP-Proyecto-Final-SMS-Spam>  
**Fecha de entrega única:** martes 8 de diciembre de 2026

> **Propósito de esta guía:** resumir en un solo lugar, con lenguaje claro y directo, cómo cumplimos **al 100 %** cada entregable y cada criterio de evaluación de `planteamiento_proyecto.pdf`, unificar las cifras exactas que los tres debemos dominar, explicar cómo correr el código y las demos (consola y web), y coordinar los últimos pasos antes de la exposición.

---

## 1. Mapa punto por punto contra `planteamiento_proyecto.pdf`

### 1.1 Entregables obligatorios de la Sección 8

| # | Entregable requerido (Sección 8) | Estado | Cómo se cumplió | Archivos exactos (GitHub / Paquete `entrega_final_RNAP/`) |
| :-: | :--- | :-: | :--- | :--- |
| **1** | **Programa** (enlace al repositorio o `.zip`, README, dependencias, código, script de descarga, resultados y modelo `< 100 MB`) | ✅ | Repositorio público en GitHub + copia autocontenida con los 8 scripts de `src/`, particiones fijas, métricas, figuras y checkpoint `best_gru_model.pt` de **1.80 MB** (`< 100 MB`). | Raíz: `README.md`, `requirements.txt`, `src/`, `data/`, `results/`<br>Entrega: `entrega_final_RNAP/1_programa_codigo/` (incluye `enlace_repositorio.txt`) |
| **2** | **Artículo LNCS** (PDF + fuentes `.tex`, `.bib`, figuras; ≤ 10 páginas; sin modificar plantilla) | ✅ | Artículo científico en español con `llncs.cls` y `splncs04.bst` intactos, **10 páginas exactas**, 13 referencias verificadas (11 revisadas por pares), 4 figuras (1 TikZ + 3 PDF en escala de grises) y enlace real a GitHub. | Raíz: `reporte/reporte.pdf`, `reporte/reporte.tex`, `reporte/referencias.bib`, `reporte/llncs.cls`, `reporte/splncs04.bst`<br>Entrega: `entrega_final_RNAP/2_articulo_LNCS/` (con `figures/`) |
| **3** | **Presentación** (PDF de diapositivas; 12 min + 5 de preguntas; todos exponen; demo de 1 min) | ✅ | Presentación Beamer 16:9 institucional IPN–UPIIT de **11 diapositivas** (0 errores), cronograma exacto de **12:00 min** (4:00 min por persona), guion oral completo y demo en vivo/video. | Raíz: `anexos/presentacion.pdf`, `anexos/presentacion.tex`, `anexos/guion_presentacion.md`, `anexos/assets/`<br>Entrega: `entrega_final_RNAP/3_presentacion/` |
| **4** | **Bitácora de uso de IA** (Sección 6, campos `a`–`g`) | ✅ | Tabla completa con las 7 columnas obligatorias `(a)`–`(g)` estandarizada con Google Gemini, detallando instrucciones, resultados, verificaciones y cambios aceptados/descartados. | Raíz: `BITACORA_IA.md`<br>Entrega: `entrega_final_RNAP/4_bitacora_IA/BITACORA_IA.md` |
| **5** | **Declaración de contribuciones** (media página con tareas de cada integrante) | ✅ | Documento LaTeX limpio de **media página** (1 hoja con espacio para firmas) detallando responsabilidades concretas de Eduardo, Eliphelet y Dante. | Raíz: `anexos/declaracion_contribuciones.pdf` y `.tex`<br>Entrega: `entrega_final_RNAP/5_declaracion_contribuciones/` |

---

### 1.2 Tabla 4 — Lista de verificación del programa (40 puntos)

| Id | Criterio observable | Pts | Cómo se cumplió en lenguaje sencillo | Archivo(s) exactos |
| :-: | :--- | :-: | :--- | :--- |
| **P1** | El repositorio se instala y ejecuta siguiendo el README en un entorno limpio. | 5 | `README.md` da los comandos paso a paso para Windows y Linux/macOS (`venv` + `pip install -r requirements.txt` + ejecución en orden de los scripts). | `README.md`, `requirements.txt`, `src/download_data.py` |
| **P2** | La partición está en el código y no hay fuga: preprocesamiento ajustado sólo con entrenamiento. | 6 | Se eliminan **415 duplicados** antes de dividir 70/15/15 (`SEED=42`), con aserciones de traslape cero (`overlap = 0`). Tanto el vocabulario neuronal (`2,973` tokens) y `pos_weight` (`7.0423`) como el `TfidfVectorizer` se ajustan **solo con `train.csv`**. | `src/preprocess.py`, `data/splits/split_summary.json`, `src/train_baseline.py`, `src/train_gru.py` |
| **P3** | La línea base está implementada y evaluada con el mismo protocolo que el modelo propuesto. | 4 | `TfidfVectorizer` (1–2 gramas, `min_df=1`, sublineal) + `LogisticRegression` (`C=10.0`, `class_weight="balanced"`, `liblinear`) ajustada en `train.csv`, seleccionada entre 32 candidatos en `val.csv` por PR-AUC y evaluada una vez en `test.csv`. | `src/train_baseline.py`, `results/baseline_metrics.json` |
| **P4** | El modelo propuesto está implementado; se reportan arquitectura, número de parámetros y tiempo de entrenamiento. | 5 | `SMSGRUClassifier` (`Embedding` + `Dropout` + `BiGRU` + `MaskedMeanMaxPool` + `Dropout` + `Linear`) con **455,297 parámetros entrenables** (1.80 MB) y tiempo real en CPU (**47.86 ± 17.28 s/corrida**). | `src/model_gru.py`, `results/gru_architecture.csv`, `results/gru_results.json`, `results/best_gru_model.pt` |
| **P5** | Los hiperparámetros se eligieron con validación; la prueba se usó una sola vez. | 3 | 6 ensayos de hiperparámetros y barrido del umbral $\tau^* \in [0.10, 0.90]$ realizados exclusivamente sobre `val.csv` (con `model.eval()` y `torch.no_grad()`); `test.csv` se evalúa una sola vez al final. | `src/train_gru.py`, `results/gru_results.json` |
| **P6** | Hay al menos una ablación o comparación controlada con conclusión explícita. | 5 | Ablación controlada retirando `Dropout` (`p=0.3` vs. `p=0.0`) bajo las mismas 3 semillas: sin `Dropout`, la pérdida de validación diverge desde la época 4, PR-AUC baja de `0.9913` a `0.9851` y *recall* cae `3.47 pp`. | `src/train_gru.py`, `results/comparison_table.csv`, `results/figures/learning_curves.pdf` |
| **P7** | Las métricas corresponden a la tarea; los resultados principales usan ≥ 3 semillas (media ± DE). | 4 | Ante 87.56 % *ham* y 12.44 % *spam*, usamos **PR-AUC** (principal) y **F1 macro** (secundaria) con **3 semillas fijas (`42, 123, 2026`)** y DE muestral (`ddof=1`). | `src/train_gru.py`, `results/comparison_table.csv`, `results/gru_results.json` |
| **P8** | El modelo propuesto supera a la línea base en la métrica principal, o se demuestra con evidencia por qué no. | 4 | La BiGRU supera a la línea base en PR-AUC (`0.9913 ± 0.0034` vs. `0.9847`, $+0.0067 = 1.98\,\text{DE}$) y en F1 macro (`0.9792 ± 0.0059` vs. `0.9729`); las 3 semillas individuales superaron a TF-IDF. | `results/comparison_table.csv`, `results/figures/model_comparison.pdf` |
| **P9** | Análisis de errores con evidencia (matriz de confusión, ejemplos, residuos o Grad-CAM). | 4 | Matriz de confusión en prueba + extracción y clasificación por causa probable de los **9 errores exactos** (5 FP y 4 FN), más mapa de calor *leave-one-out* en la app web. | `src/evaluate_errors.py`, `results/error_analysis.json`, `results/figures/confusion_matrix_test.pdf`, `src/app_streamlit.py` |

---

### 1.3 Tabla 5 — Lista de verificación del artículo (35 puntos)

| Id | Criterio observable | Pts | Cómo se cumplió en lenguaje sencillo | Ubicación en `reporte/reporte.tex` / `.pdf` |
| :-: | :--- | :-: | :--- | :--- |
| **A1** | Plantilla LNCS sin modificaciones; máximo 10 páginas; figuras y tablas numeradas y citadas. | 3 | Usa `llncs.cls` y `splncs04.bst` intactos; **10 páginas exactas**; 5 tablas y 4 figuras (todas numeradas, citadas y legibles en escala de grises). | Todo `reporte/reporte.pdf` (10 págs.) |
| **A2** | El resumen incluye problema, método, datos, resultado cuantitativo principal y conclusión. | 3 | Resumen de ~234 palabras (dentro del rango 150–250) + 5 palabras clave que cubren todos los elementos solicitados. | Pág. 1 (`\begin{abstract}` y `\keywords`) |
| **A3** | La introducción plantea pregunta o hipótesis verificable, objetivo y contribuciones. | 4 | Define usuarios, tarea formal, justificación neuronal, hipótesis verificable explícita, objetivo y 4 contribuciones numeradas. | Sección 1 (Págs. 1–2) |
| **A4** | Trabajos relacionados: ≥ 5 trabajos revisados por pares, comparados por enfoque, datos y métrica. | 4 | Tabla 1 compara **6 artículos revisados por pares** (Almeida 2011, Delany 2012, Jain 2019, Roy 2020, Ghourabi 2020, Liu 2021) y explicita el hueco de investigación. | Sección 2 y Tabla 1 (Págs. 2–3) |
| **A5** | La metodología permite reimplementar el modelo y la línea base (arquitectura, pérdida, optimizador, hiperparámetros). | 5 | Incluye diagrama de bloques TikZ (Fig. 1), tabla exacta de capas y parámetros (Tabla 2), ecuación de `BCEWithLogitsLoss` ponderada (Ec. 1), `AdamW`, `Dropout`, calibración de $\tau^*$ y especificación completa de TF-IDF + RL. | Sección 3, Fig. 1 y Tabla 2 (Págs. 3–5) |
| **A6** | Se describen datos, partición, medidas contra la fuga y justificación de las métricas. | 5 | Detalla licencia CC BY 4.0, eliminación de 415 duplicados, partición 70/15/15 (Tabla 3), 4 medidas cero fuga, tasas OOV, prueba de sanidad, 6 ensayos de validación, hardware y tiempos. | Sección 4 y Tabla 3 (Págs. 5–6) |
| **A7** | Resultados en tablas o figuras con línea base, ablación y variabilidad entre semillas. | 5 | Tabla 4 (media ± DE, 3 semillas), Fig. 2 (comparativa con barras de error) y Fig. 3 (curvas de aprendizaje de pérdida y PR-AUC). | Sección 5.1, Tabla 4, Figs. 2 y 3 (Págs. 6–7) |
| **A8** | La discusión explica los resultados y errores, y declara limitaciones y amenazas a la validez. | 4 | Matriz de confusión (Fig. 4), auditoría de los 9 errores reales (Tabla 5), 4 limitaciones/amenazas a la validez e implicaciones éticas (asimetría de costos, sesgo OOV y cuarentena revisable). | Secciones 5.2–5.3, Fig. 4 y Tabla 5 (Págs. 7–9) |
| **A9** | Las conclusiones responden a la pregunta y se sostienen en los resultados; trabajo futuro concreto. | 1 | Confirma directamente la hipótesis con cifras exactas y propone 4 pasos concretos (BPE/caracteres, corpus multilingüe temporal, *temperature scaling* e INT8). | Sección 6 (Pág. 9) |
| **A10** | Referencias en estilo LNCS, ≥ 8, todas citadas y verificables. | 1 | **13 referencias reales** en `splncs04.bst` (11 revisadas por pares, 1 dataset UCI y 1 libro), todas citadas en el texto con DOI/URL y enlace real al código en GitHub. | `reporte/referencias.bib` y Referencias (Págs. 9–10) |

---

### 1.4 Tabla 6 — Lista de verificación de la presentación (25 puntos)

| Id | Criterio observable | Pts | Cómo se cubre en la exposición | Diapositiva(s) y archivo |
| :-: | :--- | :-: | :--- | :--- |
| **E1** | Plantea el problema, el usuario y por qué se usan redes neuronales en ≤ 2 minutos. | 3 | Eduardo presenta portada + problema, usuarios (final y operador), tarea formal, hipótesis y por qué BiGRU frente a TF-IDF en **00:00–02:00 exactos**. | Diapositivas 1–2 (`anexos/presentacion.pdf`) |
| **E2** | Describe los datos, la partición y cómo se evitó la fuga de información. | 3 | Embudo visual `5,574 -> -415 duplicados -> 5,159`, tabla 70/15/15 y los 4 candados contra filtración de datos. | Diapositiva 3 |
| **E3** | Explica la arquitectura con un diagrama y la justifica frente a alternativas. | 4 | Diagrama de bloques TikZ de `SMSGRUClassifier`, tabla de 455,297 parámetros y comparación directa contra LSTM y Transformers. | Diapositivas 4–5 |
| **E4** | Presenta resultados en tabla o figura legible, con línea base y variabilidad. | 4 | Tabla principal (media ± DE, 3 semillas), gráfica `model_comparison.pdf` y curvas de ablación `learning_curves.pdf`. | Diapositivas 6–7 |
| **E5** | Muestra análisis de errores y limitaciones. | 3 | Matriz de confusión (`confusion_matrix_test.pdf`), síntesis de los 9 errores, tabla de casos críticos, 4 limitaciones y despliegue ético con cuarentena. | Diapositivas 8–9 |
| **E6** | Demuestra el sistema funcionando (en vivo o en video de un minuto). | 3 | Demo en tiempo real (~1–3 ms/SMS) en consola (`src/demo.py`) y/o app web (`src/app_streamlit.py`), más respaldo opcional en video de 1 min (`entrega_final_RNAP/6_video_demo/`). | Diapositiva 10 + `src/demo.py` + `src/app_streamlit.py` |
| **E7** | Respeta los 12 minutos y todos los integrantes exponen. | 2 | Cronograma repartido equitativamente: **4:00 min Eduardo + 4:00 min Eliphelet + 4:00 min Dante = 12:00 min exactos**. | `anexos/guion_presentacion.md` (Sección 1) |
| **E8** | Cualquier integrante responde preguntas técnicas sobre el código y el modelo. | 3 | Los 3 integrantes repasan las 12 preguntas técnicas con referencias exactas al código en `anexos/guion_presentacion.md`. | `anexos/guion_presentacion.md` (Sección 3) |

---

## 2. Resumen ejecutivo de resultados y cifras clave (los 3 debemos dominar los mismos números)

### 2.1 Datos y prevención de fuga (`data/splits/split_summary.json`)
- **Dataset:** UCI SMS Spam Collection (inglés, licencia **CC BY 4.0**, `5,574` SMS originales).
- **Limpieza:** `0` vacíos, `0` conflictos de etiqueta y **`415` duplicados exactos eliminados** antes de dividir.
- **Total único:** **`5,159` mensajes** (`4,517` *ham* = `87.56 %` | `642` *spam* = `12.44 %`).
- **Partición estratificada fija 70 / 15 / 15 (`SEED = 42`, traslape = `0`):**
  - **Entrenamiento (70 %):** `3,611` (`3,162` ham / `449` spam — `12.43 %`)
  - **Validación (15 %):** `774` (`677` ham / `97` spam — `12.53 %`)
  - **Prueba (15 %):** `774` (`678` ham / `96` spam — `12.40 %`)
- **Vocabulario (ajustado solo en *train*, `min_freq = 2`, `max_len = 80`):** `|V| = 2,973` tokens; tasa OOV de `5.91 %` (train), `9.32 %` (val) y `9.53 %` (test).
- **Peso de clase positiva (solo *train*):** $w_{\text{pos}} = 3{,}162 / 449 = 7.0423$.

### 2.2 Arquitectura BiGRU (`results/gru_architecture.csv`)
- **Parámetros entrenables totales:** **`455,297`** (`0` no entrenables; `1.74 MB` en FP32; **`1.80 MB`** serializados con vocabulario en `results/best_gru_model.pt`).
  - `Embedding(2973, 128, pad=0)`: `380,544` parámetros
  - `GRU(128, 64, 1 capa, bidireccional=True)`: `74,496` parámetros
  - `MaskedMeanMaxPool` + `Dropout(p=0.3)`: `0` parámetros
  - `Linear(256, 1)`: `257` parámetros
- **Prueba de sanidad (lote balanceado `n = 32`, 80 pasos):** pérdida `0.6924 -> 0.000014`, exactitud `1.0`, PR-AUC `1.0`.
- **Umbral calibrado solo en validación (para compensar $w_{\text{pos}} = 7.0423$):** **$\tau^* = 0.88$** (semilla `42`, época `7`).

### 2.3 Tabla comparativa principal en prueba (`n = 774`, 3 semillas: `42, 123, 2026`, `ddof = 1`)

| Modelo | Parámetros | Tiempo (CPU) | PR-AUC (Principal) | F1 macro | Precisión (spam) | Recall (spam) | AUROC |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + Reg. Logística (Línea base) | 38,325 | 0.11 s | 0.9847 | 0.9729 | 0.9677 | 0.9375 | 0.9967 |
| **BiGRU propuesta (`p = 0.3`)** | **455,297** | **47.86 ± 17.28 s** | **0.9913 ± 0.0034** | **0.9792 ± 0.0059** | 0.9653 ± 0.0155 | **0.9618 ± 0.0060** | **0.9979 ± 0.0009** |
| BiGRU ablación (`p = 0.0`, sin Dropout) | 455,297 | 32.29 ± 4.12 s | 0.9851 ± 0.0016 | 0.9755 ± 0.0033 | **0.9891 ± 0.0108** | 0.9271 ± 0.0180 | 0.9952 ± 0.0013 |

- **Ventaja frente a la línea base:** `+0.0067` en PR-AUC (**`1.98 DE`**), `+0.0063` en F1 macro (`> 1 DE`) y **`+2.43 pp` en *recall* de spam** (`96.18 %` vs. `93.75 %`). Las 3 semillas individuales de la BiGRU (`0.9878`, `0.9916`, `0.9946`) superaron a TF-IDF (`0.9847`).
- **Conclusión de la ablación (sin `Dropout`):** retirar `Dropout` provoca divergencia de pérdida en validación desde la época 4, baja PR-AUC en `-0.0063`, baja F1 macro en `-0.0036` y desploma el *recall* en **`-3.47 pp`** (`0.9271`).
- **Transparencia metodológica:** en validación, TF-IDF logró `0.9834` vs. `0.9731 ± 0.0036` de la BiGRU y entrena en `0.11 s`; la BiGRU generalizó mejor en el conjunto intacto de prueba.

### 2.4 Los 9 errores en prueba (`results/error_analysis.json`, semilla `42`, $\tau^* = 0.88$)
- **Matriz de confusión:** `673` TN (`99.3 %` ham), `92` TP (`95.8 %` spam), **`5` FP** (`0.7 %` ham) y **`4` FN** (`4.2 %` spam) $\to$ **9 errores de 774 SMS (`1.16 %`)**.
- **Patrón global:** los errores casi duplican la longitud de los aciertos (`31.78` vs. `16.00` tokens) y tienen mayor tasa OOV (`11.03 %` vs. `9.52 %`).
- **5 Falsos Positivos:** `#755` (`0.998`, 27.8 % OOV, jerga y `!`), `#555` (`0.993`, 23.8 % OOV + `<NUM>`), `#431` (`0.973`, cadena viral de 67 tokens con `<NUM>`), `#659` (`0.949`, lista numerada reenviada, 20 % OOV) y `#377` (`0.907`, caso fronterizo con *text/free/ring*).
- **4 Falsos Negativos:** `#213` (`0.003`, spam conversacional sin URL/teléfono/monto), `#673` (`0.326`, tono personal atípico con `<URL>`), `#450` (`0.686`, palabras concatenadas `minmoremobsEMSPOBox...` bajo $\tau^* = 0.88$) y `#477` (`0.725`, dominio inédito `Cashbin.co.uk` bajo $\tau^* = 0.88$).

---

## 3. Guía rápida de ejecución (reproducción y demos)

Desde la raíz del proyecto (o desde `entrega_final_RNAP/1_programa_codigo/`):

### 3.1 Instalación limpia (una sola vez)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### 3.2 Reproducir todo el experimento desde cero (orden exacto)
```powershell
python src/download_data.py     # 1. Descarga UCI SMS Spam Collection (5,574 SMS)
python src/preprocess.py        # 2. Quita 415 duplicados y crea splits 70/15/15 (SEED=42)
python src/train_baseline.py    # 3. Entrena y evalúa TF-IDF + Reg. Logística (~3 s)
python src/model_gru.py         # 4. Muestra tabla de capas y 455,297 parámetros
python src/train_gru.py         # 5. Sanidad, búsqueda en val, 3 semillas y ablación (~9 min CPU)
python src/evaluate_errors.py   # 6. Genera figuras en escala de grises y error_analysis.json
```

### 3.3 Demostración en consola (rápida, ~1–3 ms/SMS en CPU)
```powershell
# Recomendado para la Diapositiva 10 (ejemplos integrados + modo interactivo en vivo)
python src/demo.py --examples --interactive

# Otros modos útiles:
python src/demo.py -v
python src/demo.py "Hi, are we still meeting at 5pm?" "URGENT! You won £1000. Call 09061701461 now!"
```

### 3.4 Demostración en aplicación web moderna (Streamlit)
```powershell
streamlit run src/app_streamlit.py
```
- **Pestaña 1 — Analizador interactivo y explicabilidad:** permite probar los 24 SMS curados de `data/demo_examples.csv` (independientes de `test.csv`) o texto libre multilínea, ver la barra de probabilidad frente a $\tau^* = 0.88$, el duelo en vivo **BiGRU vs. TF-IDF** y el mapa de calor palabra por palabra (*leave-one-out*).
- **Pestaña 2 — Evaluación por lote (CSV):** evalúa de golpe los 24 ejemplos (`21/24` = `87.5 %` BiGRU, `23/24` = `95.8 %` TF-IDF) o cualquier `.csv` externo con columnas `mensaje,etiqueta`.
- **Pestaña 3 — Simulador de Bandeja vs. Cuarentena:** mueve el deslizador $\tau \in [0.10, 0.99]$ para demostrar en vivo por qué recomendamos **cuarentena revisable** en lugar de borrado automático.

---

## 4. Reparto de la exposición (12:00 min exactos) y últimos pasos presenciales

### 4.1 Cronograma exacto (4:00 min por persona)

| Bloque | Integrante | Franja | Diapositivas | Temas y criterios cubiertos |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **Eduardo Manuel Padilla Niño** | `00:00 – 04:00` (4:00 min) | **1 a 4** | Portada, problema/usuarios/hipótesis/por qué RNN (**E1 cierra ≤ 02:00**), datos + 415 duplicados + 4 candados cero fuga (**E2**), diagrama BiGRU + 455,297 parámetros + justificación vs. LSTM/Transformer (**E3**). |
| **2** | **Eliphelet Natanael Olvera Rodriguez** | `04:00 – 08:00` (4:00 min) | **5 a 8** | Pérdida ponderada + `AdamW` + $\tau^*$ en val + prueba de sanidad + línea base (**E3/E4**), tabla y gráfica de resultados en prueba (**E4**), ablación sin `Dropout` + curvas (**E4**), matriz de confusión y resumen de los 9 errores (**E5**). |
| **3** | **Dante Molina López** | `08:00 – 12:00` (4:00 min) | **9 a 11** | Casos ilustrativos de FP/FN + 4 limitaciones + ética/cuarentena (**E5**), **demostración en vivo de 1 minuto** (`src/demo.py` / `app_streamlit.py`, **E6**), conclusiones confirmando hipótesis y 4 pasos de trabajo futuro (**Cierre**). |

### 4.2 Últimos pasos presenciales antes de entregar y exponer (checklist final)

- [ ] **Firmar la declaración de contribuciones:** imprimir o firmar digitalmente `entrega_final_RNAP/5_declaracion_contribuciones/declaracion_contribuciones.pdf` (media página con los nombres de Eduardo, Eliphelet y Dante) y reemplazar el PDF firmado en `5_declaracion_contribuciones/` (y en `anexos/` si desean guardarlo firmado).
- [ ] **Grabar video de respaldo de 1:00 minuto (Plan B para E6):** grabar la pantalla ejecutando `python src/demo.py --examples --interactive` (o `streamlit run src/app_streamlit.py`) mostrando 1 `HAM`, 1 `SPAM` y 1 mensaje escrito en vivo, y guardar el `.mp4` dentro de `entrega_final_RNAP/6_video_demo/`.
- [ ] **Ensayar con cronómetro (2 veces mínimo):** comprobar que Eduardo entregue la palabra a Eliphelet exactamente en `04:00` (con Diap. 2 terminada antes de `02:00`), Eliphelet a Dante en `08:00`, y Dante cierre en `12:00`.
- [ ] **Repasar las 12 preguntas técnicas de E8:** abrir `anexos/guion_presentacion.md` (Sección 3) y verificar que los tres sepamos responder sobre `BCEWithLogitsLoss`, por qué $\tau^* = 0.88$, cómo evitamos fuga, `pack_padded_sequence`, `MaskedMeanMaxPool`, la ablación sin `Dropout` y los 9 errores.
- [ ] **Verificar el paquete final antes de subirlo a la plataforma:** confirmar que la carpeta `entrega_final_RNAP/` (subcarpetas `1_` a `6_`) esté completa y comprimida en el único archivo `.zip` que pide la Sección 8.
