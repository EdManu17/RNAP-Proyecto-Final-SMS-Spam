# Guion y Estructura de Presentación Oral (12 minutos + 5 minutos de preguntas)

**Unidad de aprendizaje:** Redes Neuronales y Aprendizaje Profundo (VI semestre, Ingeniería en Inteligencia Artificial, UPIIT–IPN)  
**Docente:** Dr. Ricardo Ramos Aguilar  
**Proyecto:** Detección de SMS no deseados mediante una red neuronal recurrente bidireccional GRU con *embeddings*  
**Integrantes:** Eduardo Manuel Padilla Niño, Eliphelet Natanael Olvera Rodriguez y Dante Molina López  
**Duración total:** **12:00 minutos exactos** (11 diapositivas) + **5:00 minutos** de preguntas técnicas (criterios **E1–E8**, Tabla 6).

---

## 1. Mapa de cronometraje y reparto equitativo (Criterio E7)

Cada integrante expone exactamente **4:00 minutos (240 s)** y participa en un bloque técnico coherente:

| Diap. | Título | Criterio | Responsable | Inicio – Fin | Duración |
| :---: | :--- | :---: | :--- | :---: | :---: |
| 1 | Portada y objetivo del proyecto | E1 / E7 | **Eduardo Manuel Padilla Niño** | 00:00 – 00:25 | 0:25 |
| 2 | Problema, usuarios, hipótesis y por qué redes neuronales | **E1 (≤ 2 min)** | **Eduardo Manuel Padilla Niño** | 00:25 – 02:00 | 1:35 |
| 3 | Datos, deduplicación estricta y protocolo cero fuga | **E2** | **Eduardo Manuel Padilla Niño** | 02:00 – 03:10 | 1:10 |
| 4 | Arquitectura propuesta: diagrama BiGRU y justificación | **E3** | **Eduardo Manuel Padilla Niño** | 03:10 – 04:00 | 0:50 |
| 5 | Entrenamiento, línea base y protocolo multiesemilla | **E3 / E4** | **Eliphelet Natanael Olvera Rodriguez** | 04:00 – 05:00 | 1:00 |
| 6 | Resultados principales en prueba (`n = 774`) | **E4** | **Eliphelet Natanael Olvera Rodriguez** | 05:00 – 06:15 | 1:15 |
| 7 | Estudio de ablación (*Dropout*) y curvas de aprendizaje | **E4** | **Eliphelet Natanael Olvera Rodriguez** | 06:15 – 07:10 | 0:55 |
| 8 | Análisis de los 9 errores en prueba (matriz de confusión) | **E5** | **Eliphelet Natanael Olvera Rodriguez** | 07:10 – 08:00 | 0:50 |
| 9 | Causas de error, limitaciones, validez e implicaciones éticas | **E5** | **Dante Molina López** | 08:00 – 09:30 | 1:30 |
| 10 | Demostración del sistema en vivo / video (`src/demo.py`) | **E6 (1 min)** | **Dante Molina López** | 09:30 – 10:45 | 1:15 |
| 11 | Conclusiones, verificación de hipótesis y trabajo futuro | Cierre | **Dante Molina López** | 10:45 – 12:00 | 1:15 |

> **Totales verificados:** Eduardo = **4:00 min** | Eliphelet = **4:00 min** | Dante = **4:00 min** | **Total = 12:00 min exactos**.  
> **Control del criterio E1:** las diapositivas 1 y 2 cierran exactamente en el minuto **02:00** ($\le 2$ min).

---

## 2. Guion diapositiva por diapositiva

### Bloque 1 — Eduardo Manuel Padilla Niño (00:00 – 04:00 | 4:00 min)

#### Diapositiva 1 — Portada y contexto (00:00 – 00:25 | 0:25)
- **Contenido visual:** Título del artículo, logotipo/datos de UPIIT–IPN, nombre de la materia, docente, los 3 integrantes, fecha (8 de diciembre de 2026) y cifra gancho en recuadro: *PR-AUC = 0.9913 ± 0.0034 en CPU (< 1 min de entrenamiento)*.
- **Guion oral:**
  > "Buenos días. Somos Eduardo Padilla, Eliphelet Olvera y Dante Molina. Presentamos nuestro proyecto final de Redes Neuronales y Aprendizaje Profundo: detección de SMS no deseados mediante una red neuronal recurrente bidireccional GRU con *embeddings*, evaluada bajo un protocolo reproducible sin fuga de datos."

#### Diapositiva 2 — Problema, usuario, hipótesis y por qué redes neuronales (00:25 – 02:00 | 1:35) **[Criterio E1]**
- **Contenido visual:**
  - **Usuarios beneficiados:** (1) Usuario final (protección ante *smishing* y preservación de códigos 2FA/alertas bancarias) y (2) Operador o plataforma móvil (decisión automática entre bandeja principal o cuarentena).
  - **Tarea formal:** Clasificación binaria secuencial $x = (w_1, \dots, w_T) \to \hat{p} = P(y=1\mid x) \in [0,1] \to \hat{y} \in \{0:\text{ham},\, 1:\text{spam}\}$.
  - **Hipótesis verificable:** Sobre UCI SMS Spam Collection deduplicado (70/15/15 sin fuga), una BiGRU con *embeddings* desde cero, *Dropout* y pérdida ponderada supera a TF-IDF + Regresión Logística en PR-AUC y F1 macro por encima de la variabilidad entre semillas.
  - **Justificación de redes neuronales:** Bolsa de palabras (TF-IDF) ignora el orden contextual en textos cortos con jerga y abreviaturas; una RNN bidireccional con *embeddings* densos aprende representaciones y dependencias secuenciales no lineales.
- **Guion oral:**
  > "Aunque usamos mensajería instantánea, el SMS sigue siendo crítico para códigos bancarios 2FA y citas médicas, lo que lo hace blanco de *smishing*. Nuestro sistema apoya a dos usuarios: al usuario final y al operador que decide qué SMS entra a la bandeja principal o pasa a cuarentena. Formalmente es clasificación binaria desbalanceada de secuencias de texto. Nuestra hipótesis es verificable: en el corpus UCI deduplicado sin fuga, una BiGRU regularizada supera a una línea base TF-IDF + Regresión Logística en PR-AUC y F1 macro más allá de la variabilidad entre semillas. ¿Por qué redes neuronales? Porque TF-IDF trata palabras como frecuencias aisladas y pierde orden e intención en SMS cortos llenos de jerga; los *embeddings* densos y las compuertas recurrentes sí capturan contexto secuencial bidireccional."
- **Marca de control:** Al cerrar esta diapositiva el cronómetro debe marcar **02:00 o menos**.

#### Diapositiva 3 — Datos, partición y medidas contra fuga de información (02:00 – 03:10 | 1:10) **[Criterio E2]**
- **Contenido visual:**
  - Fuente: **UCI SMS Spam Collection** (licencia **CC BY 4.0**, 5,574 mensajes originales en inglés).
  - Embudo de limpieza: `5,574 originales` $\to$ **415 duplicados exactos eliminados** $\to$ `5,159 mensajes únicos` (87.56% *ham*, 12.44% *spam*; 0 vacíos, 0 conflictos de etiqueta).
  - Tabla compacta de partición estratificada fija **70/15/15** (`SEED=42`):
    - Entrenamiento: 3,611 (3,162 ham / 449 spam, 12.43%)
    - Validación: 774 (677 ham / 97 spam, 12.53%)
    - Prueba: 774 (678 ham / 96 spam, 12.40%)
  - Sello visual **"Cero Fuga (4 candados)"**: (1) Deduplicación previa + aserciones de intersección `0`; (2) Vocabulario neuronal (`min_freq=2`, $|V|=2{,}973$) y $w_{\text{pos}}=7.0423$ ajustados solo en *train*; (3) TF-IDF dentro de `Pipeline` solo en *train*; (4) *Test* usado una sola vez al final.
  - Nota de métrica: con 87.56% *ham*, exactitud y AUROC son optimistas $\to$ **PR-AUC** (primaria) y **F1 macro** (secundaria).
- **Guion oral:**
  > "Usamos UCI SMS Spam Collection bajo licencia CC BY 4.0. Un hallazgo clave al revisar literatura previa es que muchos trabajos usan los 5,574 mensajes crudos sin quitar 415 duplicados, provocando fuga de información entre particiones. En `preprocess.py` eliminamos duplicados antes de dividir y fijamos una partición estratificada 70/15/15 con semilla 42, verificando mediante aserciones traslape cero. Además, el vocabulario de 2,973 tokens, el vectorizador TF-IDF y el peso de clase se ajustan estrictamente en entrenamiento, y el conjunto de prueba de 774 SMS se toca una sola vez al final. Dado el desbalance del 12.4% de spam, priorizamos PR-AUC y F1 macro en lugar de exactitud."

#### Diapositiva 4 — Arquitectura propuesta: diagrama BiGRU y justificación (03:10 – 04:00 | 0:50) **[Criterio E3]**
- **Contenido visual:**
  - **Diagrama de bloques** (reutilizar el diagrama TikZ de la Fig. 1 de `reporte/reporte.tex` exportado con alto contraste):
    `SMS crudo` $\to$ `Tokenizador determinista (<URL>, <EMAIL>, <MONEY>, <PHONE>, <NUM>)` $\to$ `Embedding(2973, 128)` $\to$ `Dropout(0.3)` $\to$ `BiGRU(1 capa, H=64×2)` $\to$ `Masked Mean+Max Pool (256)` $\to$ `Dropout(0.3)` $\to$ `Linear(256→1)`.
  - Mini-tabla de parámetros: **Embedding: 380,544** | **BiGRU: 74,496** | **Linear: 257** | **Total: 455,297 parámetros (1.80 MB)**.
  - **Justificación frente a alternativas:**
    - vs. **LSTM**: 2 compuertas en vez de 3 ($\sim 25\%$ menos parámetros recurrentes, menor riesgo de sobreajuste con $N_{\text{train}}=3{,}611$).
    - vs. **Transformer**: evita sobreparametrización y alto costo en memoria; entrena en $<1$ min en CPU.
    - **Bidireccionalidad + `pack_padded_sequence` + `MaskedMeanMaxPool`**: captura ganchos iniciales y teléfonos/URLs finales sin contaminar estados ocultos con `<PAD>`.
- **Guion oral:**
  > "La arquitectura `SMSGRUClassifier` normaliza entidades de alta cardinalidad fila por fila —enlaces, teléfonos, montos— sin estadísticas globales, pasa los tokens por un *Embedding* de 128 dimensiones, *Dropout* de 0.3 y una BiGRU de una capa con 64 unidades por dirección. Elegimos BiGRU frente a LSTM porque tiene ~25% menos parámetros recurrentes y frente a Transformers porque con 3,611 SMS de entrenamiento un Transformer sobreparametriza y exige mucho más cómputo; nuestra red tiene solo 455,297 parámetros y pesa 1.80 MB. Usamos `pack_padded_sequence` para ignorar relleno y concatenamos *mean* y *max pooling* enmascarados para unir contexto global con las señales más fuertes de spam. Cedo la palabra a Eliphelet."

---

### Bloque 2 — Eliphelet Natanael Olvera Rodriguez (04:00 – 08:00 | 4:00 min)

#### Diapositiva 5 — Protocolo de entrenamiento, línea base y control experimental (04:00 – 05:00 | 1:00) **[Criterios E3 / E4]**
- **Contenido visual:**
  - **Función de pérdida y optimización:** `BCEWithLogitsLoss(pos_weight=7.0423)` sobre logits crudos (sin sigmoide previa), `AdamW` ($\eta = 2\times 10^{-3}$, `weight_decay=1e-4`), recorte de gradiente (`max_norm=1.0`), `ReduceLROnPlateau` y parada temprana (paciencia 5).
  - **Calibración de umbral:** $\tau^* \in [0.10, 0.90]$ optimizado **solo en validación** por F1 macro para compensar el sesgo probabilístico de `pos_weight`.
  - **Prueba de sanidad (Revisión 3):** sobreajuste verificado en lote balanceado ($n=32$, 80 pasos): pérdida $0.6924 \to 1.4\times 10^{-5}$, PR-AUC $= 1.0$.
  - **Línea base (mismo protocolo):** `TfidfVectorizer` (bigramas `(1,2)`, `min_df=1`, sublineal) + `LogisticRegression` ($C=10$, `class_weight="balanced"`, 38,325 parám., 0.11 s), elegido entre 32 candidatos en validación.
  - **Diseño multiesemilla:** 6 ensayos de hiperparámetros en validación $\to$ corrida final con **3 semillas (`42, 123, 2026`)** reportando media $\pm$ DE muestral ($\text{ddof}=1$) en CPU Intel de 8 hilos.
- **Guion oral:**
  > "Gracias Eduardo. Entrenamos la BiGRU pasando logits crudos a `BCEWithLogitsLoss` con peso positivo 7.04 para compensar el desbalance, optimizador AdamW, recorte de gradiente y parada temprana. Como `pos_weight` desplaza las probabilidades hacia arriba, calibramos el umbral $\tau^*$ exclusivamente en validación maximizando F1 macro. Antes de experimentar validamos que el modelo sobreajusta un lote de 32 SMS hasta pérdida $10^{-5}$. Para una comparación justa, la línea base TF-IDF con Regresión Logística también se ajustó en validación sobre 32 configuraciones, eligiendo bigramas y $C=10$. Finalmente evaluamos la BiGRU y una ablación sin *Dropout* en tres semillas: 42, 123 y 2026."

#### Diapositiva 6 — Resultados principales en prueba (`n = 774`) (05:00 – 06:15 | 1:15) **[Criterio E4]**
- **Contenido visual:**
  - **Figura principal:** `results/figures/model_comparison.pdf` (gráfica de barras con barras de error $\pm 1\,\text{DE}$).
  - **Tabla comparativa legible (prueba, `n = 774`):**

| Modelo | Parámetros | Tiempo (CPU) | **PR-AUC** | **F1 macro** | Precisión | Recall | AUROC |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + Reg. Logística | 38,325 | 0.11 s | 0.9847 | 0.9729 | 0.9677 | 0.9375 | 0.9967 |
| **BiGRU ($p=0.3$, propuesta)** | **455,297** | **47.9 ± 17.3 s** | **0.9913 ± 0.0034** | **0.9792 ± 0.0059** | 0.9653 ± 0.0155 | **0.9618 ± 0.0060** | **0.9979 ± 0.0009** |
| BiGRU ($p=0.0$, ablación) | 455,297 | 32.3 ± 4.1 s | 0.9851 ± 0.0016 | 0.9755 ± 0.0033 | **0.9891 ± 0.0108** | 0.9271 ± 0.0180 | 0.9952 ± 0.0013 |

  - **Tres hallazgos destacados:**
    1. BiGRU supera a la línea base en PR-AUC ($\Delta = +0.0067$, equivalente a **$1.98\,\text{DE}$**) y F1 macro ($\Delta = +0.0063$, $>1\,\text{DE}$).
    2. Las 3 semillas individuales (`0.9878`, `0.9916`, `0.9946`) superaron a TF-IDF (`0.9847`).
    3. Mayor ganancia en **recall de spam (+2.43 pp)** manteniendo precisión comparable; transparencia: en validación TF-IDF fue ligeramente superior (`0.9834` vs `0.9731`), mostrando que es un competidor muy rápido y fuerte.
- **Guion oral:**
  > "En la evaluación única sobre prueba, la BiGRU propuesta supera a la línea base tanto en PR-AUC —0.9913 ± 0.0034 frente a 0.9847, una mejora de 1.98 desviaciones estándar— como en F1 macro —0.9792 frente a 0.9729. De hecho, las tres semillas individuales superaron a TF-IDF. La principal ventaja práctica está en el *recall* de spam, que sube 2.43 puntos porcentuales hasta 96.18% sin sacrificar precisión. Con rigor científico señalamos también que en validación TF-IDF estuvo ligeramente arriba y entrena en solo 0.11 segundos frente a 48 segundos de la BiGRU, por lo que TF-IDF sigue siendo una excelente alternativa cuando la restricción principal es velocidad de entrenamiento."

#### Diapositiva 7 — Estudio de ablación (*Dropout*) y curvas de aprendizaje (06:15 – 07:10 | 0:55) **[Criterio E4]**
- **Contenido visual:**
  - **Figura:** `results/figures/learning_curves.pdf` (panel izquierdo: pérdida `BCEWithLogitsLoss`; panel derecho: PR-AUC en validación, media ± DE de 3 semillas).
  - **Comparación directa ($p=0.3$ vs. $p=0.0$):**
    - Sin *Dropout*, la pérdida de validación diverge desde la época 4 (brecha *train–val* sube de `0.2405` a `0.2529`).
    - Retirar *Dropout* cae **PR-AUC en $-0.0063$**, **F1 macro en $-0.0036$** y **recall en $-3.47$ pp** (duplica falsos negativos aunque sube precisión a `0.9891`).
  - **Conclusión explícita de la ablación:** *Dropout* controla la memorización de los 449 SMS spam de entrenamiento y preserva la generalización sobre patrones nuevos.
- **Guion oral:**
  > "Para verificar el aporte de la regularización realizamos una ablación controlada retirando *Dropout* bajo las mismas tres semillas. En las curvas de aprendizaje se observa claramente cómo sin *Dropout* la pérdida de validación diverge desde la época 4 y dispara la parada temprana prematuramente. En prueba, eliminar *Dropout* reduce el PR-AUC en 0.0063 y desploma el *recall* en 3.47 puntos porcentuales: el modelo memoriza los 449 spam de entrenamiento y se vuelve demasiado conservador ante spam nuevo. Con esto concluimos que *Dropout* es indispensable en este régimen de datos."

#### Diapositiva 8 — Análisis cuantitativo de los 9 errores en prueba (07:10 – 08:00 | 0:50) **[Criterio E5]**
- **Contenido visual:**
  - **Figura:** `results/figures/confusion_matrix_test.pdf` (mejor *checkpoint* elegido en validación: semilla `42`, época 7, $\tau^*=0.88$).
    - **673 TN** (99.3% ham), **92 TP** (95.8% spam), **5 FP** (0.7% ham), **4 FN** (4.2% spam) $\to$ **solo 9 errores en 774 SMS (1.16%)**.
  - **Patrón estructural de los errores:**
    - Longitud media casi el doble: **31.78 tokens** en errores vs. **16.00 tokens** en aciertos.
    - Mayor tasa fuera de vocabulario (OOV): **11.03%** en errores vs. **9.52%** en aciertos.
  - **Resumen rápido de los 9 casos:**
    - *5 Falsos Positivos:* cadenas virales/listas numeradas (`#431`, `#659`), jerga con 24–28% OOV (`#755`, `#555`) y caso fronterizo (`#377`, $\hat{p}=0.907$ con *text/free/ring*).
    - *4 Falsos Negativos:* spam conversacional sin URL/teléfono (`#213`, $\hat{p}=0.003$), tono personal con enlace (`#673`), concatenación sin espacios (`#450`, $\hat{p}=0.686$) y dominio inédito (`#477`, $\hat{p}=0.725$).
- **Guion oral:**
  > "Al auditar el mejor *checkpoint* seleccionado en validación —semilla 42, umbral 0.88— la matriz de confusión sobre prueba muestra 673 verdaderos negativos, 92 verdaderos positivos y apenas 9 errores en 774 mensajes: 5 falsos positivos y 4 falsos negativos, es decir, 1.16% de error. Un hallazgo importante es que los mensajes erróneos casi duplican la longitud promedio de los aciertos —31.8 frente a 16 tokens— y concentran mayor tasa de palabras fuera de vocabulario. En los 5 falsos positivos dominan cadenas reenviadas con números y jerga informal; en los 4 falsos negativos aparecen spam conversacional sin entidades y palabras concatenadas. Dante profundizará en estas causas, limitaciones y la demo en vivo."

---

### Bloque 3 — Dante Molina López (08:00 – 12:00 | 4:00 min)

#### Diapositiva 9 — Causas de error, limitaciones, amenazas a la validez y ética (08:00 – 09:30 | 1:30) **[Criterio E5]**
- **Contenido visual:**
  - **Inspección de 3 casos ilustrativos (Tabla 5 del artículo):**
    - FP `#755` ($\hat{p}=0.998$, OOV 27.8%): `"CERI U REBEL! SWEET DREAMZ..."` $\to$ jerga OOV + signos `!`.
    - FN `#213` ($\hat{p}=0.003$, OOV 0%): `"Xmas & New Years Eve tickets..."` $\to$ tono conversacional sin URL, teléfono ni precio.
    - FN `#450` y `#477` ($\hat{p}=0.686$ y $0.725$): superan $0.50$, pero quedan bajo $\tau^*=0.88$ (palabras concatenadas `minmoremobsEMSPOBox...` y dominio inédito).
  - **4 Limitaciones y amenazas a la validez:**
    1. *Deriva temporal e idiomática:* corpus de 2011 solo en inglés (no cubre *smishing* moderno ni español).
    2. *Cobertura léxica finita:* $|V|=2{,}973$ desde cero sobre 449 spam (OOV 9.53% en prueba).
    3. *Sin marcas de tiempo ni remitente:* impidió partición temporal/por emisor (mitigada con deduplicación estricta).
    4. *Asimetría de corridas:* `liblinear` determinista (1 corrida) frente a 3 semillas de la BiGRU.
  - **Ética y despliegue responsable (R8):** Licencia CC BY 4.0; **asimetría de costos** (un FP bloquea un código bancario 2FA; un FN expone a fraude); riesgo de sesgo dialectal ante alto OOV $\to$ **siempre usar cuarentena revisable y umbral $\tau$ configurable, nunca borrado automático**.
- **Guion oral:**
  > "Gracias Eliphelet. Si miramos ejemplos concretos, el falso positivo 755 tiene casi 28% de palabras fuera de vocabulario y muchas exclamaciones, lo que confunde a la red. En el otro extremo, el falso negativo 213 anuncia boletos en tono completamente coloquial sin URL ni teléfono, casi indistinguible de un mensaje real sin conocer al remitente; y los casos 450 y 477 recibieron probabilidades altas —0.69 y 0.72— pero quedaron debajo del umbral 0.88. Reconocemos cuatro limitaciones clave: el corpus es de 2011 y solo en inglés, el vocabulario aprendido desde cero deja 9.5% de OOV, no hay metadatos de tiempo ni remitente, y la línea base es determinista. Desde la ética, existe una fuerte asimetría de costos: bloquear un código 2FA por falso positivo es tan riesgoso como dejar pasar fraude; además, la jerga dialectal genera más OOV. Por eso el filtro debe operar como carpeta de cuarentena revisable con umbral ajustable, nunca eliminando SMS automáticamente."

#### Diapositiva 10 — Demostración del sistema en funcionamiento (09:30 – 10:45 | 1:15) **[Criterio E6: 1 min de demo]**
- **Contenido visual:**
  - Diapositiva limpia de soporte con el comando visible en grande:
    ```bash
    python src/demo.py --examples --interactive
    ```
  - Recuadro lateral con los datos del checkpoint que se carga en vivo: `results/best_gru_model.pt` (1.80 MB, semilla `42`, época 7, $|V|=2{,}973$, umbral calibrado $\tau^*=0.88$, inferencia CPU en ~1–3 ms).
  - **Plan B (respaldo):** video grabado de **1:00 minuto exacto** incrustado/listo en pantalla en caso de imprevisto técnico.
- **Protocolo exacto para el minuto de demo (09:40 – 10:40):**
  1. *(0:00 – 0:15)* Abrir terminal ya posicionada en la raíz del proyecto y ejecutar `python src/demo.py --examples --interactive` (o reproducir el video). Señalar en el encabezado el peso del modelo (1.79 MB), 455,297 parámetros y el umbral calibrado $\tau^*=0.88$.
  2. *(0:15 – 0:30)* Mostrar rápidamente dos ejemplos integrados: un `HAM` con número/cita (`prob = 0.0036 → HAM`) y un `SPAM` con premio y teléfono (`prob = 1.0000 → SPAM`, mostrando entidades `<MONEY>, <PHONE>`).
  3. *(0:30 – 0:55)* Escribir **un mensaje nuevo en vivo** (por ejemplo, sugerido por el profesor o preparado en el momento: `"URGENT: Your bank card is locked. Verify now at www.secure-check.com or call 0800123456"` y/o `"Hi, can you send me the notes from today's neural networks class?"`) y mostrar la probabilidad, la barra con el umbral `0.88`, la clasificación instantánea (`~1–3 ms`) y las entidades detectadas.
  4. *(0:55 – 1:00)* Escribir `salir` y regresar a la diapositiva final.
- **Guion oral:**
  > "Ahora demostraremos el sistema funcionando en tiempo real con `src/demo.py`, cargando el *checkpoint* guardado de 1.8 megabytes y su vocabulario entrenado solo con *train*. [Ejecuta comando]. Como ven, clasifica en 1 a 3 milisegundos en CPU: un recordatorio legítimo con horario obtiene 0.36% de probabilidad y se clasifica como HAM, mientras que un mensaje con premio y teléfono detecta las entidades `<MONEY>` y `<PHONE>` con 100% de probabilidad y marca SPAM frente al umbral calibrado de 0.88. Ahora probamos un SMS nuevo escrito en tiempo real... [teclea y comenta salida]. Funciona de forma determinista y sin depender de GPU."

#### Diapositiva 11 — Conclusiones y trabajo futuro (10:45 – 12:00 | 1:15)
- **Contenido visual:**
  - **Respuesta directa a la hipótesis:** **Confirmada** — BiGRU ($p=0.3$) supera a TF-IDF + Regresión Logística en PR-AUC (`0.9913 ± 0.0034` vs `0.9847`, $+1.98\,\text{DE}$), F1 macro (`0.9792` vs `0.9729`) y recall de spam (`+2.43 pp`).
  - **Síntesis de 3 aprendizajes:** (1) Deduplicación previa evita fuga oculta; (2) *Dropout* previene sobreajuste y sostiene el recall (`+3.47 pp` vs ablación); (3) Calibrar $\tau^*$ en validación corrige el sesgo de `pos_weight`.
  - **4 pasos concretos de trabajo futuro:**
    1. Subpalabras (**BPE**) o *embeddings* de caracteres para abatir el 9.53% de OOV y resistir palabras concatenadas.
    2. Corpus multilingües actuales (incluyendo español) con **partición temporal** para evaluar deriva de *smishing*.
    3. Calibración probabilística (**temperature scaling**) acoplada a matrices de costo asimétricas.
    4. Cuantización **INT8** para despliegue móvil de mínima huella.
  - Pie de diapositiva: Enlace al repositorio reproducible (`README.md`, `requirements.txt`, `src/`, `results/best_gru_model.pt`).
- **Guion oral:**
  > "En conclusión, nuestra hipótesis se confirma con evidencia reproducible: en el corpus UCI deduplicado sin fuga, la BiGRU regularizada supera consistentemente a TF-IDF + Regresión Logística en PR-AUC, F1 macro y recuperación de spam, entrenando en menos de un minuto en CPU. La ablación demostró el papel crítico de *Dropout* y el análisis de los 9 errores señaló causas muy concretas como palabras fuera de vocabulario y texto concatenado. Como trabajo futuro concreto proponemos cuatro acciones: tokenización por subpalabras BPE para reducir OOV, validación temporal sobre corpus multilingües modernos, calibración probabilística con *temperature scaling* y cuantización INT8 para dispositivos móviles. Todo el código, las semillas y el modelo están documentados para reproducirse desde cero. Muchas gracias; quedamos atentos a sus preguntas."

---

## 3. Guía rápida de preguntas técnicas frecuentes (Preparación para Criterio E8)

> **Regla del criterio E8 (Tabla 6):** *Cualquier integrante responde preguntas técnicas sobre el código y el modelo.* Todos los integrantes deben repasar estas 12 preguntas antes de la exposición.

| # | Pregunta técnica probable del docente | Respuesta precisa y concreta (con referencia al código) |
| :-: | :--- | :--- |
| 1 | **¿Por qué usaron `BCEWithLogitsLoss` sin `sigmoid` en el `forward()`?** | En `src/model_gru.py` (`SMSGRUClassifier.forward`), `nn.Linear(256, 1)` devuelve logits crudos $z_i$. `BCEWithLogitsLoss` combina sigmoide + entropía cruzada binaria internamente usando el truco *log-sum-exp*, evitando inestabilidad numérica y desvanecimiento de gradientes. `torch.sigmoid` solo se aplica en inferencia/evaluación (`evaluate_loader`, `demo.py`). |
| 2 | **¿Cómo evitaron exactamente la fuga de información en el código?** | En 4 puntos: (1) `src/preprocess.py` normaliza espacios/minúsculas solo como clave para eliminar 415 duplicados **antes** de dividir 70/15/15 y verifica intersección vacía con `assert`; (2) `src/train_gru.py` repite aserciones de traslape cero y llama `Vocabulary.fit_on_train(train_texts)` solo sobre `train.csv`; (3) `pos_weight = 3162/449` se calcula solo en `train`; (4) `src/train_baseline.py` mete `TfidfVectorizer` en un `Pipeline` ajustado solo en `train`. `test.csv` nunca entra en selección de hiperparámetros ni de umbral. |
| 3 | **¿Por qué el umbral calibrado es $\tau^* = 0.88$ y no $0.50$?** | Porque usamos `pos_weight = 7.0423` en `BCEWithLogitsLoss`, lo cual multiplica la penalización de falsos negativos por ~7x y empuja las probabilidades predichas hacia arriba (calibración sesgada hacia 1). En `select_best_threshold()` (`src/train_gru.py`), barremos $[0.10, 0.90]$ en pasos de $0.01$ **solo sobre validación** maximizando F1 macro; el óptimo compensó ese desplazamiento en $\tau^*=0.88$. |
| 4 | **¿Para qué sirve `pack_padded_sequence` y qué pasaría si no lo usaran?** | Como los SMS tienen longitud variable (hasta $L_{\max}=80$), `collate_batch` rellena lotes con `<PAD>` (índice 0). Si pasáramos el tensor relleno directo a la GRU, la dirección *backward* leería muchos `<PAD>` antes del texto real y corrompería los estados ocultos. `pack_padded_sequence(..., enforce_sorted=False)` hace que la GRU procese únicamente los tokens válidos de cada mensaje. |
| 5 | **¿Por qué concatenaron *Masked Mean Pooling* y *Masked Max Pooling* en vez de usar solo el último estado oculto?** | El último estado oculto tiende a diluir palabras clave que aparecieron en medio del SMS. `MaskedMeanMaxPool` (`src/model_gru.py`) enmascara las posiciones de `<PAD>` (sumando sobre la máscara para el promedio y llenando con `-1e9` antes de `max`) y concatena ambos vectores ($\mathbb{R}^{128} \oplus \mathbb{R}^{128} = \mathbb{R}^{256}$), combinando el tono global del mensaje con los disparos locales más fuertes de spam (`<URL>`, `win`, `<PHONE>`). |
| 6 | **¿Por qué eligieron BiGRU frente a LSTM o un Transformer (p. ej. DistilBERT)?** | Una celda GRU tiene 2 compuertas (*reset* y *update*) frente a 3 de la LSTM (sin estado de celda separado), reduciendo ~25% los parámetros recurrentes y ayudando a no sobreajustar con 3,611 ejemplos. Un Transformer preentrenado pesa >250 MB (rebasaría el límite de 100 MB del entregable y el presupuesto de CPU) y no era necesario para validar nuestra hipótesis frente a TF-IDF; nuestra BiGRU tiene 455,297 parámetros (1.80 MB) y entrena en ~48 s en CPU. |
| 7 | **¿Por qué la línea base TF-IDF obtuvo mayor PR-AUC en validación (`0.9834`) que la BiGRU (`0.9731`), pero perdió en prueba (`0.9847` vs `0.9913`)?** | En validación realizamos búsqueda en malla sobre 32 configuraciones de TF-IDF (eligiendo el máximo puntual en `val`), mientras que en la BiGRU solo evaluamos 6 ensayos y además promediamos 3 semillas. Al evaluar en el conjunto intacto de prueba (`n=774`), las 3 semillas de la BiGRU (`0.9878`, `0.9916`, `0.9946`) generalizaron mejor gracias a las representaciones densas y a la normalización de entidades, superando a TF-IDF por $+0.0067$ ($1.98\,\text{DE}$). |
| 8 | **¿Cómo verificaron que no cometieron errores clásicos de PyTorch (Revisión 3)?** | (1) `run_overfit_sanity_check()` verifica que el modelo sobreajusta un lote balanceado de 32 SMS (`loss: 0.6924 → 1.4e-5`, `PR-AUC=1.0`); (2) toda evaluación en validación, prueba y `demo.py` usa `model.eval()` y `@torch.no_grad()` desactivando Dropout y gradientes; (3) no aplicamos aumento de datos en validación; (4) `clip_grad_norm_(..., 1.0)` evita explosión de gradientes en la RNN; (5) se verifica recarga exacta de `best_gru_model.pt` en `evaluate_errors.py`. |
| 9 | **¿Qué demostró exactamente la ablación sin *Dropout* y por qué subió la precisión a `0.9891`?** | Al fijar `dropout=0.0` bajo las mismas 3 semillas, el modelo memorizó más rápido los 449 SMS spam de entrenamiento: la pérdida de validación divergió desde la época 4 y el clasificador se volvió excesivamente estricto (solo marcaba como spam mensajes casi idénticos a los memorizados). Eso elevó ligeramente la precisión (`0.9891`), pero desplomó el *recall* de `0.9618` a `0.9271` ($-3.47$ pp) y bajó PR-AUC de `0.9913` a `0.9851`. |
| 10 | **¿Por qué calcularon la desviación estándar con `ddof=1` y qué significa una mejora de `1.98 DE`?** | Con 3 semillas (`42, 123, 2026`), `ddof=1` calcula la desviación estándar muestral insesgada (más conservadora que `ddof=0`). Que la diferencia entre BiGRU y TF-IDF en PR-AUC (`+0.0067`) equivalga a $1.98\,\text{DE}$ (y que las 3 corridas individuales superen a la línea base) indica que la ventaja no es ruido aleatorio de inicialización. |
| 11 | **¿Por qué el tokenizador normaliza `<URL>`, `<PHONE>`, `<MONEY>` y no cuenta como fuga?** | En `tokenize_sms()` (`src/train_gru.py`), las expresiones regulares son reglas deterministas aplicadas fila por fila sin leer ninguna estadística del corpus (sin frecuencias ni umbrales aprendidos). Su propósito es agrupar entidades únicas (cada teléfono o URL distinta sería OOV) en tokens informativos antes de construir el vocabulario solo con `train.csv`. |
| 12 | **Si tuvieran una semana más, ¿cómo corregirían los 9 errores encontrados en prueba?** | Dos acciones directas: (1) sustituir la tokenización por palabra (`min_freq=2`, OOV 9.53%) por subpalabras (**BPE**) o CNN de caracteres para resolver jerga como `dreamz` (FP `#755`) y concatenaciones como `minmoremobsEMSPOBox` (FN `#450`); y (2) aplicar **temperature scaling** en validación para obtener probabilidades calibradas que permitan elegir un umbral basado en costos reales (penalizando más bloquear un 2FA que enviar a cuarentena). |

---

## 4. Lista rápida de ensayo previo a la exposición

- [ ] Ensayar al menos 2 veces con cronómetro real comprobando las transiciones exactas en **02:00** (fin E1), **04:00** (cambio Eduardo $\to$ Eliphelet), **08:00** (cambio Eliphelet $\to$ Dante) y **12:00** (cierre total).
- [x] Exportar las diapositivas en formato **PDF** para el entregable de la Sección 8 (`anexos/presentacion.pdf`, 11 diapositivas en Beamer 16:9 con las figuras vectoriales `results/figures/model_comparison.pdf`, `learning_curves.pdf`, `confusion_matrix_test.pdf` y el diagrama de bloques de `reporte/reporte.tex`).
- [ ] Probar `python src/demo.py --examples --interactive` en el equipo de exposición **y** grabar un respaldo en video de **1:00 minuto** por si surge cualquier problema de consola o proyector.
- [ ] Verificar que los 3 integrantes puedan abrir y explicar `src/preprocess.py`, `src/model_gru.py`, `src/train_gru.py` y `src/demo.py` durante los 5 minutos de preguntas (E8).
