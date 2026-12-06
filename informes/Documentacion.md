# Clasificación automatizada de entornos inmobiliarios mediante redes neuronales Convolucionales (CNN)

**Asignatura:** Técnicas Avanzadas de Machine Learning — Evaluación Final Transversal 
**Docente:** Jazna Meza | **Sección:** 001D | **Fecha:** 7 de diciembre de 2026  
**Integrantes:** Felipe Rubio, Ximena Soliz, Yassmin Bazán  

---

## 1. Descripción del Problema de Negocio

Una empresa del sector inmobiliario utiliza drones para capturar fotografías aéreas y de entorno de las propiedades antes de publicarlas en su plataforma comercial. El valor de tasación y el atractivo de un inmueble dependen directamente de su entorno inmediato (presencia de áreas verdes, vista al mar, zonas urbanas o relieve montañoso).

Actualmente, la clasificación manual de miles de fotografías por propiedad genera un cuello de botella operativo lento, costoso y sujeto a criterios inconsistentes entre revisores. Para resolverlo, se desarrolló un **prototipo funcional de Visión por Computador basado en Deep Learning** que clasifica automáticamente cada imagen (`150×150×3` RGB) en **6 categorías de entorno** (`buildings`, `forest`, `glacier`, `mountain`, `sea`, `street`), alimentando de forma trazable el flujo de tasación comercial y catalogación web.

---

## 2. Objetivos del Proyecto

* **Objetivo General:** Desarrollar, optimizar y auditar un Pipeline Integrado de Deep Learning bajo metodología CRISP-DM capaz de clasificar automáticamente entornos inmobiliarios a partir de imágenes aéreas, maximizando su generalización sobre datos no vistos (`test_ds`) y respaldando sus decisiones mediante explicabilidad visual (XAI) y control ético.
* **Objetivos Específicos:**
  1. Definir y ejecutar una variante reproducible del problema (`SEED = 29`) con preprocesamiento optimizado y aumento de datos físicamente válido para paisajes.
  2. Contrastar objetivamente el desempeño, generalización y costo computacional entre una **CNN Base sin regularizar** y una **CNN Final Optimizada**.
  3. Evaluar de manera controlada técnicas de regularización (*Data Augmentation*, *Dropout*, *Early Stopping*, *Batch Normalization* y penalizaciones $L_1/L_2$) y ajuste fino de hiperparámetros libre de fuga de datos.
  4. Auditar el modelo campeón mediante métricas multiclase (*ROC-AUC OvR*), mapas de atención **Grad-CAM** y análisis de sesgos y sobreconfianza en predicciones erróneas.

---

## 3. Definición de KPIs de Negocio

Para vincular el desempeño técnico del modelo con el impacto operativo en la tasación inmobiliaria, se establecieron tres indicadores clave:

| KPI | Definición Operativa | Meta del Negocio | Resultado Alcanzado | Estado |
| :--- | :--- | :---: | :---: | :---: |
| **KPI 1: Exactitud en Entornos No Vistos** | Porcentaje de fotografías correctamente catalogadas en el conjunto independiente `test_ds` (`3,000` imágenes). | $\ge 83.0\%$ | **`85.17%`** (`F1 Macro = 0.8543`) | Cumplido |
| **KPI 2: Tasa de Automatización Segura** | Porcentaje de imágenes procesadas automáticamente con confianza `Softmax >= 0.80` sin requerir etiquetado manual inicial. | $\ge 80.0\%$ | **`83.3%`** (`10 / 12` en lote de validación operativa) | Cumplido |
| **KPI 3: Control de Riesgo por Sobreconfianza** | Proporción de errores cometidos con confianza $\ge 80\%$, mitigados mediante derivación *Human-in-the-Loop* (HITL). | Monitoreo y mitigación activa | **`45.8%`** (`204 / 445` errores; `6.80%` del total) bajo filtro HITL | Mitigado |

---

## 4. Fuentes de Datos y Variante Propia del Problema

### 4.1 Fuente de Datos
Se utilizó el **Intel Image Classification Dataset**, compuesto por imágenes RGB de paisajes naturales y urbanos estandarizadas a **`150×150×3` píxeles** en **6 clases excluyentes**: `buildings`, `forest`, `glacier`, `mountain`, `sea` y `street`. El dataset cuenta con descarga automatizada en el notebook (`cargar_datos()`) y se organiza localmente sin versionar imágenes crudas en el repositorio.

### 4.2 Declaración Explícita de la Variante Propia del Problema
Para garantizar autenticidad, reproducibilidad y rigor experimental frente a soluciones genéricas, el equipo definió cuatro restricciones propias:
1. **Semilla y partición controlada (`SEED = 29`, `BATCH_SIZE = 32`):** División determinista de `seg_train` en **`80%` entrenamiento (`train_ds`, `11,228` imágenes)** y **`20%` validación (`val_ds`, `2,806` imágenes)**, manteniendo **`3,000` imágenes de `seg_test` (`test_ds`)** completamente aisladas hasta la evaluación final.
2. **Invarianza física del dominio en *Data Augmentation*:** Aplicación exclusiva de transformaciones geométricas válidas para tomas aéreas (`RandomFlip("horizontal")`, `RandomRotation(0.03)` [$\pm 10.8^\circ$] y `RandomZoom(0.1)` [$\pm 10\%$]), descartando *flip* vertical para no invertir el horizonte natural.
3. **Auditoría enfocada en fronteras visualmente similares:** Evaluación específica sobre los pares de mayor ambigüedad geométrica y textural (`glacier` vs. `mountain` y `buildings` vs. `street`).
4. **Evaluación en escenarios degradados y control de sobreconfianza:** Inspección visual con **Grad-CAM** sobre escenas con neblina densa u oleaje y establecimiento de un umbral operacional de confianza (`0.80`) para intervención humana.

---

## 5. Preparación y Análisis Exploratorio de los Datos (EDA)

### 5.1 Auditoría de Equilibrio de Clases
En la Etapa 2 (`analizar_dataset()`), se auditó la distribución de muestras por clase en todas las particiones para descartar sesgos de muestreo antes del entrenamiento:
* **Entrenamiento (`80%` — `11,228` imágenes):** *Ratio Max/Min* = **`1.15x`** (entre `1,761` en `buildings` y `2,023` en `mountain`, en torno al equilibrio ideal teórico de $100\% / 6 = 16.67\%$).
* **Validación (`20%` — `2,806` imágenes):** *Ratio Max/Min* = **`1.14x`** (entre `430` y `492` imágenes por clase).
* **Prueba (`test_ds` — `3,000` imágenes):** *Ratio Max/Min* = **`1.27x`**, con distribución homogénea entre `437` (`buildings`) y `553` (`glacier`) imágenes por clase.

### 5.2 Pipeline de Preprocesamiento
En la Etapa 3 (`preprocesar_datos()`):
* **Normalización de intensidad:** Escalado lineal de píxeles de `[0, 255]` a `[0.0, 1.0]` mediante `keras.layers.Rescaling(1.0 / 255.0)` para estabilizar los gradientes de `ReLU` y `Adam`.
* **Codificación de etiquetas:** Formato *one-hot* (`label_mode="categorical"`) compatible con `categorical_crossentropy` y el cálculo matricial de `ROC-AUC` multiclase.
* **Optimización de E/S:** Paralelización de transformaciones con `num_parallel_calls=tf.data.AUTOTUNE` para alimentar eficientemente el cómputo en GPU.

---

## 6. Metodología Utilizada (CRISP-DM)

El desarrollo se estructuró bajo las **6 fases de CRISP-DM**, encapsuladas en un **Pipeline Modular de 9 Etapas** orquestado por `ejecutar_pipeline_completo()` y trazado mediante el diccionario maestro `ctx`:

    [1. Negocio] ─► [2. Comprensión Datos] ─► [3. Preparación Datos] ─► [4. Modelado & Opt.] ─► [5. Evaluación & XAI] ─► [6. Despliegue]
      KPIs y         Etapas 1-2: Ingesta       Etapa 3: Rescaling        Etapas 4-6 y 9:          Etapas 7-8: Test,        Artefacto .keras
      caso dron      y EDA (Ratio 1.15x)       [0,1] + DA geométrico     4 Hitos Reg. + 4 Hiperp. ROC-AUC, Grad-CAM        + Regla HITL <0.80

* **Prevención estricta de *Data Leakage*:** Todas las decisiones de arquitectura, regularización e hiperparámetros se rigen exclusivamente por **`Val_Loss`** sobre `val_ds`. El conjunto `test_ds` permanece intocado hasta la Etapa 7.
* **Persistencia e ingeniería:** Limpieza activa de memoria GPU entre experimentos (`tf.keras.backend.clear_session()` + `gc.collect()`) y guardado incremental de checkpoints en `.csv`, `.json` y `.keras`.

---

## 7. Desarrollo de los Modelos de Aprendizaje Automático

Se utilizó un constructor paramétrico único (`construir_modelo()`) para garantizar igualdad de condiciones estructurales entre el enfoque base y el enfoque regularizado/optimizado:

1. **Bloque de Entrada y Aumento:** `Input(150, 150, 3)` + capa `data_augmentation` (activa en GPU únicamente cuando `training=True`).
2. **Extractor Convolucional (3 bloques):**
   * `Conv_1`: `32` filtros ($3\times3$, `ReLU`) + `MaxPooling2D(2×2)` $\rightarrow$ `(74, 74, 32)` (`896` parámetros).
   * `Conv_2`: `64` filtros ($3\times3$, `ReLU`) + `MaxPooling2D(2×2)` $\rightarrow$ `(36, 36, 64)` (`18,496` parámetros).
   * `Conv_3`: `128` filtros ($3\times3$, `ReLU`) + `MaxPooling2D(2×2)` $\rightarrow$ `(17, 17, 128)` (`73,856` parámetros).
3. **Cabeza Clasificadora:** `Flatten` (`36,992` rasgos) $\rightarrow$ `Dense_1` (`128` neuronas, `ReLU`, `4,735,104` parámetros = **98% del modelo**) $\rightarrow$ `Dropout(0.5)` $\rightarrow$ `Output` (`6` neuronas, `Softmax`, `774` parámetros).
* **Total de parámetros entrenables:** **`4,829,126` (`4.83M`)**.

### Diagnóstico del Modelo Base vs. Experimentación de Regularización
* **Modelo Base (`01_Baseline_E2` — CNN sin regularizar):** Alcanzó `97.11%` de exactitud en entrenamiento pero cayó a `79.86%` en validación (`Val_Loss = 1.0388`, `Test_Acc = 79.80%`), evidenciando un **sobreajuste severo con brecha de `17.25%`**.
* **Catálogo Representativo de Regularización (`3` fases):** A partir de 14 variantes exploradas, se ejecutaron los 4 hitos representativos en bucle:
  * **Penalización `L2` aislada (`06_Solo_L2_1e-3`):** Redujo la brecha a `9.02%`, pero resultó insuficiente (`Val_Loss = 0.8084`, `Test_Acc = 77.53%`) sin invarianza geométrica.
  * **Descarte de `Batch Normalization` (`10_DA_BN_Dropout0.4_ES`):** Combinar `BatchNorm` con *Data Augmentation* y *Dropout* provocó inestabilidad estadística entre entrenamiento y validación (***variance shift***), degradando `Val_Loss` a `0.7090` (`Test_Acc = 75.53%`) y elevando el tiempo de entrenamiento a `452.06 s`.
  * **Sinergia Ganadora (`13_Variante_DA_Drop0.5_ES`):** La combinación **`Data Augmentation + Dropout(0.5) + Early Stopping`** (sin `BatchNorm`) lideró el catálogo con **`Val_Loss = 0.4583`**, **`Val_Acc = 84.68%`** y **`Test_Acc = 83.57%`** (brecha `-1.19%`) en `138.44 s`.

---

## 8. Optimización de Hiperparámetros y Aplicación de las Técnicas Seleccionadas

Partiendo de la arquitectura regularizada (`DA + Dropout 0.5 + Early Stopping`, sin `BatchNorm`), se ejecutó una **búsqueda controlada variando un hiperparámetro a la vez** (`optimizar_hiperparametros()`) con optimizador `Adam`, pérdida `categorical_crossentropy` y `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)`:

| Ranking (`Val_Loss`) | Configuración Evaluada | Hiperparámetro Evaluado | Val Loss | Parámetros | Resultado / Decisión |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **1.º (Ganador)** | **`0. Base Reg` (`lr=0.001, drop=0.5, dense=128`)** | **Configuración base regularizada** | **`0.4488`** | **`4.83M`** | **Seleccionado (`Val_Acc = 85.46%`, `Test_Acc = 85.17%`)** |
| **2.º** | `1. LR Fino` (`lr=0.0005, drop=0.5, dense=128`) | Learning Rate $\div 2$ (`0.0005`) | `0.4761` | `4.83M` | Convergencia más conservadora (`Val_Acc = 84.00%`) |
| **3.º** | `3. Densa Mayor` (`lr=0.001, drop=0.5, dense=256`) | Neuronas densas `128` $\rightarrow$ `256` | `0.4912` | `9.56M` | Descartado: duplica memoria (`+98%`) sin mejorar pérdida |
| **4.º** | `2. Drop Moderado` (`lr=0.001, drop=0.4, dense=128`) | Dropout `0.5` $\rightarrow$ `0.4` | `0.4933` | `4.83M` | Descartado: mayor co-adaptación neuronal en `Dense_1` |

**Justificación de selección:** Frente al ruido estocástico introducido por `Data Augmentation + Dropout(0.5)`, el optimizador `Adam` con **`lr = 0.001`** (`0. Base Reg`) exploró eficientemente el paisaje de pérdida y alcanzó su mínimo global en la época `18` (detenido en época `23` por `patience=5` y restaurado con `restore_best_weights=True`), superando tanto al ajuste más conservador (`lr = 0.0005`) como a la duplicación de capacidad en `Dense_1` (`9.56M` parámetros).

---

## 9. Evaluación de Resultados, Explicabilidad (XAI) y Auditoría Ética

### 9.1 Comparación Directa: CNN Base vs. CNN Final Optimizada (`test_ds` — 3,000 imágenes)

| Dimensión / Métrica | CNN Base (`01_Baseline_E2`) | CNN Final Optimizada (`0. Base Reg`) | Impacto / Mejora |
| :--- | :---: | :---: | :---: |
| **Test Accuracy** | `79.80%` (`2,394 / 3,000`) | **`85.17%`** (`2,555 / 3,000`) | **`+5.37` puntos porcentuales** |
| **Precision / Recall (Weighted)** | `0.8022` / `0.7980` | **`0.8539`** / **`0.8517`** | `+0.0517` / `+0.0537` |
| **F1-Score (Weighted / Macro)** | `0.7971` / — | **`0.8522`** / **`0.8543`** | `+0.0551` (Weighted) |
| **ROC-AUC Multiclase (Macro OvR)** | — | **`0.9773`** (`Weighted: 0.9767`) | Separación probabilística sobresaliente |
| **Val Loss / Brecha Overfitting** | `1.0388` / `17.25%` | **`0.4488`** / **`3.02%`** | **`-56.8%` pérdida** / `-14.23 pp` en brecha |
| **Parámetros / Velocidad por Época** | `4.83M` / `11.40 s/ép` (`113.98 s`) | **`4.83M`** / **`9.80 s/ép`** (`225.46 s` en 23 ép.) | Misma huella de memoria, `-14.0%` s/época |

### 9.2 Desempeño por Clase y Análisis de Errores
* **Clases más sólidas:** `forest` (`F1 = 0.9670`, `AUC = 0.9985`, `95.78%` Recall) y `street` (`F1 = 0.8647`, `AUC = 0.9856`, `84.83%` Recall), seguidas de `sea` (`F1 = 0.8537`, `AUC = 0.9772`) y `buildings` (`F1 = 0.8370`, `AUC = 0.9773`).
* **Clases con mayor solapamiento:** `mountain` (`F1 = 0.8046`, `AUC = 0.9658`) y `glacier` (`F1 = 0.7986`, `AUC = 0.9591`).
* **Diagnóstico de los `445` errores (`14.83%`):** El **`69.9%`** de los fallos (**`311` casos**) se concentra en similitud visual compartida: **`glacier <-> mountain` (`75 + 66 = 141` casos)** por laderas rocosas nevadas, **`buildings <-> street` (`62 + 37 = 99` casos)** por encuadres urbanos mixtos, y transiciones costeras/montañosas de **`sea` hacia `glacier` o `mountain` (`45 + 26 = 71` casos)**.

### 9.3 Explicabilidad Visual (Grad-CAM) y Auditoría de Sesgos
* **Validación espacial con Grad-CAM (`Conv_3`):** Los mapas de activación confirmaron el enfoque en estructuras visuales pertinentes del paisaje: copas y troncos en **`forest (1.00)`**, calzada y perspectiva vial en **`street (1.00)`**, fachadas y balcones en **`buildings (1.00)`**, borde del hielo en **`glacier (0.96)`** y cumbres entre nubes en **`mountain (0.83)`**. En el caso límite de **`sea`** dominado por una ola rompiendo en primer plano, la red predijo **`glacier`**, pero Grad-CAM demostró que enfocó exactamente la cresta de espuma blanca (texturalmente similar al hielo) y asignó una **confianza baja de `0.42` (`42.2% < 0.80`)**, activando automáticamente la derivación *Human-in-the-Loop*.
* **Hallazgo ético y mitigación:** De los `445` errores, **`204` (`45.8%` de los errores; `6.80%` del total de `3,000` imágenes)** ocurrieron con confianza **`>= 80%`**. Para evitar tasaciones inmobiliarias sesgadas sin alerta, el despliegue incorpora un protocolo ***Human-in-the-Loop*** que deriva a revisión manual toda predicción con confianza `< 0.80` o con pares conflictivos (`glacier/mountain`, `buildings/street`) en el *top-2*.

---

## 10. Conclusiones, Limitaciones y Recomendaciones para el Negocio

### 10.1 Conclusiones
Se valida la **CNN Regularizada y Optimizada `0. Base Reg` (`Data Augmentation + Dropout 0.5 + Early Stopping`, `Dense 128`, `lr = 0.001`)** como solución óptima para la empresa inmobiliaria. Frente a la CNN Base sin regularizar, eleva la exactitud en prueba a **`85.17%` (`+5.37 pp`, superando el KPI 1 $\ge 83.0\%$)**, logra un **`ROC-AUC Macro` de `0.9773`**, reduce la brecha de sobreajuste de **`17.25%` a `3.02%`** manteniendo **`4.83M` de parámetros**, y ofrece trazabilidad visual mediante **Grad-CAM** junto con resguardo operacional *Human-in-the-Loop*.

### 10.2 Limitaciones y Recomendaciones Futuras
1. **Calibración probabilística (*Temperature Scaling*):** Ajustar un parámetro escalar $T > 1$ sobre los *logits* en validación para reducir la tasa de errores con confianza $\ge 80\%$ sin degradar el `85.17%` de Accuracy.
2. **Transfer Learning y mayor resolución:** Evaluar arquitecturas preentrenadas (*EfficientNetB0* o *ResNet50* sobre ImageNet) para elevar el `F1-Score` de `glacier`, `mountain` y `buildings` por encima de `0.90`.
3. **Aumento fotométrico y etiquetado *Multi-label*:** Incorporar `RandomContrast` y `RandomBrightness` para mayor robustez ante neblina/oleaje, y habilitar clasificación *multi-label* junto con metadatos GPS/altitud del dron en escenas urbanas o costeras compuestas.

---

## Anexo: Trazabilidad de Decisiones Experimentales

| Hito / Iteración | Decisión Técnica Aplicada | Evidencia Cuantitativa | Cambio Adoptado en el Pipeline |
| :--- | :--- | :--- | :--- |
| **1. Línea Base** | CNN de 3 bloques (`32-64-128`) + `Dense(128)` sin regularizar (`01_Baseline_E2`). | `Train_Acc = 97.11%`, `Val_Acc = 79.86%` (`Brecha = 17.25%`), `Val_Loss = 1.0388`, `Test_Acc = 79.80%`. | Se diagnostica sobreajuste severo; se diseña estudio sistemático de regularización. |
| **2. Regularización** | Evaluación comparativa en bucle de `L2`, `BatchNorm + DA + Dropout + ES` y `DA + Dropout(0.5) + ES` (`SEED = 29`). | `BatchNorm + DA` degradó `Val_Loss` (`0.7090`) y elevó tiempo (`452.06 s`); `13_Variante_DA_Drop0.5_ES` lideró (`Val_Loss = 0.4583`, `Test_Acc = 83.57%`). | Se descarta `BatchNorm` por *variance shift* y se consolida `DA + Dropout(0.5) + EarlyStopping(patience=5)`. |
| **3. Hiperparámetros** | Búsqueda controlada moviendo 1 variable a la vez (`lr`: `0.001` vs `0.0005`, `dropout`: `0.5` vs `0.4`, `Dense`: `128` vs `256`). | `0. Base Reg` (`lr=0.001`, `Dense 128`) alcanza `Val_Loss = 0.4488` y `Test_Acc = 85.17%` con `4.83M` params (`Brecha = 3.02%`). | Se descarta `Dense(256)` (`9.56M` params) y se serializa `mejor_modelo_final.keras`. |
| **4. Auditoría XAI y Ética** | Evaluación final en `test_ds`, `Grad-CAM` en `Conv_3` y análisis de confianza por error. | `ROC-AUC Macro = 0.9773`; `45.8%` de fallos (`204/445`) con confianza `>= 80%`. | Se incorpora regla operacional *Human-in-the-Loop* (`confianza < 0.80`) en despliegue. |

## 11. Reproducibilidad, Requisitos y Estructura del Proyecto

### 11.1 Estructura del Repositorio

```text
├── EFT_FelipeRubio_XimenaSoliz_YassminBazan.ipynb                  # Pipeline completo de 9 etapas ejecutable
├── InformeTecnicoEFT_FelipeRubio_XimenaSoliz_YassminBazan.pdf      # Informe ejecutivo visual 
├── Documentacion.md                                                # Documentación técnica reproducible
├── README.md                                        # Portada ejecutiva e inicio rápido del repositorio
└── artifacts_eft/                                   # Artefactos generados automáticamente (ignorados en Git)
    ├── resultados_pipeline.csv                      # Ranking del catálogo de regularización
    ├── historiales_pipeline.json                    # Curvas época por época de regularización
    ├── mejor_modelo_reg.keras                       # Checkpoint campeón de regularización
    ├── opt_hiperparametros_resultados.csv           # Tabla comparativa de ajuste de hiperparámetros
    ├── opt_hiperparametros_historiales.json         # Historiales de optimización controlada
    ├── mejor_modelo_final.keras                     # Modelo final serializado (0. Base Reg, 85.17% Test Acc)
    ├── auditoria_gradcam.png                        # Mapas de atención espacial sobre Conv_3
    ├── auditoria_sesgos_f1.png                      # Comparativa de equidad F1-Score por clase
    ├── comparacion_cnn_base_vs_final.png            # Panel comparativo de 4 dimensiones (Ev. 2 vs. Ev. 3)
    └── evidencia_predicciones_test.png              # Grilla de inferencia en test_ds con regla HITL (< 0.80)
```

### 11.2 Requisitos del Entorno y Ejecución

* **Entorno recomendado:** Google Colab y **Python 3.10+**.
* **Dependencias principales:** `tensorflow==2.21.0`, `numpy`, `pandas`, `matplotlib`, `scikit-learn`.
* **Pasos para reproducir de extremo a extremo:**
  1. Abrir `EFT_FelipeRubio_XimenaSoliz_YassminBazan.ipynb` y activar aceleración por hardware (**Entorno de ejecución > Cambiar tipo de entorno de ejecución > GPU**).
  2. Ejecutar las celdas de definición del pipeline (`In [1]` a `In [6]`), donde se fijan `SEED = 29`, `IMG_SIZE = (150, 150)` y `BATCH_SIZE = 32`.
  3. Ejecutar `ctx = ejecutar_pipeline_completo(forzar_reinicio=False)`: la función descarga y extrae automáticamente el dataset desde el repositorio remoto (`cargar_datos()`), ejecuta las 9 etapas con persistencia incremental y reconstruye el diccionario maestro `ctx` con todas las métricas y artefactos.
  4. Para reentrenar desde cero ignorando checkpoints previos en `artifacts_eft/`, cambiar el parámetro a `forzar_reinicio=True`.