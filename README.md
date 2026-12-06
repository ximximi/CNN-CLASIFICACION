# Clasificación automatizada de entornos inmobiliarios con CNN

**Evaluación Final Transversal — Técnicas Avanzadas de Machine Learning **  
**Institución:** Duoc UC | **Docente:** Jazna Meza | **Sección:** 001D  
**Autores:** Felipe Rubio, Ximena Soliz, Yassmin Bazán  

---

## Resumen Ejecutivo

Prototipo funcional de **Visión por Computador basado en Redes Neuronales Convolucionales (CNN)** desarrollado bajo metodología **CRISP-DM** para automatizar la clasificación de fotografías aéreas capturadas con drones en el sector inmobiliario. El modelo clasifica imágenes RGB (`150×150×3`) en **6 categorías de entorno** (`buildings`, `forest`, `glacier`, `mountain`, `sea`, `street`) e integra explicabilidad visual (**Grad-CAM**) y un protocolo operacional ***Human-in-the-Loop* (HITL)** para derivar predicciones ambiguas (`Softmax < 0.80`) a revisión humana.

> Para revisar el detalle completo de arquitectura, ablación de regularización, análisis matemático de errores y trazabilidad experimental, consulta **[Documentacion.md](./Documentacion.md)**.

---

## Resultados Principales y Cumplimiento de KPIs

Evaluación realizada sobre las **`3,000` imágenes aisladas de prueba (`test_ds`)** con semilla reproducible `SEED = 29`:

| Métrica / Indicador | CNN Base (`01_Baseline_E2`) | CNN Final (`0. Base Reg`) | Impacto / Estado |
| :--- | :---: | :---: | :---: |
| **Test Accuracy (KPI 1 $\ge 83.0\%$)** | `79.80%` | **`85.17%`** (`2,555 / 3,000`) | **`+5.37 pp` (Cumplido)** |
| **F1-Score Macro / Weighted** | `0.7971` (Weighted) | **`0.8543`** / **`0.8522`** | `+0.0551` (Weighted) |
| **ROC-AUC Multiclase (Macro OvR)** | — | **`0.9773`** | Separación sobresaliente |
| **Validation Loss** | `1.0388` | **`0.4488`** | **`-56.8%` de pérdida** |
| **Brecha Overfitting (`Train - Val`)** | `17.25%` | **`3.02%`** | **`-14.23 pp` de sobreajuste** |
| **Parámetros Entrenables** | `4.83M` | **`4.83M`** | Sin incremento de memoria |
| **Control de Riesgo (KPI 3 HITL)** | Sin filtro | **`45.8%`** de fallos (`204/445`) con conf. $\ge 80\%$ | Mitigado con umbral `< 0.80` |

### Comparación Multidimensional y Explicabilidad Visual (Grad-CAM)

| CNN Base vs. CNN Final Optimizada | Mapas de Atención Espacial (`Conv_3`) |
| :---: | :---: |
| ![Comparación CNN Base vs Final](./artifacts_eft/comparacion_cnn_base_vs_final.png) | ![Auditoría Grad-CAM](./artifacts_eft/auditoria_gradcam.png) |

---

## Estructura del Repositorio

```text
├── README.md                                                              # Portada ejecutiva e inicio rápido
├── Documentacion.md                                                       # Documentación técnica reproducible 
├── EFT_FelipeRubio_XimenaSoliz_YassminBazan.ipynb                         # Pipeline modular completo de 9 etapas
├── requirements.txt                                                       # Dependencias del proyecto
├── informes/
│   ├── Informe_Ejecutivo_EFT_FelipeRubio_XimenaSoliz_YassminBazan.pdf     # Informe ejecutivo (máx. 7 páginas)
│   └── EFT_FelipeRubio_XimenaSoliz_YassminBazan.pdf                       # Respaldo PDF del notebook ejecutado
├── artifacts_eft/                                                         # Métricas serializadas y visualizaciones
│   ├── resultados_pipeline.csv
│   ├── historiales_pipeline.json
│   ├── opt_hiperparametros_resultados.csv
│   ├── opt_hiperparametros_historiales.json
│   ├── comparacion_cnn_base_vs_final.png
│   ├── auditoria_gradcam.png
│   ├── auditoria_sesgos_f1.png
│   └── evidencia_predicciones_test.png
└── historial_evaluaciones/                                                # Entrega previa (Evaluación 3)
```

---

## Inicio Rápido y Reproducibilidad

1. **Clonar el repositorio:**
   ```bash
   git clone https://github.com/ximximi/CNN-CLASIFICACION.git
   cd CNN-CLASIFICACION
   ```
2. **Ejecutar el pipeline completo (recomendado en Google Colab con GPU T4):**
   * Abrir `EFT_FelipeRubio_XimenaSoliz_YassminBazan.ipynb`.
   * Activar aceleración por hardware (**Entorno de ejecución > Cambiar tipo de entorno de ejecución > GPU**).
   * Ejecutar las celdas de definición del pipeline (`SEED = 29`, `IMG_SIZE = (150, 150)`, `BATCH_SIZE = 32`) y lanzar:
     ```python
     ctx = ejecutar_pipeline_completo(forzar_reinicio=False)
     ```
   * El flujo descarga automáticamente el *Intel Image Classification Dataset*, ejecuta las 9 etapas de entrenamiento, optimización y auditoría XAI, y guarda los resultados en `artifacts_eft/`.
