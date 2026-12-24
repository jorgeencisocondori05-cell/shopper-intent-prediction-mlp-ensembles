# Shopper Intent Prediction: MLP & Ensembles

Predicción de intención de compra en sesiones de e-commerce comparando **weak learners**, **comités de votación**, **Bagging**, **Random Forest** y un **Perceptrón Multicapa (MLP) regularizado**, orientado a una decisión real de negocio: **asignar chat con un asesor solo al 15% de las sesiones con mayor probabilidad de compra**.

## 📌 Objetivo y Supuestos de Negocio

- **Unidad de análisis:** Sesión de navegación (`online_shoppers_intention.csv`, UCI id 468).
- **Tamaño:** 12,330 sesiones × 18 columnas (1,908 compras; tasa base de **15.47%**).
- **Punto de operación:** Cupo fijo del **15%** superior según probabilidad predicha (370 de 2,466 sesiones en el conjunto de prueba).
- **Matriz de costos (supuestos declarados):**
  - Ticket promedio: `S/ 180`
  - **FN (venta perdida):** `S/ 45` (25% de recuperación estimada)
  - **FP (costo de asesor):** `S/ 8` por sesión atendida
  - **Beneficio del cupo:** `(compradores atendidos × 45) - (sesiones atendidas × 8)`

> **Decisión clave (sin fuga de datos):** Se excluye la variable **`PageValues`** de todos los modelos. Aunque dispara el PR-AUC en validación (`0.287 → 0.664` en un árbol de profundidad 4 y `0.314 → 0.686` en regresión logística), se calcula a partir de páginas que ya llevan hacia el checkout y no llega a tiempo para intervenir en el chat.

## 🧪 Metodología y Preprocesamiento

- **Partición estratificada (`random_state=42`):**
  - **Train:** 8,384 sesiones (1,297 compras)
  - **Validación:** 1,480 sesiones (229 compras) — *todas las decisiones de hiperparámetros, activación y regularización se toman aquí.*
  - **Test:** 2,466 sesiones (382 compras) — *evaluado una sola vez al final.*
- **Dos representaciones:**
  - **Árboles (16 entradas):** Variables numéricas y códigos categóricos como enteros (para evaluar importancia falsa por cardinalidad).
  - **MLP y Regresión Logística (73 entradas):** `log1p` + `StandardScaler` en conteos/duraciones, `StandardScaler` en tasas y `OneHotEncoder` en variables categóricas (`Month`, `VisitorType`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`).

## 📊 Resultados en Test (Cupo = 370 sesiones)

| Modelo | Precision@15% | Recall@15% | Lift@15% | PR-AUC | Compradores atendidos | Beneficio (S/) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP regularizado (L2 1e-3)** | **0.400 ± 0.012** | **0.387 ± 0.011** | **2.58 ± 0.08** | **0.359 ± 0.009** | **148** | **3,700.0** |
| Bagging (200 árboles profundos) | 0.373 | 0.361 | 2.41 | 0.345 | 138 | 3,250.0 |
| Random Forest (300, sqrt) | 0.370 | 0.359 | 2.39 | 0.346 | 137 | 3,205.0 |
| Votación blanda (stump + logit + NB) | 0.357 | 0.346 | 2.30 | 0.312 | 132 | 2,980.0 |
| Votación dura (5 stumps por familia) | 0.276 | 0.267 | 1.78 | 0.242 | 102 | 1,630.0 |
| Baseline de negocio (recurrente y > p75) | 0.262 | 0.254 | 1.69 | 0.229 | 97 | 1,405.0 |
| Weak learner (stump) | 0.211 | 0.204 | 1.36 | 0.199 | 78 | 550.0 |

### Conclusiones principales
- **Ganador en beneficio esperado:** `MLP regularizado (L2 1e-3)` con **S/ 3,700** (+S/ 2,295 frente a la regla de negocio) e inferencia en `0.0935 ms/sesión`.
- **Explicabilidad para Marketing:** `Random Forest` mediante importancia por permutación, ya que permite mostrar qué variables mueven el ranking sin abrir la red neuronal.
- **Robustez:** El MLP atiende de forma similar a visitantes nuevos (`recall@15% = 0.472`) y recurrentes (`0.362`), pero **Noviembre** concentra gran parte del cupo (`0.609` frente a `0.212` en el resto del año).

## 🗂️ Estructura del Notebook

- **P0. Preparación:** Carga automática de datos desde UCI (`ucimlrepo`), partición estratificada y funciones de costo.
- **P1. Diseño y weak learners:** Análisis de fuga en `PageValues`, stump, votación dura/blanda y métricas de diversidad (`Q de Yule`).
- **P2. Bagging y Random Forest:** Error OOB, reducción de varianza por bootstrap, decorrelación e importancia por impureza vs. permutación.
- **P3. Del perceptrón al MLP:** Diseño de arquitectura, conteo manual de parámetros y comparación de activaciones (`sigmoid`, `tanh`, `ReLU`).
- **P4. Forward, backward y regularización:** Verificación manual en NumPy, gradientes con `GradientTape`, desvanecimiento del gradiente y comparación de Dropout / L2 / Early Stopping.
- **P5. Síntesis y cupo de asesores:** Tabla final en test con intervalos bootstrap al 90% y análisis por subgrupos.

## ⚙️ Entorno y Reproducibilidad

```text
python        3.13.18
numpy         2.4.6
pandas        2.2.3
scikit-learn  1.6.1
tensorflow    2.21.0
