<div align="center">

# Scoring de crédito justo e incierto con redes neuronales

**Clasificador de impago sobre Home Credit con capa custom, pérdida FAIR, Keras Tuner y MC-Dropout: reduce la brecha de género un 72 % (5,6 → 1,6 pp) a cambio de 0,59 pp de AUC en test**

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3-D00000?logo=keras&logoColor=white)
![Estado](https://img.shields.io/badge/estado-entregado-2B6CB0)

Máster MIAX · Bloque 4, Diseño de redes confiables (Tarea 1) · Junio 2026<br>
Gonzalo de Ramón · Alonso Díaz · Óscar Romero Quincoces

[**Informe (PDF)**](report/Taller_B4_T1_informe.pdf) · [**Presentación (PPTX)**](report/Taller_B4_T1_presentacion.pptx) · [Frontera de Pareto](notebooks/06_tarea3_keras_tuner.ipynb) · [Incertidumbre](notebooks/07_tarea4_incertidumbre.ipynb) · [Enunciado (PDF)](Taller_B4_T1.pdf)

</div>

> **EN** — Credit-default classifier on Home Credit Default Risk built to be accurate, fair to gender and honest about its confidence: custom debt-ratio layer, dependence-penalised FAIR loss, Keras Tuner Pareto front and MC-Dropout.
> The chosen model (corr², λ = 5) cuts the male–female gap by 72 % (5.6 → 1.6 pp) for −0.59 pp of test AUC; uncertainty rises 47 % when all external scores are missing.

---

<p align="center"><img src="results/figures/06_tuner__pareto_3medidas.png" width="90%" alt="Frontera de Pareto AUC frente a brecha de género para tres medidas de dependencia"></p>
<p align="center"><sub>Frontera de Pareto en validación: AUC frente a brecha de género M−F para las tres medidas de dependencia (media ± desviación de 3 semillas). La estrella es el compromiso elegido, corr² con λ = 5.</sub></p>

## En una frase

> Una red que predice el impago (`TARGET`) a partir de ingresos, anualidades y las puntuaciones externas `EXT_SOURCE_1/2/3`,
> **sin usar el género como entrada pero penalizando en la pérdida la dependencia entre la predicción y `CODE_GENDER`**.
> Recorrer el peso de esa penalización (λ) traza la frontera precisión–equidad; el modelo elegido además devuelve, para
> cada cliente, la clase y la varianza de su predicción.

## Resultados

Test de 46.127 registros que ningún modelo vio durante el entrenamiento ni el ajuste (tabla E5,
[`results/tables/06_tuner__base_vs_mejor_fair.csv`](results/tables/06_tuner__base_vs_mejor_fair.csv)):

| Modelo | λ | AUC test | Brecha M−F (pp) | ΔTPR (pp) | ΔFPR (pp) |
|---|---:|---:|---:|---:|---:|
| Base 03 (MLP sin FAIR, referencia) | — | 0,7437 | 5,358 | — | — |
| Base del tuner (λ = 0, con capa custom) | 0 | 0,7404 | 5,615 | 8,282 | 11,076 |
| **Mejor FAIR (corr²)** | **5** | **0,7345** | **1,568** | **1,817** | **3,349** |

- Frente a la base comparable del tuner (misma topología y mismo `class_weight`): brecha −72 % y AUC −0,59 pp; frente a
  la base 03, −0,92 pp de AUC.
- *Equalized odds* mejora en sus dos componentes: ΔTPR 8,28 → 1,82 pp y ΔFPR 11,08 → 3,35 pp.
- La brecha real de impago en los datos es de +3,14 pp (10,14 % hombres frente a 7,00 % mujeres); en las predicciones
  del modelo base sube a 5,4–5,6 pp. `EXT_SOURCE_1` actúa de proxy del género (correlación −0,31), por eso quitar el género
  no basta.

**Por tarea**

| Tarea | Resultado (test) |
|---|---|
| 1 · Capa custom `DebtRatioSaturatingLayer` | Ratio de endeudamiento saturado con `sign(x)·\|x\|^p`, p entrenable; converge a p ≈ 0,87. AUC 0,7437, igual que la base (brecha 5,33 frente a 5,35 pp): aporta método, no rendimiento |
| 2 · Pérdida FAIR `BCE + λ·D(ŷ, S)` | Tres medidas de dependencia (corr², HSIC, MMD²) sobre la probabilidad; corr² elegida por coste O(n) y por comprar más equidad por punto de AUC |
| 3 · Keras Tuner + Pareto | RandomSearch ≈ Hyperband (0,7379 frente a 0,7374 en validación); backbone de 1 capa, 64 unidades, dropout 0,3, relu, lr ≈ 0,0072; λ* = 5 por presupuesto de AUC ≤ 1 pp |
| 4 · Incertidumbre (MC-Dropout, T = 100) | AUC de la media 0,7346 (sin coste); varianza casi igual en buenos y malos pagadores (0,00148 frente a 0,00146); sube un 47 % (0,00152 → 0,00222) sin ninguna fuente externa, pero solo con n = 27 |

<table>
<tr>
<td width="50%"><img src="results/figures/06_tuner__equalized_odds_base_vs_fair.png" alt="Equidad en test: base frente a modelo FAIR"><br><sub><b>Equidad en test.</b> Brecha de género, ΔTPR y ΔFPR del modelo base (λ = 0) frente al FAIR (corr², λ = 5); la línea punteada es la brecha real del EDA.</sub></td>
<td width="50%"><img src="results/figures/07_incert__varianza_vs_n_ext_missing.png" alt="Varianza MC-Dropout según fuentes externas ausentes"><br><sub><b>Incertidumbre.</b> Varianza de MC-Dropout según el número de <code>EXT_SOURCE</code> ausentes: plana hasta 2 y repunte con las 3 ausentes (n = 27).</sub></td>
</tr>
</table>

## Cómo funciona

```mermaid
flowchart LR
    A["Home Credit<br/>307.511 × 122"] --> B["02 · Preprocesado<br/>split 70/15/15 sin fuga,<br/>flags de ausencia, 13 features"]
    B --> C["03 · Base<br/>MLP + class_weight"]
    C --> D["04 · Tarea 1<br/>capa DTI + saturación x^p"]
    D --> E["05 · Tarea 2<br/>BCE + λ·D(ŷ, género)"]
    E --> F["06 · Tarea 3<br/>Keras Tuner +<br/>frontera de Pareto"]
    F --> G["07 · Tarea 4<br/>MC-Dropout T=100:<br/>clase + varianza"]
```

1. **Preprocesado** (`02`): split estratificado 70/15/15 (semilla 42), estadísticos solo en train, imputación por mediana
   (gana a KNN: AUC val 0,728 frente a 0,725), flags de ausencia antes de imputar, winsorización y `log1p`.
2. **Base** (`03`): `Dense(64) → Dropout(0,3) → Dense(32) → Dropout(0,3) → sigmoide`, BCE + Adam, `class_weight`
   balanceado (solo el 8,07 % impaga) y parada por `val_auc`.
3. **Capa custom** ([`src/custom_layers.py`](src/custom_layers.py)): DTI = anualidad / (|ingreso| + ε), saturado con un
   exponente entrenable acotado a [0,1; 3] y concatenado como feature 14.
4. **Pérdida FAIR** ([`src/fair_loss.py`](src/fair_loss.py)): el género viaja empaquetado en `y_true = [TARGET, S]` y solo
   se usa en entrenamiento; en inferencia desaparece.
5. **Keras Tuner** ([`src/tuning.py`](src/tuning.py)): busca la topología; λ queda fuera del tuner y se barre aparte con
   3 semillas para trazar la frontera.
6. **Incertidumbre** ([`src/uncertainty.py`](src/uncertainty.py)): MC-Dropout con el dropout activo en inferencia, más un
   segundo modelo que predice el error `|p − y|`; el 10 % de filas con más varianza acumula más error (14,7 % frente a
   12,9 %), útil como alarma para revisión manual.

La teoría de cada tarea está en [`docs/teoria/`](docs/teoria/) y todas las decisiones de diseño, en
[`docs/DECISIONES.md`](docs/DECISIONES.md).

## Reproducir

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab notebooks/
```

- Keras 3 + TensorFlow (todo en `float32`) y Keras Tuner, que necesita `tensorboard` durante la búsqueda.
- El CSV de Home Credit **no se versiona**: descarga `application_train.csv` de
  [Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/overview) y colócalo en `data/` (instrucciones en
  [`data/README.md`](data/README.md)).
- Ejecuta los notebooks en orden; cada uno consume las salidas del anterior:

| Orden | Notebook | Produce |
| ----- | -------- | ------- |
| 01 | `01_EDA.ipynb` | Diagnóstico del dataset |
| 02 | `02_preprocesado.ipynb` | `data/processed/` — `train/val/test.parquet`, `preprocessor.joblib`, contrato `(X, y, s)` |
| 03 | `03_modelo_base.ipynb` | Modelo base sin FAIR (referencia E5) |
| 04 | `04_tarea1_capa_custom.ipynb` | Capa custom DTI integrada en el MLP |
| 05 | `05_tarea2_fair_loss.ipynb` | FAIR loss (3 medidas) + tabla E5 |
| 06 | `06_tarea3_keras_tuner.ipynb` | Keras Tuner + frontera de Pareto; guarda `data/models/06_modelo_compromiso.*` y `results/.../06_tuner__*` |
| 07 | `07_tarea4_incertidumbre.ipynb` | MC-Dropout (T = 100) sobre el modelo de compromiso + 2.º modelo del error; `results/.../07_incert__*` |

- `data/processed/` y `data/models/` se generan en local y no están en el repositorio.

## Estructura

```
fair-credit-risk-nn/
├── notebooks/
│   ├── 01_EDA.ipynb                    # EDA orientado a las 4 tareas
│   ├── 02_preprocesado.ipynb           # pipeline sin fuga (D-P.1 a D-P.7)
│   ├── 03_modelo_base.ipynb            # modelo base sin FAIR (referencia E5)
│   ├── 04_tarea1_capa_custom.ipynb     # Tarea 1 — capa del ratio de endeudamiento
│   ├── 05_tarea2_fair_loss.ipynb       # Tarea 2 — FAIR loss con 3 medidas
│   ├── 06_tarea3_keras_tuner.ipynb     # Tarea 3 — Keras Tuner + Pareto (E2)
│   └── 07_tarea4_incertidumbre.ipynb   # Tarea 4 — clase + varianza (E3)
├── src/
│   ├── custom_layers.py                # DebtRatioSaturatingLayer
│   ├── fair_loss.py                    # corr², HSIC y MMD diferenciables
│   ├── tuning.py                       # búsqueda de topología con Keras Tuner
│   └── uncertainty.py                  # mc_dropout_predict, estabilidad_T, calibración, modelo del error
├── results/
│   ├── figures/                        # gráficas (Pareto, equalized odds, incertidumbre, curvas de pérdida)
│   └── tables/                         # Pareto, barridos por semilla, base vs mejor FAIR, incertidumbre en test
├── report/
│   ├── Taller_B4_T1_informe.pdf        # documento de entrega
│   ├── Taller_B4_T1_informe.html
│   ├── Taller_B4_T1_presentacion.pptx
│   ├── assets/                         # figuras usadas en el informe
│   └── _build/                         # secciones HTML y scripts que montan informe y presentación
├── docs/
│   ├── INDEX.md                        # índice de fuentes y teoría
│   ├── DECISIONES.md                   # registro de decisiones de diseño
│   ├── CONVENCIONES_MODELADO.md        # convenciones comunes de los notebooks 03–07
│   └── teoria/                         # un documento por tarea + dependencia y confiabilidad
├── data/README.md                      # cómo obtener el dataset (el CSV no se versiona)
├── Taller_B4_T1.pdf                    # enunciado
├── requirements.txt
└── LICENSE
```

## Créditos y licencia

Gonzalo de Ramón, Alonso Díaz y Óscar Romero Quincoces. Enunciado del máster MIAX; datos de la competición
[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/overview) de Kaggle (no
redistribuidos). Licencia MIT.

Proyecto académico: el modelo no está pensado para decisiones de crédito reales.

<details>
<summary>Notas de la entrega</summary>

**Taller B4-T1 — Diseño de Redes Confiables (Justicia e Incertidumbre).** Grupos de 3 estudiantes; entrega el 25 de
junio a las 18:00 por el aula virtual (repositorio de GitHub + documento PDF) y presentación de 5 minutos ese mismo día.

**Las 4 tareas del enunciado**

1. **Arquitectura customizada** (`src/custom_layers.py`): capa que calcula internamente el ratio de endeudamiento
   combinando variables financieras de entrada y aplica una saturación o restricción matemática antes de las capas densas.
2. **Aprendizaje justo — FAIR loss** (`src/fair_loss.py`): función de coste que combina el error de clasificación con una
   penalización por dependencia estadística entre la predicción y `CODE_GENDER`.
3. **AutoML — Keras Tuner** (`src/tuning.py`): búsqueda de la topología óptima explorando el trade-off precisión–justicia
   sobre la frontera de Pareto (AUC frente a dependencia FAIR).
4. **Incertidumbre** (`src/uncertainty.py`): la predicción sobre test devuelve la clase y su varianza.

**Estado del proyecto (2026-06-23).** Las 4 tareas están cerradas y ejecutadas (notebooks 01–07).

- ✅ **Andamiaje del repo y teoría.** Documentación por tarea en `docs/teoria/` (seis documentos: uno por cada tarea más
  apoyo transversal de dependencia y contexto de redes confiables).
- ✅ **Dataset verificado.** Home Credit oficial (307.511 × 122), documentado en `data/README.md`. Solo en local; no se
  versiona.
- ✅ **EDA avanzado** (`notebooks/01_EDA.ipynb`), orientado a las 4 tareas.
- ✅ **Preprocesado completo** (`notebooks/02_preprocesado.ipynb`): split train/val/test sin fuga, flags de ausencia,
  centinela `DAYS_EMPLOYED`, winsorización, `log1p`, `DAYS_BIRTH` (edad) y contrato de salida `(X, y, s)` por corte. Las
  decisiones D-P.1 a D-P.7 están confirmadas, con la D-P.2 cerrada por experimento (gana la imputación por mediana; ver
  *Anexo D-P.2* del notebook).
- ✅ **Registro de decisiones** en `docs/DECISIONES.md`.
- ✅ **Modelo base** (`notebooks/03_modelo_base.ipynb`): MLP de referencia sin FAIR ni capa custom (λ = 0), compilado con
  BCE + Adam + AUC, `class_weight` balanceado, parada por `val_auc` (`restore_best_weights`) y auditoría de equidad por
  group gap M−F. Es la línea base del «base vs mejor FAIR» (E5) y monta el dropout que reutilizan Keras Tuner (06) y
  MC-Dropout (07). Decisiones D-MB.1 a D-MB.5 confirmadas.
- ✅ **Tarea 1 — Capa custom** (`notebooks/04_tarea1_capa_custom.ipynb`): `DebtRatioSaturatingLayer` (DTI + saturación
  `x^p` entrenable) integrada en el MLP. AUC test 0,7437 y brecha 5,33 pp, prácticamente igual que la base (la versión
  anterior de este README daba AUC ≈ 0,745 y «mejora del group gap»; las cifras correctas, 0,7437 y 5,33 pp, son las de la salida del notebook y coinciden con el informe).
- ✅ **Tarea 2 — FAIR loss** (`notebooks/05_tarea2_fair_loss.ipynb`): `L = BCE(ŷ, TARGET) + λ·D(ŷ, S)` con corr²
  (principal), HSIC y MMD, diferenciables sobre la probabilidad sigmoide. El género viaja en `y_true = [TARGET, S]`
  (patrón D-2.5). Alimenta el barrido de λ y la tabla E5. Decisiones D-2.x confirmadas. En el barrido aislado de este
  notebook ganó MMD con λ = 10; en el integrado de la Tarea 3, corr² con λ = 5.
- ✅ **Tarea 3 — Keras Tuner** (`notebooks/06_tarea3_keras_tuner.ipynb`): RandomSearch ≈ Hyperband (empate técnico, se
  elige RandomSearch) sobre la capa custom DTI. Backbone: 1 capa, 64 unidades, dropout 0,3, relu, lr ≈ 0,0072. Frontera de
  Pareto con las 3 medidas y la FAIR loss real; compromiso por presupuesto de AUC: corr², λ* = 5. Modelo persistido en
  `data/models/06_modelo_compromiso.{weights.h5,json}` (local). Artefactos con prefijo `06_tuner__`. Decisiones D-3.1 a
  D-3.4 confirmadas.
- ✅ **Tarea 4 — Incertidumbre** (`notebooks/07_tarea4_incertidumbre.ipynb`): hereda el modelo de compromiso del 06 y
  produce clase + varianza por MC-Dropout (T = 100, sin coste de AUC) más el 2.º modelo del error `|p − y|`. Entregable E3
  (varianza buen frente a mal pagador) + cruce D-4.3 con `N_EXT_MISSING` (+47 % solo en el extremo sin las 3 fuentes
  externas, n = 27, Spearman global ≈ 0), calibración/alarma y τ por coste (τ = 0,66 con C_FN = 5). Decisiones D-4.1 a
  D-4.5 confirmadas.

**Material no versionado.** `docs/_fuentes/` (apuntes de clase y lecturas del profesor) se conserva solo en local por
protección de datos.

</details>
