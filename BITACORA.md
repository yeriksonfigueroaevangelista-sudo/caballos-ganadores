# Bitácora del Proyecto — Predicción del Caballo Ganador

Documento vivo para mantener **continuidad total** del proyecto: qué se ha fabricado, cómo funciona cada pieza, qué hallazgos guían las decisiones, qué falta y cuál es el siguiente paso exacto.

> **Regla de trabajo:** Avanzamos **un paso pequeño por vez**, verificando cada pieza antes de pasar a la siguiente y actualizando esta bitácora al cerrar cada paso.

---

## 1. Resumen ejecutivo y arquitectura del enfoque

- **Objetivo:** Predecir el caballo ganador de cada carrera (`race_id`) y generar el ranking para la carrera futura `R_NEXT` (`2026-12-12`, Blue Meadow, 2000 m, Turf, Rainy, Soft, 10 caballos).
- **Evaluación de la propuesta original (regresión):**
  - **Qué corregir:** No haremos regresión directa sobre `won` (0/1) porque genera valores fuera de `[0, 1]` e ignora la competencia dentro de cada carrera. Tampoco evaluaremos solo R² sobre `finish_time_sec` crudo (la distancia explica casi todo el R² sin garantizar acertar el ganador).
  - **Solución adoptada:** **Regresión sobre rendimiento continuo normalizado**:
    - Target principal: `speed_mps = distance_m / finish_time_sec` (rango estable `15.73`–`17.16 m/s`).
    - Target alternativo a comparar: `delta_to_race_mean` (`finish_time_sec - promedio_de_la_carrera`, `std = 1.01 s`).
  - **Regla de decisión por carrera:** Se predice la velocidad de cada caballo de la carrera y se elige ganador a `argmax(speed_mps_pred)` (ordenando 1.º a N.º). Opcionalmente se convierten los puntajes en probabilidades mediante *softmax* calibrado en validación.
  - **Challenger (Paso 7):** Compararemos el mejor regresor contra un modelo de clasificación/ranking solo para referencia.
- **Métricas clave:**
  - De regresión: `MAE`, `RMSE`, `R²`.
  - De negocio/decisión por carrera: **Top-1 Accuracy (ganador acertado)**, **Top-3 Accuracy (podio)**, **MRR** y **correlación de Spearman** promedio por carrera.
- **Repositorio GitHub:** `https://github.com/yeriksonfigueroaevangelista-sudo/caballos-ganadores.git` (rama `main`).
- **Entorno Python:** `C:\Users\UserGPC\anaconda3\python.exe` — **Python `3.13.9`** (`pandas 2.3.3`, `numpy 2.3.5`, `scikit-learn 1.7.2`, `matplotlib 3.10.6`, `scipy 1.16.3`, `joblib 1.5.2`, `seaborn 0.13.2`, `statsmodels 0.14.5`). No están instalados `xgboost`, `lightgbm` ni `catboost` (no se necesitan por ahora; `scikit-learn` trae `HistGradientBoostingRegressor`, `Ridge`, `RandomForestRegressor`, etc.).

---

## 2. Hallazgos reales del dataset (diagnóstico inicial)

Exploración realizada antes de escribir código de modelado (solo lectura, con librería estándar de Python):

### Integridad de los 6 CSV
- **Sin duplicados** en ninguno de los 6 archivos, ni en llaves compuestas `(race_id, horse_id)`, `(race_id, post_position)`, `(race_id, jockey_id)`, `(race_id, finish_position)`.
- **1 ganador exacto** en cada una de las 700 carreras (`finish_position == 1` equivale siempre a `won == 1`).
- **Orden 100% monótono:** en las 700 carreras, menor `finish_time_sec` siempre corresponde a mejor `finish_position`.
- **Nulos detectados (solo en `race_results.csv`):**
  - `avg_finish_last5`: **40 nulos** (exactamente la primera carrera de cada uno de los 40 caballos). Validado al 100% contra recálculo causal (diferencia máxima `0.0033` por redondeo).
  - `finish_time_sec`: **77 nulos** (incluye **4 ganadores**). Se conservan para historial causal y se excluyen solo al entrenar el target continuo.
  - `odds`: **98 nulos** (incluye 4 ganadores; además **1,777** valores truncados en `80.0`).
- **Rango de fechas:** históricas de `2023-01-07` a `2026-01-29`. **Brecha temporal:** `R_NEXT` es `2026-12-12` (~10.5 meses después; tener presente como limitación).

### Trampas y señales importantes detectadas
1. **`odds` NO disponible en `upcoming_race_entries.csv`:** tiene correlación `+0.803` con `delta_to_mean`, pero **no se usará como feature**. Solo sirve como benchmark externo de mercado en validación/test.
2. **Posible *leakage* en `jockeys.career_win_rate_pct`:** correlación de **`0.801`** con el win-rate observado en todo `2023–2026`. En el Paso 6 compararemos el modelo **con y sin** esta columna, priorizando tasas estrictamente causales (solo carreras previas).
3. **Interacción fuerte `stamina_rating × distance_m`:** la correlación global de `stamina_rating` con `delta_to_mean` parece nula (`-0.030`), pero cambia de signo con la distancia:
   - `1000 m`: `+0.111` (más lento)
   - `1600 m`: `+0.060`
   - `2000 m`: **`-0.134`** (más rápido) — **misma distancia que `R_NEXT`**
   - `2400 m`: **`-0.306`** (mucho más rápido)
4. **Afinidades caballo × contexto:**
   - `std(media del caballo en delta_spd)` = `0.1369 m/s`
   - `std(residuo caballo × track_condition)` = `0.0423 m/s`
   - `std(residuo caballo × distancia)` = `0.0380 m/s`
   - `std(residuo caballo × superficie)` = `0.0164 m/s`
5. **Trampa categórica en `color`:** `Palomino` solo tiene **1 caballo (`H030`)**, el más lento (`top_speed_rating = 53.9`). No usar `color` sin agrupar para evitar sobreajuste.
6. **Margen cerrado al ganador:** la mediana entre 1.º y 2.º lugar es **0.45 s** (180/687 carreras completas tienen margen `< 0.2 s`).

### Baselines de referencia (dataset completo histórico)
| Baseline | Top-1 Accuracy | Detalle |
| :--- | ---: | :--- |
| Azar | **10.1%** | Promedio de `1 / num_runners` |
| Mayor `top_speed_rating` (ingenuo) | **46.4%** | 325 / 700 carreras |
| Favorito de mercado (`odds` mínimo) | **69.6%** | 421 / 605 carreras completas (**solo benchmark**; desempate por orden de salida en pandas) |

### Alertas del entorno local resueltas
- Existía un repo Git vacío accidental en `C:\Users\UserGPC\.git`. **No se toca ni se hace commit ahí**; inicializamos un repo Git propio y aislado dentro de `C:\Users\UserGPC\Downloads\archive (1)`.
- `~/.gitconfig` tenía un salto de línea al inicio de `user.email`. Se fija `user.email` limpio de forma **local** dentro de este repositorio.

---

## 3. Inventario de archivos fabricados

| Archivo | Paso | Estado | Cómo funciona / Para qué sirve |
| :--- | :---: | :---: | :--- |
| `.gitignore` | 0 | Creado | Evita subir caché de Python (`__pycache__`, `*.pyc`), entornos virtuales (`.venv/`), archivos temporales y credenciales. Los 6 CSV originales sí se versionan (~334 KB total) para reproducibilidad. |
| `README.md` | 0 | Creado | Portada del repositorio en GitHub: objetivo, tabla de CSVs, estructura objetivo, entorno de Python y enlace a esta bitácora. |
| `BITACORA.md` | 0 | Creado / Vivo | Este registro vivo de continuidad: arquitectura, hallazgos, inventario de cada archivo creado, historial de avances, métricas y próximo paso. |
| `requirements.txt` | 1 | Creado | Fija las versiones exactas verificadas en Anaconda (`Python 3.13.9`) para que cualquiera pueda reproducir el proyecto con `pip install -r requirements.txt`. |
| `src/__init__.py` | 2 | Creado | Convierte `src/` en un paquete Python importable con `python -m src.<modulo>`. |
| `src/config.py` | 2 | Creado | Fuente única de verdad para rutas de los 6 CSV, semilla (`42`), split temporal (`70/15/15`), targets (`speed_mps`, `delta_to_race_mean`) y listas explícitas *anti-leakage* (`FORBIDDEN_FEATURES`, `SUSPECT_STATIC_FEATURES`, `TRAP_CATEGORICAL_FEATURES`). |
| `src/data_loader.py` | 2 | Creado | Carga los 6 CSV, renombra columnas homónimas (`horse_weight_kg`, `jockey_base_weight_kg`), ejecuta 15+ aserciones de integridad (llaves, nulos, 1 ganador/carrera, monotonicidad tiempo-posición, ausencia de `odds` en `R_NEXT`) y construye `history_df` (7,054 × 33) + `upcoming_df` (10 × 27) con targets continuos. |
| `src/eda.py` | 3 | Creado | Genera 5 gráficos PNG de alta resolución y el reporte markdown `reports/eda_summary.md` de forma reproducible. |
| `reports/01_target_and_margins.png` | 3 | Generado | Compara `finish_time_sec` crudo vs `speed_mps` normalizado y muestra el margen ganador 2.º − 1.º (`mediana = 0.45 s`). |
| `reports/02_stamina_speed_by_distance.png` | 3 | Generado | Demuestra la inversión de `stamina_rating` al subir la distancia (`+0.111` en 1000 m → `-0.134` en 2000 m / `R_NEXT` → `-0.306` en 2400 m). |
| `reports/03_feature_correlations.png` | 3 | Generado | Ranking de correlaciones con `speed_mps`, marcando `odds` (prohibida) y `career_win_rate_pct` (sospechosa de fuga). |
| `reports/04_context_and_horse_affinities.png` | 3 | Generado | Efecto de condición, superficie, posición de partida y desviación estándar de afinidades caballo × contexto. |
| `reports/05_r_next_profile.png` | 3 | Generado | Mapa `top_speed_rating` vs `stamina_rating` (color = `avg_finish_last5`) de los 10 caballos de `R_NEXT`. |
| `reports/eda_summary.md` | 3 | Generado | Reporte consolidado en Markdown con los 5 gráficos incrustados y todas las tablas exactas (visible en GitHub). |
| `src/metrics.py` | 4 | Creado | Implementa split temporal estricto (`temporal_race_split` 70/15/15 con asserts *anti-leakage*), métricas de regresión (`MAE`, `RMSE`, `R²`), ranking por carrera (`Top-1`, `Top-3`, `MRR`, `Spearman`), `softmax_race_probs` y evaluación de baselines en Val y Test. |
| `src/baseline.py` | 5 | Creado | Primer regresor extremo a extremo (`Ridge(alpha=10)`) sobre features básicas limpias (assert bloqueando `odds`, `color`, `career_win_rate_pct` e IDs). Compara `speed_mps` vs `delta_to_race_mean` únicamente en Val y exporta `reports/baseline_results.csv`. |
| `reports/baseline_results.csv` | 5 | Generado | Tabla numérica con las métricas exactas del baseline en Val para comparar contra los modelos mejorados en Pasos 6–7. |
| `src/features.py` | 6 | Creado | Motor de features 100% causal (iteración carrera por carrera): interacciones físicas (`stamina_rating × distance_m`, etc.), historiales Bayesianos/EWMA de caballo y jinete, afinidades `caballo × condición/distancia/superficie/pista`, features relativas a la carrera, test automático *anti-leakage* y ablación en Val. |
| `reports/feature_ablation.csv` | 6 | Generado | Resultados exactos de la ablación progresiva por grupo de features en Val (incluyendo descarte de `career_win_rate_pct`). |
| `src/train.py` | 7 | Creado | Compara 12 configuraciones de regresores (`Ridge`, `Huber`, `ElasticNet`, `HistGBR`, `RandomForest`, `ExtraTrees`) en 2 targets + *challenger* `LogisticRegression`, calibra temperatura *softmax* en Val, evalúa **una sola vez en Test**, genera diagnóstico/análisis de errores y guarda el modelo reentrenado en las 700 carreras. |
| `reports/model_comparison_val.csv` | 7 | Generado | Ranking completo de los 25 experimentos evaluados en Val (`MRR`, `Spearman`, `Top-1`, `Top-3`, `MAE`, `R²`). |
| `reports/final_test_metrics.csv` | 7 | Generado | Tabla final en Test (105 carreras intactas): ingenuo vs baseline vs mejor regresor vs *challenger* vs `odds`. |
| `reports/error_analysis_test.csv` | 7 | Generado | Detalle de las 49 carreras de Test donde el ganador no fue nuestro #1 (41/49 quedaron en Top-3). |
| `reports/06_model_diagnostics.png` | 7 | Generado | 4 paneles en Test: real vs predicho, residuos, top-15 importancia por permutación y curva de calibración *softmax*. |
| `models/best_model.joblib` | 7 | Guardado | Bundle serializado (`4.96 MB`) del `RandomForest(d=8)` ganador reentrenado en las `6,977` filas válidas de las 700 carreras + `temperature=0.0727` y metadatos. |
| `src/predict_upcoming.py` | 8 | Creado | Carga `models/best_model.joblib`, calcula features causales de `R_NEXT`, verifica 0 nulos y suma de probabilidades = `100%`, y exporta el ranking 1–10 en CSV y PNG. |
| `reports/upcoming_prediction.csv` | 8 | Generado | Predicción final completa para los 10 caballos de `R_NEXT` con velocidad, tiempo estimado, probabilidad y drivers causales. |
| `reports/07_upcoming_prediction.png` | 8 | Generado | Visualización en 2 paneles de probabilidades calibradas y margen en segundos respecto al #1 para `R_NEXT`. |

---

## 4. Hoja de ruta y estado de los pasos

- [x] **Paso 0 — Git, GitHub y Bitácora** *(commit `ab43acf`)*
- [x] **Paso 1 — Verificar entorno Python y `requirements.txt`** *(commit `71a3308`)*
- [x] **Paso 2 — `src/config.py` y `src/data_loader.py` (carga e integridad)** *(commit `15a77e0`)*
- [x] **Paso 3 — `src/eda.py` (gráficos exploratorios en `reports/`)** *(commit `b97dfaf`)*
- [x] **Paso 4 — `src/metrics.py` (split temporal estricto + métricas de ranking)** *(commit `f889144`)*
- [x] **Paso 5 — Baseline regresor extremo a extremo (`Ridge` sobre `speed_mps`)** *(commit `40f5cd3`)*
- [x] **Paso 6 — `src/features.py` (features causales, interacciones, ablación y test *anti-leakage*)** *(commit `204157f`)*
- [x] **Paso 7 — `src/train.py` (comparativa de regresores + *challenger* + calibración *softmax* + test final)** *(commit `da27725`)*
- [x] **Paso 8 — `src/predict_upcoming.py` (predicción de `R_NEXT` y cierre)** *(completado)*

---

## 5. Registro cronológico de sesiones y cambios

### 2026-12-27 — Diagnóstico inicial y Paso 0 (GitHub + Bitácora)
- **Hecho:**
  - Inspección completa de los 6 CSV y perfilado de integridad, correlaciones, nulos, baselines e interacciones (`stamina_rating × distance_m`, `caballo × track_condition`, `odds`, `career_win_rate_pct`).
  - Verificación del entorno Python: `anaconda3` (`pandas 2.3.3`, `scikit-learn 1.7.2`) listo; `git 2.54.0` + Git Credential Manager `2.7.3` listos.
  - Plan técnico aprobado por el usuario (`caballos-ganadores.git`).
  - Creados `.gitignore`, `README.md` y `BITACORA.md`.
  - Inicialización de repo Git aislado en rama `main` dentro de `archive (1)` y configuración local de autor y remoto `origin`.
- **Pendiente inmediato al cerrar este paso:** Pasar al **Paso 1** (`requirements.txt` y verificación reproducible de paquetes en Anaconda).

### 2026-12-27 — Paso 1 (Entorno Python y `requirements.txt`)
- **Hecho:**
  - Verificadas versiones exactas en `C:\Users\UserGPC\anaconda3\python.exe` (`Python 3.13.9`): `pandas 2.3.3`, `numpy 2.3.5`, `scikit-learn 1.7.2`, `matplotlib 3.10.6`, `scipy 1.16.3`, `joblib 1.5.2`, `seaborn 0.13.2`, `statsmodels 0.14.5`.
  - Confirmado que `xgboost`, `lightgbm` y `catboost` no están instalados (evitamos descargas innecesarias en esta etapa).
  - Creado `requirements.txt` con versiones exactas.
  - Nota de comando estándar: usar `& "C:\Users\UserGPC\anaconda3\python.exe"` (porque el `python` del PATH apunta a un venv distinto sin librerías de ML).

### 2026-12-27 — Paso 2 (`src/config.py` y `src/data_loader.py`)
- **Hecho:**
  - Creados `src/__init__.py`, `src/config.py` y `src/data_loader.py`.
  - Ejecutado `& "C:\Users\UserGPC\anaconda3\python.exe" -m src.data_loader`: **VALIDACIÓN DE DATOS OK**.
  - Resultado exacto:
    - Histórico: `7,054` filas × `33` cols (`700` carreras, `2023-01-07` → `2026-01-29`).
    - Targets continuos válidos: `6,977` (`77` nulos en `finish_time_sec`, 4 de ellos ganadores; se conservan para historiales causales).
    - `speed_mps`: `min=15.733`, `med=16.459`, `max=17.159`.
    - `delta_to_race_mean`: `min=-4.370`, `std=1.009`, `max=3.536`.
    - Próxima carrera (`R_NEXT`, `2026-12-12`): `10` filas × `27` cols.
    - Exactamente `27` columnas compartidas y `6` solo en histórico (`delta_to_race_mean`, `finish_position`, `finish_time_sec`, `odds`, `speed_mps`, `won`), coincidentes al 100% con `FORBIDDEN_FEATURES`.

### 2026-12-27 — Paso 3 (`src/eda.py` y `reports/`)
- **Hecho:**
  - Creado `src/eda.py` y ejecutado con `& "C:\Users\UserGPC\anaconda3\python.exe" -m src.eda`.
  - Generados 5 PNGs (`01_target_and_margins.png` a `05_r_next_profile.png`) y `reports/eda_summary.md`.
  - Inspección visual completada: ajustadas posiciones de etiquetas en `02_stamina_speed_by_distance.png` y `05_r_next_profile.png` para evitar solapamientos.
  - Nota de exactitud: corregido el benchmark de favorito de mercado (`odds` mínimo) de `68.8%` a **`69.6%`** (`421/605`), ya que la comprobación inicial con tuplas `(odds, won)` desempataba siempre a favor de `won=0`.
  - Lectura deportiva preliminar en `R_NEXT` (2000 m, Turf, Soft): tensión clara entre `H001 Brave Flash` (máxima velocidad `85.7`, `last5=2.2`, pero menor resistencia `60.3`), `H019 Noble Arrow` (`last5=2.0`, equilibrado `75.8`/`68.9`) y `H032 Thunder Blaze` (alta resistencia `79.8`, velocidad `75.2`).

### 2026-12-27 — Paso 4 (`src/metrics.py`)
- **Hecho:**
  - Creado `src/metrics.py` y ejecutado con `& "C:\Users\UserGPC\anaconda3\python.exe" -m src.metrics`.
  - **Split temporal estricto (70/15/15 por carrera, sin solapamiento de fechas ni `race_id`):**
    - `Train`: `490` carreras | `4,947` filas (`2023-01-07` → `2025-02-27`).
    - `Val`: `105` carreras | `1,061` filas (`2025-03-01` → `2025-08-14`).
    - `Test`: `105` carreras | `1,046` filas (`2025-08-16` → `2026-01-29`).
  - **Baselines de referencia:**
    - `Val` — Azar: Top-1 `10.1%` / Top-3 `30.3%` · `top_speed_rating`: Top-1 **`46.7%`** / Top-3 `82.9%` / MRR `0.658` / Spearman `0.680` · `odds` *(benchmark)*: Top-1 **`68.5%`** / Top-3 `96.7%` / MRR `0.820` / Spearman `0.853` (`n=92`).
    - `Test` — Azar: Top-1 `10.2%` / Top-3 `30.7%` · `top_speed_rating`: Top-1 **`40.0%`** / Top-3 `84.8%` / MRR `0.628` / Spearman `0.709` · `odds` *(benchmark)*: Top-1 **`76.8%`** / Top-3 `94.9%` / MRR `0.860` / Spearman `0.841` (`n=99`).

### 2026-12-27 — Paso 5 (`src/baseline.py`)
- **Hecho:**
  - Creado y ejecutado `src/baseline.py` (`Ridge(alpha=10)` sin `odds`, `color`, `career_win_rate_pct` ni IDs), evaluado **solo en Val** (`n=105`, Test reservado):
    - `speed_mps`: `MAE=0.0963` | `RMSE=0.1220` | `R²=0.574` | **Top-1 `46.7%`** | Top-3 `81.9%` | MRR `0.658` | Spearman `0.709`.
    - `delta_to_race_mean`: `MAE=0.5281` | `RMSE=0.6790` | `R²=0.511` | **Top-1 `47.6%`** | Top-3 `82.9%` | MRR `0.660` | Spearman `0.710`.
  - **Diagnóstico clave:** `stamina_rating` no entra ni en el top 10 de coeficientes porque el modelo lineal aún no tiene `stamina_rating × distance_m`, ni afinidad `caballo × condición/distancia`, ni historial causal del caballo/jinete. Hay **~21 puntos de brecha** hasta el favorito de mercado en Val (`68.5%`, Spearman `0.853`).

### 2026-12-27 — Paso 6 (`src/features.py`)
- **Hecho:**
  - Creado y ejecutado `src/features.py` con iteración estrictamente cronológica carrera por carrera.
  - **Test automático *anti-leakage*:** **OK** (carrera sonda `R0351`; `351` carreras previas/propia bit-for-bit idénticas al corromper tiempos y ganador; sensibilidad confirmada en carreras posteriores).
  - **Nulos en `R_NEXT` con todas las features:** **ninguno**.
  - **Ablación en Val (`Ridge alpha=25`, Test reservado):**
    - `speed_mps`: `01_base` (`R²=0.574`, Top-1 `45.7%`, Top-3 `81.9%`, Spearman `0.710`) → `03_+historial_causal` (`R²=0.721`, **Top-1 `53.3%`**, **Top-3 `91.4%`**, Spearman `0.813`) → `05_+relativas_carrera` (**`R²=0.739`**, **`MAE=0.0761`**, Top-3 `91.4%`, **Spearman `0.822`**).
    - `delta_to_race_mean`: `01_base` (`R²=0.511`, MAE `0.5280`, Spearman `0.710`) → `05_+relativas_carrera` (**`R²=0.726`**, **MAE `0.4023 s`**, Top-1 `51.4%`, Spearman `0.816`).
  - **Decisión sobre `career_win_rate_pct` (sospechosa):** **DESCARTADA definitivamente.** No mejora ranking ni Spearman sobre nuestras features causales (`49.5% → 49.5%` en `speed_mps`, `51.4% → 50.5%` en `delta_to_race_mean`).

### 2026-12-27 — Paso 7 (`src/train.py`, Test final y modelo guardado)
- **Hecho:**
  - Creado y ejecutado `src/train.py` (25 modelos evaluados en Val).
  - **Ganador de regresión en Val:** `RandomForest(d=8)` con target `speed_mps` (`MRR=0.729`, `Spearman=0.815`, `Top-1=55.2%`, `R²=0.739`, `temperature=0.0727`).
  - **Evaluación única en Test intacto (`105` carreras):**
    - Mayor `top_speed_rating` (ingenuo): Top-1 `40.0%` | Top-3 `84.8%` | MRR `0.628` | Spearman `0.709`.
    - Baseline `Ridge` (Paso 5): Top-1 `43.8%` | Top-3 `82.9%` | MRR `0.657` | Spearman `0.717`.
    - **Nuestro mejor regresor (`RandomForest(d=8)` sobre `speed_mps`):** **Top-1 `53.3%`** | **Top-3 `92.4%`** | **MRR `0.729`** | **Spearman `0.799`** | `MAE=0.0763` | `RMSE=0.0979` | `R²=0.741` | `log_loss=1.120` | `Brier=0.0581`.
    - *Challenger* `LogReg(C=0.2)` sobre `won`: Top-1 `55.2%` | Top-3 `92.4%` | MRR `0.737` | Spearman `0.805` *(prácticamente empatado con la regresión)*.
    - Favorito de mercado (`odds`, solo benchmark): Top-1 `76.8%` | Top-3 `94.9%` | MRR `0.860` | Spearman `0.841` (`n=99`).
  - **Análisis de errores:** `49/105` errores Top-1 en Test, pero en **`41` de esos `49` (`83.7%`) el ganador real fue Top-3**.
  - **Features más importantes (permutación en Test):** `horse_avg_finish_causal`, `horse_combo_affinity`, `jockey_delta_spd_mean_s`, `top_speed_rating`, `jockey_delta_spd_mean_s_diff_race`, `horse_delta_spd_mean_s`.
  - Guardado `models/best_model.joblib` (`4.96 MB`) reentrenado en las `6,977` filas válidas de las 700 carreras.

### 2026-12-27 — Paso 8 (`src/predict_upcoming.py` y cierre del proyecto)
- **Hecho:**
  - Creado y ejecutado `src/predict_upcoming.py` sobre `R_NEXT` (`2026-12-12`, Blue Meadow, `2000 m`, Turf, Rainy, Soft).
  - Verificaciones superadas: `10` filas, `0` valores nulos en features, suma de probabilidades = **`100.00%`**.
  - **Ranking predicho para `R_NEXT`:**
    1. **`H001` Brave Flash** (`J13`): `16.5485 m/s` (`120.86 s`) · **`25.7%`** (`spd=85.7`, `sta=60.3`, `last5=2.2`, `combo=+0.079`)
    2. **`H019` Noble Arrow** (`J01`): `16.5226 m/s` (`121.05 s`, `+0.19 s`) · **`18.0%`** (`spd=75.8`, `sta=68.9`, `last5=2.0`, `combo=+0.051`)
    3. **`H038` Velvet Pickle** (`J14`): `16.5050 m/s` (`121.18 s`, `+0.32 s`) · **`14.1%`** (`spd=71.5`, `sta=67.4`, `last5=5.8`, `combo=-0.034`; impulsado por jinete fuerte `J14`)
    4. **`H032` Thunder Blaze** (`J04`): `16.4937 m/s` (`121.26 s`, `+0.40 s`) · **`12.1%`** (mejor `combo=+0.124` y `sta=79.8`)
    5. `H022` Pepper Hooves (`7.8%`), 6. `H020` Noble Muffin (`5.9%`), 7. `H029` Silver Whisper (`5.4%`), 8. `H021` Noble Pancake (`5.2%`), 9. `H031` Sunny Dancer (`3.0%`), 10. `H039` Wild Pickle (`2.8%`).
  - Generados `reports/upcoming_prediction.csv` y `reports/07_upcoming_prediction.png`.
  - Actualizados `README.md` y `BITACORA.md` con cierre completo del proyecto.

---

## 6. Dónde quedamos / Próximo paso

- **Estado actual:** **Proyecto v1 completado y publicado en GitHub** (`caballos-ganadores`, Pasos 0–8 cerrados).
- **Limitaciones conocidas / ideas para una v2 futura:**
  1. **Brecha temporal de 317 días** entre la última carrera histórica (`2026-01-29`) y `R_NEXT` (`2026-12-12`).
  2. **Margen cerrado en la punta:** solo `0.19 s` separan al #1 (`H001`) del #2 (`H019`).
  3. **Siguientes mejoras si quieres continuar:** probar `LightGBM`/`XGBoost` con objetivo *LambdaRank*, ensamble `RandomForest + Ridge + LogReg`, ajuste de hiperparámetros con *walk-forward cross-validation* y features de afinidad *jinete × caballo* o *caballo × pista específica*.
