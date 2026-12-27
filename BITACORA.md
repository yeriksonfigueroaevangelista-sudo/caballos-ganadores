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
| Favorito de mercado (`odds` mínimo) | **68.8%** | 416 / 605 carreras completas (**solo benchmark**) |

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

*(Aquí iremos agregando `src/*.py`, gráficos de `reports/`, modelos en `models/` y `reports/upcoming_prediction.csv` a medida que los fabriquemos).*

---

## 4. Hoja de ruta y estado de los pasos

- [x] **Paso 0 — Git, GitHub y Bitácora** *(completado y subido a GitHub: commit `ab43acf` en `origin/main`)*
- [x] **Paso 1 — Verificar entorno Python y `requirements.txt`** *(Python 3.13.9 en Anaconda verificado)*
- [ ] **Paso 2 — `src/config.py` y `src/data_loader.py` (carga e integridad)**
- [ ] **Paso 3 — `src/eda.py` (gráficos exploratorios en `reports/`)**
- [ ] **Paso 4 — `src/metrics.py` (split temporal estricto + métricas de ranking)**
- [ ] **Paso 5 — Baseline regresor extremo a extremo (`Ridge` sobre `speed_mps`)**
- [ ] **Paso 6 — `src/features.py` (features causales, interacciones, ablación y test *anti-leakage*)**
- [ ] **Paso 7 — `src/train.py` (comparativa de regresores + *challenger* + calibración *softmax* + test final)**
- [ ] **Paso 8 — `src/predict_upcoming.py` (predicción de `R_NEXT` y cierre)**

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

---

## 6. Dónde quedamos / Próximo paso

- **Estado actual:** Git/GitHub conectado (`origin/main`) y entorno Python documentado en `requirements.txt`.
- **Próximo paso (Paso 2):** Crear `src/__init__.py`, `src/config.py` (rutas, constantes, semilla y exclusión explícita de columnas con *leakage*/no disponibles) y `src/data_loader.py` (carga y unión validada de los 6 CSV).
