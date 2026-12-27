# Predicción del Caballo Ganador (Regresión)

Proyecto completo de Machine Learning construido paso a paso para predecir al caballo ganador de cada carrera mediante **regresión sobre rendimiento continuo (`speed_mps = distance_m / finish_time_sec`)**, ordenamiento por carrera y probabilidades calibradas (*softmax*).

> **Continuidad y detalle técnico completo:** consulta **[BITACORA.md](BITACORA.md)** (arquitectura, hallazgos, inventario archivo por archivo, decisiones *anti-leakage* y log de cada paso).

## Resultados finales en Test intacto (`105` carreras)

| Sistema | Top-1 | Top-3 | MRR | Spearman |
| :--- | ---: | ---: | ---: | ---: |
| Azar esperado (`1 / num_runners`) | `10.2%` | `30.7%` | — | — |
| Mayor `top_speed_rating` (ingenuo) | `40.0%` | `84.8%` | `0.628` | `0.709` |
| Baseline `Ridge` (sin features causales) | `43.8%` | `82.9%` | `0.657` | `0.717` |
| **Mejor regresor: `RandomForest(d=8)` (`speed_mps`)** | **`53.3%`** | **`92.4%`** | **`0.729`** | **`0.799`** |
| *Challenger* `LogReg(C=0.2)` sobre `won` | `55.2%` | `92.4%` | `0.737` | `0.805` |
| Favorito de mercado (`odds`, solo benchmark, `n=99`) | `76.8%` | `94.9%` | `0.860` | `0.841` |

- **Métricas de regresión del ganador en Test:** `MAE = 0.0763 m/s` · `RMSE = 0.0979 m/s` · `R² = 0.741` · `log_loss = 1.120` · `Brier = 0.0581`.
- De los `49` errores Top-1 en Test, en **`41` (`83.7%`) el ganador real terminó en nuestro Top-3**.
- **Sin `odds`** en entrenamiento ni inferencia (no existe en `upcoming_race_entries.csv`) y sin `career_win_rate_pct` (descartada en ablación).

## Predicción para `R_NEXT` (`2026-12-12`, Blue Meadow, `2000 m`, Turf, Rainy, Soft)

| Pos | Caballo | Jinete | `pred_speed_mps` | Tiempo est. | Probabilidad |
| ---: | :--- | :--- | ---: | ---: | ---: |
| **#1** | `H001` Brave Flash | `J13` Max Weber | `16.5485` | `120.86 s` | **`25.7%`** |
| **#2** | `H019` Noble Arrow | `J01` Ava Reyes | `16.5226` | `121.05 s` | **`18.0%`** |
| **#3** | `H038` Velvet Pickle | `J14` Nia Adeyemi | `16.5050` | `121.18 s` | **`14.1%`** |

Ranking completo (1–10) en **[reports/upcoming_prediction.csv](reports/upcoming_prediction.csv)** y gráfico en **[reports/07_upcoming_prediction.png](reports/07_upcoming_prediction.png)**.

## Estructura del repositorio

```text
caballos-ganadores/
├── horses.csv ... upcoming_race_entries.csv   # 6 CSV originales (solo lectura)
├── BITACORA.md                                # Bitácora viva y guía de continuidad
├── README.md                                  # Este resumen
├── requirements.txt                           # Versiones exactas verificadas (Python 3.13.9)
├── src/
│   ├── __init__.py
│   ├── config.py                              # Rutas, semilla, split y listas anti-leakage
│   ├── data_loader.py                         # Carga, unión y validaciones de integridad
│   ├── eda.py                                 # 5 gráficos + reports/eda_summary.md
│   ├── metrics.py                             # Split temporal 70/15/15 y métricas de ranking
│   ├── baseline.py                            # Baseline Ridge limpio (Paso 5)
│   ├── features.py                            # Features causales + test anti-leakage + ablación
│   ├── train.py                               # Comparativa, calibración, Test y guardado
│   └── predict_upcoming.py                    # Inferencia final sobre R_NEXT
├── reports/                                   # Gráficos PNG, CSVs de métricas y reporte EDA
└── models/
    └── best_model.joblib                      # RandomForest(d=8) reentrenado en 700 carreras
```

## Cómo reproducir todo desde cero

Usando el entorno de Anaconda (`C:\Users\UserGPC\anaconda3\python.exe`):

```powershell
$py = "C:\Users\UserGPC\anaconda3\python.exe"
& $py -m src.data_loader       # Paso 2: integridad de datos
& $py -m src.eda               # Paso 3: gráficos y reports/eda_summary.md
& $py -m src.metrics           # Paso 4: split temporal y baselines
& $py -m src.baseline          # Paso 5: baseline Ridge en Val
& $py -m src.features          # Paso 6: test anti-leakage y ablación en Val
& $py -m src.train             # Paso 7: comparativa, calibración, Test y modelo
& $py -m src.predict_upcoming  # Paso 8: predicción final R_NEXT
```
