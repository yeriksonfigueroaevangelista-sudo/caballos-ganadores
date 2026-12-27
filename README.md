# Predicción del Caballo Ganador (Regresión)

Proyecto de Machine Learning paso a paso para predecir al caballo ganador de cada carrera mediante **modelos de regresión sobre rendimiento continuo** (`speed_mps` y/o `delta_to_race_mean`), ordenando los resultados dentro de cada carrera para obtener el ranking y probabilidades de victoria.

## Continuidad y Bitácora

Toda la historia técnica del proyecto —qué archivos fabricamos, cómo funciona cada uno, hallazgos de los datos, métricas y próximo paso exacto— se mantiene actualizada en **[BITACORA.md](BITACORA.md)**.

## Dataset incluido

| Archivo | Filas | Descripción |
| :--- | ---: | :--- |
| `horses.csv` | 40 | Atributos estáticos de los caballos (edad, peso, `top_speed_rating`, `stamina_rating`, etc.) |
| `jockeys.csv` | 15 | Perfil de los jinetes (experiencia, peso base, `career_win_rate_pct`) |
| `races.csv` | 700 | Metadatos de carreras (`2023-01-07` a `2026-01-29`: pista, distancia, superficie, clima, condición) |
| `race_results.csv` | 7,054 | Resultados históricos por caballo (`finish_position`, `finish_time_sec`, `won`, `odds`, `avg_finish_last5`) |
| `upcoming_race_info.csv` | 1 | Información de la carrera futura `R_NEXT` (`2026-12-12`, Blue Meadow, 2000 m, Turf, Rainy, Soft) |
| `upcoming_race_entries.csv` | 10 | Participantes de `R_NEXT` (**sin columna `odds`**) |

## Estructura objetivo

```text
caballos-ganadores/
├── horses.csv ... upcoming_race_entries.csv   # Datos originales (solo lectura)
├── BITACORA.md                                # Registro vivo del proyecto
├── README.md                                  # Este resumen
├── .gitignore
├── requirements.txt                           # Dependencias verificadas (Anaconda Python 3.13.9)
├── src/                                       # Módulos Python (Pasos 2–8)
├── reports/                                   # Gráficos EDA, métricas y predicciones
└── models/                                    # Mejor modelo serializado
```

## Entorno de ejecución

Se utiliza el entorno de **Anaconda** local (`C:\Users\UserGPC\anaconda3\python.exe`), que ya incluye `pandas 2.3.3`, `scikit-learn 1.7.2`, `numpy`, `matplotlib`, `scipy` y `joblib`.
