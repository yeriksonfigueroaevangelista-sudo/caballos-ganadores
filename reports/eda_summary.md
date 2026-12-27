# Reporte Visual de EDA — Caballos Ganadores

Generado automáticamente por `src/eda.py` (Paso 3). Todos los gráficos se basan en los datos históricos validados (`src/data_loader.py`).

## 1. Targets continuos y margen del ganador

![Targets y márgenes](01_target_and_margins.png)

- **Registros válidos con `speed_mps`:** `6977` de `7054` (`77` nulos en `finish_time_sec`, 4 de ellos ganadores).
- **`speed_mps`:** min `15.733`, mediana `16.459`, max `17.159` m/s.
- **Margen 2.º − 1.º:** mediana `0.45 s`, media `0.56 s`, `< 0.2 s` en **`26.2%`** (`180/687`) de las carreras completas.

## 2. Interacción clave: `stamina_rating × distance_m`

![Interacción por distancia](02_stamina_speed_by_distance.png)

| Distancia (m) | n | `top_speed_rating` | `stamina_rating` | `age_years` | `jockey_weight_kg` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | 1107 | -0.755 | +0.111 | +0.162 | +0.005 |
| 1200 | 1245 | -0.754 | +0.080 | +0.152 | +0.038 |
| 1400 | 1220 | -0.722 | +0.092 | +0.130 | +0.008 |
| 1600 | 1142 | -0.705 | +0.060 | +0.135 | +0.022 |
| 2000 | 1193 | -0.664 | -0.134 | +0.081 | +0.043 |
| 2400 | 1070 | -0.617 | -0.306 | +0.028 | +0.068 |

> **Nota:** En `delta_to_race_mean`, una correlación **negativa** significa **más rápido** que el promedio. A `2000 m` (la distancia de `R_NEXT`) y `2400 m`, `stamina_rating` se vuelve decisiva.

## 3. Correlaciones globales y alertas de fuga

![Correlaciones con speed_mps](03_feature_correlations.png)

| Feature | corr(`speed_mps`) | corr(`delta_to_race_mean`) | corr(`won`) |
| :--- | ---: | ---: | ---: |
| `odds` *(prohibida)* | -0.763 | +0.803 | -0.357 |
| `top_speed_rating` | +0.728 | -0.692 | +0.379 |
| `avg_finish_last5` | -0.714 | +0.682 | -0.361 |
| `career_win_rate_pct` *(sospechosa)* | +0.223 | -0.233 | +0.129 |
| `horse_weight_kg` | -0.138 | +0.136 | -0.004 |
| `age_years` | -0.124 | +0.109 | -0.055 |
| `career_starts` | +0.088 | -0.077 | -0.027 |
| `post_position` | -0.059 | +0.065 | -0.055 |
| `distance_m` | +0.040 | -0.000 | -0.002 |
| `jockey_weight_kg` | -0.028 | +0.032 | -0.020 |
| `years_experience` | +0.027 | -0.023 | +0.018 |
| `jockey_base_weight_kg` | -0.021 | +0.024 | -0.018 |
| `height_hands` | +0.011 | -0.019 | +0.055 |
| `stamina_rating` | -0.007 | -0.030 | +0.061 |

## 4. Contexto y afinidades caballo × entorno

![Contexto y afinidades](04_context_and_horse_affinities.png)

| Efecto / Residuo (`delta_spd`, `n ≥ 10`) | Desv. estándar (m/s) |
| :--- | ---: |
| Caballo (global) | `0.1369` |
| Caballo × Condición | `0.0423` |
| Caballo × Distancia | `0.0380` |
| Caballo × Superficie | `0.0164` |

## 5. Baselines históricos de referencia (Top-1 Accuracy)

| Baseline | Top-1 Accuracy | Detalle |
| :--- | ---: | :--- |
| Azar (1 / num_runners) | **10.1%** | promedio sobre 700 carreras |
| Mayor `top_speed_rating` (ingenuo) | **46.4%** | 325 / 700 carreras |
| Favorito de mercado (`odds` mínimo, **benchmark**) | **69.6%** | 421 / 605 carreras completas |

## 6. Perfil de los 10 caballos de `R_NEXT`

Carrera: `R_NEXT` · `2026-12-12` · `Blue Meadow` · **`2000 m`** · `Turf` · `Rainy` · **`Soft`**

![Perfil R_NEXT](05_r_next_profile.png)

| Post | Caballo | Jinete | `top_speed_rating` | `stamina_rating` | `avg_finish_last5` | `jockey_weight_kg` |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| 1 | `H039` Wild Pickle | `J05` Eli Santos | 78.2 | 69.1 | 4.4 | 57.6 |
| 2 | `H020` Noble Muffin | `J15` Omar Haddad | 68.3 | 62.7 | 7.4 | 54.2 |
| 3 | `H019` Noble Arrow | `J01` Ava Reyes | 75.8 | 68.9 | 2.0 | 54.4 |
| 4 | `H021` Noble Pancake | `J07` Gus Ivanov | 67.6 | 78.7 | 8.0 | 56.3 |
| 5 | `H022` Pepper Hooves | `J09` Ivan Cole | 73.7 | 63.9 | 7.6 | 58.8 |
| 6 | `H032` Thunder Blaze | `J04` Dan Novak | 75.2 | 79.8 | 5.4 | 54.1 |
| 7 | `H038` Velvet Pickle | `J14` Nia Adeyemi | 71.5 | 67.4 | 5.8 | 55.5 |
| 8 | `H031` Sunny Dancer | `J03` Chloe Park | 50.9 | 85.0 | 9.0 | 52.1 |
| 9 | `H029` Silver Whisper | `J02` Ben Carter | 73.5 | 68.8 | 6.0 | 59.3 |
| 10 | `H001` Brave Flash | `J13` Max Weber | 85.7 | 60.3 | 2.2 | 62.3 |
