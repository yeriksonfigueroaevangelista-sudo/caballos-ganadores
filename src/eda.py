"""Análisis exploratorio visual y reproducible (Paso 3).

Genera 5 gráficos en `reports/` y un resumen en `reports/eda_summary.md`
listo para visualizar localmente o directamente en GitHub.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # Renderizado sin interfaz gráfica

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config
from src.data_loader import load_datasets

sns.set_theme(style="whitegrid", context="notebook")


def _compute_winner_margins(history_df: pd.DataFrame) -> pd.Series:
    """Calcula la diferencia en segundos entre el 2.º y el 1.º lugar por carrera."""
    top2 = history_df.loc[
        history_df["finish_position"].isin([1, 2]) & history_df["finish_time_sec"].notna(),
        ["race_id", "finish_position", "finish_time_sec"],
    ]
    piv = top2.pivot(index="race_id", columns="finish_position", values="finish_time_sec").dropna()
    return (piv[2] - piv[1]).rename("margin_sec")


def _plot_targets_and_margins(valid_df: pd.DataFrame, margins: pd.Series) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # 1) finish_time_sec crudo (dominado por distancia)
    sns.boxplot(data=valid_df, x="distance_m", y="finish_time_sec", ax=axes[0], color="#4C78A8")
    axes[0].set_title("Tiempo crudo por distancia\n(dominado por distance_m)")
    axes[0].set_xlabel("Distancia (m)")
    axes[0].set_ylabel("finish_time_sec (s)")

    # 2) speed_mps normalizado
    sns.histplot(valid_df["speed_mps"], bins=40, kde=True, ax=axes[1], color="#2A9D8F")
    axes[1].axvline(valid_df["speed_mps"].median(), color="#E76F51", linestyle="--", label=f"Mediana: {valid_df['speed_mps'].median():.2f} m/s")
    axes[1].set_title("Distribución de speed_mps\n(target continuo normalizado)")
    axes[1].set_xlabel("Velocidad promedio (m/s)")
    axes[1].set_ylabel("Registros")
    axes[1].legend()

    # 3) Margen del ganador (2.º - 1.º)
    sns.histplot(margins, bins=35, kde=True, ax=axes[2], color="#E9C46A")
    med_m = margins.median()
    pct_tight = 100.0 * (margins < 0.2).mean()
    axes[2].axvline(med_m, color="#264653", linestyle="--", label=f"Mediana: {med_m:.2f} s")
    axes[2].axvline(0.2, color="#E63946", linestyle=":", label=f"< 0.2 s: {pct_tight:.1f}% carreras")
    axes[2].set_title("Margen ganador (2.º − 1.º)")
    axes[2].set_xlabel("Segundos de diferencia")
    axes[2].set_ylabel("Carreras")
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "01_target_and_margins.png", dpi=150)
    plt.close(fig)


def _plot_distance_interactions(valid_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cols = ["top_speed_rating", "stamina_rating", "age_years", "jockey_weight_kg"]
    for dist, grp in valid_df.groupby("distance_m"):
        entry = {"distance_m": int(dist), "n": len(grp)}
        for col in cols:
            entry[col] = grp[col].corr(grp["delta_to_race_mean"])
        rows.append(entry)
    corr_dist = pd.DataFrame(rows).sort_values("distance_m").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    labels = {
        "top_speed_rating": "top_speed_rating",
        "stamina_rating": "stamina_rating (se invierte en 2000–2400 m)",
        "age_years": "age_years",
        "jockey_weight_kg": "jockey_weight_kg",
    }
    colors = {
        "top_speed_rating": "#2A9D8F",
        "stamina_rating": "#E76F51",
        "age_years": "#457B9D",
        "jockey_weight_kg": "#9B5DE5",
    }
    for col in cols:
        ax.plot(
            corr_dist["distance_m"],
            corr_dist[col],
            marker="o",
            linewidth=2.3,
            label=labels[col],
            color=colors[col],
        )

    ax.axhline(0, color="#333333", linewidth=1, linestyle="--")
    ax.axvline(2000, color="#E63946", linewidth=1.2, linestyle=":", alpha=0.8)
    ax.text(2015, -0.38, "R_NEXT\n(2000 m)", color="#E63946", fontsize=9, fontweight="bold")
    ax.set_xticks(corr_dist["distance_m"])
    ax.set_title("Correlación con delta_to_race_mean según distancia\n(negativo = MÁS RÁPIDO que el promedio de la carrera)")
    ax.set_xlabel("Distancia (m)")
    ax.set_ylabel("Correlación de Pearson")
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "02_stamina_speed_by_distance.png", dpi=150)
    plt.close(fig)
    return corr_dist


def _plot_feature_correlations(valid_df: pd.DataFrame) -> pd.DataFrame:
    features = [
        "top_speed_rating",
        "avg_finish_last5",
        "career_win_rate_pct",
        "horse_weight_kg",
        "age_years",
        "career_starts",
        "post_position",
        "stamina_rating",
        "jockey_weight_kg",
        "years_experience",
        "jockey_base_weight_kg",
        "height_hands",
        "distance_m",
        "odds",
    ]
    corr_tbl = pd.DataFrame(
        {
            "corr_speed_mps": [valid_df[f].corr(valid_df["speed_mps"]) for f in features],
            "corr_delta_mean": [valid_df[f].corr(valid_df["delta_to_race_mean"]) for f in features],
            "corr_won": [valid_df[f].corr(valid_df["won"]) for f in features],
        },
        index=features,
    )
    corr_tbl = corr_tbl.reindex(corr_tbl["corr_speed_mps"].abs().sort_values().index)

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    bar_colors = []
    for f in corr_tbl.index:
        if f == "odds":
            bar_colors.append("#E63946")  # prohibida (no disponible en R_NEXT)
        elif f == "career_win_rate_pct":
            bar_colors.append("#F4A261")  # sospechosa de fuga estática
        else:
            bar_colors.append("#2A9D8F")

    ax.barh(corr_tbl.index, corr_tbl["corr_speed_mps"], color=bar_colors)
    ax.axvline(0, color="#333333", linewidth=1)
    ax.set_title("Correlación de Pearson con speed_mps\n(Rojo: `odds` prohibida | Naranja: `career_win_rate_pct` sospechosa de fuga)")
    ax.set_xlabel("Correlación con speed_mps")

    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "03_feature_correlations.png", dpi=150)
    plt.close(fig)
    return corr_tbl.iloc[::-1]


def _plot_context_and_affinities(valid_df: pd.DataFrame) -> dict[str, float]:
    df = valid_df.copy()
    df["delta_spd"] = df["speed_mps"] - df.groupby("race_id")["speed_mps"].transform("mean")
    df["dist_grp"] = pd.cut(
        df["distance_m"], bins=[0, 1400, 1600, 3000], labels=["short", "mid", "long"]
    )

    h_mean = df.groupby("horse_id")["delta_spd"].mean()
    def _resid_std(group_cols: list[str], min_n: int = 10) -> float:
        stats = df.groupby(group_cols, observed=True)["delta_spd"].agg(["mean", "count"]).reset_index()
        stats = stats.loc[stats["count"] >= min_n]
        resid = stats["mean"] - stats["horse_id"].map(h_mean)
        return float(np.sqrt(np.mean(resid ** 2)))

    stds = {
        "Caballo (global)": float(np.sqrt(np.mean(h_mean ** 2))),
        "Caballo × Condición": _resid_std(["horse_id", "track_condition"]),
        "Caballo × Distancia": _resid_std(["horse_id", "dist_grp"]),
        "Caballo × Superficie": _resid_std(["horse_id", "surface"]),
    }

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    sns.boxplot(data=df, x="track_condition", y="speed_mps", order=["Firm", "Good", "Soft", "Heavy"], ax=axes[0, 0], color="#457B9D")
    axes[0, 0].set_title("Velocidad por condición de pista")

    sns.boxplot(data=df, x="surface", y="speed_mps", order=["Turf", "Synthetic", "Dirt"], ax=axes[0, 1], color="#2A9D8F")
    axes[0, 1].set_title("Velocidad por superficie")

    post_mean = df.groupby("post_position")["delta_spd"].mean().reset_index()
    sns.barplot(data=post_mean, x="post_position", y="delta_spd", ax=axes[1, 0], color="#F4A261")
    axes[1, 0].axhline(0, color="#333333", linewidth=1)
    axes[1, 0].set_title("Sesgo de posición de partida (delta_spd medio)")
    axes[1, 0].set_ylabel("delta_spd (m/s)")

    labels = list(stds.keys())
    vals = list(stds.values())
    sns.barplot(x=vals, y=labels, ax=axes[1, 1], color="#E76F51")
    for i, v in enumerate(vals):
        axes[1, 1].text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=9)
    axes[1, 1].set_xlim(0, max(vals) * 1.2)
    axes[1, 1].set_title("Desv. estándar de efectos y residuos (m/s, n≥10)")
    axes[1, 1].set_xlabel("m/s")

    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "04_context_and_horse_affinities.png", dpi=150)
    plt.close(fig)
    return stds


def _plot_r_next_profile(upcoming_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 6))
    sc = ax.scatter(
        upcoming_df["top_speed_rating"],
        upcoming_df["stamina_rating"],
        c=upcoming_df["avg_finish_last5"],
        cmap="RdYlGn_r",
        s=220,
        edgecolor="#222222",
        linewidth=1.0,
    )
    label_offsets = {
        "H031": (8, -6),
        "H021": (-92, -6),
        "H032": (8, 4),
        "H038": (-90, -18),
        "H029": (-95, 10),
        "H019": (-6, -26),
        "H039": (8, 6),
        "H020": (-65, -26),
        "H022": (8, -8),
        "H001": (-85, 12),
    }
    for _, row in upcoming_df.iterrows():
        hid = row["horse_id"]
        dx, dy = label_offsets.get(hid, (6, 4))
        ax.annotate(
            f"{hid} {row['name']}\n(last5={row['avg_finish_last5']:.1f})",
            (row["top_speed_rating"], row["stamina_rating"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
            arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.6, "alpha": 0.7},
        )
    ax.set_xlim(48, 91)
    ax.set_ylim(58, 88)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("avg_finish_last5 (menor = mejor forma)")
    ax.set_title("Perfil de los 10 caballos de R_NEXT (2000 m, Turf, Rainy, Soft)")
    ax.set_xlabel("top_speed_rating")
    ax.set_ylabel("stamina_rating")

    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "05_r_next_profile.png", dpi=150)
    plt.close(fig)


def _compute_baselines(history_df: pd.DataFrame) -> dict[str, tuple[float, str]]:
    random_rate = (1.0 / history_df.groupby("race_id")["horse_id"].transform("count")).groupby(
        history_df["race_id"]
    ).first().mean()

    idx_top_speed = history_df.groupby("race_id")["top_speed_rating"].idxmax()
    ts_hits = int(history_df.loc[idx_top_speed, "won"].sum())
    n_races = int(history_df["race_id"].nunique())

    # Carreras con odds completos en todos los corredores
    odds_complete = history_df.groupby("race_id")["odds"].apply(lambda s: s.notna().all())
    complete_ids = odds_complete[odds_complete].index
    sub = history_df.loc[history_df["race_id"].isin(complete_ids)]
    idx_fav = sub.groupby("race_id")["odds"].idxmin()
    fav_hits = int(sub.loc[idx_fav, "won"].sum())

    return {
        "Azar (1 / num_runners)": (100.0 * random_rate, f"promedio sobre {n_races} carreras"),
        "Mayor `top_speed_rating` (ingenuo)": (100.0 * ts_hits / n_races, f"{ts_hits} / {n_races} carreras"),
        "Favorito de mercado (`odds` mínimo, **benchmark**)": (
            100.0 * fav_hits / len(complete_ids),
            f"{fav_hits} / {len(complete_ids)} carreras completas",
        ),
    }


def _write_summary_md(
    history_df: pd.DataFrame,
    upcoming_df: pd.DataFrame,
    margins: pd.Series,
    corr_dist: pd.DataFrame,
    corr_tbl: pd.DataFrame,
    stds: dict[str, float],
    baselines: dict[str, tuple[float, str]],
) -> None:
    lines = [
        "# Reporte Visual de EDA — Caballos Ganadores",
        "",
        "Generado automáticamente por `src/eda.py` (Paso 3). Todos los gráficos se basan en los datos históricos validados (`src/data_loader.py`).",
        "",
        "## 1. Targets continuos y margen del ganador",
        "",
        "![Targets y márgenes](01_target_and_margins.png)",
        "",
        f"- **Registros válidos con `speed_mps`:** `{int(history_df['speed_mps'].notna().sum())}` de `{len(history_df)}` (`77` nulos en `finish_time_sec`, 4 de ellos ganadores).",
        f"- **`speed_mps`:** min `{history_df['speed_mps'].min():.3f}`, mediana `{history_df['speed_mps'].median():.3f}`, max `{history_df['speed_mps'].max():.3f}` m/s.",
        f"- **Margen 2.º − 1.º:** mediana `{margins.median():.2f} s`, media `{margins.mean():.2f} s`, `< 0.2 s` en **`{100*(margins<0.2).mean():.1f}%`** (`{int((margins<0.2).sum())}/{len(margins)}`) de las carreras completas.",
        "",
        "## 2. Interacción clave: `stamina_rating × distance_m`",
        "",
        "![Interacción por distancia](02_stamina_speed_by_distance.png)",
        "",
        "| Distancia (m) | n | `top_speed_rating` | `stamina_rating` | `age_years` | `jockey_weight_kg` |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in corr_dist.iterrows():
        lines.append(
            f"| {int(r['distance_m'])} | {int(r['n'])} | {r['top_speed_rating']:+.3f} | "
            f"{r['stamina_rating']:+.3f} | {r['age_years']:+.3f} | {r['jockey_weight_kg']:+.3f} |"
        )

    lines += [
        "",
        "> **Nota:** En `delta_to_race_mean`, una correlación **negativa** significa **más rápido** que el promedio. A `2000 m` (la distancia de `R_NEXT`) y `2400 m`, `stamina_rating` se vuelve decisiva.",
        "",
        "## 3. Correlaciones globales y alertas de fuga",
        "",
        "![Correlaciones con speed_mps](03_feature_correlations.png)",
        "",
        "| Feature | corr(`speed_mps`) | corr(`delta_to_race_mean`) | corr(`won`) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for feat, r in corr_tbl.iterrows():
        tag = ""
        if feat == "odds":
            tag = " *(prohibida)*"
        elif feat == "career_win_rate_pct":
            tag = " *(sospechosa)*"
        lines.append(
            f"| `{feat}`{tag} | {r['corr_speed_mps']:+.3f} | {r['corr_delta_mean']:+.3f} | {r['corr_won']:+.3f} |"
        )

    lines += [
        "",
        "## 4. Contexto y afinidades caballo × entorno",
        "",
        "![Contexto y afinidades](04_context_and_horse_affinities.png)",
        "",
        "| Efecto / Residuo (`delta_spd`, `n ≥ 10`) | Desv. estándar (m/s) |",
        "| :--- | ---: |",
    ]
    for k, v in stds.items():
        lines.append(f"| {k} | `{v:.4f}` |")

    lines += [
        "",
        "## 5. Baselines históricos de referencia (Top-1 Accuracy)",
        "",
        "| Baseline | Top-1 Accuracy | Detalle |",
        "| :--- | ---: | :--- |",
    ]
    for k, (pct, det) in baselines.items():
        lines.append(f"| {k} | **{pct:.1f}%** | {det} |")

    lines += [
        "",
        "## 6. Perfil de los 10 caballos de `R_NEXT`",
        "",
        f"Carrera: `{upcoming_df['race_id'].iloc[0]}` · `{upcoming_df['date'].iloc[0].date()}` · `{upcoming_df['track'].iloc[0]}` · **`{int(upcoming_df['distance_m'].iloc[0])} m`** · `{upcoming_df['surface'].iloc[0]}` · `{upcoming_df['weather'].iloc[0]}` · **`{upcoming_df['track_condition'].iloc[0]}`**",
        "",
        "![Perfil R_NEXT](05_r_next_profile.png)",
        "",
        "| Post | Caballo | Jinete | `top_speed_rating` | `stamina_rating` | `avg_finish_last5` | `jockey_weight_kg` |",
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for _, r in upcoming_df.sort_values("post_position").iterrows():
        lines.append(
            f"| {int(r['post_position'])} | `{r['horse_id']}` {r['name']} | `{r['jockey_id']}` {r['jockey_name']} | "
            f"{r['top_speed_rating']:.1f} | {r['stamina_rating']:.1f} | {r['avg_finish_last5']:.1f} | {r['jockey_weight_kg']:.1f} |"
        )

    lines += [""]
    (config.REPORTS_DIR / "eda_summary.md").write_text("\n".join(lines), encoding="utf-8")


def run_eda() -> None:
    """Ejecuta el EDA completo y guarda gráficos + resumen markdown en `reports/`."""
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    history_df, upcoming_df, _ = load_datasets()
    valid_df = history_df.dropna(subset=["speed_mps"]).copy()

    margins = _compute_winner_margins(history_df)
    _plot_targets_and_margins(valid_df, margins)
    corr_dist = _plot_distance_interactions(valid_df)
    corr_tbl = _plot_feature_correlations(valid_df)
    stds = _plot_context_and_affinities(valid_df)
    _plot_r_next_profile(upcoming_df)
    baselines = _compute_baselines(history_df)
    _write_summary_md(history_df, upcoming_df, margins, corr_dist, corr_tbl, stds, baselines)

    generated = sorted(p.name for p in config.REPORTS_DIR.iterdir() if p.is_file())
    print("=== EDA VISUAL GENERADO EN reports/ ===")
    for name in generated:
        print(f"  - {name}")


if __name__ == "__main__":
    run_eda()
