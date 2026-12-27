"""Inferencia final sobre la carrera futura `R_NEXT` (Paso 8).

Carga `models/best_model.joblib`, calcula las features causales de `R_NEXT`
usando todo el historial hasta `2026-01-29`, genera ranking 1–10 con
velocidad/tiempo estimado y probabilidades de victoria calibradas (softmax),
y exporta `reports/upcoming_prediction.csv` + `reports/07_upcoming_prediction.png`.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config
from src.data_loader import load_datasets
from src.features import build_feature_tables
from src.metrics import softmax_race_probs

sns.set_theme(style="whitegrid", context="notebook")


def _plot_prediction(pred_df: pd.DataFrame, model_name: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

    labels = [f"#{int(r['rank'])}  {r['horse_id']} {r['name']}" for _, r in pred_df.iterrows()]
    colors = ["#2A9D8F" if i == 0 else ("#E9C46A" if i < 3 else "#8D99AE") for i in range(len(pred_df))]

    # 1) Probabilidad de victoria calibrada
    axes[0].barh(labels[::-1], pred_df["win_prob_pct"].to_numpy()[::-1], color=colors[::-1])
    for i, val in enumerate(pred_df["win_prob_pct"].to_numpy()[::-1]):
        axes[0].text(val + 0.5, i, f"{val:.1f}%", va="center", fontsize=9)
    axes[0].set_xlim(0, max(pred_df["win_prob_pct"]) * 1.22)
    axes[0].set_title(f"Probabilidad calibrada de victoria — R_NEXT\n({model_name})")
    axes[0].set_xlabel("Probabilidad (%)")

    # 2) Tiempo estimado (s) vs el ganador predicho
    gap = pred_df["pred_time_sec"] - pred_df["pred_time_sec"].min()
    axes[1].barh(labels[::-1], gap.to_numpy()[::-1], color=colors[::-1])
    for i, (t, g) in enumerate(zip(pred_df["pred_time_sec"].to_numpy()[::-1], gap.to_numpy()[::-1])):
        axes[1].text(g + 0.03, i, f"{t:.2f} s (+{g:.2f}s)", va="center", fontsize=8.5)
    axes[1].set_xlim(0, max(gap) * 1.38)
    axes[1].set_title("Tiempo estimado (2000 m, Turf, Soft)\ny margen respecto al #1")
    axes[1].set_xlabel("Diferencia estimada respecto al #1 (s)")

    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "07_upcoming_prediction.png", dpi=150)
    plt.close(fig)


def predict_upcoming() -> pd.DataFrame:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = config.MODELS_DIR / "best_model.joblib"
    assert model_path.exists(), f"No se encontró {model_path}; ejecuta primero src.train"

    bundle = joblib.load(model_path)
    pipe = bundle["pipeline"]
    feature_cols = bundle["feature_cols"]
    higher_is_better = bool(bundle["higher_is_better"])
    temperature = float(bundle["temperature"])
    model_name = str(bundle["model_name"])
    target = str(bundle["target"])

    history_df, upcoming_df, _ = load_datasets()
    _, up_feat = build_feature_tables(history_df, upcoming_df)

    # Validaciones de integridad antes de predecir
    assert len(up_feat) == 10, f"Se esperaban 10 corredores en R_NEXT, se hallaron {len(up_feat)}"
    missing = int(up_feat[feature_cols].isna().sum().sum())
    assert missing == 0, f"Hay {missing} valores nulos en features de R_NEXT"

    out = up_feat.copy()
    out["pred_score"] = pipe.predict(out[feature_cols])
    out["win_prob"] = softmax_race_probs(
        out, "pred_score", temperature=temperature, higher_is_better=higher_is_better
    )
    assert np.isclose(out["win_prob"].sum(), 1.0, atol=1e-6), "Las probabilidades no suman 1.0"

    if target == config.PRIMARY_TARGET:
        out["pred_speed_mps"] = out["pred_score"]
        out["pred_time_sec"] = out["distance_m"] / out["pred_speed_mps"]
    else:
        out["pred_speed_mps"] = np.nan
        out["pred_time_sec"] = np.nan

    out = out.sort_values(
        ["pred_score", "post_position"],
        ascending=[not higher_is_better, True],
    ).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    out["win_prob_pct"] = 100.0 * out["win_prob"]

    keep_cols = [
        "rank",
        "horse_id",
        "name",
        "jockey_id",
        "jockey_name",
        "post_position",
        "pred_speed_mps",
        "pred_time_sec",
        "win_prob_pct",
        "top_speed_rating",
        "stamina_rating",
        "avg_finish_last5",
        "horse_avg_finish_causal",
        "horse_combo_affinity",
        "horse_cond_resid_s",
        "horse_dist_resid_s",
        "jockey_delta_spd_mean_s",
        "jockey_weight_kg",
        "days_since_last_race",
    ]
    pred_df = out[keep_cols].copy()

    out_csv = config.REPORTS_DIR / "upcoming_prediction.csv"
    pred_df.to_csv(out_csv, index=False)
    _plot_prediction(pred_df, model_name)

    race_date = str(up_feat["date"].iloc[0].date())
    last_hist_date = str(history_df["date"].max().date())
    gap_days = int((up_feat["date"].iloc[0] - history_df["date"].max()).days)

    print(f"=== PREDICCIÓN FINAL R_NEXT ({race_date} | Blue Meadow | 2000 m | Turf | Rainy | Soft) ===")
    print(f"Modelo: {model_name} (target={target}, temperature={temperature:.4f})")
    print(f"Nota: brecha temporal desde última carrera ({last_hist_date}) = {gap_days} días.\n")
    for _, r in pred_df.iterrows():
        print(
            f"  #{int(r['rank']):2d} | {r['horse_id']} {r['name']:15s} | J={r['jockey_id']} | "
            f"pred={r['pred_speed_mps']:.4f} m/s ({r['pred_time_sec']:.2f} s) | "
            f"prob={r['win_prob_pct']:5.1f}% | "
            f"spd={r['top_speed_rating']:.1f} sta={r['stamina_rating']:.1f} "
            f"last5={r['avg_finish_last5']:.1f} combo={r['horse_combo_affinity']:+.3f}"
        )
    print(f"\nSuma de probabilidades: {pred_df['win_prob_pct'].sum():.2f}%")
    print(f"Guardado en: {out_csv} y reports/07_upcoming_prediction.png")
    return pred_df


if __name__ == "__main__":
    predict_upcoming()
