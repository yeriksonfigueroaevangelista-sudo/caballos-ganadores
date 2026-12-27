"""Ingeniería de features estrictamente causal, test anti-leakage y ablación (Paso 6).

Diseño clave para impedir fuga de datos:
  1. Se procesan las carreras en orden cronológico estricto (`date`, `race_id`).
  2. Para cada carrera, PRIMERO se leen las estadísticas históricas acumuladas
     y SOLO DESPUÉS (si no es `R_NEXT`) se actualizan los acumuladores con los
     resultados reales de esa carrera.
  3. Un test automático corrompe una carrera intermedia y verifica que ni esa
     carrera ni ninguna carrera anterior cambian ni un decimal en sus features.
"""

from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.baseline import BASIC_CATEGORICAL_FEATURES, BASIC_NUMERIC_FEATURES
from src.data_loader import load_datasets
from src.metrics import evaluate_predictions, temporal_race_split

# --- Definición modular de grupos de features ---

INTERACTION_FEATURES = [
    "rel_post_position",
    "jockey_wt_above_base",
    "distance_km",
    "stamina_x_dist",
    "speed_x_dist",
    "age_x_dist",
    "is_long_race",
    "stamina_x_long",
    "jockey_wt_x_dist",
    "stamina_x_soft_heavy",
    "horse_wt_x_soft_heavy",
    "days_since_last_race",
]

CAUSAL_HISTORY_FEATURES = [
    "horse_prev_races",
    "horse_delta_spd_mean_s",
    "horse_delta_spd_last5",
    "horse_delta_spd_ewma",
    "horse_win_rate_causal",
    "horse_top3_rate_causal",
    "horse_avg_finish_causal",
    "jockey_delta_spd_mean_s",
    "jockey_win_rate_causal",
]

AFFINITY_FEATURES = [
    "horse_cond_resid_s",
    "horse_dist_resid_s",
    "horse_surf_resid_s",
    "horse_track_resid_s",
    "horse_combo_affinity",
]

RELATIVE_SOURCE_COLS = [
    "top_speed_rating",
    "stamina_rating",
    "avg_finish_last5",
    "horse_delta_spd_mean_s",
    "horse_delta_spd_ewma",
    "jockey_delta_spd_mean_s",
    "jockey_win_rate_causal",
    "horse_cond_resid_s",
    "horse_dist_resid_s",
    "horse_weight_kg",
    "jockey_weight_kg",
    "age_years",
]
RELATIVE_FEATURES = [f"{c}_diff_race" for c in RELATIVE_SOURCE_COLS]

CATEGORICAL_FEATURES = list(BASIC_CATEGORICAL_FEATURES)


def _dist_group(distance_m: float) -> str:
    if distance_m <= 1400:
        return "short"
    if distance_m == 1600:
        return "mid"
    return "long"


def _add_static_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega interacciones físicas y de dominio que solo usan datos pre-carrera."""
    out = df.copy()
    dist_c = (out["distance_m"] - 1600.0) / 800.0
    is_soft_heavy = out["track_condition"].isin(["Soft", "Heavy"]).astype(float)

    out["rel_post_position"] = (out["post_position"] - 1.0) / np.maximum(
        out["num_runners"] - 1.0, 1.0
    )
    out["jockey_wt_above_base"] = out["jockey_weight_kg"] - out["jockey_base_weight_kg"]
    out["distance_km"] = out["distance_m"] / 1000.0
    out["stamina_x_dist"] = out["stamina_rating"] * dist_c
    out["speed_x_dist"] = out["top_speed_rating"] * dist_c
    out["age_x_dist"] = out["age_years"] * dist_c
    out["is_long_race"] = (out["distance_m"] >= 2000).astype(float)
    out["stamina_x_long"] = out["stamina_rating"] * out["is_long_race"]
    out["jockey_wt_x_dist"] = out["jockey_weight_kg"] * dist_c
    out["stamina_x_soft_heavy"] = out["stamina_rating"] * is_soft_heavy
    out["horse_wt_x_soft_heavy"] = out["horse_weight_kg"] * is_soft_heavy
    out["dist_grp"] = out["distance_m"].map(_dist_group)
    return out


def _add_causal_histories(
    combined_df: pd.DataFrame,
    ewma_alpha: float = 0.25,
) -> pd.DataFrame:
    """Calcula historiales y afinidades caballo/jinete de forma 100% causal."""
    df = combined_df.sort_values(["date", "race_id", "post_position"]).reset_index(drop=True)
    n = len(df)

    # Arreglos de salida
    days_since_last = np.full(n, np.nan)
    h_prev_races = np.zeros(n, dtype=float)
    h_dspd_mean_s = np.zeros(n, dtype=float)
    h_dspd_last5 = np.full(n, np.nan)
    h_dspd_ewma = np.full(n, np.nan)
    h_win_rate = np.full(n, 0.10, dtype=float)
    h_top3_rate = np.full(n, 0.30, dtype=float)
    h_avg_fin = np.full(n, 5.5, dtype=float)

    j_dspd_mean_s = np.zeros(n, dtype=float)
    j_win_rate = np.full(n, 0.10, dtype=float)

    h_cond_resid_s = np.zeros(n, dtype=float)
    h_dist_resid_s = np.zeros(n, dtype=float)
    h_surf_resid_s = np.zeros(n, dtype=float)
    h_track_resid_s = np.zeros(n, dtype=float)

    # Acumuladores de estado (solo contienen carreras estrictamente anteriores)
    h_last_date: dict[str, pd.Timestamp] = {}
    h_races: dict[str, int] = defaultdict(int)
    h_wins: dict[str, int] = defaultdict(int)
    h_top3: dict[str, int] = defaultdict(int)
    h_fin_sum: dict[str, float] = defaultdict(float)

    h_spd_sum: dict[str, float] = defaultdict(float)
    h_spd_cnt: dict[str, int] = defaultdict(int)
    h_spd_last5: dict[str, deque] = defaultdict(lambda: deque(maxlen=5))
    h_spd_ewma: dict[str, float] = {}

    j_races: dict[str, int] = defaultdict(int)
    j_wins: dict[str, int] = defaultdict(int)
    j_spd_sum: dict[str, float] = defaultdict(float)
    j_spd_cnt: dict[str, int] = defaultdict(int)

    # Afinidades (sumas de residuo = delta_spd - media_global_caballo_en_ese_momento)
    hc_sum: dict[tuple[str, str], float] = defaultdict(float)
    hc_cnt: dict[tuple[str, str], int] = defaultdict(int)
    hd_sum: dict[tuple[str, str], float] = defaultdict(float)
    hd_cnt: dict[tuple[str, str], int] = defaultdict(int)
    hs_sum: dict[tuple[str, str], float] = defaultdict(float)
    hs_cnt: dict[tuple[str, str], int] = defaultdict(int)
    ht_sum: dict[tuple[str, str], float] = defaultdict(float)
    ht_cnt: dict[tuple[str, str], int] = defaultdict(int)

    # Hiperparámetros de shrinkage bayesiano (m = pseudoconteos)
    m_horse = 10.0
    m_jockey = 15.0
    m_cond = 8.0
    m_dist = 8.0
    m_surf = 10.0
    m_track = 10.0

    # Iteración carrera por carrera en orden cronológico estricto
    race_groups = df.groupby(["date", "race_id"], sort=False).indices
    for (_, _), idxs in race_groups.items():
        # --- FASE 1: Lectura pura del pasado (sin tocar resultados actuales) ---
        for idx in idxs:
            row = df.iloc[idx]
            hid = row["horse_id"]
            jid = row["jockey_id"]
            dt = row["date"]
            cond = row["track_condition"]
            dg = row["dist_grp"]
            surf = row["surface"]
            trk = row["track"]

            if hid in h_last_date:
                days_since_last[idx] = float((dt - h_last_date[hid]).days)

            hr = h_races[hid]
            h_prev_races[idx] = float(hr)
            h_win_rate[idx] = (h_wins[hid] + 1.0) / (hr + 10.0)
            h_top3_rate[idx] = (h_top3[hid] + 3.0) / (hr + 10.0)
            h_avg_fin[idx] = (h_fin_sum[hid] + 5.5 * 3.0) / (hr + 3.0)

            hsc = h_spd_cnt[hid]
            h_global = h_spd_sum[hid] / hsc if hsc > 0 else 0.0
            h_dspd_mean_s[idx] = h_spd_sum[hid] / (hsc + m_horse)
            if len(h_spd_last5[hid]) > 0:
                h_dspd_last5[idx] = float(np.mean(h_spd_last5[hid]))
            if hid in h_spd_ewma:
                h_dspd_ewma[idx] = h_spd_ewma[hid]

            jr = j_races[jid]
            j_win_rate[idx] = (j_wins[jid] + 1.5) / (jr + 15.0)
            jsc = j_spd_cnt[jid]
            j_dspd_mean_s[idx] = j_spd_sum[jid] / (jsc + m_jockey)

            # Residuos caballo × contexto (suavizados hacia 0)
            h_cond_resid_s[idx] = hc_sum[(hid, cond)] / (hc_cnt[(hid, cond)] + m_cond)
            h_dist_resid_s[idx] = hd_sum[(hid, dg)] / (hd_cnt[(hid, dg)] + m_dist)
            h_surf_resid_s[idx] = hs_sum[(hid, surf)] / (hs_cnt[(hid, surf)] + m_surf)
            h_track_resid_s[idx] = ht_sum[(hid, trk)] / (ht_cnt[(hid, trk)] + m_track)
            _ = h_global

        # --- FASE 2: Actualización causal con los resultados de esta carrera ---
        race_sub = df.iloc[idxs]
        if bool(race_sub["is_upcoming"].any()):
            continue

        valid_spds = race_sub["speed_mps"].dropna()
        race_mean_spd = float(valid_spds.mean()) if not valid_spds.empty else np.nan

        for idx in idxs:
            row = df.iloc[idx]
            hid = row["horse_id"]
            jid = row["jockey_id"]
            dt = row["date"]
            cond = row["track_condition"]
            dg = row["dist_grp"]
            surf = row["surface"]
            trk = row["track"]

            fp = row["finish_position"]
            won = row["won"]
            spd = row["speed_mps"]

            # Capturar media global previa del caballo antes de incorporar esta carrera
            prev_h_mean = h_spd_sum[hid] / h_spd_cnt[hid] if h_spd_cnt[hid] > 0 else 0.0

            h_last_date[hid] = dt
            h_races[hid] += 1
            j_races[jid] += 1
            if pd.notna(won) and int(won) == 1:
                h_wins[hid] += 1
                j_wins[jid] += 1
            if pd.notna(fp):
                h_fin_sum[hid] += float(fp)
                if int(fp) <= 3:
                    h_top3[hid] += 1

            if pd.notna(spd) and not np.isnan(race_mean_spd):
                delta_spd = float(spd) - race_mean_spd
                resid = delta_spd - prev_h_mean

                h_spd_sum[hid] += delta_spd
                h_spd_cnt[hid] += 1
                h_spd_last5[hid].append(delta_spd)
                if hid in h_spd_ewma:
                    h_spd_ewma[hid] = ewma_alpha * delta_spd + (1.0 - ewma_alpha) * h_spd_ewma[hid]
                else:
                    h_spd_ewma[hid] = delta_spd

                j_spd_sum[jid] += delta_spd
                j_spd_cnt[jid] += 1

                hc_sum[(hid, cond)] += resid
                hc_cnt[(hid, cond)] += 1
                hd_sum[(hid, dg)] += resid
                hd_cnt[(hid, dg)] += 1
                hs_sum[(hid, surf)] += resid
                hs_cnt[(hid, surf)] += 1
                ht_sum[(hid, trk)] += resid
                ht_cnt[(hid, trk)] += 1

    df["days_since_last_race"] = days_since_last
    df["horse_prev_races"] = h_prev_races
    df["horse_delta_spd_mean_s"] = h_dspd_mean_s
    df["horse_delta_spd_last5"] = h_dspd_last5
    df["horse_delta_spd_ewma"] = h_dspd_ewma
    df["horse_win_rate_causal"] = h_win_rate
    df["horse_top3_rate_causal"] = h_top3_rate
    df["horse_avg_finish_causal"] = h_avg_fin
    df["jockey_delta_spd_mean_s"] = j_dspd_mean_s
    df["jockey_win_rate_causal"] = j_win_rate
    df["horse_cond_resid_s"] = h_cond_resid_s
    df["horse_dist_resid_s"] = h_dist_resid_s
    df["horse_surf_resid_s"] = h_surf_resid_s
    df["horse_track_resid_s"] = h_track_resid_s
    df["horse_combo_affinity"] = (
        df["horse_delta_spd_mean_s"] + df["horse_cond_resid_s"] + df["horse_dist_resid_s"]
    )
    return df


def _add_relative_race_features(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega la diferencia de cada caballo respecto al promedio de sus rivales de carrera."""
    out = df.copy()
    for col in RELATIVE_SOURCE_COLS:
        race_mean = out.groupby("race_id")[col].transform("mean")
        out[f"{col}_diff_race"] = out[col] - race_mean
    return out


def build_feature_tables(
    history_df: pd.DataFrame,
    upcoming_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construye `(hist_feat_df, up_feat_df)` de forma unificada y 100% causal."""
    h = history_df.copy()
    h["is_upcoming"] = False
    u = upcoming_df.copy()
    u["is_upcoming"] = True
    for col in config.FORBIDDEN_FEATURES:
        if col not in u.columns:
            u[col] = np.nan

    combined = pd.concat([h, u], ignore_index=True, sort=False)
    combined = _add_static_interactions(combined)
    combined = _add_causal_histories(combined)
    combined = _add_relative_race_features(combined)

    hist_feat = combined.loc[~combined["is_upcoming"]].drop(columns=["is_upcoming"]).reset_index(drop=True)
    up_feat = combined.loc[combined["is_upcoming"]].drop(columns=["is_upcoming"]).reset_index(drop=True)
    return hist_feat, up_feat


def run_causality_test(history_df: pd.DataFrame, upcoming_df: pd.DataFrame) -> None:
    """Verifica matemáticamente que alterar una carrera futura NO cambia features previas ni propias."""
    race_order = (
        history_df[["race_id", "date"]]
        .drop_duplicates()
        .sort_values(["date", "race_id"])
        .reset_index(drop=True)
    )
    probe_idx = len(race_order) // 2
    probe_race = race_order.iloc[probe_idx]["race_id"]
    earlier_races = set(race_order.iloc[: probe_idx + 1]["race_id"])

    orig_hist, _ = build_feature_tables(history_df, upcoming_df)

    corrupted = history_df.copy()
    mask = corrupted["race_id"] == probe_race
    corrupted.loc[mask, "finish_time_sec"] = corrupted.loc[mask, "finish_time_sec"] + 50.0
    corrupted.loc[mask, "speed_mps"] = corrupted.loc[mask, "distance_m"] / corrupted.loc[mask, "finish_time_sec"]
    corrupted.loc[mask, "finish_position"] = 1
    corrupted.loc[mask, "won"] = 1

    pert_hist, _ = build_feature_tables(corrupted, upcoming_df)

    check_cols = (
        BASIC_NUMERIC_FEATURES
        + INTERACTION_FEATURES
        + CAUSAL_HISTORY_FEATURES
        + AFFINITY_FEATURES
        + RELATIVE_FEATURES
    )
    a = orig_hist.loc[orig_hist["race_id"].isin(earlier_races), check_cols].to_numpy(dtype=float)
    b = pert_hist.loc[pert_hist["race_id"].isin(earlier_races), check_cols].to_numpy(dtype=float)
    assert np.allclose(a, b, equal_nan=True), "FUGA DETECTADA: una carrera alteró features previas/propias"

    # Confirmar que R_NEXT sí se ve afectado por el pasado (el test realmente prueba sensibilidad)
    orig_up_col = orig_hist.loc[~orig_hist["race_id"].isin(earlier_races), "horse_delta_spd_mean_s"].to_numpy()
    pert_up_col = pert_hist.loc[~pert_hist["race_id"].isin(earlier_races), "horse_delta_spd_mean_s"].to_numpy()
    assert not np.allclose(orig_up_col, pert_up_col, equal_nan=True), (
        "Alerta: corromper una carrera intermedia no cambió las features posteriores"
    )
    print(f"=== TEST ANTI-LEAKAGE CAUSAL: OK (carrera sonda={probe_race}, {len(earlier_races)} carreras intactas) ===")


def _eval_feature_set(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    target: str,
    higher_is_better: bool,
    label: str,
) -> dict:
    blocked = set(config.FORBIDDEN_FEATURES + config.TRAP_CATEGORICAL_FEATURES + config.ID_COLUMNS)
    assert not blocked.intersection(num_cols + cat_cols), "Feature prohibida detectada"

    num_pipe = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    pre = ColumnTransformer(
        transformers=[("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)]
    )
    pipe = Pipeline(steps=[("pre", pre), ("model", Ridge(alpha=25.0))])

    fit_df = train_df.dropna(subset=[target])
    pipe.fit(fit_df[num_cols + cat_cols], fit_df[target])

    ev = val_df.copy()
    ev["pred"] = pipe.predict(ev[num_cols + cat_cols])
    m = evaluate_predictions(ev, target_col=target, pred_col="pred", higher_is_better=higher_is_better)
    return {"config": label, "target": target, "n_num_feats": len(num_cols), **m}


def run_ablation() -> pd.DataFrame:
    """Ejecuta test anti-leakage y compara grupos de features en Val (Ridge)."""
    history_df, upcoming_df, _ = load_datasets()
    run_causality_test(history_df, upcoming_df)

    hist_feat, up_feat = build_feature_tables(history_df, upcoming_df)
    train_df, val_df, _ = temporal_race_split(hist_feat)

    # Verificar que R_NEXT no tenga nulos en features calculadas
    full_num = (
        BASIC_NUMERIC_FEATURES
        + INTERACTION_FEATURES
        + CAUSAL_HISTORY_FEATURES
        + AFFINITY_FEATURES
        + RELATIVE_FEATURES
    )
    up_nulls = up_feat[full_num + CATEGORICAL_FEATURES].isna().sum()
    up_nulls = up_nulls[up_nulls > 0].to_dict()
    print(f"Nulos en R_NEXT con todas las features: {up_nulls if up_nulls else 'ninguno'}")

    configs = [
        ("01_base", BASIC_NUMERIC_FEATURES),
        ("02_base+interacciones", BASIC_NUMERIC_FEATURES + INTERACTION_FEATURES),
        ("03_+historial_causal", BASIC_NUMERIC_FEATURES + INTERACTION_FEATURES + CAUSAL_HISTORY_FEATURES),
        ("04_+afinidades", BASIC_NUMERIC_FEATURES + INTERACTION_FEATURES + CAUSAL_HISTORY_FEATURES + AFFINITY_FEATURES),
        ("05_+relativas_carrera", full_num),
        ("06_+career_win_rate_pct (sospechosa)", full_num + ["career_win_rate_pct"]),
    ]

    rows = []
    for label, num_cols in configs:
        for target, hib in ((config.PRIMARY_TARGET, True), (config.ALT_TARGET, False)):
            rows.append(_eval_feature_set(train_df, val_df, num_cols, CATEGORICAL_FEATURES, target, hib, label))

    res_df = pd.DataFrame(rows)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = config.REPORTS_DIR / "feature_ablation.csv"
    res_df.to_csv(out_csv, index=False)

    print("\n=== ABLACIÓN DE FEATURES EN VAL (Ridge alpha=25, Test reservado) ===")
    for target in (config.PRIMARY_TARGET, config.ALT_TARGET):
        print(f"\n[Target: {target}]")
        sub = res_df.loc[res_df["target"] == target]
        for _, r in sub.iterrows():
            print(
                f"  {r['config']:36s} (n={int(r['n_num_feats']):2d}) | "
                f"MAE={r['mae']:.4f} | R2={r['r2']:.3f} | "
                f"Top-1={100*r['top1_acc']:5.1f}% | Top-3={100*r['top3_acc']:5.1f}% | "
                f"MRR={r['mrr']:.3f} | Spearman={r['spearman']:.3f}"
            )
    print(f"\nGuardado en: {out_csv}")
    return res_df


if __name__ == "__main__":
    run_ablation()
