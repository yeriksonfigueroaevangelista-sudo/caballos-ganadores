"""Split temporal estricto y métricas de regresión + ranking por carrera (Paso 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src import config
from src.data_loader import load_datasets


def temporal_race_split(
    history_df: pd.DataFrame,
    train_ratio: float = config.TRAIN_RATIO,
    val_ratio: float = config.VAL_RATIO,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Divide carreras en Train / Val / Test por orden cronológico estricto.

    Nunca mezcla caballos de la misma carrera ni carreras futuras en Train.
    """
    races_order = (
        history_df[["race_id", "date"]]
        .drop_duplicates()
        .sort_values(["date", "race_id"])
        .reset_index(drop=True)
    )
    n_races = len(races_order)
    n_train = int(round(n_races * train_ratio))
    n_val = int(round(n_races * val_ratio))

    train_ids = set(races_order.iloc[:n_train]["race_id"])
    val_ids = set(races_order.iloc[n_train : n_train + n_val]["race_id"])
    test_ids = set(races_order.iloc[n_train + n_val :]["race_id"])

    # Aserciones anti-leakage del split
    assert train_ids.isdisjoint(val_ids), "Fuga: race_id compartido entre Train y Val"
    assert train_ids.isdisjoint(test_ids), "Fuga: race_id compartido entre Train y Test"
    assert val_ids.isdisjoint(test_ids), "Fuga: race_id compartido entre Val y Test"
    assert len(train_ids) + len(val_ids) + len(test_ids) == n_races, "Se perdieron carreras en split"

    train_df = history_df.loc[history_df["race_id"].isin(train_ids)].copy()
    val_df = history_df.loc[history_df["race_id"].isin(val_ids)].copy()
    test_df = history_df.loc[history_df["race_id"].isin(test_ids)].copy()

    assert train_df["date"].max() < val_df["date"].min(), "Solapamiento de fechas Train/Val"
    assert val_df["date"].max() < test_df["date"].min(), "Solapamiento de fechas Val/Test"
    return train_df, val_df, test_df


def regression_metrics(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> dict[str, float]:
    """Calcula MAE, RMSE y R² ignorando valores faltantes en el target."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = ~np.isnan(yt) & ~np.isnan(yp)
    yt, yp = yt[mask], yp[mask]
    return {
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(root_mean_squared_error(yt, yp)),
        "r2": float(r2_score(yt, yp)),
    }


def ranking_metrics(
    df: pd.DataFrame,
    score_col: str,
    higher_is_better: bool = True,
) -> dict[str, float]:
    """Evalúa precisión de decisión dentro de cada carrera (`race_id`)."""
    top1_hits = 0
    top3_hits = 0
    rr_sum = 0.0
    spearmans: list[float] = []
    n_races = 0

    for _, grp in df.groupby("race_id", sort=False):
        if grp[score_col].isna().any():
            continue
        ordered = grp.sort_values(
            [score_col, "post_position"],
            ascending=[not higher_is_better, True],
        ).reset_index(drop=True)
        ordered["pred_rank"] = np.arange(1, len(ordered) + 1)

        winner_rows = ordered.loc[ordered["won"] == 1, "pred_rank"]
        if winner_rows.empty:
            continue
        winner_rank = int(winner_rows.iloc[0])

        n_races += 1
        top1_hits += int(winner_rank == 1)
        top3_hits += int(winner_rank <= 3)
        rr_sum += 1.0 / winner_rank

        corr, _ = spearmanr(ordered["pred_rank"], ordered["finish_position"])
        if not np.isnan(corr):
            spearmans.append(float(corr))

    return {
        "n_races": n_races,
        "top1_acc": top1_hits / n_races if n_races else np.nan,
        "top3_acc": top3_hits / n_races if n_races else np.nan,
        "mrr": rr_sum / n_races if n_races else np.nan,
        "spearman": float(np.mean(spearmans)) if spearmans else np.nan,
    }


def evaluate_predictions(
    df: pd.DataFrame,
    target_col: str,
    pred_col: str,
    higher_is_better: bool = True,
) -> dict[str, float]:
    """Combina métricas de regresión + métricas de ranking por carrera."""
    reg = regression_metrics(df[target_col], df[pred_col])
    rnk = ranking_metrics(df, pred_col, higher_is_better=higher_is_better)
    return {**reg, **rnk}


def softmax_race_probs(
    df: pd.DataFrame,
    score_col: str,
    temperature: float = 1.0,
    higher_is_better: bool = True,
) -> pd.Series:
    """Convierte scores continuos en probabilidades de victoria dentro de cada carrera."""
    assert temperature > 0, "temperature debe ser > 0"
    sign = 1.0 if higher_is_better else -1.0

    def _group_softmax(s: pd.Series) -> pd.Series:
        z = (sign * s.to_numpy(dtype=float)) / temperature
        z = z - np.max(z)
        exp_z = np.exp(z)
        return pd.Series(exp_z / exp_z.sum(), index=s.index)

    return df.groupby("race_id", group_keys=False)[score_col].apply(_group_softmax)


def _print_split_and_baselines() -> None:
    history_df, _, _ = load_datasets()
    train_df, val_df, test_df = temporal_race_split(history_df)

    print("=== SPLIT TEMPORAL ESTRICTO (70/15/15 POR CARRERA) ===")
    for name, part in (("Train", train_df), ("Val", val_df), ("Test", test_df)):
        print(
            f"  {name:5s}: {part['race_id'].nunique():3d} carreras | {len(part):4d} filas | "
            f"{part['date'].min().date()} -> {part['date'].max().date()}"
        )

    print("\n=== BASELINES DE REFERENCIA (SOLO RANKING) ===")
    for name, part in (("Val", val_df), ("Test", test_df)):
        n_runners = part.groupby("race_id")["horse_id"].count()
        rand_top1 = float((1.0 / n_runners).mean())
        rand_top3 = float((np.minimum(3.0, n_runners) / n_runners).mean())

        ts_rnk = ranking_metrics(part, "top_speed_rating", higher_is_better=True)

        complete_odds = part.groupby("race_id")["odds"].apply(lambda s: s.notna().all())
        odds_sub = part.loc[part["race_id"].isin(complete_odds[complete_odds].index)]
        odds_rnk = ranking_metrics(odds_sub, "odds", higher_is_better=False)

        print(f"\n[{name}]")
        print(f"  Azar (esperado)               : Top-1={100*rand_top1:5.1f}% | Top-3={100*rand_top3:5.1f}%")
        print(
            f"  Mayor top_speed_rating        : Top-1={100*ts_rnk['top1_acc']:5.1f}% | "
            f"Top-3={100*ts_rnk['top3_acc']:5.1f}% | MRR={ts_rnk['mrr']:.3f} | "
            f"Spearman={ts_rnk['spearman']:.3f} (n={ts_rnk['n_races']})"
        )
        print(
            f"  Favorito odds (solo benchmark): Top-1={100*odds_rnk['top1_acc']:5.1f}% | "
            f"Top-3={100*odds_rnk['top3_acc']:5.1f}% | MRR={odds_rnk['mrr']:.3f} | "
            f"Spearman={odds_rnk['spearman']:.3f} (n={odds_rnk['n_races']})"
        )


if __name__ == "__main__":
    _print_split_and_baselines()
