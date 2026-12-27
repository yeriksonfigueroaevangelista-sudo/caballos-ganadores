"""Comparación de modelos regresores, calibración softmax y evaluación final en Test (Paso 7).

Flujo metodológico estricto:
  1. Selección de modelo, target e hiperparámetros usando SOLO Train -> Val.
  2. Calibración de temperatura softmax para probabilidades usando SOLO Val.
  3. Reentrenamiento en Train+Val y evaluación ÚNICA en el Test intacto (105 carreras).
  4. Comparativa honesta en Test contra baselines, challenger de clasificación y `odds`.
  5. Reentrenamiento final con las 700 carreras históricas para predecir `R_NEXT` en Paso 8.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import minimize_scalar
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, HuberRegressor, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.baseline import BASIC_CATEGORICAL_FEATURES, BASIC_NUMERIC_FEATURES
from src.data_loader import load_datasets
from src.features import (
    AFFINITY_FEATURES,
    CATEGORICAL_FEATURES,
    CAUSAL_HISTORY_FEATURES,
    INTERACTION_FEATURES,
    RELATIVE_FEATURES,
    build_feature_tables,
)
from src.metrics import (
    evaluate_predictions,
    ranking_metrics,
    softmax_race_probs,
    temporal_race_split,
)

sns.set_theme(style="whitegrid", context="notebook")

ALL_NUMERIC_FEATURES = (
    BASIC_NUMERIC_FEATURES
    + INTERACTION_FEATURES
    + CAUSAL_HISTORY_FEATURES
    + AFFINITY_FEATURES
    + RELATIVE_FEATURES
)
ALL_FEATURES = ALL_NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _make_preprocessor(num_cols: list[str], cat_cols: list[str], dense: bool = False) -> ColumnTransformer:
    num_pipe = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)),
        ]
    )
    return ColumnTransformer(
        transformers=[("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)]
    )


def _assert_no_leakage(feature_cols: list[str]) -> None:
    blocked = set(
        config.FORBIDDEN_FEATURES
        + config.SUSPECT_STATIC_FEATURES
        + config.TRAP_CATEGORICAL_FEATURES
        + config.ID_COLUMNS
    )
    leaked = blocked.intersection(feature_cols)
    assert not leaked, f"Fuga detectada en lista de features: {leaked}"


def _build_regressor_candidates() -> list[tuple[str, object, bool]]:
    """Devuelve `(nombre, estimador, requiere_denso)`."""
    return [
        ("Ridge(a=5)", Ridge(alpha=5.0), False),
        ("Ridge(a=25)", Ridge(alpha=25.0), False),
        ("Ridge(a=100)", Ridge(alpha=100.0), False),
        ("Ridge(a=300)", Ridge(alpha=300.0), False),
        ("Huber(a=0.01)", HuberRegressor(alpha=0.01, max_iter=500), False),
        ("Huber(a=0.1)", HuberRegressor(alpha=0.1, max_iter=500), False),
        ("ElasticNet(a=0.001)", ElasticNet(alpha=0.001, l1_ratio=0.3, max_iter=5000, random_state=config.RANDOM_SEED), False),
        ("ElasticNet(a=0.005)", ElasticNet(alpha=0.005, l1_ratio=0.3, max_iter=5000, random_state=config.RANDOM_SEED), False),
        (
            "HistGBR(d=3,lr=0.04)",
            HistGradientBoostingRegressor(
                max_depth=3,
                learning_rate=0.04,
                max_iter=200,
                min_samples_leaf=30,
                l2_regularization=5.0,
                random_state=config.RANDOM_SEED,
            ),
            True,
        ),
        (
            "HistGBR(d=4,lr=0.04)",
            HistGradientBoostingRegressor(
                max_depth=4,
                learning_rate=0.04,
                max_iter=200,
                min_samples_leaf=35,
                l2_regularization=10.0,
                random_state=config.RANDOM_SEED,
            ),
            True,
        ),
        (
            "RandomForest(d=8)",
            RandomForestRegressor(
                n_estimators=250,
                max_depth=8,
                min_samples_leaf=10,
                random_state=config.RANDOM_SEED,
                n_jobs=-1,
            ),
            False,
        ),
        (
            "ExtraTrees(d=10)",
            ExtraTreesRegressor(
                n_estimators=250,
                max_depth=10,
                min_samples_leaf=8,
                random_state=config.RANDOM_SEED,
                n_jobs=-1,
            ),
            False,
        ),
    ]


def _fit_temperature(df: pd.DataFrame, score_col: str, higher_is_better: bool) -> float:
    """Ajusta temperatura softmax minimizando negative log-likelihood del ganador."""

    def _nll(temp: float) -> float:
        probs = softmax_race_probs(df, score_col, temperature=temp, higher_is_better=higher_is_better)
        win_probs = np.clip(probs.loc[df["won"] == 1].to_numpy(dtype=float), 1e-12, 1.0)
        return float(-np.mean(np.log(win_probs)))

    res = minimize_scalar(_nll, bounds=(0.01, 5.0), method="bounded")
    return float(res.x)


def _race_prob_metrics(df: pd.DataFrame, prob_col: str) -> dict[str, float]:
    """Calcula log-loss y Brier score de ganador por carrera."""
    win_probs = np.clip(df.loc[df["won"] == 1, prob_col].to_numpy(dtype=float), 1e-12, 1.0)
    log_loss = float(-np.mean(np.log(win_probs)))
    brier = float(np.mean((df[prob_col].to_numpy(dtype=float) - df["won"].to_numpy(dtype=float)) ** 2))
    return {"race_log_loss": log_loss, "brier": brier}


def _plot_diagnostics(
    test_eval: pd.DataFrame,
    target_col: str,
    pred_col: str,
    prob_col: str,
    pipe: Pipeline,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    # 1) Predicho vs Real
    valid = test_eval.dropna(subset=[target_col])
    sns.scatterplot(
        data=valid, x=target_col, y=pred_col, alpha=0.45, s=28, color="#2A9D8F", ax=axes[0, 0]
    )
    lo = min(valid[target_col].min(), valid[pred_col].min())
    hi = max(valid[target_col].max(), valid[pred_col].max())
    axes[0, 0].plot([lo, hi], [lo, hi], color="#E63946", linestyle="--", linewidth=1.5)
    axes[0, 0].set_title(f"Test: {target_col} real vs predicho")
    axes[0, 0].set_xlabel(f"Real ({target_col})")
    axes[0, 0].set_ylabel(f"Predicho ({target_col})")

    # 2) Distribución de residuos
    resid = valid[target_col] - valid[pred_col]
    sns.histplot(resid, bins=35, kde=True, color="#457B9D", ax=axes[0, 1])
    axes[0, 1].axvline(0, color="#E63946", linestyle="--")
    axes[0, 1].set_title(f"Distribución de residuos en Test (MAE={np.mean(np.abs(resid)):.4f})")
    axes[0, 1].set_xlabel("Real − Predicho")

    # 3) Permutation importance (top 15 features en Test)
    perm = permutation_importance(
        pipe,
        valid[ALL_FEATURES],
        valid[target_col],
        n_repeats=10,
        random_state=config.RANDOM_SEED,
        scoring="neg_root_mean_squared_error",
    )
    imp = pd.Series(perm.importances_mean, index=ALL_FEATURES).sort_values(ascending=False).head(15)
    sns.barplot(x=imp.values, y=imp.index, color="#E76F51", ax=axes[1, 0])
    axes[1, 0].set_title("Top 15 importancia por permutación (RMSE en Test)")
    axes[1, 0].set_xlabel("Aumento medio en RMSE al permutar")

    # 4) Curva de calibración de probabilidades de victoria
    bins = np.linspace(0.0, 1.0, 11)
    cal = test_eval[[prob_col, "won"]].copy()
    cal["bin"] = pd.cut(cal[prob_col], bins=bins, include_lowest=True)
    grp = cal.groupby("bin", observed=True).agg(
        mean_pred=(prob_col, "mean"),
        win_rate=("won", "mean"),
        count=("won", "count"),
    ).dropna()
    axes[1, 1].plot([0, 1], [0, 1], color="#333333", linestyle="--", label="Calibración perfecta")
    axes[1, 1].plot(grp["mean_pred"], grp["win_rate"], marker="o", linewidth=2, color="#2A9D8F", label="Modelo (softmax)")
    axes[1, 1].set_title("Calibración de probabilidades de victoria (Test)")
    axes[1, 1].set_xlabel("Probabilidad predicha")
    axes[1, 1].set_ylabel("Frecuencia real de victoria")
    axes[1, 1].legend()

    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "06_model_diagnostics.png", dpi=150)
    plt.close(fig)


def _save_error_analysis(test_eval: pd.DataFrame, pred_col: str, prob_col: str, higher_is_better: bool) -> pd.DataFrame:
    rows = []
    for rid, grp in test_eval.groupby("race_id", sort=False):
        ordered = grp.sort_values([pred_col, "post_position"], ascending=[not higher_is_better, True]).reset_index(drop=True)
        ordered["pred_rank"] = np.arange(1, len(ordered) + 1)
        pred_win = ordered.iloc[0]
        true_win = ordered.loc[ordered["won"] == 1].iloc[0]
        if pred_win["horse_id"] != true_win["horse_id"]:
            margin_pred = abs(float(pred_win[pred_col] - ordered.iloc[1][pred_col]))
            fav_horse = (
                grp.loc[grp["odds"].idxmin(), "horse_id"] if grp["odds"].notna().all() else None
            )
            rows.append(
                {
                    "race_id": rid,
                    "date": str(pred_win["date"].date()),
                    "distance_m": int(pred_win["distance_m"]),
                    "track_condition": pred_win["track_condition"],
                    "pred_horse": pred_win["horse_id"],
                    "pred_prob": round(float(pred_win[prob_col]), 3),
                    "true_winner": true_win["horse_id"],
                    "true_winner_rank": int(true_win["pred_rank"]),
                    "true_winner_prob": round(float(true_win[prob_col]), 3),
                    "pred_margin_top2": round(margin_pred, 4),
                    "odds_favorite": fav_horse,
                }
            )
    err_df = pd.DataFrame(rows)
    err_df.to_csv(config.REPORTS_DIR / "error_analysis_test.csv", index=False)
    return err_df


def run_training() -> None:
    _assert_no_leakage(ALL_FEATURES)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    history_df, upcoming_df, _ = load_datasets()
    hist_feat, _ = build_feature_tables(history_df, upcoming_df)
    train_df, val_df, test_df = temporal_race_split(hist_feat)

    # 1) Comparativa de regresores en Val
    val_rows = []
    val_preds_speed: dict[str, np.ndarray] = {}
    val_preds_delta: dict[str, np.ndarray] = {}

    for target, higher_is_better in (
        (config.PRIMARY_TARGET, True),
        (config.ALT_TARGET, False),
    ):
        train_fit = train_df.dropna(subset=[target])
        for name, est, dense in _build_regressor_candidates():
            pipe = Pipeline(
                steps=[("pre", _make_preprocessor(ALL_NUMERIC_FEATURES, CATEGORICAL_FEATURES, dense=dense)), ("model", est)]
            )
            pipe.fit(train_fit[ALL_FEATURES], train_fit[target])
            preds = pipe.predict(val_df[ALL_FEATURES])

            ev = val_df.copy()
            ev["pred"] = preds
            m = evaluate_predictions(ev, target_col=target, pred_col="pred", higher_is_better=higher_is_better)
            val_rows.append({"model": name, "kind": "regression", "target": target, **m})

            if target == config.PRIMARY_TARGET:
                val_preds_speed[name] = preds
            else:
                val_preds_delta[name] = preds

    # 2) Challenger de clasificación (LogisticRegression sobre `won`)
    clf_pipe = Pipeline(
        steps=[
            ("pre", _make_preprocessor(ALL_NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("model", LogisticRegression(C=0.2, max_iter=2000, random_state=config.RANDOM_SEED)),
        ]
    )
    clf_pipe.fit(train_df[ALL_FEATURES], train_df["won"])
    val_ev_clf = val_df.copy()
    val_ev_clf["pred_prob"] = clf_pipe.predict_proba(val_df[ALL_FEATURES])[:, 1]
    clf_rnk = ranking_metrics(val_ev_clf, "pred_prob", higher_is_better=True)
    val_rows.append(
        {"model": "LogReg(C=0.2) [challenger]", "kind": "classification", "target": "won", "mae": np.nan, "rmse": np.nan, "r2": np.nan, **clf_rnk}
    )

    val_df_res = pd.DataFrame(val_rows)
    # Ordenar regresores por Spearman + MRR + Top-1 (evita sobreajustar al ruido de 105 carreras)
    val_df_res = val_df_res.sort_values(["mrr", "spearman", "top1_acc"], ascending=False).reset_index(drop=True)
    val_df_res.to_csv(config.REPORTS_DIR / "model_comparison_val.csv", index=False)

    print("=== COMPARATIVA EN VAL (ORDENADA POR MRR / SPEARMAN) ===")
    for _, r in val_df_res.head(14).iterrows():
        r2_str = f"{r['r2']:.3f}" if pd.notna(r["r2"]) else "  n/a"
        mae_str = f"{r['mae']:.4f}" if pd.notna(r["mae"]) else "   n/a"
        print(
            f"  {r['model']:26s} | {r['target']:18s} | MAE={mae_str} | R2={r2_str} | "
            f"Top-1={100*r['top1_acc']:5.1f}% | Top-3={100*r['top3_acc']:5.1f}% | "
            f"MRR={r['mrr']:.3f} | Spearman={r['spearman']:.3f}"
        )

    # 3) Selección estricta del mejor modelo de REGRESIÓN en Val
    reg_only = val_df_res.loc[val_df_res["kind"] == "regression"].reset_index(drop=True)
    best_row = reg_only.iloc[0]
    best_name = str(best_row["model"])
    best_target = str(best_row["target"])
    best_hib = best_target == config.PRIMARY_TARGET

    # Recuperar estimador ganador y calibrar softmax SOLO en Val
    cand_map = {n: (est, dense) for n, est, dense in _build_regressor_candidates()}
    best_est_cls_template, best_dense = cand_map[best_name]

    val_best = val_df.copy()
    val_best["pred"] = (
        val_preds_speed[best_name] if best_target == config.PRIMARY_TARGET else val_preds_delta[best_name]
    )
    best_temp = _fit_temperature(val_best, "pred", higher_is_better=best_hib)

    print(
        f"\n>>> GANADOR DE REGRESIÓN EN VAL: {best_name} | target={best_target} | "
        f"MRR={best_row['mrr']:.3f} | Spearman={best_row['spearman']:.3f} | "
        f"Top-1={100*best_row['top1_acc']:.1f}% | temperature={best_temp:.4f}"
    )

    # 4) Reentrenamiento en Train+Val y evaluación ÚNICA en Test intacto
    from sklearn.base import clone

    train_val_df = pd.concat([train_df, val_df], ignore_index=True)
    tv_fit = train_val_df.dropna(subset=[best_target])

    eval_pipe = Pipeline(
        steps=[
            ("pre", _make_preprocessor(ALL_NUMERIC_FEATURES, CATEGORICAL_FEATURES, dense=best_dense)),
            ("model", clone(best_est_cls_template)),
        ]
    )
    eval_pipe.fit(tv_fit[ALL_FEATURES], tv_fit[best_target])

    test_eval = test_df.copy()
    test_eval["pred"] = eval_pipe.predict(test_eval[ALL_FEATURES])
    test_eval["pred_prob"] = softmax_race_probs(
        test_eval, "pred", temperature=best_temp, higher_is_better=best_hib
    )

    best_test_m = evaluate_predictions(
        test_eval, target_col=best_target, pred_col="pred", higher_is_better=best_hib
    )
    best_test_p = _race_prob_metrics(test_eval, "pred_prob")

    # Comparación en Test: baseline Ridge simple (Paso 5), challenger LogReg, naive y odds
    base_pipe = Pipeline(
        steps=[
            ("pre", _make_preprocessor(BASIC_NUMERIC_FEATURES, BASIC_CATEGORICAL_FEATURES)),
            ("model", Ridge(alpha=10.0)),
        ]
    )
    tv_base_fit = train_val_df.dropna(subset=[config.PRIMARY_TARGET])
    base_pipe.fit(tv_base_fit[BASIC_NUMERIC_FEATURES + BASIC_CATEGORICAL_FEATURES], tv_base_fit[config.PRIMARY_TARGET])
    test_base = test_df.copy()
    test_base["pred"] = base_pipe.predict(test_base[BASIC_NUMERIC_FEATURES + BASIC_CATEGORICAL_FEATURES])
    base_test_m = evaluate_predictions(test_base, config.PRIMARY_TARGET, "pred", higher_is_better=True)

    clf_test_pipe = Pipeline(
        steps=[
            ("pre", _make_preprocessor(ALL_NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("model", LogisticRegression(C=0.2, max_iter=2000, random_state=config.RANDOM_SEED)),
        ]
    )
    clf_test_pipe.fit(train_val_df[ALL_FEATURES], train_val_df["won"])
    test_clf = test_df.copy()
    test_clf["pred_prob"] = clf_test_pipe.predict_proba(test_clf[ALL_FEATURES])[:, 1]
    clf_test_rnk = ranking_metrics(test_clf, "pred_prob", higher_is_better=True)

    ts_test_rnk = ranking_metrics(test_df, "top_speed_rating", higher_is_better=True)
    complete_odds = test_df.groupby("race_id")["odds"].apply(lambda s: s.notna().all())
    odds_sub = test_df.loc[test_df["race_id"].isin(complete_odds[complete_odds].index)]
    odds_test_rnk = ranking_metrics(odds_sub, "odds", higher_is_better=False)

    final_rows = [
        {"system": "Mayor top_speed_rating (ingenuo)", **ts_test_rnk, "mae": np.nan, "rmse": np.nan, "r2": np.nan, "race_log_loss": np.nan, "brier": np.nan},
        {"system": "Baseline Ridge (Paso 5, sin features causales)", **base_test_m, "race_log_loss": np.nan, "brier": np.nan},
        {"system": f"MEJOR REGRESOR: {best_name} ({best_target})", **best_test_m, **best_test_p},
        {"system": "Challenger LogReg(C=0.2) sobre `won`", **clf_test_rnk, "mae": np.nan, "rmse": np.nan, "r2": np.nan, "race_log_loss": np.nan, "brier": np.nan},
        {"system": "Favorito mercado (`odds`, solo benchmark)", **odds_test_rnk, "mae": np.nan, "rmse": np.nan, "r2": np.nan, "race_log_loss": np.nan, "brier": np.nan},
    ]
    final_df = pd.DataFrame(final_rows)
    final_df.to_csv(config.REPORTS_DIR / "final_test_metrics.csv", index=False)

    print("\n=== EVALUACIÓN FINAL ÚNICA EN TEST (105 CARRERAS INTACTAS) ===")
    for _, r in final_df.iterrows():
        print(
            f"  {r['system']:48s} | Top-1={100*r['top1_acc']:5.1f}% | "
            f"Top-3={100*r['top3_acc']:5.1f}% | MRR={r['mrr']:.3f} | "
            f"Spearman={r['spearman']:.3f} (n={int(r['n_races'])})"
        )
    print(
        f"  Detalles regresor ganador: MAE={best_test_m['mae']:.4f} | RMSE={best_test_m['rmse']:.4f} | "
        f"R2={best_test_m['r2']:.3f} | log_loss={best_test_p['race_log_loss']:.3f} | Brier={best_test_p['brier']:.4f}"
    )

    # 5) Diagnóstico visual y análisis de errores en Test
    _plot_diagnostics(test_eval, best_target, "pred", "pred_prob", eval_pipe)
    err_df = _save_error_analysis(test_eval, "pred", "pred_prob", higher_is_better=best_hib)
    print(
        f"Errores Top-1 en Test: {len(err_df)}/{best_test_m['n_races']} carreras "
        f"(en {int((err_df['true_winner_rank'] <= 3).sum())} de ellas el ganador real fue Top-3)."
    )

    # 6) Reentrenar ganador en TODO el historial (700 carreras) para predecir R_NEXT en Paso 8
    full_fit = hist_feat.dropna(subset=[best_target])
    final_pipe = Pipeline(
        steps=[
            ("pre", _make_preprocessor(ALL_NUMERIC_FEATURES, CATEGORICAL_FEATURES, dense=best_dense)),
            ("model", clone(best_est_cls_template)),
        ]
    )
    final_pipe.fit(full_fit[ALL_FEATURES], full_fit[best_target])

    bundle = {
        "model_name": best_name,
        "target": best_target,
        "higher_is_better": best_hib,
        "feature_cols": ALL_FEATURES,
        "numeric_cols": ALL_NUMERIC_FEATURES,
        "categorical_cols": CATEGORICAL_FEATURES,
        "temperature": best_temp,
        "pipeline": final_pipe,
        "test_metrics": {**best_test_m, **best_test_p},
        "train_rows_full": len(full_fit),
    }
    model_path = config.MODELS_DIR / "best_model.joblib"
    joblib.dump(bundle, model_path)
    print(f"Modelo final guardado (reentrenado en {len(full_fit)} filas) -> {model_path}")


if __name__ == "__main__":
    run_training()
