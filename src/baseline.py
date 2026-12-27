"""Modelo baseline de regresión extremo a extremo (Paso 5).

Entrena un `Ridge` simple sobre features básicas disponibles en R_NEXT
(sin `odds`, sin `color`, sin `career_win_rate_pct` y sin IDs) y compara
los targets continuos `speed_mps` vs `delta_to_race_mean` únicamente en Val.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.data_loader import load_datasets
from src.metrics import evaluate_predictions, temporal_race_split

BASIC_NUMERIC_FEATURES = [
    "distance_m",
    "num_runners",
    "post_position",
    "jockey_weight_kg",
    "avg_finish_last5",
    "age_years",
    "horse_weight_kg",
    "height_hands",
    "top_speed_rating",
    "stamina_rating",
    "career_starts",
    "years_experience",
    "jockey_base_weight_kg",
]

BASIC_CATEGORICAL_FEATURES = [
    "track",
    "surface",
    "weather",
    "track_condition",
    "sex",
    "trainer",
]


def _assert_clean_features(feature_cols: list[str]) -> None:
    """Garantiza que no se cuele ninguna columna prohibida, sospechosa o trampa."""
    blocked = set(
        config.FORBIDDEN_FEATURES
        + config.SUSPECT_STATIC_FEATURES
        + config.TRAP_CATEGORICAL_FEATURES
        + config.ID_COLUMNS
    )
    leaked = blocked.intersection(feature_cols)
    assert not leaked, f"Features bloqueadas detectadas en baseline: {leaked}"


def build_ridge_pipeline(alpha: float = 10.0) -> Pipeline:
    """Construye el pipeline preprocesamiento + Ridge."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    pre = ColumnTransformer(
        transformers=[
            ("num", num_pipe, BASIC_NUMERIC_FEATURES),
            ("cat", cat_pipe, BASIC_CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(steps=[("preprocessor", pre), ("model", Ridge(alpha=alpha))])


def run_baseline() -> pd.DataFrame:
    """Entrena el baseline en Train y evalúa únicamente en Val."""
    feature_cols = BASIC_NUMERIC_FEATURES + BASIC_CATEGORICAL_FEATURES
    _assert_clean_features(feature_cols)

    history_df, _, _ = load_datasets()
    train_df, val_df, _ = temporal_race_split(history_df)

    # Confirmar compatibilidad exacta con upcoming_race_entries
    results = []
    coef_table = {}
    for target, higher_is_better in (
        (config.PRIMARY_TARGET, True),
        (config.ALT_TARGET, False),
    ):
        train_fit = train_df.dropna(subset=[target]).copy()
        pipe = build_ridge_pipeline(alpha=10.0)
        pipe.fit(train_fit[feature_cols], train_fit[target])

        val_eval = val_df.copy()
        val_eval["pred"] = pipe.predict(val_eval[feature_cols])
        metrics = evaluate_predictions(
            val_eval,
            target_col=target,
            pred_col="pred",
            higher_is_better=higher_is_better,
        )
        results.append(
            {
                "model": f"Ridge(alpha=10) baseline",
                "target": target,
                "train_rows": len(train_fit),
                **metrics,
            }
        )

        # Guardar top coeficientes estandarizados
        feat_names = pipe.named_steps["preprocessor"].get_feature_names_out()
        coefs = pd.Series(pipe.named_steps["model"].coef_, index=feat_names)
        coef_table[target] = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(10)

    res_df = pd.DataFrame(results)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = config.REPORTS_DIR / "baseline_results.csv"
    res_df.to_csv(out_csv, index=False)

    print("=== BASELINE RIDGE EN VAL (TEST RESERVADO) ===")
    for _, r in res_df.iterrows():
        print(
            f"  Target={r['target']:18s} | MAE={r['mae']:.4f} | RMSE={r['rmse']:.4f} | "
            f"R2={r['r2']:.3f} | Top-1={100*r['top1_acc']:5.1f}% | "
            f"Top-3={100*r['top3_acc']:5.1f}% | MRR={r['mrr']:.3f} | "
            f"Spearman={r['spearman']:.3f} (n={int(r['n_races'])})"
        )

    print("\n--- Top 10 coeficientes estandarizados (speed_mps) ---")
    for name, val in coef_table[config.PRIMARY_TARGET].items():
        print(f"  {name:35s}: {val:+.4f}")

    print(f"\nGuardado en: {out_csv}")
    return res_df


if __name__ == "__main__":
    run_baseline()
