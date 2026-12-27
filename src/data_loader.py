"""Carga, unión limpia y validación de integridad de los 6 CSV del dataset."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config


@dataclass(frozen=True)
class RawTables:
    """Contenedor tipado para las tablas originales sin modificar."""

    horses: pd.DataFrame
    jockeys: pd.DataFrame
    races: pd.DataFrame
    race_results: pd.DataFrame
    upcoming_info: pd.DataFrame
    upcoming_entries: pd.DataFrame


def load_raw_tables() -> RawTables:
    """Lee los 6 CSV desde disco parseando las fechas."""
    horses = pd.read_csv(config.HORSES_CSV)
    jockeys = pd.read_csv(config.JOCKEYS_CSV)
    races = pd.read_csv(config.RACES_CSV, parse_dates=["date"])
    race_results = pd.read_csv(config.RACE_RESULTS_CSV)
    upcoming_info = pd.read_csv(config.UPCOMING_INFO_CSV, parse_dates=["date"])
    upcoming_entries = pd.read_csv(config.UPCOMING_ENTRIES_CSV)
    return RawTables(
        horses=horses,
        jockeys=jockeys,
        races=races,
        race_results=race_results,
        upcoming_info=upcoming_info,
        upcoming_entries=upcoming_entries,
    )


def validate_raw_tables(raw: RawTables) -> None:
    """Ejecuta aserciones estrictas de integridad referencial, llaves y consistencia."""
    for name, df in (
        ("horses", raw.horses),
        ("jockeys", raw.jockeys),
        ("races", raw.races),
        ("race_results", raw.race_results),
        ("upcoming_info", raw.upcoming_info),
        ("upcoming_entries", raw.upcoming_entries),
    ):
        assert not df.empty, f"Tabla vacía: {name}"
        assert df.duplicated().sum() == 0, f"Filas duplicadas en {name}"

    # Llaves primarias únicas
    assert raw.horses["horse_id"].is_unique, "horse_id duplicado en horses.csv"
    assert raw.jockeys["jockey_id"].is_unique, "jockey_id duplicado en jockeys.csv"
    assert raw.races["race_id"].is_unique, "race_id duplicado en races.csv"
    assert raw.upcoming_info["race_id"].is_unique, "race_id duplicado en upcoming_race_info.csv"

    # Sin nulos en tablas maestras y futuras
    for name, df in (
        ("horses", raw.horses),
        ("jockeys", raw.jockeys),
        ("races", raw.races),
        ("upcoming_info", raw.upcoming_info),
        ("upcoming_entries", raw.upcoming_entries),
    ):
        null_count = int(df.isna().sum().sum())
        assert null_count == 0, f"Nulos inesperados ({null_count}) en {name}"

    # Llaves compuestas en resultados históricos
    res = raw.race_results
    for cols in (
        ["race_id", "horse_id"],
        ["race_id", "post_position"],
        ["race_id", "jockey_id"],
        ["race_id", "finish_position"],
    ):
        assert res.duplicated(subset=cols).sum() == 0, f"Duplicados en clave {cols}"

    # Integridad referencial (histórico + futuro)
    horse_ids = set(raw.horses["horse_id"])
    jockey_ids = set(raw.jockeys["jockey_id"])
    race_ids = set(raw.races["race_id"])
    upcoming_race_ids = set(raw.upcoming_info["race_id"])

    assert set(res["race_id"]) == race_ids, "Desajuste entre race_id de races y race_results"
    assert set(res["horse_id"]).issubset(horse_ids), "horse_id desconocido en race_results"
    assert set(res["jockey_id"]).issubset(jockey_ids), "jockey_id desconocido en race_results"

    ue = raw.upcoming_entries
    assert set(ue["race_id"]).issubset(upcoming_race_ids), "race_id desconocido en upcoming_entries"
    assert set(ue["horse_id"]).issubset(horse_ids), "horse_id desconocido en upcoming_entries"
    assert set(ue["jockey_id"]).issubset(jockey_ids), "jockey_id desconocido en upcoming_entries"
    assert ue.duplicated(subset=["race_id", "horse_id"]).sum() == 0, "Caballo duplicado en R_NEXT"
    assert ue.duplicated(subset=["race_id", "post_position"]).sum() == 0, "Post duplicado en R_NEXT"
    assert ue.duplicated(subset=["race_id", "jockey_id"]).sum() == 0, "Jinete duplicado en R_NEXT"

    # Reglas de negocio por carrera
    winners_per_race = res.groupby("race_id")["won"].sum()
    assert (winners_per_race == 1).all(), "Debe haber exactamente 1 ganador por carrera"
    assert ((res["finish_position"] == 1) == (res["won"] == 1)).all(), (
        "finish_position == 1 no coincide con won == 1"
    )

    counts = res.groupby("race_id").size().rename("actual_runners")
    expected = raw.races.set_index("race_id")["num_runners"]
    assert (counts == expected.loc[counts.index]).all(), "num_runners no coincide con filas"

    up_counts = ue.groupby("race_id").size()
    up_expected = raw.upcoming_info.set_index("race_id")["num_runners"]
    assert (up_counts == up_expected.loc[up_counts.index]).all(), (
        "num_runners de R_NEXT no coincide con upcoming_entries"
    )

    # Orden monótono: menor finish_time_sec => mejor finish_position
    valid_times = res.dropna(subset=["finish_time_sec"]).sort_values(
        ["race_id", "finish_position"]
    )
    diffs = valid_times.groupby("race_id")["finish_time_sec"].diff().dropna()
    assert (diffs >= 0).all(), "finish_time_sec no es monótono respecto a finish_position"

    # Verificar brecha temporal y ausencia de odds en upcoming
    assert raw.races["date"].max() < raw.upcoming_info["date"].min(), (
        "La carrera futura no es posterior al historial"
    )
    assert "odds" not in ue.columns, (
        "odds apareció en upcoming_entries; revisar estrategia de features"
    )


def _merge_master(
    entries: pd.DataFrame,
    races: pd.DataFrame,
    horses: pd.DataFrame,
    jockeys: pd.DataFrame,
) -> pd.DataFrame:
    """Une entradas con carreras, caballos y jinetes evitando colisiones de nombres."""
    horses_renamed = horses.rename(columns={"weight_kg": "horse_weight_kg"})
    jockeys_renamed = jockeys.rename(columns={"weight_kg": "jockey_base_weight_kg"})

    df = (
        entries.merge(races, on="race_id", how="left", validate="many_to_one")
        .merge(horses_renamed, on="horse_id", how="left", validate="many_to_one")
        .merge(jockeys_renamed, on="jockey_id", how="left", validate="many_to_one")
    )
    return df.sort_values(["date", "race_id", "post_position"]).reset_index(drop=True)


def add_regression_targets(history_df: pd.DataFrame) -> pd.DataFrame:
    """Agrega los targets continuos `speed_mps` y `delta_to_race_mean` al historial.

    Las filas con `finish_time_sec` nulo quedan con target NaN para poder conservarlas
    al calcular historiales causales basados en `finish_position` / `won`.
    """
    df = history_df.copy()
    df["speed_mps"] = np.where(
        df["finish_time_sec"].notna(),
        df["distance_m"] / df["finish_time_sec"],
        np.nan,
    )
    race_mean_time = df.groupby("race_id")["finish_time_sec"].transform("mean")
    df["delta_to_race_mean"] = df["finish_time_sec"] - race_mean_time
    return df


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame, RawTables]:
    """Carga, valida y devuelve `(history_df, upcoming_df, raw_tables)`."""
    raw = load_raw_tables()
    validate_raw_tables(raw)

    history_df = _merge_master(raw.race_results, raw.races, raw.horses, raw.jockeys)
    history_df = add_regression_targets(history_df)

    upcoming_df = _merge_master(
        raw.upcoming_entries, raw.upcoming_info, raw.horses, raw.jockeys
    )
    return history_df, upcoming_df, raw


def print_summary() -> None:
    """Imprime un diagnóstico rápido del dataset maestro validado."""
    history_df, upcoming_df, _ = load_datasets()
    n_races = history_df["race_id"].nunique()
    n_valid_target = int(history_df["speed_mps"].notna().sum())
    n_missing_target = int(history_df["speed_mps"].isna().sum())
    n_missing_winners = int(
        history_df.loc[history_df["speed_mps"].isna(), "won"].sum()
    )

    print("=== VALIDACIÓN DE DATOS: OK ===")
    print(f"Histórico: {history_df.shape[0]} filas x {history_df.shape[1]} columnas | {n_races} carreras")
    print(f"Rango fechas histórico: {history_df['date'].min().date()} -> {history_df['date'].max().date()}")
    print(
        f"Targets continuos válidos: {n_valid_target} | "
        f"nulos en finish_time_sec: {n_missing_target} (ganadores: {n_missing_winners})"
    )
    print(
        f"speed_mps: min={history_df['speed_mps'].min():.3f}, "
        f"med={history_df['speed_mps'].median():.3f}, "
        f"max={history_df['speed_mps'].max():.3f}"
    )
    print(
        f"delta_to_race_mean: min={history_df['delta_to_race_mean'].min():.3f}, "
        f"std={history_df['delta_to_race_mean'].std():.3f}, "
        f"max={history_df['delta_to_race_mean'].max():.3f}"
    )
    print(
        f"Próxima carrera ({upcoming_df['race_id'].iloc[0]}): "
        f"{upcoming_df['date'].iloc[0].date()} | {upcoming_df.shape[0]} filas x {upcoming_df.shape[1]} cols"
    )
    shared = sorted(set(history_df.columns) & set(upcoming_df.columns))
    only_hist = sorted(set(history_df.columns) - set(upcoming_df.columns))
    print(f"Columnas compartidas ({len(shared)}) | Solo en histórico ({len(only_hist)}): {only_hist}")


if __name__ == "__main__":
    print_summary()
