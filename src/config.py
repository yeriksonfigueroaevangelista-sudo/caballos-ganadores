"""Configuración central: rutas, constantes, targets y reglas anti-leakage."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"

# Archivos originales (solo lectura)
HORSES_CSV = BASE_DIR / "horses.csv"
JOCKEYS_CSV = BASE_DIR / "jockeys.csv"
RACES_CSV = BASE_DIR / "races.csv"
RACE_RESULTS_CSV = BASE_DIR / "race_results.csv"
UPCOMING_INFO_CSV = BASE_DIR / "upcoming_race_info.csv"
UPCOMING_ENTRIES_CSV = BASE_DIR / "upcoming_race_entries.csv"

# Reproducibilidad y split temporal (proporción de carreras ordenadas por fecha)
RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Targets continuos de regresión
PRIMARY_TARGET = "speed_mps"
ALT_TARGET = "delta_to_race_mean"

# Columnas PROHIBIDAS como features de entrada:
# - Resultados de la carrera actual (leakage directo)
# - `odds` (no disponible en upcoming_race_entries.csv; solo benchmark de mercado)
FORBIDDEN_FEATURES = (
    "odds",
    "finish_position",
    "finish_time_sec",
    "won",
    "speed_mps",
    "delta_to_race_mean",
)

# Columnas sospechosas de fuga estática (se evalúan en ablación en el Paso 6)
SUSPECT_STATIC_FEATURES = ("career_win_rate_pct",)

# Categorías problemáticas detectadas en el diagnóstico (Palomino = solo H030)
TRAP_CATEGORICAL_FEATURES = ("color",)

# Columnas de identificación/metadata no predictivas por sí solas
ID_COLUMNS = ("race_id", "date", "horse_id", "jockey_id", "name", "jockey_name")
