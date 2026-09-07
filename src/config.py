"""Felles konfigurasjon: filstier, målstasjoner og featuresett.

Samlet ett sted slik at pipeline, modelltrening og prediksjon
alltid bruker de samme kolonnene og stasjonene.
"""

from pathlib import Path

# Prosjektrot = mappen over src/
ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

STATIONS_CSV = RAW_DIR / "stations.csv"
TRIPS_CSV = RAW_DIR / "trips.csv"
WEATHER_CSV = RAW_DIR / "weather.csv"

MODEL_READY_CSV = PROCESSED_DIR / "model_ready.csv"
MODEL_FILE = MODELS_DIR / "trained_model.pkl"

SEED = 42

# Stasjonene modellen predikerer for
TARGET_STATIONS = [
    "Møllendalsplass",
    "Torgallmenningen",
    "Grieghallen",
    "Høyteknologisenteret",
    "Studentboligene",
    "Akvariet",
    "Damsgårdsveien 71",
    "Dreggsallmenningen Sør",
    "Florida Bybanestopp",
]

def require_raw_data():
    """Gir en tydelig feilmelding hvis rådatafilene mangler."""
    missing = [p.name for p in (STATIONS_CSV, TRIPS_CSV, WEATHER_CSV) if not p.exists()]
    if missing:
        raise SystemExit(
            f"Fant ikke rådatafilene: {', '.join(missing)}\n"
            f"Legg dem i {RAW_DIR} og kjør på nytt."
        )


TARGET = "free_bikes_next_hour"

NUM_FEATURES = [
    "free_bikes",
    "temperature",
    "wind_speed",
    "precipitation",
    "dep_prev_hour",
    "arr_prev_hour",
    "weekday",
    "bike_fill_ratio",
    "hour_sin",
    "hour_cos",
    "is_rush",
    "is_weekend",
    "is_night",
    "month_sin",
    "month_cos",
    "is_winter",
]

CAT_FEATURES = ["station"]

FEATURE_COLS = CAT_FEATURES + NUM_FEATURES
