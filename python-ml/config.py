"""Configuración centralizada del microservicio de Machine Learning SUNASS-ML."""

from pathlib import Path
import os
import sys

BASE_DIR = Path(__file__).resolve().parent
LOCAL_PACKAGES_DIR = BASE_DIR / ".packages"
if LOCAL_PACKAGES_DIR.exists() and str(LOCAL_PACKAGES_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGES_DIR))

MODEL_STORAGE_DIR = Path(
    os.getenv("MODEL_STORAGE_DIR", str(BASE_DIR / "models" / "artifacts"))
).resolve()
MODEL_STORAGE_DIR.mkdir(parents=True, exist_ok=True)

DATA_STORAGE_DIR = Path(
    os.getenv("DATA_STORAGE_DIR", str(BASE_DIR / "models" / "datasets"))
).resolve()
DATA_STORAGE_DIR.mkdir(parents=True, exist_ok=True)

ML_HOST = os.getenv("ML_HOST", "0.0.0.0")
ML_PORT = int(os.getenv("ML_PORT", "8000"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
RARE_CATEGORY_MIN_FREQ = int(os.getenv("RARE_CATEGORY_MIN_FREQ", "5"))
HIGH_CARDINALITY_TOP_K = int(os.getenv("HIGH_CARDINALITY_TOP_K", "50"))
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.20"))
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
APP_API_KEY = os.getenv("APP_API_KEY", "")
