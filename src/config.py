import os
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


# ============================================================
# PROJECT
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

APP_NAME = os.getenv(
    "APP_NAME",
    "Wildlife ML System"
)

APP_VERSION = os.getenv(
    "APP_VERSION",
    "1.0.0"
)


# ============================================================
# DATA DIRECTORIES
# ============================================================

DATA_DIR = BASE_DIR / "data"

RAW_DATA_DIR = DATA_DIR / "raw"

RAW_DATASET_DIR = RAW_DATA_DIR / "dataset"

TRAIN_DIR = RAW_DATA_DIR / "train"

VALIDATION_DIR = RAW_DATA_DIR / "validation"

TEST_DIR = RAW_DATA_DIR / "test"

PROCESSED_DATA_DIR = DATA_DIR / "processed"

UPLOADED_DATA_DIR = DATA_DIR / "uploaded"

RETRAINING_DATA_DIR = (
    UPLOADED_DATA_DIR / "retraining"
)


# ============================================================
# MODEL DIRECTORIES
# ============================================================

MODELS_DIR = BASE_DIR / "models"

MODEL_NAME = "wildlife_classifier"

MODEL_PATH = (
    MODELS_DIR /
    f"{MODEL_NAME}.keras"
)

CLASS_NAMES_PATH = (
    MODELS_DIR /
    "class_names.json"
)


# ============================================================
# RESULTS
# ============================================================

RESULTS_DIR = BASE_DIR / "results"

VISUALIZATIONS_DIR = (
    BASE_DIR / "visualizations"
)


# ============================================================
# IMAGE CONFIGURATION
# ============================================================

IMAGE_SIZE = 224

NUM_CHANNELS = 3


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

BATCH_SIZE = 32

EPOCHS = 20

RANDOM_STATE = 42

LEARNING_RATE = 0.0001


# ============================================================
# PREDICTION CONFIGURATION
# ============================================================

CONFIDENCE_THRESHOLD = 0.60


# ============================================================
# API CONFIGURATION
# ============================================================

API_HOST = os.getenv(
    "API_HOST",
    "127.0.0.1"
)

API_PORT = int(
    os.getenv(
        "API_PORT",
        "8000"
    )
)


# ============================================================
# DATABASE CONFIGURATION
# ============================================================

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"sqlite:///{BASE_DIR / 'wildlife.db'}"
)


# ============================================================
# CREATE REQUIRED DIRECTORIES
# ============================================================

for directory in [
    DATA_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    UPLOADED_DATA_DIR,
    RETRAINING_DATA_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    VISUALIZATIONS_DIR,
]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )
