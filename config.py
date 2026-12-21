"""Configuration constants for the NOVA Smart Appointment Booking Assistant."""

from __future__ import annotations

import os
from datetime import time
from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent
DATABASE_DIR: Path = BASE_DIR / "database"
SCHEMA_PATH: Path = DATABASE_DIR / "schema.sql"
DEFAULT_DB_PATH: Path = DATABASE_DIR / "nova.db"

AI_MODELS_DIR: Path = BASE_DIR / "ai_models"
AI_DATA_DIR: Path = AI_MODELS_DIR / "data"
AI_ARTIFACTS_DIR: Path = AI_MODELS_DIR / "artifacts"
INTENT_DATASET_PATH: Path = AI_DATA_DIR / "intent_dataset.csv"
SLOT_DATASET_PATH: Path = AI_DATA_DIR / "slot_dataset.csv"
INTENT_MODEL_PATH: Path = AI_ARTIFACTS_DIR / "intent_classifier.joblib"
SLOT_MODEL_PATH: Path = AI_ARTIFACTS_DIR / "slot_model.joblib"
MODEL_METRICS_PATH: Path = AI_ARTIFACTS_DIR / "metrics.json"

# Application metadata
APP_NAME: str = "NOVA"
APP_SUBTITLE: str = "Smart Appointment Booking Assistant"
DISCLAIMER_BANNER: str = (
    "Educational prototype. Not for real medical, financial, or enterprise use."
)

# Business hours configuration (local time; production must handle time zones)
BUSINESS_START_TIME: time = time(9, 0)
BUSINESS_END_TIME: time = time(17, 0)
SLOT_STEP_MINUTES: int = 30
# Monday=0 through Friday=4
BUSINESS_WEEKDAYS: tuple[int, ...] = (0, 1, 2, 3, 4)

# Seeded services: (name, duration_minutes)
DEFAULT_SERVICES: tuple[tuple[str, int], ...] = (
    ("Consultation", 30),
    ("Checkup", 45),
    ("Follow-up", 20),
)

# Seeded demo administrator (override via NOVA_ADMIN_PASSWORD before public hosting)
DEMO_ADMIN_PASSWORD_LITERAL: str = "NovaDemo123!"
DEFAULT_ADMIN_NAME: str = "NOVA Administrator"
DEFAULT_ADMIN_EMAIL: str = os.getenv("NOVA_ADMIN_EMAIL", "admin@nova.local")
DEFAULT_ADMIN_PASSWORD: str = os.getenv("NOVA_ADMIN_PASSWORD", DEMO_ADMIN_PASSWORD_LITERAL)

# Security and validation limits
PBKDF2_ITERATIONS: int = 200_000
SALT_BYTES: int = 16
MIN_PASSWORD_LENGTH: int = 8
MAX_PASSWORD_LENGTH: int = 128
MAX_NAME_LENGTH: int = 100
MAX_EMAIL_LENGTH: int = 254
MAX_CHAT_INPUT_LENGTH: int = 500
MAX_LOGIN_ATTEMPTS: int = 5
LOGIN_LOCKOUT_SECONDS: int = 60

# NLP & ML configuration
INTENT_LABELS: tuple[str, ...] = (
    "book",
    "cancel",
    "check_availability",
    "view_appointments",
    "greeting",
    "other",
)
RANDOM_SEED: int = 42
