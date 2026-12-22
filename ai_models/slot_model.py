"""Inference wrapper for NOVA's demonstration slot suitability ranking model.

Note: Trained solely on synthetic data labels; not a clinical or enterprise scheduling engine.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

import config
from ai_models.train_model import SLOT_FEATURE_COLUMNS, train_slot_model


def load_slot_model(model_path: Path | None = None) -> Any:
    """Load the persisted Random Forest slot suitability model, training if missing."""
    resolved = model_path or config.SLOT_MODEL_PATH
    if not resolved.exists():
        train_slot_model(model_path=resolved)
    return joblib.load(resolved)


def score_slots(
    slots: list[dict[str, Any]],
    model_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Score and rank available slots by predicted suitability probability (descending)."""
    if not slots:
        return []

    model = load_slot_model(model_path=model_path)
    feature_rows = [
        {
            "hour_of_day": float(slot["hour_of_day"]),
            "day_of_week": int(slot["day_of_week"]),
            "service_duration": int(slot["duration_minutes"]),
            "existing_bookings_day": int(slot["bookings_that_day"]),
            "days_until": int(slot["days_until"]),
            "is_adjacent": int(slot["is_adjacent"]),
        }
        for slot in slots
    ]
    features_df = pd.DataFrame(feature_rows, columns=list(SLOT_FEATURE_COLUMNS))
    proba_matrix = model.predict_proba(features_df)
    classes = list(model.classes_)
    pos_index = classes.index(1) if 1 in classes else 0

    ranked: list[dict[str, Any]] = []
    for slot, probs in zip(slots, proba_matrix):
        enriched = dict(slot)
        enriched["suitability_score"] = round(float(probs[pos_index]), 4)
        ranked.append(enriched)

    ranked.sort(
        key=lambda item: (-item["suitability_score"], item["start_time"]),
    )
    return ranked


def get_top_suggested_slots(
    slots: list[dict[str, Any]],
    top_k: int = 3,
    model_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Return the top-k highest-scoring available slots."""
    return score_slots(slots, model_path=model_path)[:top_k]
