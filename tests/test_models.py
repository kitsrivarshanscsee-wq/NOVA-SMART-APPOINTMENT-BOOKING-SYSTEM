"""Tests for synthetic data generation, model training, loading, and output shapes."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import config
from ai_models.generate_data import INTENT_TEMPLATES, generate_intent_dataset, generate_slot_dataset
from ai_models.intent_classifier import load_intent_model, predict_intent
from ai_models.slot_model import get_top_suggested_slots, load_slot_model, score_slots
from ai_models.train_model import train_all_models


def test_synthetic_generators_meet_template_and_schema_requirements(tmp_path: Path) -> None:
    """Intent generator has >= 40 templates per intent and slot generator outputs expected columns."""
    for intent in config.INTENT_LABELS:
        assert len(INTENT_TEMPLATES[intent]) >= 40

    intent_csv = tmp_path / "intent.csv"
    slot_csv = tmp_path / "slot.csv"

    intent_df = generate_intent_dataset(output_path=intent_csv)
    slot_df = generate_slot_dataset(n_samples=200, output_path=slot_csv)

    assert intent_csv.exists()
    assert slot_csv.exists()
    assert set(intent_df["intent"].unique()) == set(config.INTENT_LABELS)
    assert set(slot_df.columns) == {
        "hour_of_day",
        "day_of_week",
        "service_duration",
        "existing_bookings_day",
        "days_until",
        "is_adjacent",
        "suitable",
    }
    assert set(slot_df["suitable"].unique()).issubset({0, 1})


def test_train_load_and_inference_shapes(tmp_path: Path) -> None:
    """Training persists joblib models and inference returns valid shapes and labels."""
    intent_model_path = tmp_path / "intent.joblib"
    slot_model_path = tmp_path / "slot.joblib"
    metrics_path = tmp_path / "metrics.json"
    intent_csv = tmp_path / "intent.csv"
    slot_csv = tmp_path / "slot.csv"

    metrics = train_all_models(
        metrics_path=metrics_path,
        intent_model_path=intent_model_path,
        slot_model_path=slot_model_path,
        intent_dataset_path=intent_csv,
        slot_dataset_path=slot_csv,
    )

    assert intent_model_path.exists()
    assert slot_model_path.exists()
    assert metrics_path.exists()
    assert metrics["intent_classifier"]["accuracy"] > 0.7
    assert metrics["slot_model"]["accuracy"] > 0.6

    loaded_intent = load_intent_model(intent_model_path)
    loaded_slot = load_slot_model(slot_model_path)
    assert len(loaded_intent.classes_) == len(config.INTENT_LABELS)
    assert len(loaded_slot.classes_) == 2

    pred = predict_intent("Book a checkup next Tuesday at 3pm", model_path=intent_model_path)
    assert pred.intent in config.INTENT_LABELS
    assert pred.intent == "book"
    assert 0.0 <= pred.confidence <= 1.0
    assert len(pred.probabilities) == len(config.INTENT_LABELS)

    sample_slots = [
        {
            "start_time": datetime(2026, 12, 22, 10, 0).isoformat(),
            "hour_of_day": 10.0,
            "day_of_week": 1,
            "duration_minutes": 30,
            "bookings_that_day": 2,
            "days_until": 5,
            "is_adjacent": 1,
        },
        {
            "start_time": datetime(2026, 12, 22, 16, 0).isoformat(),
            "hour_of_day": 16.0,
            "day_of_week": 4,
            "duration_minutes": 45,
            "bookings_that_day": 10,
            "days_until": 0,
            "is_adjacent": 0,
        },
        {
            "start_time": datetime(2026, 12, 22, 14, 0).isoformat(),
            "hour_of_day": 14.0,
            "day_of_week": 2,
            "duration_minutes": 30,
            "bookings_that_day": 3,
            "days_until": 3,
            "is_adjacent": 0,
        },
        {
            "start_time": datetime(2026, 12, 22, 9, 0).isoformat(),
            "hour_of_day": 9.0,
            "day_of_week": 0,
            "duration_minutes": 20,
            "bookings_that_day": 1,
            "days_until": 1,
            "is_adjacent": 0,
        },
    ]
    ranked = score_slots(sample_slots, model_path=slot_model_path)
    assert len(ranked) == 4
    assert all(0.0 <= item["suitability_score"] <= 1.0 for item in ranked)
    assert ranked[0]["suitability_score"] >= ranked[-1]["suitability_score"]

    top3 = get_top_suggested_slots(sample_slots, top_k=3, model_path=slot_model_path)
    assert len(top3) == 3
