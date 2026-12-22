"""Inference wrapper for NOVA's NLP intent classifier."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

import config
from ai_models.train_model import train_intent_model


@dataclass(frozen=True)
class IntentPrediction:
    """Predicted intent label and per-class confidence scores."""

    intent: str
    confidence: float
    probabilities: dict[str, float]


def load_intent_model(model_path: Path | None = None) -> Any:
    """Load the persisted intent classifier, training automatically if missing."""
    resolved = model_path or config.INTENT_MODEL_PATH
    if not resolved.exists():
        train_intent_model(model_path=resolved)
    return joblib.load(resolved)


def predict_intent(text: str, model_path: Path | None = None) -> IntentPrediction:
    """Classify a user message into one of NOVA's six intents."""
    cleaned = text.strip() if isinstance(text, str) else ""
    if not cleaned:
        return IntentPrediction(intent="other", confidence=0.0, probabilities={})

    model = load_intent_model(model_path=model_path)
    probs = model.predict_proba([cleaned])[0]
    classes = [str(c) for c in model.classes_]
    prob_map = {label: round(float(score), 4) for label, score in zip(classes, probs)}
    best_idx = int(probs.argmax())
    return IntentPrediction(
        intent=classes[best_idx],
        confidence=float(probs[best_idx]),
        probabilities=prob_map,
    )
