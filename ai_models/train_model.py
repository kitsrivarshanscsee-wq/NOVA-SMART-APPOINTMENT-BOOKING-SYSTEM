"""CLI and library routines to generate synthetic data, train models, and persist artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

import config
from ai_models.generate_data import generate_intent_dataset, generate_slot_dataset

SLOT_FEATURE_COLUMNS: tuple[str, ...] = (
    "hour_of_day",
    "day_of_week",
    "service_duration",
    "existing_bookings_day",
    "days_until",
    "is_adjacent",
)


def train_intent_model(
    dataset_path: Path | None = None,
    model_path: Path | None = None,
    seed: int = config.RANDOM_SEED,
) -> dict[str, Any]:
    """Generate synthetic intent data, train TF-IDF + LogisticRegression, and save with joblib."""
    df = generate_intent_dataset(seed=seed, output_path=dataset_path)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["intent"],
        test_size=0.2,
        stratify=df["intent"],
        random_state=seed,
    )

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True)),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    acc = float(accuracy_score(y_test, preds))
    report_dict = classification_report(y_test, preds, output_dict=True, zero_division=0)
    report_text = classification_report(y_test, preds, zero_division=0)

    resolved_model_path = model_path or config.INTENT_MODEL_PATH
    resolved_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, resolved_model_path)

    return {
        "label": "Measured on synthetic held-out split",
        "dataset_rows": int(len(df)),
        "test_rows": int(len(y_test)),
        "accuracy": round(acc, 4),
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "model_path": str(resolved_model_path),
    }


def train_slot_model(
    dataset_path: Path | None = None,
    model_path: Path | None = None,
    seed: int = config.RANDOM_SEED,
) -> dict[str, Any]:
    """Generate synthetic slot data, train a Random Forest classifier, and save with joblib."""
    df = generate_slot_dataset(seed=seed, output_path=dataset_path)
    X = df[list(SLOT_FEATURE_COLUMNS)]
    y = df["suitable"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=seed,
    )

    clf = RandomForestClassifier(
        n_estimators=120,
        max_depth=8,
        random_state=seed,
    )
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)

    acc = float(accuracy_score(y_test, preds))
    report_dict = classification_report(y_test, preds, output_dict=True, zero_division=0)
    report_text = classification_report(y_test, preds, zero_division=0)

    resolved_model_path = model_path or config.SLOT_MODEL_PATH
    resolved_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, resolved_model_path)

    return {
        "label": "Measured on synthetic held-out split (demonstration ranking model)",
        "dataset_rows": int(len(df)),
        "test_rows": int(len(y_test)),
        "accuracy": round(acc, 4),
        "positive_rate": round(float(y.mean()), 4),
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "model_path": str(resolved_model_path),
    }


def train_all_models(
    metrics_path: Path | None = None,
    intent_model_path: Path | None = None,
    slot_model_path: Path | None = None,
    intent_dataset_path: Path | None = None,
    slot_dataset_path: Path | None = None,
) -> dict[str, Any]:
    """Train both synthetic-data demonstration models and write metrics JSON."""
    intent_metrics = train_intent_model(
        dataset_path=intent_dataset_path,
        model_path=intent_model_path,
    )
    slot_metrics = train_slot_model(
        dataset_path=slot_dataset_path,
        model_path=slot_model_path,
    )
    combined = {
        "note": "All metrics below are measured on synthetic data only.",
        "intent_classifier": intent_metrics,
        "slot_model": slot_metrics,
    }

    resolved_metrics_path = metrics_path or config.MODEL_METRICS_PATH
    resolved_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_metrics_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    return combined


def ensure_models_ready() -> dict[str, Any] | None:
    """Train missing models automatically on first launch; load existing metrics if present."""
    models_missing = (
        not config.INTENT_MODEL_PATH.exists()
        or not config.SLOT_MODEL_PATH.exists()
        or not config.MODEL_METRICS_PATH.exists()
    )
    if models_missing:
        return train_all_models()
    return json.loads(config.MODEL_METRICS_PATH.read_text(encoding="utf-8"))


def main() -> None:
    """CLI entry point: python -m ai_models.train_model."""
    metrics = train_all_models()
    intent = metrics["intent_classifier"]
    slot = metrics["slot_model"]

    print("=== NOVA Model Training Summary (SYNTHETIC DATA) ===")
    print(f"\n[Intent Classifier - {intent['label']}]")
    print(f"Dataset rows (synthetic): {intent['dataset_rows']} | Test split: {intent['test_rows']}")
    print(f"Accuracy (synthetic data): {intent['accuracy']:.4f}")
    print("Classification Report (synthetic data):")
    print(intent["classification_report_text"])

    print(f"[Slot Suitability Random Forest - {slot['label']}]")
    print(f"Dataset rows (synthetic): {slot['dataset_rows']} | Test split: {slot['test_rows']}")
    print(f"Accuracy (synthetic data): {slot['accuracy']:.4f}")
    print("Classification Report (synthetic data):")
    print(slot["classification_report_text"])
    print(f"Saved artifacts to: {config.AI_ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
