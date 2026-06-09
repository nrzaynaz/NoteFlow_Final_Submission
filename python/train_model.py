"""
Train a small ML model for NoteFlow.

This creates synthetic training data for the feedback classifier.
In a stronger version, you can replace this with real recorded/labelled samples.
"""

from pathlib import Path
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib

MODEL_PATH = Path("model.pkl")

LABELS = ["correct", "sharp", "flat", "unstable", "silent"]


def generate_synthetic_data(n_per_class: int = 250, seed: int = 42):
    rng = np.random.default_rng(seed)

    X = []
    y = []

    # Feature order:
    # pitch_error_cents, volume, stability, detected_freq, expected_freq

    # correct: close to expected, audible, stable
    for _ in range(n_per_class):
        X.append([
            rng.normal(0, 12),
            rng.uniform(0.04, 0.25),
            rng.uniform(0.001, 0.018),
            rng.uniform(350, 700),
            rng.uniform(350, 700),
        ])
        y.append("correct")

    # sharp: too high
    for _ in range(n_per_class):
        X.append([
            rng.uniform(35, 180),
            rng.uniform(0.04, 0.25),
            rng.uniform(0.001, 0.035),
            rng.uniform(350, 800),
            rng.uniform(350, 700),
        ])
        y.append("sharp")

    # flat: too low
    for _ in range(n_per_class):
        X.append([
            rng.uniform(-180, -35),
            rng.uniform(0.04, 0.25),
            rng.uniform(0.001, 0.035),
            rng.uniform(250, 700),
            rng.uniform(350, 700),
        ])
        y.append("flat")

    # unstable: audible but shaky
    for _ in range(n_per_class):
        X.append([
            rng.uniform(-80, 80),
            rng.uniform(0.03, 0.25),
            rng.uniform(0.045, 0.18),
            rng.uniform(250, 900),
            rng.uniform(350, 700),
        ])
        y.append("unstable")

    # silent: very low volume or no detected pitch
    for _ in range(n_per_class):
        X.append([
            rng.uniform(-10, 10),
            rng.uniform(0.0, 0.018),
            rng.uniform(0.0, 0.02),
            0.0,
            rng.uniform(350, 700),
        ])
        y.append("silent")

    return np.array(X, dtype=np.float32), np.array(y)


def main():
    X, y = generate_synthetic_data()

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", DecisionTreeClassifier(max_depth=5, random_state=1)),
    ])

    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)

    print(f"Saved model to {MODEL_PATH.resolve()}")
    print("Labels:", ", ".join(LABELS))


if __name__ == "__main__":
    main()
