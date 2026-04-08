"""
Model performance tests: validate accuracy and F1-score on held-out test set.
Requires backend/model/model.pkl from the training notebook.
"""
import os

import joblib
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt"
COLUMNS = ["variance", "skewness", "curtosis", "entropy", "class"]
FEATURE_COLUMNS = ["variance", "skewness", "curtosis", "entropy"]
TARGET_COLUMN = "class"

MIN_ACCURACY = 0.95
MIN_F1 = 0.95

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "model.pkl")


@pytest.fixture
def model_and_test_data():
    """Load model and prepare test set with same split as training."""
    df = pd.read_csv(DATA_URL, header=None, names=COLUMNS)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_test = X_test.values  # numpy array, matches API input format

    if not os.path.isfile(MODEL_PATH):
        pytest.fail(
            f"Model file not found at {MODEL_PATH}. "
            "Train the model in the notebook and export to backend/model/model.pkl"
        )

    model = joblib.load(MODEL_PATH)
    return model, X_test, y_test


def test_model_accuracy(model_and_test_data):
    """Accuracy on test set must be at least 0.95."""
    model, X_test, y_test = model_and_test_data
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    assert acc >= MIN_ACCURACY, (
        f"Accuracy {acc:.4f} is below threshold {MIN_ACCURACY}. "
        "Model may need retraining or evaluation on updated data."
    )


def test_model_f1_score(model_and_test_data):
    """F1-score on test set must be at least 0.95."""
    model, X_test, y_test = model_and_test_data
    y_pred = model.predict(X_test)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    assert f1 >= MIN_F1, (
        f"F1-score {f1:.4f} is below threshold {MIN_F1}. "
        "Model may need retraining or hyperparameter tuning."
    )
