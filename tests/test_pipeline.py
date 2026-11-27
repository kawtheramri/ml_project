"""Tests unitaires du pipeline ML (Churn)."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.chdir(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from model_pipeline import prepare_data, train_model  # noqa: E402


def test_prepare_data():
    """Les données sont bien découpées en train/test."""
    X_train, X_test, y_train, y_test, scaler = prepare_data()
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert len(X_train) > len(X_test)
    assert scaler is not None


def test_train_model():
    """Le modèle s'entraîne et prédit des classes 0 ou 1."""
    X_train, X_test, y_train, _, _ = prepare_data()
    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)
    assert set(predictions) <= {0, 1}
