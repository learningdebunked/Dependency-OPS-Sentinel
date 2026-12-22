"""Retraining in ModelMonitor (issue #34)."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from dos_sentinel.core.model_monitor import ModelMonitor

FEATURES = ["feature1", "feature2"]


def _dataset(rng, n=400, shift=0.0):
    x1 = rng.normal(0, 1, n) + shift
    x2 = rng.normal(0, 1, n)
    y = (x1 + x2 > shift).astype(int)
    return pd.DataFrame({"feature1": x1, "feature2": x2, "target": y})


@pytest.fixture
def reference():
    return _dataset(np.random.default_rng(0))


@pytest.fixture
def model(reference):
    return LogisticRegression().fit(reference[FEATURES], reference["target"])


def test_drift_triggers_a_retrain_that_replaces_the_model(reference, model):
    monitor = ModelMonitor(model=model, reference_data=reference, target_column="target")
    before = monitor.last_retrain_time
    coef_before = model.coef_.copy()

    drifted = _dataset(np.random.default_rng(1), shift=3.0)
    X, y = drifted[FEATURES], drifted["target"].to_numpy()
    metrics = monitor.update_metrics(X, y, model.predict(X), current_data=drifted)

    assert metrics.drift_score > monitor.drift_threshold
    assert monitor.model is not model
    assert monitor.model.score(X, y) > monitor.min_validation_score
    assert monitor.last_retrain_time > before
    assert len(monitor.reference_data) > len(reference)
    # The caller's model object is left as it was.
    np.testing.assert_array_equal(model.coef_, coef_before)


def test_retrain_interval_triggers_a_retrain_without_drift(reference, model):
    monitor = ModelMonitor(model=model, reference_data=reference, target_column="target")
    monitor.last_retrain_time = datetime.now() - timedelta(seconds=monitor.retrain_interval + 1)

    X, y = reference[FEATURES], reference["target"].to_numpy()
    monitor.update_metrics(X, y, model.predict(X), current_data=reference)

    assert monitor.model is not model


def test_failed_validation_keeps_the_current_model(reference, model):
    monitor = ModelMonitor(
        model=model,
        reference_data=reference,
        target_column="target",
        min_validation_score=1.01,  # unreachable
        max_retries=3,
    )
    coef_before = model.coef_.copy()

    assert monitor._retrain_model(reference[FEATURES], reference["target"].to_numpy()) is False
    assert monitor.model is model
    np.testing.assert_array_equal(model.coef_, coef_before)
    assert len(monitor.reference_data) == len(reference)


def test_each_attempt_fits_a_fresh_model_on_its_own_split(reference, model, monkeypatch):
    monitor = ModelMonitor(
        model=model,
        reference_data=reference,
        target_column="target",
        min_validation_score=1.01,
        max_retries=3,
    )
    fitted = []
    original_fit = LogisticRegression.fit

    def recording_fit(self, X, y, *args, **kwargs):
        # Keep the model itself: the monitor drops a rejected candidate, and a new one can then
        # get the same id().
        fitted.append((self, tuple(X.index)))
        return original_fit(self, X, y, *args, **kwargs)

    monkeypatch.setattr(LogisticRegression, "fit", recording_fit)
    monitor._retrain_model(reference[FEATURES], reference["target"].to_numpy())

    assert len(fitted) == 3
    assert len({id(fitted_model) for fitted_model, _ in fitted}) == 3
    assert all(fitted_model is not model for fitted_model, _ in fitted)
    assert len({rows for _, rows in fitted}) == 3


def test_retrain_works_when_a_class_has_a_single_sample(reference, model):
    data = reference.copy()
    data.loc[0, "target"] = 2  # one sample of a third class: a stratified split would fail
    monitor = ModelMonitor(model=model, reference_data=reference, target_column="target")

    assert monitor._retrain_model(data[FEATURES], data["target"].to_numpy()) is True
    assert monitor.model is not model


class _ThresholdModel:
    """A model that is not a scikit-learn estimator, so it can't be cloned."""

    def __init__(self):
        self.cut = None

    def fit(self, X, y):
        self.cut = float(X["feature1"].median())
        return self

    def predict(self, X):
        return (X["feature1"] + X["feature2"] > 0).astype(int).to_numpy()


def test_models_that_cannot_be_cloned_are_deep_copied(reference):
    model = _ThresholdModel().fit(reference[FEATURES], reference["target"])
    monitor = ModelMonitor(model=model, reference_data=reference, target_column="target")

    drifted = _dataset(np.random.default_rng(2), shift=0.5)
    assert monitor._retrain_model(drifted[FEATURES], drifted["target"].to_numpy()) is True
    assert isinstance(monitor.model, _ThresholdModel)
    assert monitor.model is not model
    assert monitor.model.cut != model.cut


def test_empty_training_data_still_raises(reference, model):
    monitor = ModelMonitor(model=model, reference_data=reference, target_column="target")
    with pytest.raises(RuntimeError, match="Empty training data"):
        monitor._retrain_model(reference[FEATURES].iloc[:0], np.array([]))
    assert monitor.model is model
