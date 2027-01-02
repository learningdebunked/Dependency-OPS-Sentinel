# src/dos_sentinel/core/model_monitor.py
import copy
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.utils.multiclass import type_of_target


@dataclass
class ModelMetrics:
    """Container for model performance metrics and drift information."""

    timestamp: datetime
    accuracy: float
    precision: float
    recall: float
    drift_score: Optional[float] = None
    data_drift: Optional[float] = None
    prediction_drift: Optional[float] = None
    training_time: Optional[float] = None
    validation_score: Optional[float] = None


class ModelMonitor:
    """
    Monitors model performance and handles automatic retraining.

    This class tracks model performance metrics, detects data and concept drift,
    and manages the model retraining process with proper validation and fallback.
    """

    def __init__(
        self,
        model,
        reference_data: pd.DataFrame,
        target_column: str,
        drift_threshold: float = 0.15,
        retrain_interval: int = 24 * 3600,  # 24 hours in seconds
        performance_metrics_window: int = 1000,
        min_validation_score: float = 0.7,
        max_retries: int = 3,
    ):
        """
        Initialize the ModelMonitor.

        Args:
            model: The machine learning model to monitor
            reference_data: Initial reference dataset for drift detection
            target_column: Name of the target column in the data
            drift_threshold: Threshold for triggering retraining (0-1)
            retrain_interval: Minimum time between retraining attempts in seconds
            performance_metrics_window: Number of recent metrics to keep
            min_validation_score: Minimum validation score to accept a retrained model
            max_retries: Maximum number of retry attempts for model training
        """
        self.model = model
        self.reference_data = reference_data
        self.target_column = target_column
        self.drift_threshold = drift_threshold
        self.retrain_interval = retrain_interval
        self.performance_metrics_window = performance_metrics_window
        self.min_validation_score = min_validation_score
        self.max_retries = max_retries
        self.metrics_history: List[ModelMetrics] = []
        self.last_retrain_time = datetime.now()
        self.logger = logging.getLogger(__name__)
        self.logger.info("ModelMonitor initialized with %s model", model.__class__.__name__)

    def check_drift(self, current_data: pd.DataFrame) -> Tuple[bool, float]:
        """
        Check for data and concept drift between reference and current data.

        Args:
            current_data: Current batch of data to compare against reference

        Returns:
            Tuple of (drift_detected, max_drift_score)
        """
        try:
            # Calculate data drift (using KL divergence or similar)
            data_drift = self._calculate_data_drift(current_data)

            # Calculate prediction drift
            prediction_drift = self._calculate_prediction_drift(current_data)

            # Check if drift exceeds threshold
            max_drift = max(data_drift, prediction_drift)
            drift_detected = max_drift > self.drift_threshold

            self.logger.debug(
                "Drift check - Data: %.4f, Prediction: %.4f, Threshold: %.4f",
                data_drift,
                prediction_drift,
                self.drift_threshold,
            )

            return drift_detected, max_drift

        except Exception as e:
            self.logger.error("Error in drift detection: %s", str(e), exc_info=True)
            return False, 0.0

    def _calculate_data_drift(self, current_data: pd.DataFrame) -> float:
        """Calculate data drift between reference and current data."""
        try:
            # For simplicity, using mean absolute difference of feature means
            # In practice, use more sophisticated methods like KL divergence, KS test, etc.
            ref_means = self.reference_data.drop(columns=[self.target_column]).mean(
                numeric_only=True
            )
            curr_means = current_data.drop(columns=[self.target_column]).mean(numeric_only=True)
            drift = (ref_means - curr_means).abs().mean()
            return float(drift)
        except Exception as e:
            self.logger.error("Error calculating data drift: %s", str(e))
            return 0.0

    def _calculate_prediction_drift(self, current_data: pd.DataFrame) -> float:
        """Calculate prediction drift between reference and current data."""
        try:
            X_ref = self.reference_data.drop(columns=[self.target_column])
            y_ref = self.reference_data[self.target_column]

            X_curr = current_data.drop(columns=[self.target_column])
            y_curr = current_data[self.target_column]

            # Get predictions
            y_pred_ref = self.model.predict(X_ref)
            y_pred_curr = self.model.predict(X_curr)

            # Calculate performance metrics
            ref_accuracy = accuracy_score(y_ref, y_pred_ref)
            curr_accuracy = accuracy_score(y_curr, y_pred_curr)

            return float(abs(ref_accuracy - curr_accuracy))

        except Exception as e:
            self.logger.error("Error calculating prediction drift: %s", str(e))
            return 0.0

    def update_metrics(
        self,
        X: pd.DataFrame,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        current_data: Optional[pd.DataFrame] = None,
    ) -> ModelMetrics:
        """
        Update model metrics and check for retraining.

        Args:
            X: Feature matrix used for predictions
            y_true: True target values
            y_pred: Model predictions
            current_data: Optional current data batch for drift detection

        Returns:
            ModelMetrics: Updated metrics
        """
        try:
            # Calculate performance metrics
            accuracy = accuracy_score(y_true, y_pred)
            precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
            recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)

            # Calculate drift if current data is provided
            drift_score = None
            data_drift = None
            prediction_drift = None

            if current_data is not None:
                drift_detected, drift_score = self.check_drift(current_data)
                data_drift = self._calculate_data_drift(current_data)
                prediction_drift = self._calculate_prediction_drift(current_data)

                # Check if retraining is needed
                current_time = datetime.now()
                time_since_retrain = (current_time - self.last_retrain_time).total_seconds()

                if drift_detected or time_since_retrain > self.retrain_interval:
                    retrain_success = self._retrain_model(X, y_true)
                    if not retrain_success:
                        self.logger.warning("Model retraining was not successful")

            # Store metrics
            metrics = ModelMetrics(
                timestamp=datetime.now(),
                accuracy=accuracy,
                precision=precision,
                recall=recall,
                drift_score=drift_score,
                data_drift=data_drift,
                prediction_drift=prediction_drift,
            )

            self.metrics_history.append(metrics)

            # Keep only the most recent metrics
            if len(self.metrics_history) > self.performance_metrics_window:
                self.metrics_history.pop(0)

            return metrics

        except Exception as e:
            self.logger.error("Error updating metrics: %s", str(e), exc_info=True)
            raise

    def _retrain_model(self, X: pd.DataFrame, y: np.ndarray) -> bool:
        """
        Retrain the model with new data using a robust training pipeline.

        Args:
            X: Features for training
            y: Target values

        Returns:
            bool: True if retraining was successful, False otherwise

        Raises:
            RuntimeError: If retraining fails with detailed error information
        """
        retry_count = 0
        best_score = -1.0
        training_start_time = time.time()

        self.logger.info("Starting model retraining process...")

        try:
            # 1. Data validation
            if X.empty or len(y) == 0:
                raise ValueError("Empty training data provided")

            if len(X) != len(y):
                raise ValueError(f"Feature and target length mismatch: {len(X)} vs {len(y)}")

            # 2. Retry mechanism. Each attempt fits a fresh copy of the model on its own split,
            # so self.model is never touched unless a candidate passes validation.
            while retry_count < self.max_retries:
                try:
                    X_train, X_val, y_train, y_val = train_test_split(
                        X,
                        y,
                        test_size=0.2,
                        random_state=42 + retry_count,
                        stratify=y if self._can_stratify(y) else None,
                    )
                    candidate = self._fresh_copy(self.model)
                    candidate.fit(X_train, y_train)

                    val_score = accuracy_score(y_val, candidate.predict(X_val))
                    best_score = max(best_score, val_score)

                    if val_score > self.min_validation_score:
                        self.model = candidate
                        break

                    retry_count += 1
                    self.logger.warning(
                        "Retry %d/%d: Validation score %.4f below threshold %.4f",
                        retry_count,
                        self.max_retries,
                        val_score,
                        self.min_validation_score,
                    )

                except Exception as e:
                    retry_count += 1
                    self.logger.error(
                        "Retry %d/%d failed: %s",
                        retry_count,
                        self.max_retries,
                        str(e),
                        exc_info=True,
                    )
                    if retry_count < self.max_retries:
                        time.sleep(2**retry_count)  # Exponential backoff
            else:
                self.logger.warning(
                    "No retrained model reached validation score %.4f (best %.4f); "
                    "keeping the current model",
                    self.min_validation_score,
                    best_score,
                )
                return False

            # 3. Update reference data with new training data
            self.reference_data = (
                pd.concat([self.reference_data, X.assign(**{self.target_column: y})])
                .drop_duplicates()
                .tail(10000)
            )  # Keep most recent 10k samples

            # Update retrain timestamp
            self.last_retrain_time = datetime.now()

            training_time = time.time() - training_start_time
            self.logger.info(
                "Model retraining completed successfully in %.2f seconds. Validation score: %.4f",
                training_time,
                val_score,
            )

            # Update metrics with training information
            if self.metrics_history:
                self.metrics_history[-1].training_time = training_time
                self.metrics_history[-1].validation_score = val_score

            return True

        except Exception as e:
            self.logger.error("Critical error during model retraining: %s", str(e), exc_info=True)
            raise RuntimeError(f"Model retraining failed: {str(e)}") from e

    @staticmethod
    def _fresh_copy(model):
        """Return an unfitted copy of a scikit-learn estimator, or a deep copy of anything else."""
        try:
            return clone(model)
        except TypeError:
            return copy.deepcopy(model)

    @staticmethod
    def _can_stratify(y) -> bool:
        """A stratified split needs a discrete target with at least two samples of every class."""
        if type_of_target(y) not in ("binary", "multiclass"):
            return False
        _, counts = np.unique(np.asarray(y), return_counts=True)
        return bool(counts.min() >= 2)

    def get_performance_trends(self, window: int = 100) -> Dict[str, List[float]]:
        """
        Get performance trends over time.

        Args:
            window: Number of most recent metrics to return

        Returns:
            Dictionary containing lists of metrics over time
        """
        if not self.metrics_history:
            return {}

        # Get the most recent metrics
        recent_metrics = self.metrics_history[-window:]

        return {
            "timestamps": [m.timestamp for m in recent_metrics],
            "accuracy": [m.accuracy for m in recent_metrics],
            "precision": [m.precision for m in recent_metrics],
            "recall": [m.recall for m in recent_metrics],
            "drift_score": [m.drift_score or 0 for m in recent_metrics],
            "data_drift": [m.data_drift or 0 for m in recent_metrics],
            "prediction_drift": [m.prediction_drift or 0 for m in recent_metrics],
            "training_time": [m.training_time or 0 for m in recent_metrics],
            "validation_score": [m.validation_score or 0 for m in recent_metrics],
        }
