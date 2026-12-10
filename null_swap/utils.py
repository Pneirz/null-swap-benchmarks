from typing import Callable, NamedTuple, Sequence
import numpy as np
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)


class MetricSpec(NamedTuple):
    """Metric function plus how to obtain predictions and read the score."""

    fn: Callable[[np.ndarray, np.ndarray], float]
    higher_is_better: bool
    needs_proba: bool


def _f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, zero_division=0, average="binary"))


def _auc(y_true: np.ndarray, proba: np.ndarray) -> float:
    proba = np.asarray(proba)
    if proba.ndim == 2:
        if proba.shape[1] == 2:
            return float(roc_auc_score(y_true, proba[:, 1]))
        return float(roc_auc_score(y_true, proba, multi_class="ovr"))
    return float(roc_auc_score(y_true, proba))


def _log_loss(y_true: np.ndarray, proba: np.ndarray) -> float:
    return float(log_loss(y_true, proba))


def _brier(y_true: np.ndarray, proba: np.ndarray) -> float:
    proba = np.asarray(proba)
    if proba.ndim == 2:
        proba = proba[:, 1]
    return float(brier_score_loss(y_true, proba))


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(mean_absolute_error(y_true, y_pred))


_CLASSIFICATION_METRICS = {
    "auc": MetricSpec(_auc, higher_is_better=True, needs_proba=True),
    "brier": MetricSpec(_brier, higher_is_better=False, needs_proba=True),
    "log_loss": MetricSpec(_log_loss, higher_is_better=False, needs_proba=True),
    "f1": MetricSpec(_f1, higher_is_better=True, needs_proba=False),
}

_REGRESSION_METRICS = {
    "rmse": MetricSpec(_rmse, higher_is_better=False, needs_proba=False),
    "mae": MetricSpec(_mae, higher_is_better=False, needs_proba=False),
}

_DEFAULT_METRIC = {"classification": "brier", "regression": "rmse"}


def get_metric_spec(
    task_type: str,
    metric: str | None = None,
) -> MetricSpec:
    """
    Return the metric spec for the given task type and metric name.

    Parameters
    ----------
    task_type : str
        'classification' or 'regression'
    metric : str, optional
        Metric name. If None, uses the default for task_type.
        Classification: 'brier' (default, proper score), 'log_loss',
        'auc', 'f1'
        Regression: 'rmse' (default), 'mae'
        Notes: 'log_loss' is dominated by probability clipping for models
        with hard 0/1 probabilities (e.g. deep decision trees); prefer
        'brier' there. 'auc' is rank-based: fine for deltas and p_perm,
        but its increments saturate near the ceiling (see README).

    Returns
    -------
    MetricSpec
        (fn, higher_is_better, needs_proba) where fn is
        (y_true, y_pred_or_proba) -> float

    Raises
    ------
    ValueError
        If task_type or metric is invalid
    """
    if task_type not in ("classification", "regression"):
        raise ValueError(
            f"task_type must be 'classification' or 'regression', got {task_type!r}"
        )

    registry = (
        _CLASSIFICATION_METRICS
        if task_type == "classification"
        else _REGRESSION_METRICS
    )
    if metric is None:
        metric = _DEFAULT_METRIC[task_type]
    if metric not in registry:
        supported = ", ".join(repr(name) for name in registry)
        raise ValueError(
            f"Unknown {task_type} metric {metric!r}. Supported: {supported}"
        )
    return registry[metric]


def validate_estimator(estimator: object, task_type: str) -> None:
    """
    Validate that estimator is sklearn-compatible.

    Parameters
    ----------
    estimator : object
        Estimator to validate
    task_type : str
        'classification' or 'regression'

    Raises
    ------
    ValueError
        If estimator lacks required methods
    """
    if not hasattr(estimator, "fit"):
        raise ValueError(f"Estimator must have fit() method, got {type(estimator)}")

    if task_type == "classification":
        if not hasattr(estimator, "predict_proba"):
            raise ValueError(
                f"Classification estimator must have predict_proba() method, "
                f"got {type(estimator)}"
            )
    elif task_type == "regression":
        if not hasattr(estimator, "predict"):
            raise ValueError(
                f"Regression estimator must have predict() method, "
                f"got {type(estimator)}"
            )


def parse_feature_names(
    X: np.ndarray,
    feature_names: Sequence[str] | None = None,
) -> list:
    """
    Parse feature names from X.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_samples, n_features)
    feature_names : sequence, optional
        If provided, validate and return. Otherwise, return [0, 1, 2, ...]

    Returns
    -------
    list
        Feature names/indices

    Raises
    ------
    ValueError
        If feature_names length doesn't match X.shape[1]
    """
    n_features = X.shape[1]

    if feature_names is None:
        return list(range(n_features))

    feature_names = list(feature_names)
    if len(feature_names) != n_features:
        raise ValueError(
            f"feature_names length ({len(feature_names)}) must match "
            f"X.shape[1] ({n_features})"
        )

    return feature_names
