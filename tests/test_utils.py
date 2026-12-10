import numpy as np
import pytest
from null_swap.utils import (
    get_metric_spec,
    validate_estimator,
    parse_feature_names,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import f1_score, log_loss, mean_squared_error, roc_auc_score


def test_get_metric_f1():
    """F1 spec scores hard labels and is higher-is-better."""
    spec = get_metric_spec("classification", "f1")
    y_true = np.array([0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 0, 1])
    assert np.isclose(spec.fn(y_true, y_pred), f1_score(y_true, y_pred))
    assert spec.higher_is_better
    assert not spec.needs_proba


def test_get_metric_auc():
    """AUC spec scores predict_proba output (positive-class column)."""
    spec = get_metric_spec("classification", "auc")
    y_true = np.array([0, 1, 1, 0, 1])
    proba = np.array([[0.8, 0.2], [0.3, 0.7], [0.6, 0.4], [0.9, 0.1], [0.2, 0.8]])
    assert np.isclose(spec.fn(y_true, proba), roc_auc_score(y_true, proba[:, 1]))
    assert spec.higher_is_better
    assert spec.needs_proba


def test_get_metric_log_loss():
    """log_loss spec scores probabilities and is lower-is-better."""
    spec = get_metric_spec("classification", "log_loss")
    y_true = np.array([0, 1, 1, 0, 1])
    proba = np.array([[0.8, 0.2], [0.3, 0.7], [0.6, 0.4], [0.9, 0.1], [0.2, 0.8]])
    assert np.isclose(spec.fn(y_true, proba), log_loss(y_true, proba))
    assert not spec.higher_is_better
    assert spec.needs_proba


def test_get_metric_brier():
    """Brier spec scores probabilities and is lower-is-better."""
    from sklearn.metrics import brier_score_loss

    spec = get_metric_spec("classification", "brier")
    y_true = np.array([0, 1, 1, 0, 1])
    proba = np.array([[0.8, 0.2], [0.3, 0.7], [0.6, 0.4], [0.9, 0.1], [0.2, 0.8]])
    assert np.isclose(spec.fn(y_true, proba), brier_score_loss(y_true, proba[:, 1]))
    assert not spec.higher_is_better
    assert spec.needs_proba


def test_get_metric_mae():
    """MAE spec scores point predictions and is lower-is-better."""
    from sklearn.metrics import mean_absolute_error

    spec = get_metric_spec("regression", "mae")
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.1, 2.1, 2.9, 4.2])
    assert np.isclose(spec.fn(y_true, y_pred), mean_absolute_error(y_true, y_pred))
    assert not spec.higher_is_better
    assert not spec.needs_proba


def test_get_metric_rmse():
    """RMSE spec scores hard predictions and is lower-is-better."""
    spec = get_metric_spec("regression", "rmse")
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.1, 2.1, 2.9, 4.2])
    expected = np.sqrt(mean_squared_error(y_true, y_pred))
    assert np.isclose(spec.fn(y_true, y_pred), expected)
    assert not spec.higher_is_better
    assert not spec.needs_proba


def test_get_metric_clf_default():
    """Default metric for classification is Brier (proper score)."""
    assert get_metric_spec("classification", None) == get_metric_spec(
        "classification", "brier"
    )


def test_get_metric_reg_default():
    """Default metric for regression is RMSE."""
    spec = get_metric_spec("regression", None)
    assert spec == get_metric_spec("regression", "rmse")
    y_true = np.array([1.0, 2.0, 3.0])
    assert np.isclose(spec.fn(y_true, y_true), 0.0)  # Perfect predictions


def test_get_metric_invalid_task_type():
    """Test error on invalid task_type."""
    with pytest.raises(ValueError, match="task_type"):
        get_metric_spec("invalid_type", "f1")


def test_get_metric_invalid_metric():
    """Test error on invalid metric name."""
    with pytest.raises(ValueError, match="metric"):
        get_metric_spec("classification", "invalid_metric")


def test_validate_estimator_sklearn_clf():
    """Test validation passes for sklearn classifier."""
    est = DecisionTreeClassifier()
    validate_estimator(est, "classification")  # Should not raise


def test_validate_estimator_sklearn_reg():
    """Test validation passes for sklearn regressor."""
    est = LinearRegression()
    validate_estimator(est, "regression")  # Should not raise


def test_validate_estimator_missing_fit():
    """Test validation fails if estimator lacks fit method."""
    class BadEstimator:
        pass

    with pytest.raises(ValueError, match="fit"):
        validate_estimator(BadEstimator(), "classification")


def test_parse_feature_names_array():
    """Test feature name parsing from numpy array."""
    X = np.random.randn(10, 5)
    names = parse_feature_names(X, None)
    assert names == [0, 1, 2, 3, 4]


def test_parse_feature_names_custom():
    """Test feature name parsing with custom names."""
    X = np.random.randn(10, 3)
    custom_names = ["age", "income", "score"]
    names = parse_feature_names(X, custom_names)
    assert names == custom_names


def test_parse_feature_names_mismatch():
    """Test error when custom names don't match X columns."""
    X = np.random.randn(10, 3)
    custom_names = ["age", "income"]  # Only 2, but X has 3 columns
    with pytest.raises(ValueError, match="feature_names"):
        parse_feature_names(X, custom_names)
