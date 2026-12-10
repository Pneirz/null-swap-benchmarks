import numpy as np
import pytest
import polars as pl
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from null_swap.core import nullswap_delta, nullswap_order


def test_nullswap_delta_classification(clf_data):
    """Test null-swap delta for classification."""
    X, y = clf_data
    context_indices = [0, 1]
    target_idx = 2

    delta = nullswap_delta(
        X, y,
        context_indices=context_indices,
        target_idx=target_idx,
        estimator_factory=lambda rs: DecisionTreeClassifier(
            random_state=rs, max_depth=3
        ),
        task_type="classification",
        metric_fn=lambda y_true, y_pred: abs(
            np.mean(y_true) - np.mean(y_pred)
        ),
        n_repeats=2,
        n_folds=2,
        random_seed=42,
    )

    assert isinstance(delta, float)
    assert not np.isnan(delta)


def test_nullswap_delta_regression(reg_data):
    """Test null-swap delta for regression."""
    X, y = reg_data
    context_indices = [0, 1]
    target_idx = 2

    delta = nullswap_delta(
        X, y,
        context_indices=context_indices,
        target_idx=target_idx,
        estimator_factory=lambda rs: LinearRegression(),
        task_type="regression",
        metric_fn=lambda y_true, y_pred: np.sqrt(
            np.mean((y_true - y_pred) ** 2)
        ),
        n_repeats=2,
        n_folds=2,
        random_seed=42,
    )

    assert isinstance(delta, float)
    assert not np.isnan(delta)


def test_nullswap_delta_return_all(clf_data):
    """return_all=True returns fold deltas plus per-permutation score tracks."""
    X, y = clf_data
    context_indices = [0]
    target_idx = 1

    result = nullswap_delta(
        X, y,
        context_indices=context_indices,
        target_idx=target_idx,
        estimator_factory=lambda rs: DecisionTreeClassifier(
            random_state=rs, max_depth=3
        ),
        task_type="classification",
        metric_fn=lambda y_true, y_pred: np.mean(np.abs(y_true - y_pred)),
        n_repeats=2,
        n_folds=2,
        n_permutations=3,
        random_seed=42,
        return_all=True,
    )

    n_evaluations = 2 * 2  # n_repeats * n_folds
    assert len(result.fold_deltas) == n_evaluations
    assert len(result.orig_scores) == n_evaluations
    assert len(result.pseudo_scores) == 3  # one track per permutation
    assert all(len(track) == n_evaluations for track in result.pseudo_scores)


def test_nullswap_order_order1(clf_data):
    """Test nullswap_order for order 1."""
    X, y = clf_data

    scores, records = nullswap_order(
        X, y,
        order=1,
        task_type="classification",
        estimator_factory=lambda rs: DecisionTreeClassifier(
            random_state=rs, max_depth=3
        ),
        metric_fn=lambda y_true, y_pred: np.mean(np.abs(y_true - y_pred)),
        feature_names=None,
        n_repeats=2,
        n_folds=2,
        random_seed=42,
        n_jobs=1,
    )

    assert isinstance(scores, pl.DataFrame)
    assert isinstance(records, pl.DataFrame)
    assert len(scores) == X.shape[1]


def test_nullswap_order_order2(clf_data):
    """Test nullswap_order for order 2."""
    X, y = clf_data

    scores, records = nullswap_order(
        X, y,
        order=2,
        task_type="regression",
        estimator_factory=lambda rs: LinearRegression(),
        metric_fn=lambda y_true, y_pred: np.sqrt(
            np.mean((y_true - y_pred) ** 2)
        ),
        feature_names=["f0", "f1", "f2", "f3", "f4"],
        n_repeats=2,
        n_folds=2,
        random_seed=42,
        n_jobs=1,
    )

    assert isinstance(scores, pl.DataFrame)
    assert "target_feature" in scores.columns
    assert "delta" in scores.columns
    assert "std_delta" in scores.columns
