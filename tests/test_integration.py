import numpy as np
import pytest
import polars as pl
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression
from null_swap import nullswap


def test_integration_clf_order2():
    """End-to-end: classification with order=2."""
    np.random.seed(42)
    X = np.random.randn(100, 5)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    result = nullswap(
        X, y,
        order=2,
        task_type="classification",
        metric="f1",
        estimator=DecisionTreeClassifier(max_depth=4, random_state=42),
        n_repeats=5,
        n_permutations=9,
        n_jobs=1,
    )

    assert isinstance(result, pl.DataFrame)
    assert "target_feature" in result.columns
    assert "delta" in result.columns
    assert not result.is_empty()
    assert len(result) == 5

    scores = {
        row["target_feature"]: row["delta"]
        for row in result.iter_rows(named=True)
    }
    assert scores["0"] > 0
    assert scores["1"] > 0
    assert min(scores["0"], scores["1"]) > max(
        scores["2"], scores["3"], scores["4"]
    )


def test_train_test_repetitions_are_exposed_and_aggregated():
    """Every train/test delta contributes to uncertainty and evaluation count."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(120, 3))
    y = (X[:, 0] > 0).astype(int)

    result = nullswap(
        X, y,
        order=1,
        task_type="classification",
        estimator=DecisionTreeClassifier(max_depth=2, random_state=42),
        n_repeats=3,
        n_folds=4,
        n_jobs=1,
    )

    assert result["n_evaluations"].to_list() == [12, 12, 12]
    assert result["std_delta"].null_count() == 0
    assert np.allclose(
        result["sem_delta"].to_numpy(),
        result["std_delta"].to_numpy() / np.sqrt(3),
    )
    assert np.allclose(
        result["ci95_upper"].to_numpy() - result["delta"].to_numpy(),
        1.96 * result["sem_delta"].to_numpy(),
    )

    scores = {
        row["target_feature"]: row["delta"]
        for row in result.iter_rows(named=True)
    }
    assert scores["0"] > 0
    assert scores["0"] > max(scores["1"], scores["2"])


def test_integration_reg_single_target():
    """End-to-end: regression with single target."""
    np.random.seed(42)
    X = np.random.randn(100, 4)
    y = X[:, 0] + 2 * X[:, 1] + np.random.randn(100) * 0.1

    result = nullswap(
        X, y,
        target_feature=1,
        task_type="regression",
        metric="rmse",
        estimator=DecisionTreeRegressor(max_depth=3, random_state=42),
        n_jobs=1,
    )

    assert isinstance(result, pl.DataFrame)
    assert len(result) == 1
    assert str(result["target_feature"][0]) == "1"


def test_full_context_recovers_make_regression_features():
    """Full context separates all nonzero coefficients from the noise column."""
    X, y = make_regression(
        n_samples=200,
        n_features=4,
        n_informative=3,
        noise=10.0,
        shuffle=False,
        random_state=42,
    )

    result = nullswap(
        X,
        y,
        order=X.shape[1],
        task_type="regression",
        metric="rmse",
        estimator=LinearRegression(),
        n_repeats=3,
        n_folds=5,
        n_jobs=1,
    )

    scores = {
        row["target_feature"]: row["delta"]
        for row in result.iter_rows(named=True)
    }
    assert min(scores["0"], scores["1"], scores["2"]) > scores["3"]


def test_integration_forest_estimator():
    """Test with RandomForest (multi-threading doesn't interfere)."""
    np.random.seed(42)
    X = np.random.randn(80, 3)
    y = np.random.randint(0, 2, 80)

    result = nullswap(
        X, y,
        order=1,
        task_type="classification",
        metric="f1",
        estimator=RandomForestClassifier(n_estimators=5, random_state=42),
        n_repeats=3,
        n_permutations=4,
        n_jobs=1,
    )

    assert isinstance(result, pl.DataFrame)
    assert len(result) == 3


def test_integration_pandas_input():
    """Test with pandas DataFrame input."""
    pytest.importorskip("pandas")
    import pandas as pd

    np.random.seed(42)
    X = pd.DataFrame(
        np.random.randn(50, 3),
        columns=["age", "income", "score"]
    )
    y = pd.Series(np.random.randint(0, 2, 50))

    result = nullswap(
        X, y,
        order=1,
        task_type="classification",
        estimator=DecisionTreeClassifier(max_depth=2, random_state=42),
        n_jobs=1,
    )

    assert isinstance(result, pl.DataFrame)
    assert "age" in result["target_feature"].to_list()
