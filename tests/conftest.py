import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression


@pytest.fixture
def clf_data():
    """Binary classification dataset."""
    X, y = make_classification(
        n_samples=50, n_features=5, n_informative=3,
        n_redundant=1, random_state=42
    )
    return X, y


@pytest.fixture
def reg_data():
    """Regression dataset."""
    X, y = make_regression(
        n_samples=50, n_features=5, n_informative=3,
        random_state=42
    )
    return X, y


@pytest.fixture
def clf_estimator():
    """Default classifier for tests."""
    return DecisionTreeClassifier(random_state=42, max_depth=3)


@pytest.fixture
def reg_estimator():
    """Default regressor for tests."""
    return LinearRegression()
