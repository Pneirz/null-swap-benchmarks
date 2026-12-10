import inspect

import numpy as np
import pytest
import polars as pl
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression
from null_swap import nullswap, nullswap_interactions


def test_nullswap_mode1_classification():
    """Test Mode 1: order-based classification."""
    X = np.random.RandomState(42).randn(50, 4)
    y = np.random.RandomState(42).randint(0, 2, 50)

    result = nullswap(
        X, y,
        order=1,
        task_type="classification",
        metric="f1",
        estimator=DecisionTreeClassifier(random_state=42, max_depth=3),
        n_jobs=1,
    )

    assert isinstance(result, pl.DataFrame)
    assert "target_feature" in result.columns
    assert "delta" in result.columns
    assert len(result) == 4  # One score per feature
    assert result["n_evaluations"].to_list() == [100, 100, 100, 100]


def test_nullswap_mode2_regression():
    """Test Mode 2: single target regression."""
    X = np.random.RandomState(42).randn(50, 4)
    y = np.random.RandomState(42).randn(50)

    result = nullswap(
        X, y,
        target_feature=1,
        task_type="regression",
        metric="rmse",
        estimator=LinearRegression(),
        n_jobs=1,
    )

    assert isinstance(result, pl.DataFrame)
    assert "target_feature" in result.columns
    assert "delta" in result.columns
    assert len(result) == 1


def test_nullswap_invalid_no_mode():
    """Test error when neither order nor target_feature specified."""
    X = np.random.randn(50, 4)
    y = np.random.randint(0, 2, 50)

    with pytest.raises(ValueError, match="must specify either order or target_feature"):
        nullswap(X, y, task_type="classification", estimator=DecisionTreeClassifier())


def test_nullswap_both_modes():
    """Test error when both order and target_feature specified."""
    X = np.random.randn(50, 4)
    y = np.random.randint(0, 2, 50)

    with pytest.raises(ValueError, match="Cannot specify both order and target_feature"):
        nullswap(
            X, y,
            order=2,
            target_feature=1,
            task_type="classification",
            estimator=DecisionTreeClassifier(),
        )


@pytest.mark.parametrize(
    ("parameter", "value", "message"),
    [
        ("n_repeats", 0, "n_repeats"),
        ("n_folds", 1, "n_folds"),
        ("n_permutations", 0, "n_permutations"),
    ],
)
def test_nullswap_invalid_resampling_configuration(parameter, value, message):
    X = np.random.randn(20, 2)
    y = np.random.randint(0, 2, 20)
    kwargs = {parameter: value}

    with pytest.raises(ValueError, match=message):
        nullswap(
            X,
            y,
            order=1,
            estimator=DecisionTreeClassifier(),
            **kwargs,
        )


def test_default_random_state_is_27():
    """The library default seed is 27 across public and core entry points."""
    from null_swap.core import nullswap_delta, nullswap_order

    assert inspect.signature(nullswap).parameters["random_state"].default == 27
    assert inspect.signature(nullswap_delta).parameters["random_seed"].default == 27
    assert inspect.signature(nullswap_order).parameters["random_seed"].default == 27


def test_classification_default_metric_is_brier():
    """Omitting metric for classification is equivalent to metric='brier'."""
    X = np.random.RandomState(3).randn(60, 3)
    y = (X[:, 0] > 0).astype(int)
    kwargs = dict(
        order=1,
        task_type="classification",
        estimator=DecisionTreeClassifier(max_depth=2, random_state=0),
        n_repeats=2,
        n_folds=2,
        n_jobs=1,
    )

    default = nullswap(X, y, **kwargs)
    explicit = nullswap(X, y, metric="brier", **kwargs)

    assert default["delta"].to_list() == explicit["delta"].to_list()


def test_auc_metric_detects_informative_feature():
    """AUC (predict_proba) gives positive delta only for the informative column."""
    rng = np.random.default_rng(5)
    X = rng.normal(size=(120, 3))
    y = (X[:, 0] > 0).astype(int)

    result = nullswap(
        X, y,
        order=1,
        metric="auc",
        estimator=DecisionTreeClassifier(max_depth=2, random_state=0),
        n_repeats=3,
        n_folds=3,
        n_jobs=1,
    )

    scores = {
        row["target_feature"]: row["delta"]
        for row in result.iter_rows(named=True)
    }
    assert scores["0"] > 0
    assert scores["0"] > max(scores["1"], scores["2"])


def test_log_loss_metric_detects_informative_feature():
    """log_loss is lower-is-better: delta must still be positive for signal."""
    rng = np.random.default_rng(6)
    X = rng.normal(size=(120, 3))
    y = (X[:, 0] > 0).astype(int)

    result = nullswap(
        X, y,
        order=1,
        metric="log_loss",
        estimator=DecisionTreeClassifier(max_depth=2, random_state=0),
        n_repeats=3,
        n_folds=3,
        n_jobs=1,
    )

    scores = {
        row["target_feature"]: row["delta"]
        for row in result.iter_rows(named=True)
    }
    assert scores["0"] > 0
    assert scores["0"] > max(scores["1"], scores["2"])


def test_n_permutations_averages_more_null_models():
    """Extra permutations change the null average but not the count of paired deltas."""
    rng = np.random.default_rng(11)
    X = rng.normal(size=(60, 2))
    y = X[:, 0] + 0.1 * rng.normal(size=60)
    common = dict(
        target_feature=0,
        task_type="regression",
        metric="rmse",
        estimator=LinearRegression(),
        n_repeats=2,
        n_folds=2,
        n_jobs=1,
    )

    r1 = nullswap(X, y, n_permutations=1, **common)
    r3 = nullswap(X, y, n_permutations=3, **common)

    assert r1["n_evaluations"].to_list() == r3["n_evaluations"].to_list()
    assert r1["delta"][0] != r3["delta"][0]


def test_default_n_permutations_is_19():
    """19 permutations give p_perm resolution of 0.05 = 1/(19+1)."""
    assert inspect.signature(nullswap).parameters["n_permutations"].default == 19


def test_result_contains_permutation_pvalue_columns():
    """Results expose a calibrated permutation p-value and the null spread."""
    X = np.random.RandomState(3).randn(60, 3)
    y = (X[:, 0] > 0).astype(int)

    result = nullswap(
        X, y,
        order=1,
        task_type="classification",
        estimator=DecisionTreeClassifier(max_depth=2, random_state=0),
        n_repeats=2,
        n_folds=2,
        n_permutations=4,
        n_jobs=1,
    )

    assert "p_perm" in result.columns
    assert "null_delta_sd" in result.columns
    assert all(0 < p <= 1 for p in result["p_perm"].to_list())


def test_p_perm_flags_signal_and_clears_noise():
    """The informative feature hits the p floor; noise features stay above it."""
    rng = np.random.default_rng(8)
    X = rng.normal(size=(120, 3))
    y = (X[:, 0] > 0).astype(int)

    result = nullswap(
        X, y,
        order=1,
        metric="auc",
        estimator=DecisionTreeClassifier(max_depth=2, random_state=0),
        n_repeats=3,
        n_folds=3,
        n_permutations=9,
        n_jobs=1,
    )

    pvals = {
        row["target_feature"]: row["p_perm"]
        for row in result.iter_rows(named=True)
    }
    floor = 1 / (9 + 1)
    assert pvals["0"] == pytest.approx(floor)
    assert pvals["1"] > floor
    assert pvals["2"] > floor


def test_brier_metric_detects_informative_feature():
    """Brier (predict_proba, lower-is-better) yields positive delta for signal."""
    rng = np.random.default_rng(9)
    X = rng.normal(size=(120, 3))
    y = (X[:, 0] > 0).astype(int)

    result = nullswap(
        X, y,
        order=1,
        metric="brier",
        estimator=DecisionTreeClassifier(max_depth=2, random_state=0),
        n_repeats=3,
        n_folds=3,
        n_jobs=1,
    )

    scores = {
        row["target_feature"]: row["delta"]
        for row in result.iter_rows(named=True)
    }
    assert scores["0"] > 0
    assert scores["0"] > max(scores["1"], scores["2"])


def test_mae_metric_for_regression():
    """MAE is available for regression and rewards the informative target."""
    rng = np.random.default_rng(10)
    X = rng.normal(size=(80, 3))
    y = X[:, 0] + 0.1 * rng.normal(size=80)

    result = nullswap(
        X, y,
        target_feature=0,
        task_type="regression",
        metric="mae",
        estimator=LinearRegression(),
        n_repeats=2,
        n_folds=2,
        n_jobs=1,
    )

    assert result["delta"][0] > 0


def test_p_perm_available_in_single_target_mode():
    """Mode 2 pools contexts for one target and still reports p_perm."""
    rng = np.random.default_rng(12)
    X = rng.normal(size=(80, 3))
    y = X[:, 0] + 0.1 * rng.normal(size=80)

    result = nullswap(
        X, y,
        target_feature=0,
        task_type="regression",
        metric="rmse",
        estimator=LinearRegression(),
        n_repeats=2,
        n_folds=2,
        n_permutations=9,
        n_jobs=1,
    )

    assert result["p_perm"][0] == pytest.approx(1 / 10)  # signal at the floor
    assert result["null_delta_sd"][0] >= 0


def test_p_perm_regression_floor_for_signal_high_for_noise():
    """Regression (lower-is-better ranking) separates signal from noise."""
    rng = np.random.default_rng(13)
    X = rng.normal(size=(100, 2))
    y = X[:, 0] + 0.3 * rng.normal(size=100)

    result = nullswap(
        X, y,
        order=1,
        task_type="regression",
        metric="rmse",
        estimator=LinearRegression(),
        n_repeats=3,
        n_folds=3,
        n_permutations=9,
        n_jobs=1,
    )

    pvals = {
        row["target_feature"]: row["p_perm"]
        for row in result.iter_rows(named=True)
    }
    assert pvals["0"] == pytest.approx(1 / 10)
    assert pvals["1"] > 1 / 10


def test_single_permutation_is_degenerate_but_valid():
    """n_permutations=1 cannot resolve significance but must not crash."""
    X = np.random.RandomState(4).randn(40, 2)
    y = np.random.RandomState(5).randint(0, 2, 40)

    result = nullswap(
        X, y,
        order=1,
        task_type="classification",
        estimator=DecisionTreeClassifier(max_depth=2, random_state=0),
        n_repeats=2,
        n_folds=2,
        n_permutations=1,
        n_jobs=1,
    )

    assert result["null_delta_sd"].to_list() == [0.0, 0.0]
    assert all(p in (0.5, 1.0) for p in result["p_perm"].to_list())


def test_return_records_exposes_full_context_tensor():
    """return_records=True yields one row per (context, target) with p_perm."""
    X = np.random.RandomState(6).randn(60, 3)
    y = (X[:, 0] > 0).astype(int)

    scores, records = nullswap(
        X, y,
        order=2,
        task_type="classification",
        estimator=DecisionTreeClassifier(max_depth=2, random_state=0),
        n_repeats=2,
        n_folds=2,
        n_permutations=4,
        n_jobs=1,
        return_records=True,
    )

    assert len(scores) == 3
    assert len(records) == 6  # 3 targets x 2 single-feature contexts
    for col in (
        "target_feature",
        "context_features",
        "delta",
        "std_delta",
        "p_perm",
        "null_delta_sd",
    ):
        assert col in records.columns
    assert all(0 < p <= 1 for p in records["p_perm"].to_list())

    # Pooled per-target delta must equal the mean of that target's task deltas
    for row in scores.iter_rows(named=True):
        task_deltas = records.filter(
            pl.col("target_feature") == row["target_feature"]
        )["delta"].to_list()
        assert np.isclose(float(np.mean(task_deltas)), row["delta"])


def test_return_records_single_target_mode():
    """Mode 2 with return_records exposes every context subset for the target."""
    rng = np.random.default_rng(14)
    X = rng.normal(size=(60, 3))
    y = X[:, 0] + 0.1 * rng.normal(size=60)

    scores, records = nullswap(
        X, y,
        target_feature=0,
        task_type="regression",
        metric="rmse",
        estimator=LinearRegression(),
        n_repeats=2,
        n_folds=2,
        n_permutations=4,
        n_jobs=1,
        return_records=True,
    )

    assert len(scores) == 1
    assert len(records) == 4  # subsets of {1, 2}: empty, {1}, {2}, {1, 2}
    assert "p_perm" in records.columns
    assert "delta" in records.columns


def test_interactions_labels_redundant_pair():
    """A near-duplicate feature pair: total redundancy, negative interaction."""
    rng = np.random.default_rng(15)
    x0 = rng.normal(size=200)
    X = np.column_stack([
        x0,
        x0 + 0.05 * rng.normal(size=200),  # near copy of x0
        rng.normal(size=200),              # noise
    ])
    y = (x0 > 0).astype(int)

    tensor, interactions = nullswap_interactions(
        X, y,
        order=2,
        task_type="classification",
        estimator=DecisionTreeClassifier(max_depth=3, random_state=0),
        n_repeats=3,
        n_folds=3,
        n_permutations=9,
        n_blocks=4,
        n_jobs=1,
    )

    rows = {
        (row["target_feature"], row["context_features"][0]): row
        for row in interactions.iter_rows(named=True)
    }
    assert rows[("0", "1")]["label"] in ("redundancy_total", "net_redundancy")
    assert rows[("1", "0")]["label"] in ("redundancy_total", "net_redundancy")
    assert rows[("0", "1")]["interaction"] < 0
    assert rows[("2", "0")]["label"] == "no_signal"
    # a near-copy pair is not complementary: one direction adds ~nothing
    assert rows[("0", "1")]["complementary"] is False

    assert "(no context)" in tensor.columns
    assert tensor.shape == (3, 5)  # target + marginal + 3 context columns

    for col in (
        "target_feature",
        "context_features",
        "delta_marginal",
        "p_perm_marginal",
        "delta_conditional",
        "p_perm_conditional",
        "interaction",
        "interaction_t",
        "complementary",
        "label",
    ):
        assert col in interactions.columns


def test_interactions_labels_xor_synergy():
    """XOR features: net synergy in both cells, and complementary as a pair."""
    rng = np.random.default_rng(16)
    X = rng.normal(size=(240, 3))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)

    _, interactions = nullswap_interactions(
        X, y,
        order=2,
        task_type="classification",
        estimator=DecisionTreeClassifier(max_depth=4, random_state=0),
        n_repeats=3,
        n_folds=3,
        n_permutations=9,
        n_blocks=4,
        n_jobs=1,
    )

    rows = {
        (row["target_feature"], row["context_features"][0]): row
        for row in interactions.iter_rows(named=True)
    }
    assert rows[("0", "1")]["label"] == "net_synergy"
    assert rows[("1", "0")]["label"] == "net_synergy"
    # the pair interaction is symmetric by construction
    assert rows[("0", "1")]["interaction"] == rows[("1", "0")]["interaction"]
    assert rows[("0", "1")]["interaction"] > 0
    # both add given the other -> complementary too
    assert rows[("0", "1")]["complementary"] is True


def test_interactions_independent_pair_is_additive_and_complementary():
    """Two independent informative features: complementary, no net label."""
    rng = np.random.default_rng(18)
    X = rng.normal(size=(200, 2))
    y = ((X[:, 0] + X[:, 1] + 0.7 * rng.normal(size=200)) > 0).astype(int)

    _, interactions = nullswap_interactions(
        X, y,
        order=2,
        task_type="classification",
        estimator=DecisionTreeClassifier(max_depth=4, random_state=0),
        n_repeats=3,
        n_folds=3,
        n_permutations=9,
        n_blocks=4,
        n_jobs=1,
    )

    rows = {
        (row["target_feature"], row["context_features"][0]): row
        for row in interactions.iter_rows(named=True)
    }
    assert rows[("0", "1")]["label"] == "additive"
    assert rows[("0", "1")]["complementary"] is True


def test_interactions_reject_non_proper_metric():
    """Interaction labels require a proper loss; AUC must be rejected."""
    X = np.random.RandomState(0).randn(60, 2)
    y = (X[:, 0] > 0).astype(int)

    with pytest.raises(ValueError, match="proper"):
        nullswap_interactions(
            X, y,
            order=2,
            task_type="classification",
            metric="auc",
            estimator=DecisionTreeClassifier(max_depth=3, random_state=0),
            n_jobs=1,
        )


def test_interactions_single_target_up_to_order():
    """Target mode explores every context up to order-1 for one variable."""
    rng = np.random.default_rng(17)
    x0 = rng.normal(size=200)
    X = np.column_stack([
        x0,
        x0 + 0.05 * rng.normal(size=200),  # near copy of x0
        rng.normal(size=200),              # noise
    ])
    y = (x0 > 0).astype(int)

    tensor, interactions = nullswap_interactions(
        X, y,
        target_feature=0,
        order=3,
        task_type="classification",
        estimator=DecisionTreeClassifier(max_depth=3, random_state=0),
        n_repeats=3,
        n_folds=3,
        n_permutations=9,
        n_blocks=4,
        n_jobs=1,
    )

    # contexts over {1, 2} with sizes 1..2: {1}, {2}, {1,2}
    assert interactions.height == 3
    assert set(interactions["context_size"].to_list()) == {1, 2}
    assert tensor.height == 3

    labels = {
        tuple(row["context_features"]): row["label"]
        for row in interactions.iter_rows(named=True)
    }
    assert labels[("1",)] in ("redundancy_total", "net_redundancy")
    assert labels[("1", "2")] in ("redundancy_total", "net_redundancy")
    assert labels[("2",)] == "additive"  # noise context: nothing to absorb


def test_estimator_instance_is_not_mutated():
    """nullswap must clone the estimator instead of set_params on the user's object."""
    X = np.random.RandomState(0).randn(40, 2)
    y = np.random.RandomState(1).randint(0, 2, 40)
    estimator = DecisionTreeClassifier(max_depth=2, random_state=123)

    nullswap(
        X, y,
        order=1,
        task_type="classification",
        estimator=estimator,
        n_repeats=2,
        n_folds=2,
        n_jobs=1,
    )

    assert estimator.random_state == 123
