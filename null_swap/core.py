"""Core null-swap computation functions."""
from itertools import combinations
from typing import Callable, NamedTuple, Sequence
import numpy as np
import polars as pl
from sklearn.base import clone
from sklearn.model_selection import KFold, StratifiedKFold
from joblib import Parallel, delayed
from null_swap.tasks import build_order_tasks, build_single_target_tasks


EstimatorFactory = Callable[[int], object]


def _coerce_inputs(X, y) -> tuple[np.ndarray, np.ndarray, list[str] | None]:
    """Convert X/y (numpy, pandas or polars) to arrays plus feature names."""
    try:
        import pandas as pd
    except ImportError:
        pd = None

    if pd is not None and isinstance(X, pd.DataFrame):
        feature_names = list(X.columns)
        X = np.array(X)
    elif isinstance(X, pl.DataFrame):
        feature_names = X.columns
        X = X.to_numpy()
    else:
        X = np.asarray(X)
        feature_names = None

    if pd is not None and isinstance(y, pd.Series):
        y = np.array(y)
    elif isinstance(y, pl.Series):
        y = y.to_numpy()
    else:
        y = np.asarray(y)

    return X, y, feature_names


def _make_estimator_factory(estimator: object) -> EstimatorFactory:
    """Factory that clones the user's estimator so it is never mutated."""

    def estimator_factory(seed: int) -> object:
        if not hasattr(estimator, "get_params"):
            return estimator
        est = clone(estimator)
        if "random_state" in est.get_params():
            est.set_params(random_state=seed)
        return est

    return estimator_factory


class TaskEvaluations(NamedTuple):
    """Per-fold results of one (context, target) contrast.

    ``pseudo_scores[j]`` tracks permutation j — a fixed, y-independent
    pseudo-column — through every fold, scored with that pseudo-column in
    both train and test so it is exchangeable with the original column
    under the null hypothesis.
    """

    fold_deltas: list[float]
    orig_scores: list[float]
    pseudo_scores: list[list[float]]


def _predict(model: object, X: np.ndarray, needs_proba: bool) -> np.ndarray:
    if needs_proba:
        return model.predict_proba(X)
    return model.predict(X)


def _summarize_deltas(
    results: list[TaskEvaluations],
    selected_tasks: list[int],
    n_repeats: int,
    n_folds: int,
    higher_is_better: bool,
) -> dict[str, float | int]:
    """Summarize deltas without treating correlated folds as independent.

    ``p_perm`` ranks the pooled CV score of the real column among the pooled
    CV scores of the persistent pseudo-columns. Under the null hypothesis
    (column unrelated to the target) all k+1 columns are exchangeable, so the
    p-value is calibrated even against chance associations that are specific
    to this dataset and shared across folds.
    """
    all_deltas = [
        delta
        for task_idx in selected_tasks
        for delta in results[task_idx].fold_deltas
    ]
    repeat_means = [
        float(
            np.mean(
                [
                    delta
                    for task_idx in selected_tasks
                    for delta in results[task_idx].fold_deltas[
                        repeat * n_folds:(repeat + 1) * n_folds
                    ]
                ]
            )
        )
        for repeat in range(n_repeats)
    ]

    mean_delta = float(np.mean(repeat_means))
    std_delta = (
        float(np.std(repeat_means, ddof=1))
        if len(repeat_means) > 1
        else 0.0
    )
    sem_delta = std_delta / np.sqrt(len(repeat_means))

    orig_pool = float(
        np.mean(
            [
                score
                for task_idx in selected_tasks
                for score in results[task_idx].orig_scores
            ]
        )
    )
    n_permutations = len(results[selected_tasks[0]].pseudo_scores)
    pseudo_pools = [
        float(
            np.mean(
                [
                    score
                    for task_idx in selected_tasks
                    for score in results[task_idx].pseudo_scores[perm_idx]
                ]
            )
        )
        for perm_idx in range(n_permutations)
    ]
    if higher_is_better:
        n_null_wins = sum(pool >= orig_pool for pool in pseudo_pools)
    else:
        n_null_wins = sum(pool <= orig_pool for pool in pseudo_pools)
    p_perm = (1 + n_null_wins) / (n_permutations + 1)
    null_delta_sd = (
        float(np.std(pseudo_pools, ddof=1)) if n_permutations > 1 else 0.0
    )

    return {
        "delta": mean_delta,
        "std_delta": std_delta,
        "sem_delta": float(sem_delta),
        "ci95_lower": float(mean_delta - 1.96 * sem_delta),
        "ci95_upper": float(mean_delta + 1.96 * sem_delta),
        "p_perm": float(p_perm),
        "null_delta_sd": null_delta_sd,
        "n_evaluations": len(all_deltas),
    }


def nullswap_delta(
    X: np.ndarray,
    y: np.ndarray,
    context_indices: Sequence[int],
    target_idx: int,
    estimator_factory: EstimatorFactory,
    task_type: str,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_repeats: int = 20,
    n_folds: int = 5,
    n_permutations: int = 19,
    random_seed: int = 27,
    return_all: bool = False,
    higher_is_better: bool = False,
    needs_proba: bool = False,
) -> float | TaskEvaluations:
    """
    Compute null-swap delta for one (context, target) pair.

    Draws ``n_permutations`` persistent pseudo-columns (global permutations of
    the target column, fixed across all folds and repeats, seeded by
    ``(random_seed, target_idx)``). Per fold it trains:
      1. M^(S): trained on original X[context + target]
      2. M_null(j): trained on X[context + pseudo_j], for each pseudo-column

    Each null model is scored twice:
      - on unmodified test data -> null average for the delta:
          loss metric:  delta = metric_null - metric_original
          score metric: delta = metric_original - metric_null
      - with pseudo_j substituted in the test rows as well -> a score track
        that treats pseudo_j exactly like a real column; these tracks are
        exchangeable with the original column under the null hypothesis and
        feed the calibrated ``p_perm``.

    A positive delta means that null-swapping the target feature hurts
    predictive performance. When ``needs_proba`` is True the metric receives
    ``predict_proba`` output instead of hard predictions.
    """
    if n_repeats < 1:
        raise ValueError("n_repeats must be >= 1")
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    if n_permutations < 1:
        raise ValueError("n_permutations must be >= 1")

    all_cols = list(context_indices) + [target_idx]
    target_col_pos = len(context_indices)

    perm_rng = np.random.default_rng([random_seed, target_idx])
    n_samples = X.shape[0]
    pseudo_columns = [
        X[perm_rng.permutation(n_samples), target_idx]
        for _ in range(n_permutations)
    ]

    all_fold_deltas: list[float] = []
    orig_scores: list[float] = []
    pseudo_scores: list[list[float]] = [[] for _ in range(n_permutations)]
    repeat_means: list[float] = []

    for repeat in range(n_repeats):
        if task_type == "classification":
            splitter = StratifiedKFold(
                n_splits=n_folds,
                shuffle=True,
                random_state=random_seed + repeat,
            )
            splits = splitter.split(X, y)
        else:
            splitter = KFold(
                n_splits=n_folds,
                shuffle=True,
                random_state=random_seed + repeat,
            )
            splits = splitter.split(X)

        fold_deltas: list[float] = []

        for train_idx, test_idx in splits:
            X_train = X[train_idx][:, all_cols]
            X_test = X[test_idx][:, all_cols]
            y_train = y[train_idx]
            y_test = y[test_idx]

            model = estimator_factory(random_seed + repeat)
            model.fit(X_train, y_train)
            y_pred_orig = _predict(model, X_test, needs_proba)
            metric_orig = float(metric_fn(y_test, y_pred_orig))

            null_metrics: list[float] = []
            for perm_idx, pseudo_col in enumerate(pseudo_columns):
                X_train_null = X_train.copy()
                X_train_null[:, target_col_pos] = pseudo_col[train_idx]

                model_null = estimator_factory(random_seed + repeat)
                model_null.fit(X_train_null, y_train)
                y_pred_null = _predict(model_null, X_test, needs_proba)
                null_metrics.append(float(metric_fn(y_test, y_pred_null)))

                X_test_pseudo = X_test.copy()
                X_test_pseudo[:, target_col_pos] = pseudo_col[test_idx]
                y_pred_pseudo = _predict(model_null, X_test_pseudo, needs_proba)
                pseudo_scores[perm_idx].append(
                    float(metric_fn(y_test, y_pred_pseudo))
                )

            metric_null = float(np.mean(null_metrics))

            if higher_is_better:
                delta = metric_orig - metric_null
            else:
                delta = metric_null - metric_orig
            fold_deltas.append(delta)
            all_fold_deltas.append(delta)
            orig_scores.append(metric_orig)

        repeat_means.append(float(np.mean(fold_deltas)))

    if return_all:
        return TaskEvaluations(all_fold_deltas, orig_scores, pseudo_scores)

    return float(np.mean(repeat_means))


def nullswap_order(
    X: np.ndarray,
    y: np.ndarray,
    order: int,
    task_type: str,
    estimator_factory: EstimatorFactory,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    feature_names: list[str] | None = None,
    n_repeats: int = 20,
    n_folds: int = 5,
    n_permutations: int = 19,
    random_seed: int = 27,
    n_jobs: int = -1,
    higher_is_better: bool = False,
    needs_proba: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Compute null-swap scores for all (context, target) pairs at fixed order.

    Returns (scores_df, records_df) where scores_df is aggregated by target.
    """
    if feature_names is None:
        feature_names = [str(i) for i in range(X.shape[1])]
    else:
        feature_names = [str(f) for f in feature_names]

    feature_indices = list(range(X.shape[1]))
    tasks = build_order_tasks(feature_indices, order=order)

    evaluations_per_contrast = n_repeats * n_folds
    print(
        f"  Order {order}: {len(tasks)} contrasts; "
        f"{evaluations_per_contrast} train/test evaluations each; "
        f"null = {n_permutations} persistent pseudo-columns "
        f"({n_permutations + 1} separate fits per evaluation)"
    )

    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(nullswap_delta)(
            X=X,
            y=y,
            context_indices=context,
            target_idx=target_idx,
            estimator_factory=estimator_factory,
            task_type=task_type,
            metric_fn=metric_fn,
            n_repeats=n_repeats,
            n_folds=n_folds,
            n_permutations=n_permutations,
            random_seed=random_seed,
            return_all=True,
            higher_is_better=higher_is_better,
            needs_proba=needs_proba,
        )
        for context, target_idx in tasks
    )

    task_summaries = [
        _summarize_deltas(results, [task_idx], n_repeats, n_folds, higher_is_better)
        for task_idx in range(len(tasks))
    ]

    records_data = {
        "order": [order] * len(tasks),
        "context_indices": [tuple(c) for c, _ in tasks],
        "target_idx": [t for _, t in tasks],
        "target_feature": [feature_names[t] for _, t in tasks],
        "context_features": [
            tuple(feature_names[i] for i in c) for c, _ in tasks
        ],
        "delta": [s["delta"] for s in task_summaries],
        "std_delta": [s["std_delta"] for s in task_summaries],
        "p_perm": [s["p_perm"] for s in task_summaries],
        "null_delta_sd": [s["null_delta_sd"] for s in task_summaries],
    }

    records = pl.DataFrame(records_data)

    scores_data = {
        "target_feature": [],
        "delta": [],
        "std_delta": [],
        "sem_delta": [],
        "ci95_lower": [],
        "ci95_upper": [],
        "p_perm": [],
        "null_delta_sd": [],
        "n_evaluations": [],
    }

    if not records.is_empty():
        for target_idx in feature_indices:
            selected_tasks = [
                task_idx
                for task_idx, task in enumerate(tasks)
                if task[1] == target_idx
            ]

            if selected_tasks:
                summary = _summarize_deltas(
                    results,
                    selected_tasks,
                    n_repeats,
                    n_folds,
                    higher_is_better,
                )
                scores_data["target_feature"].append(feature_names[target_idx])
                for column, value in summary.items():
                    scores_data[column].append(value)

    scores = pl.DataFrame(scores_data)

    return scores, records


def nullswap(
    X: np.ndarray,
    y: np.ndarray,
    order: int | None = None,
    target_feature: str | int | None = None,
    task_type: str = "classification",
    metric: str | None = None,
    estimator: object = None,
    n_jobs: int = -1,
    n_repeats: int = 20,
    n_folds: int = 5,
    n_permutations: int = 19,
    random_state: int = 27,
    return_records: bool = False,
) -> pl.DataFrame | tuple[pl.DataFrame, pl.DataFrame]:
    """
    Compute null-swap contrasts for a dataset.

    Two modes:
      1. Mode 1 (order-based): Enumerate all (context, target) pairs up to order N
      2. Mode 2 (single-target): Enumerate all contexts for one target feature

    Parameters
    ----------
    X : array-like
        Feature matrix (n_samples, n_features)
    y : array-like
        Target vector (n_samples,)
    order : int, optional
        Order for Mode 1 (must not specify target_feature)
    target_feature : str or int, optional
        Feature name/index for Mode 2 (must not specify order)
    task_type : str
        'classification' or 'regression'
    metric : str, optional
        Metric name. Classification: 'brier' (default, proper score),
        'log_loss', 'auc', 'f1'. Regression: 'rmse' (default), 'mae'.
        Probability-based metrics ('brier', 'log_loss', 'auc') score
        ``predict_proba`` output, which is smoother than hard-label F1 and
        gives markedly less variable deltas. Avoid 'log_loss' with models
        that emit hard 0/1 probabilities (deep trees): clipping dominates;
        use 'brier'. 'auc' is rank-based: valid for deltas and p_perm, but
        its increments saturate near the ceiling (see README).
    estimator : BaseEstimator
        Sklearn-compatible estimator (required). It is cloned per fit; the
        instance passed in is never modified.
    n_jobs : int
        Parallelization (-1 = all cores)
    n_repeats : int
        Number of repeated cross-validation runs (default: 20)
    n_folds : int
        Number of train/test folds per repetition (default: 5)
    n_permutations : int
        Persistent null permutations per contrast (default: 19). Each is a
        fixed pseudo-column reused across every fold, which both averages
        the null side of the delta and yields the ``p_perm`` permutation
        test. The smallest reachable p-value is 1/(n_permutations + 1), so
        19 gives 0.05 resolution; use 99 for 0.01.
    random_state : int
        Seed used for cross-validation and null permutations (default: 27)
    return_records : bool
        If True, return ``(scores, records)`` where ``records`` has one row
        per (context, target) contrast — the full contextual tensor — each
        with its own ``delta``, ``std_delta``, ``p_perm`` (per-cell,
        unadjusted for multiplicity) and ``null_delta_sd``. Synergies and
        redundancies live here; the ``scores`` aggregation averages them out.

    Returns
    -------
    pl.DataFrame
        Aggregated results. ``std_delta`` is the standard deviation between
        repeat-level means; ``sem_delta`` and the CI quantify mean precision
        conditional on this dataset. ``p_perm`` is a calibrated one-sided
        permutation p-value for "the feature carries no association": the
        pooled CV score of the real column is ranked among the pooled CV
        scores of the y-independent pseudo-columns, so chance associations
        specific to this dataset do not produce false positives.
        ``null_delta_sd`` is the spread of the pseudo-column scores — the
        honest scale of "chance" for this dataset and model.
    """
    from null_swap.utils import get_metric_spec, validate_estimator, parse_feature_names

    # Input validation
    if estimator is None:
        raise ValueError("estimator is required")

    validate_estimator(estimator, task_type)

    if order is None and target_feature is None:
        raise ValueError("must specify either order or target_feature")

    if order is not None and target_feature is not None:
        raise ValueError("Cannot specify both order and target_feature")

    if n_repeats < 1:
        raise ValueError("n_repeats must be >= 1")

    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")

    if n_permutations < 1:
        raise ValueError("n_permutations must be >= 1")

    # Convert inputs to numpy and parse feature names
    X, y, feature_names = _coerce_inputs(X, y)
    feature_names = parse_feature_names(X, feature_names)

    # Get metric spec (function, score direction, prediction type)
    metric_fn, higher_is_better, needs_proba = get_metric_spec(task_type, metric)

    # Estimator factory: clone so the caller's instance is never mutated
    estimator_factory = _make_estimator_factory(estimator)

    # Mode 1: Order-based
    if order is not None:
        scores, records = nullswap_order(
            X, y,
            order=order,
            task_type=task_type,
            estimator_factory=estimator_factory,
            metric_fn=metric_fn,
            feature_names=feature_names,
            n_repeats=n_repeats,
            n_folds=n_folds,
            n_permutations=n_permutations,
            random_seed=random_state,
            n_jobs=n_jobs,
            higher_is_better=higher_is_better,
            needs_proba=needs_proba,
        )
        if return_records:
            return scores, records
        return scores

    # Mode 2: Single target
    else:
        if isinstance(target_feature, str):
            if target_feature not in feature_names:
                raise ValueError(
                    f"target_feature {target_feature!r} not in feature_names"
                )
            target_idx = feature_names.index(target_feature)
        else:
            target_idx = int(target_feature)

        feature_indices = list(range(X.shape[1]))
        tasks = build_single_target_tasks(feature_indices, target_idx)

        evaluations_per_context = n_repeats * n_folds
        print(
            f"  Single target '{feature_names[target_idx]}': {len(tasks)} contexts; "
            f"{evaluations_per_context} train/test evaluations each; "
            f"null = {n_permutations} persistent pseudo-columns "
            f"({n_permutations + 1} separate fits per evaluation)"
        )

        results = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(nullswap_delta)(
                X=X,
                y=y,
                context_indices=context,
                target_idx=target_idx,
                estimator_factory=estimator_factory,
                task_type=task_type,
                metric_fn=metric_fn,
                n_repeats=n_repeats,
                n_folds=n_folds,
                n_permutations=n_permutations,
                random_seed=random_state,
                return_all=True,
                higher_is_better=higher_is_better,
                needs_proba=needs_proba,
            )
            for context, _ in tasks
        )

        task_summaries = [
            _summarize_deltas(results, [task_idx], n_repeats, n_folds, higher_is_better)
            for task_idx in range(len(tasks))
        ]

        records_data = {
            "context_indices": [tuple(c) for c, _ in tasks],
            "target_feature": [feature_names[target_idx]] * len(tasks),
            "context_features": [
                tuple(feature_names[i] for i in c) for c, _ in tasks
            ],
            "delta": [s["delta"] for s in task_summaries],
            "std_delta": [s["std_delta"] for s in task_summaries],
            "p_perm": [s["p_perm"] for s in task_summaries],
            "null_delta_sd": [s["null_delta_sd"] for s in task_summaries],
        }

        records = pl.DataFrame(records_data)

        summary = _summarize_deltas(
            results,
            list(range(len(tasks))),
            n_repeats,
            n_folds,
            higher_is_better,
        )
        scores_data = {
            "target_feature": [feature_names[target_idx]],
            **{column: [value] for column, value in summary.items()},
        }

        scores = pl.DataFrame(scores_data)
        if return_records:
            return scores, records
        return scores


def nullswap_interactions(
    X: np.ndarray,
    y: np.ndarray,
    order: int = 2,
    target_feature: str | int | None = None,
    task_type: str = "classification",
    metric: str | None = None,
    estimator: object = None,
    n_jobs: int = -1,
    n_repeats: int = 20,
    n_folds: int = 5,
    n_permutations: int = 19,
    n_blocks: int = 5,
    random_state: int = 27,
    alpha: float = 0.05,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Contextual tensor plus a factorial reading of interactions.

    For every (context S, target j) cell three full-data contrasts run with
    shared CV splits and seeds: the marginal baseline delta(j | empty), the
    conditional delta(j | S), and the pseudo-context delta(j | pseudo-S),
    where pseudo-S replaces every context column by a fixed global
    permutation. The interaction is the 2x2 factorial contrast

        interaction = delta(j | S) - delta(j | pseudo-S)
                    = s(S, j) - s(S, pj) - s(pS, j) + s(pS, pj)

    i.e. "does the actual content of S change what j is worth?", with all
    four models at the same width so the dimensionality tax cancels by
    construction. At order 2 the contrast is symmetric in the pair and is
    reported identically in both directed rows.

    Inference for the interaction uses ``n_blocks`` disjoint blocks: each
    block recomputes the factorial contrast on independent rows, and a
    Student t on the block means (df = n_blocks - 1) decides the net
    labels. Disjoint blocks give genuinely independent replicates, which
    repeated CV cannot (Dietterich 1998; Nadeau & Bengio 2003).

    Labels per cell, with a* = max(alpha, 1/(n_permutations + 1)):
      * ``no_signal``:        neither p_perm(j|empty) nor p_perm(j|S) <= a*
      * ``redundancy_total``: p_perm(j|empty) <= a* and p_perm(j|S) > a*
                              (the context fully absorbs the target)
      * ``net_redundancy``:   block t <= -t_crit
      * ``net_synergy``:      block t >= +t_crit
      * ``additive``:         otherwise
    ``complementary`` (order-2 global mode only) is a pair property: both
    directed conditional deltas positive and significant -- each feature
    keeps unique value given the other. Net labels read the identifiable
    net of synergy minus redundancy; the pure components are not separately
    identifiable (partial information decomposition).

    Interaction labels require a proper scoring rule ('brier' default or
    'log_loss' for classification; 'rmse' default or 'mae' for regression).
    Rank metrics such as AUC invert interaction signs under saturation and
    are rejected here; their deltas and p_perm remain available through
    ``nullswap``.

    Returns
    -------
    (tensor, interactions) : tuple of pl.DataFrame
        ``interactions`` has one labeled row per (context, target) cell.
    """
    from scipy.stats import t as student_t
    from null_swap.utils import get_metric_spec, validate_estimator, parse_feature_names

    if estimator is None:
        raise ValueError("estimator is required")
    validate_estimator(estimator, task_type)
    if order < 2:
        raise ValueError("order must be >= 2 for interactions")
    if n_repeats < 2:
        raise ValueError("n_repeats must be >= 2")
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    if n_permutations < 1:
        raise ValueError("n_permutations must be >= 1")
    if n_blocks < 3:
        raise ValueError("n_blocks must be >= 3 (block t inference needs df >= 2)")

    if metric is None:
        metric = "brier" if task_type == "classification" else "rmse"
    proper_metrics = {"brier", "log_loss", "rmse", "mae"}
    if metric not in proper_metrics:
        raise ValueError(
            f"Interaction labels need a proper scoring rule, got {metric!r}. "
            f"Supported: {sorted(proper_metrics)}. Rank metrics such as AUC "
            f"invert interaction signs under saturation (see README)."
        )

    X, y, feature_names = _coerce_inputs(X, y)
    feature_names = parse_feature_names(X, feature_names)
    feature_names = [str(name) for name in feature_names]
    feature_indices = list(range(X.shape[1]))
    n_samples = X.shape[0]

    metric_fn, higher_is_better, needs_proba = get_metric_spec(task_type, metric)
    estimator_factory = _make_estimator_factory(estimator)

    if target_feature is not None:
        if isinstance(target_feature, str):
            if target_feature not in feature_names:
                raise ValueError(
                    f"target_feature {target_feature!r} not in feature_names"
                )
            target_idx = feature_names.index(target_feature)
        else:
            target_idx = int(target_feature)
        candidates = [idx for idx in feature_indices if idx != target_idx]
        max_context = order - 1
        if max_context > len(candidates):
            raise ValueError("order is too large for the selected feature set")
        marginal_tasks = [([], target_idx)]
        context_tasks = [
            (list(context), target_idx)
            for size in range(1, max_context + 1)
            for context in combinations(candidates, size)
        ]
    else:
        marginal_tasks = build_order_tasks(feature_indices, order=1)
        context_tasks = build_order_tasks(feature_indices, order=order)

    n_marg = len(marginal_tasks)
    n_ctx = len(context_tasks)

    def pseudo_context_matrix(context: list[int], task_target: int) -> np.ndarray:
        rng = np.random.default_rng([random_state, 555, task_target, *context])
        Xp = X.copy()
        for col in context:
            Xp[:, col] = Xp[rng.permutation(n_samples), col]
        return Xp

    pseudo_matrices = [
        pseudo_context_matrix(context, task_target)
        for context, task_target in context_tasks
    ]

    target_note = (
        f", target {feature_names[target_idx]!r}" if target_feature is not None else ""
    )
    print(
        f"  Interactions (order {order}{target_note}): {n_ctx} cells x 3 contrasts "
        f"(marginal/conditional/pseudo-context) + {n_blocks} disjoint blocks; "
        f"metric {metric!r}; null = {n_permutations} persistent pseudo-columns"
    )

    full_jobs = (
        [(X, context, task_target) for context, task_target in marginal_tasks]
        + [(X, context, task_target) for context, task_target in context_tasks]
        + [
            (Xp, context, task_target)
            for Xp, (context, task_target) in zip(pseudo_matrices, context_tasks)
        ]
    )
    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(nullswap_delta)(
            X=Xv,
            y=y,
            context_indices=context,
            target_idx=task_target,
            estimator_factory=estimator_factory,
            task_type=task_type,
            metric_fn=metric_fn,
            n_repeats=n_repeats,
            n_folds=n_folds,
            n_permutations=n_permutations,
            random_seed=random_state,
            return_all=True,
            higher_is_better=higher_is_better,
            needs_proba=needs_proba,
        )
        for Xv, context, task_target in full_jobs
    )

    summaries = [
        _summarize_deltas(results, [i], n_repeats, n_folds, higher_is_better)
        for i in range(n_marg + n_ctx)
    ]
    pseudo_ctx_deltas = [
        float(np.mean(results[n_marg + n_ctx + i].fold_deltas)) for i in range(n_ctx)
    ]
    marginal_by_target = {
        task_target: summaries[i] for i, (_, task_target) in enumerate(marginal_tasks)
    }

    # Disjoint blocks: independent factorial replicates per canonical cell
    if task_type == "classification":
        splitter = StratifiedKFold(
            n_splits=n_blocks, shuffle=True, random_state=random_state + 9000
        )
        block_indices = [test for _, test in splitter.split(X, y)]
    else:
        splitter = KFold(
            n_splits=n_blocks, shuffle=True, random_state=random_state + 9000
        )
        block_indices = [test for _, test in splitter.split(X)]

    pair_mode = target_feature is None and order == 2

    def cell_key(i: int):
        if pair_mode:
            context, task_target = context_tasks[i]
            return frozenset((task_target, context[0]))
        return i

    canonical_cells: list[int] = []
    seen = set()
    for i in range(n_ctx):
        key = cell_key(i)
        if key not in seen:
            seen.add(key)
            canonical_cells.append(i)

    block_common = dict(
        estimator_factory=estimator_factory,
        task_type=task_type,
        metric_fn=metric_fn,
        n_repeats=3,
        n_folds=2,
        n_permutations=min(5, n_permutations),
        return_all=False,
        higher_is_better=higher_is_better,
        needs_proba=needs_proba,
    )
    block_jobs = []
    for i in canonical_cells:
        context, task_target = context_tasks[i]
        for b, sel in enumerate(block_indices):
            for Xv in (X, pseudo_matrices[i]):
                block_jobs.append(
                    (Xv[sel], y[sel], context, task_target, random_state + 1000 + b)
                )
    block_out = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(nullswap_delta)(
            X=Xb,
            y=yb,
            context_indices=context,
            target_idx=task_target,
            random_seed=seed,
            **block_common,
        )
        for Xb, yb, context, task_target, seed in block_jobs
    )

    interaction_by_key: dict = {}
    t_by_key: dict = {}
    out_pos = 0
    for i in canonical_cells:
        diffs = []
        for _ in range(n_blocks):
            d_real = float(block_out[out_pos])
            d_pseudo = float(block_out[out_pos + 1])
            out_pos += 2
            diffs.append(d_real - d_pseudo)
        diffs = np.array(diffs)
        sd = float(diffs.std(ddof=1))
        t_val = float(diffs.mean() / (sd / np.sqrt(n_blocks))) if sd > 0 else 0.0
        key = cell_key(i)
        t_by_key[key] = t_val
        interaction_by_key[key] = float(
            summaries[n_marg + i]["delta"] - pseudo_ctx_deltas[i]
        )

    t_crit = float(student_t.ppf(1 - alpha / 2, n_blocks - 1))
    alpha_eff = max(alpha, 1.0 / (n_permutations + 1))

    complementary_by_pair: dict = {}
    if pair_mode:
        cond_by_cell = {
            (task_target, context[0]): summaries[n_marg + i]
            for i, (context, task_target) in enumerate(context_tasks)
        }
        for key in {cell_key(i) for i in range(n_ctx)}:
            a, b = sorted(key)
            fwd = cond_by_cell[(a, b)]
            rev = cond_by_cell[(b, a)]
            complementary_by_pair[key] = bool(
                fwd["p_perm"] <= alpha_eff + 1e-9
                and fwd["delta"] > 0
                and rev["p_perm"] <= alpha_eff + 1e-9
                and rev["delta"] > 0
            )

    rows = []
    for i, (context, task_target) in enumerate(context_tasks):
        cond = summaries[n_marg + i]
        marg = marginal_by_target[task_target]
        key = cell_key(i)
        interaction = interaction_by_key[key]
        t_val = t_by_key[key]
        p_m, p_c = marg["p_perm"], cond["p_perm"]

        if min(p_m, p_c) > alpha_eff + 1e-9:
            label = "no_signal"
        elif p_m <= alpha_eff + 1e-9 and p_c > alpha_eff + 1e-9:
            label = "redundancy_total"
        elif t_val <= -t_crit:
            label = "net_redundancy"
        elif t_val >= t_crit:
            label = "net_synergy"
        else:
            label = "additive"

        rows.append(
            {
                "target_feature": feature_names[task_target],
                "context_features": tuple(feature_names[c] for c in context),
                "context_size": len(context),
                "delta_marginal": marg["delta"],
                "p_perm_marginal": p_m,
                "delta_conditional": cond["delta"],
                "p_perm_conditional": p_c,
                "null_delta_sd": cond["null_delta_sd"],
                "interaction": interaction,
                "interaction_t": t_val,
                "complementary": complementary_by_pair.get(key) if pair_mode else None,
                "label": label,
            }
        )

    interactions = pl.DataFrame(rows)

    if target_feature is not None:
        tensor = interactions.select(
            "context_features",
            "context_size",
            pl.col("delta_conditional").alias("delta"),
            pl.col("p_perm_conditional").alias("p_perm"),
            "null_delta_sd",
            "interaction",
            "label",
        ).sort("context_size")
    else:
        context_labels = [
            " + ".join(feature_names[c] for c in context)
            for context, _ in context_tasks
        ]
        columns = list(dict.fromkeys(context_labels))
        delta_lookup = {
            (feature_names[task_target], context_labels[i]): summaries[n_marg + i][
                "delta"
            ]
            for i, (_, task_target) in enumerate(context_tasks)
        }
        tensor_data = {
            "target_feature": [feature_names[t] for t in feature_indices],
            "(no context)": [
                marginal_by_target[t]["delta"] for t in feature_indices
            ],
        }
        for column in columns:
            tensor_data[column] = [
                delta_lookup.get((feature_names[t], column))
                for t in feature_indices
            ]
        tensor = pl.DataFrame(tensor_data)

    return tensor, interactions
