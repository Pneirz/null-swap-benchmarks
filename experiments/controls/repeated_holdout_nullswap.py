"""Exhaustive null-swap on repeated splits of one fixed dataset.

No data generation lives in this module. The null permutes observed training
values. Every target/context entry gets one null fit per saved split.
"""

from itertools import combinations
from math import comb
import hashlib

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression

from contextual_audit_core import stable_seed


def entry_count(p, max_order=3):
    if p < 1 or not 1 <= max_order <= 3:
        raise ValueError("Require positive p and orders 1..3")
    return sum(k*comb(p, k) for k in range(1, min(p, max_order)+1))


def subsets(p, max_order=3):
    entry_count(p, max_order)
    return [cols for k in range(1, min(p, max_order)+1)
            for cols in combinations(range(p), k)]


def array_hash(array):
    a = np.ascontiguousarray(array)
    return hashlib.sha256(str((a.shape, a.dtype.str)).encode()+a.tobytes()).hexdigest()


def make_splits(n, repeats, seed):
    """Twenty or more distinct 60/40 memberships, with no replacement within a split."""
    n_train = 3*n//5
    if repeats < 20 or n_train < 2 or n-n_train < 2:
        raise ValueError("Require >=20 repeats and >=2 rows in each arm")
    if comb(n, n_train) < repeats:
        raise ValueError("Not enough distinct train/test memberships")
    train, test, seen = [], [], set()
    for repeat in range(repeats):
        attempt = 0
        while True:
            order = np.random.default_rng(stable_seed(seed, "split", repeat, attempt)).permutation(n)
            key = tuple(sorted(order[:n_train]))
            if key not in seen:
                break
            attempt += 1
        seen.add(key)
        train.append(order[:n_train])
        test.append(order[n_train:])
    return np.asarray(train), np.asarray(test)


def make_permutations(n_train, p, repeats, seed):
    """One training-row permutation per target and repeat, shared across contexts."""
    return np.asarray([[np.random.default_rng(stable_seed(seed, "null", r, j)).permutation(n_train)
                        for j in range(p)] for r in range(repeats)])


def validate_inputs(X, y, train, test, permutations):
    if X.ndim != 2 or y.shape != (len(X),) or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Require finite X and one finite outcome per row")
    repeats, n_train = train.shape
    if repeats < 20 or n_train != 3*len(X)//5 or test.shape != (repeats, len(X)-n_train):
        raise ValueError("Wrong split count or 60/40 sizes")
    if permutations.shape != (repeats, X.shape[1], n_train):
        raise ValueError("Wrong permutation count")
    memberships = set()
    for r in range(repeats):
        if sorted(np.r_[train[r], test[r]].tolist()) != list(range(len(X))):
            raise ValueError("Train and test must be a disjoint exhaustive partition")
        memberships.add(tuple(sorted(train[r].tolist())))
        for perm in permutations[r]:
            if sorted(perm.tolist()) != list(range(n_train)):
                raise ValueError("Null must permute training positions without replacement")
    if len(memberships) != repeats:
        raise ValueError("Repeated train/test membership")


def permute_training(X, target_position, permutation):
    if sorted(np.asarray(permutation).tolist()) != list(range(len(X))):
        raise ValueError("Not a row permutation")
    if not 0 <= target_position < X.shape[1]:
        raise ValueError("Target is not in this fit")
    null = X.copy()
    null[:, target_position] = X[permutation, target_position]
    return null


def model_inputs(X, columns, learner):
    if learner != "rf_pair":
        return X
    if 0 in columns and 1 in columns:
        q = 2*np.logical_xor(X[:, columns.index(0)] > 0, X[:, columns.index(1)] > 0)-1
    else:
        q = np.zeros(len(X))
    return np.column_stack((X, q))


def predict(X, y, Xt, columns, learner, seed, trees, binary):
    """Preprocessing uses training only; an empty context uses a train-only constant."""
    if learner not in ("ols", "logistic", "bagging", "rf", "rf_sqrt", "rf_pair"):
        raise ValueError("Unknown learner")
    if X.shape[1] == 0:
        return np.full(len(Xt), 0. if learner == "ols" else y.mean())
    X, Xt = model_inputs(X, columns, learner), model_inputs(Xt, columns, learner)
    if learner == "ols":
        return Xt @ np.linalg.lstsq(X, y, rcond=None)[0]
    if binary and len(np.unique(y)) == 1:
        return np.full(len(Xt), y[0])
    if learner == "logistic":
        model = LogisticRegression(C=1., max_iter=2000, random_state=seed)
    else:
        cls = RandomForestClassifier if binary else RandomForestRegressor
        model = cls(n_estimators=trees, min_samples_leaf=5 if binary else 1,
                    max_features=1. if learner == "bagging" else "sqrt",
                    bootstrap=True, random_state=seed, n_jobs=1)
    model.fit(X, y)
    if learner == "logistic" and model.n_iter_.max() >= model.max_iter:
        raise RuntimeError("Logistic fit did not converge")
    if binary:
        return model.predict_proba(Xt)[:, list(model.classes_).index(1)]
    return model.predict(Xt)


def evaluate_repeat(X, y, train_ids, test_ids, permutations, repeat,
                    learner, learner_seed, trees=100, binary=True, max_order=3):
    """Yield every directed entry once, sharing only identical original fits.

    Column order is canonical in all arms, so caching does not depend on which
    variable is called the target. No test statistic selects a subset or model.
    """
    full_subsets = subsets(X.shape[1], max_order)
    Xtr, ytr, Xte, yte = X[train_ids], y[train_ids], X[test_ids], y[test_ids]
    cache = {}

    def losses(columns, null_target=None):
        a, b = Xtr[:, columns], Xte[:, columns]
        if null_target is not None:
            a = permute_training(a, columns.index(null_target), permutations[null_target])
        pred = predict(a, ytr, b, columns, learner, learner_seed, trees, binary)
        if pred.shape != yte.shape or not np.isfinite(pred).all():
            raise RuntimeError("Invalid prediction")
        if binary and ((pred < 0).any() or (pred > 1).any()):
            raise RuntimeError("Invalid predicted probability")
        loss = (yte-pred)**2
        return loss, float(loss.mean()), float(np.sqrt(loss.mean()))

    cache[()] = losses(())
    for columns in full_subsets:
        full_loss, mse_full, rmse_full = losses(columns)
        cache[columns] = (full_loss, mse_full, rmse_full)
        for target in columns:
            context = tuple(j for j in columns if j != target)
            _, mse_context, rmse_context = cache[context]
            null_loss, mse_null, rmse_null = losses(columns, target)
            delta, G = rmse_null-rmse_full, rmse_context-rmse_full
            delta_mse, G_mse = mse_null-mse_full, mse_context-mse_full
            yield dict(repeat=repeat, order=len(columns), target=target,
                       context=";".join(map(str, context)), columns=";".join(map(str, columns)),
                       learner_seed=learner_seed, n_train=len(train_ids), n_test=len(test_ids),
                       split_hash=array_hash(np.r_[train_ids, test_ids]),
                       permutation_hash=array_hash(permutations[target]),
                       risk_original=rmse_full, risk_context=rmse_context, risk_null=rmse_null,
                       delta=delta, G=G, epsilon=rmse_context-rmse_null,
                       mse_original=mse_full, mse_context=mse_context, mse_null=mse_null,
                       delta_mse=delta_mse, G_mse=G_mse, epsilon_mse=mse_context-mse_null,
                       test_loss_diff_sd=float((null_loss-full_loss).std(ddof=1)))
