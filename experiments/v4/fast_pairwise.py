"""Fast exact pairwise L1 logistic learner reusing the fixed X_S degree-2 block across K draws."""
from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


class PairwiseContextCache:
    """Precomputes standardized X_S degree-2 features on train/test; updates only target column c."""

    def __init__(self, xs_train: np.ndarray, xs_test: np.ndarray, y_train: np.ndarray):
        self.y_train = y_train
        self.n_tr, self.s = xs_train.shape
        self.n_te = xs_test.shape[0]
        self.d = self.s + 1

        # Standardize X_S on train only
        self.xs_mean = xs_train.mean(axis=0)
        xs_var = np.mean((xs_train - self.xs_mean) ** 2, axis=0)
        self.xs_scale = np.where(xs_var == 0.0, 1.0, np.sqrt(xs_var))
        xs_tr_s = (xs_train - self.xs_mean) / self.xs_scale
        xs_te_s = (xs_test - self.xs_mean) / self.xs_scale
        self.xs_tr_s = xs_tr_s
        self.xs_te_s = xs_te_s

        # Build exact PolynomialFeatures(degree=2, include_bias=False) layout
        n_poly = self.d + self.d * (self.d + 1) // 2
        self.X_tr_poly = np.empty((self.n_tr, n_poly), dtype=np.float64)
        self.X_te_poly = np.empty((self.n_te, n_poly), dtype=np.float64)

        # Linear terms: 0..s-1 are X_S, s is target c
        self.X_tr_poly[:, : self.s] = xs_tr_s
        self.X_te_poly[:, : self.s] = xs_te_s
        self.c_lin_idx = self.s

        # Quadratic terms in exact sklearn lexicographical order (i <= j)
        col = self.d
        self.c_cross_indices = []
        for i in range(self.d):
            if i < self.s:
                # Pairs (i, j) for j = i .. s-1
                span = self.s - i
                self.X_tr_poly[:, col : col + span] = xs_tr_s[:, i : i + 1] * xs_tr_s[:, i:]
                self.X_te_poly[:, col : col + span] = xs_te_s[:, i : i + 1] * xs_te_s[:, i:]
                col += span
                # Pair (i, s) = xs_i * c
                self.c_cross_indices.append(col)
                col += 1
            else:
                # Pair (s, s) = c^2
                self.c_sq_idx = col
                col += 1
        assert col == n_poly
        self.c_cross_indices = np.asarray(self.c_cross_indices, dtype=int)

    def _update_target(self, c_train: np.ndarray, c_test: np.ndarray) -> None:
        c_mean = float(np.mean(c_train))
        c_var = float(np.mean((c_train - c_mean) ** 2))
        c_scale = 1.0 if c_var == 0.0 else float(np.sqrt(c_var))
        c_tr_s = (c_train - c_mean) / c_scale
        c_te_s = (c_test - c_mean) / c_scale

        self.X_tr_poly[:, self.c_lin_idx] = c_tr_s
        self.X_te_poly[:, self.c_lin_idx] = c_te_s
        self.X_tr_poly[:, self.c_cross_indices] = self.xs_tr_s * c_tr_s[:, None]
        self.X_te_poly[:, self.c_cross_indices] = self.xs_te_s * c_te_s[:, None]
        self.X_tr_poly[:, self.c_sq_idx] = c_tr_s ** 2
        self.X_te_poly[:, self.c_sq_idx] = c_te_s ** 2

    def fit_predict_test(self, c_train: np.ndarray, c_test: np.ndarray, C: float = 0.1) -> tuple[np.ndarray, bool]:
        if self.y_train.min() == self.y_train.max():
            val = float(self.y_train[0])
            return np.full(self.n_te, val, dtype=np.float64), True
        self._update_target(c_train, c_test)
        model = LogisticRegression(
            C=C,
            l1_ratio=1.0,
            solver="liblinear",
            max_iter=2000,
            tol=1e-6,
            random_state=0,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(self.X_tr_poly, self.y_train)
        ok = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        return model.predict_proba(self.X_te_poly)[:, 1], ok

    def fit_and_callable(self, c_train: np.ndarray, c_test: np.ndarray, C: float = 0.1):
        """Fit on (xs_train, c_train) and return a fast predictor accepting replacement c_test arrays."""
        if self.y_train.min() == self.y_train.max():
            val = float(self.y_train[0])
            return (lambda c_te: np.full(len(c_te), val, dtype=np.float64)), True
        self._update_target(c_train, c_test)
        model = LogisticRegression(
            C=C,
            l1_ratio=1.0,
            solver="liblinear",
            max_iter=2000,
            tol=1e-6,
            random_state=0,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(self.X_tr_poly, self.y_train)
        ok = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        c_mean = float(np.mean(c_train))
        c_var = float(np.mean((c_train - c_mean) ** 2))
        c_scale = 1.0 if c_var == 0.0 else float(np.sqrt(c_var))

        def predict_with_c(c_te: np.ndarray) -> np.ndarray:
            c_te_s = (c_te - c_mean) / c_scale
            self.X_te_poly[:, self.c_lin_idx] = c_te_s
            self.X_te_poly[:, self.c_cross_indices] = self.xs_te_s * c_te_s[:, None]
            self.X_te_poly[:, self.c_sq_idx] = c_te_s ** 2
            return model.predict_proba(self.X_te_poly)[:, 1]

        return predict_with_c, ok


def fit_reference(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, C: float = 0.1) -> np.ndarray:
    scaler = StandardScaler().fit(x_train)
    expand = PolynomialFeatures(degree=2, include_bias=False)
    model = LogisticRegression(C=C, l1_ratio=1.0, solver="liblinear", max_iter=2000, tol=1e-6, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(expand.fit_transform(scaler.transform(x_train)), y_train)
    return model.predict_proba(expand.transform(scaler.transform(x_test)))[:, 1]


def run_check() -> None:
    rng = np.random.default_rng(12345)
    max_mat_diff = 0.0
    max_pred_diff = 0.0
    for trial in range(10):
        n_tr, n_te, s = 256, 256, 25
        xs_tr = rng.standard_normal((n_tr, s))
        xs_te = rng.standard_normal((n_te, s))
        # Include a constant column on trial 5 to test zero-variance guard
        if trial == 5:
            xs_tr[:, 3] = 7.0
            xs_te[:, 3] = 7.0
        y_tr = rng.integers(0, 2, n_tr)
        cache = PairwiseContextCache(xs_tr, xs_te, y_tr)
        for draw in range(5):
            c_tr = np.full(n_tr, 1.0) if (trial == 5 and draw == 0) else rng.standard_normal(n_tr)
            c_te = np.full(n_te, 1.0) if (trial == 5 and draw == 0) else rng.standard_normal(n_te)
            x_tr = np.column_stack((xs_tr, c_tr))
            x_te = np.column_stack((xs_te, c_te))

            scaler = StandardScaler().fit(x_tr)
            expand = PolynomialFeatures(degree=2, include_bias=False)
            ref_tr = expand.fit_transform(scaler.transform(x_tr))
            ref_te = expand.transform(scaler.transform(x_te))
            cache._update_target(c_tr, c_te)
            max_mat_diff = max(max_mat_diff, float(np.max(np.abs(cache.X_tr_poly - ref_tr))))
            max_mat_diff = max(max_mat_diff, float(np.max(np.abs(cache.X_te_poly - ref_te))))

            pred_fast, _ = cache.fit_predict_test(c_tr, c_te)
            pred_ref = fit_reference(x_tr, y_tr, x_te)
            max_pred_diff = max(max_pred_diff, float(np.max(np.abs(pred_fast - pred_ref))))

    # Also test binary target
    c_tr = rng.integers(0, 2, 256).astype(float)
    c_te = rng.integers(0, 2, 256).astype(float)
    xs_tr = rng.standard_normal((256, 24))
    xs_te = rng.standard_normal((256, 24))
    y_tr = rng.integers(0, 2, 256)
    cache = PairwiseContextCache(xs_tr, xs_te, y_tr)
    pred_fast, _ = cache.fit_predict_test(c_tr, c_te)
    pred_ref = fit_reference(np.column_stack((xs_tr, c_tr)), y_tr, np.column_stack((xs_te, c_te)))
    max_pred_diff = max(max_pred_diff, float(np.max(np.abs(pred_fast - pred_ref))))

    print(f"max_mat_diff={max_mat_diff:.3e}, max_pred_diff={max_pred_diff:.3e}")
    assert max_mat_diff < 1e-12
    assert max_pred_diff < 1e-12
    print("CHECK PASSED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        run_check()
