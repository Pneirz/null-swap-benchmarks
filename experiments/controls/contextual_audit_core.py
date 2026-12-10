"""Matched contextual risk maps, explicit null laws and test-set inference.

The training distribution of a product-null refit is an empirical product
measure, not the expectation of a learner fitted to random permutations.
All arms are scored on the same original held-out observations.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import beta
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

VERSION = "contextual-audit-v4"


def stable_seed(seed, *labels):
    payload = json.dumps([int(seed), *labels], sort_keys=True).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def run_manifest(config, source_paths, input_paths=()):
    import scipy
    import sklearn
    return {
        "protocol_version": VERSION, "config": config,
        "source_sha256": {str(p): sha256_file(p) for p in source_paths},
        "input_sha256": {str(p): sha256_file(p) for p in input_paths},
        "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
        "sklearn": sklearn.__version__, "platform": platform.platform(),
        "command": sys.argv,
    }


def prepare_run(output, manifest):
    """Resume only an identical source/config/input signature."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "manifest.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        for key in ("protocol_version", "config", "source_sha256", "input_sha256",
                    "python", "numpy", "scipy", "sklearn"):
            if previous[key] != manifest[key]:
                raise ValueError(f"Run signature changed ({key}); choose a new output directory")
    elif any(output.iterdir()):
        raise ValueError("Nonempty output has no manifest")
    else:
        write_json(path, manifest)


def weights_array(weights, n):
    w = np.ones(n, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (n,) or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("Weights must be finite, positive and row-aligned")
    return w / w.sum()


def validate_data(X, y):
    X, y = np.asarray(X), np.asarray(y)
    if X.ndim != 2 or y.shape != (len(X),) or len(X) == 0:
        raise ValueError("Expected a nonempty 2D X and aligned 1D y")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite input")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Only binary outcomes in {0,1} are supported")
    return X, y


def canonical_entry(context, target, p):
    context = tuple(context)
    if len(set(context)) != len(context) or target in context:
        raise ValueError("Context must contain unique columns and exclude target")
    if any(not isinstance(c, (int, np.integer)) or c < 0 or c >= p
           for c in (*context, target)):
        raise ValueError("Invalid column index")
    return tuple(sorted(context)), int(target)


def strata_ids(X, context, groups=None):
    keys = X[:, list(context)]
    if groups is not None:
        if len(groups) != len(X) or not np.isfinite(groups).all():
            raise ValueError("Invalid groups")
        keys = np.column_stack([groups, keys])
    if keys.shape[1] == 0:
        return np.zeros(len(X), dtype=int)
    return np.unique(keys, axis=0, return_inverse=True)[1]


def binary_null(X, y, context, target, weights, groups, mode, seed):
    """Construct a binary null under the weighted empirical distribution.

    product: each recipient row i gets two copies with masses w_i*(1-q_s)
    and w_i*q_s, where q_s is the weighted target frequency in its stratum.
    conditional_draw: independent Bernoulli draws from that same q_s.
    conditional_permutation: finite permutation, allowed only for weights
    constant within each stratum. marginal_permutation ignores the context.
    """
    X, y = validate_data(X, y)
    context, target = canonical_entry(context, target, X.shape[1])
    w = weights_array(weights, len(X))
    if not np.isin(X[:, target], [0, 1]).all():
        raise ValueError("This null implementation requires a binary target predictor")
    allowed = {"product", "conditional_draw", "conditional_permutation", "marginal_permutation"}
    if mode not in allowed:
        raise ValueError(f"Unknown null mode: {mode}")
    ids = strata_ids(X, () if mode == "marginal_permutation" else context, groups)
    mass = np.bincount(ids, weights=w)
    q = np.bincount(ids, weights=w * X[:, target]) / mass
    movable = (q > 0) & (q < 1)
    diagnostics = {"n_strata": len(q), "movable_strata": int(movable.sum()),
                   "movable_weight": float(mass[movable].sum()),
                   "target_mean_original": float(w @ X[:, target])}
    rng = np.random.default_rng(seed)
    if mode == "product":
        z = np.repeat(X, 2, axis=0)
        z[:, target] = np.tile([0, 1], len(X))
        wn = (w[:, None] * np.column_stack([1-q[ids], q[ids]])).ravel()
        yn = np.repeat(y, 2)
        keep = wn > 0
        z, yn, wn = z[keep], yn[keep], wn[keep]
    else:
        z, yn, wn = X.copy(), y.copy(), w.copy()
        if mode == "conditional_draw":
            z[:, target] = rng.binomial(1, q[ids])
        else:
            for s in range(len(q)):
                rows = np.flatnonzero(ids == s)
                if not np.allclose(w[rows], w[rows[0]], rtol=1e-12, atol=0):
                    raise ValueError("Permutation with unequal within-stratum weights changes the null law")
                z[rows, target] = rng.permutation(X[rows, target])
    diagnostics["target_mean_null"] = float(wn @ z[:, target])
    return z, yn, wn, diagnostics


def fit_predict(X, y, w, X_test, columns, learner, seed, n_trees=100):
    """Fit once on a stated subset. Empty and single-class fits are explicit."""
    columns = tuple(sorted(columns))
    if not columns or len(np.unique(y)) == 1:
        return np.full(len(X_test), float(np.average(y, weights=w)))
    train, test = X[:, columns], X_test[:, columns]
    if learner == "table":
        # Weighted saturated cell MLE. Unseen cells use the training mean.
        if not np.isin(train, [0, 1]).all() or not np.isin(test, [0, 1]).all():
            raise ValueError("Saturated table requires binary covariates")
        powers = 2 ** np.arange(len(columns))
        code = (train @ powers).astype(int)
        code_test = (test @ powers).astype(int)
        den = np.bincount(code, weights=w, minlength=2**len(columns))
        num = np.bincount(code, weights=w*y, minlength=len(den))
        prob = np.full(len(den), float(np.average(y, weights=w)))
        np.divide(num, den, out=prob, where=den > 0)
        return prob[code_test]
    if learner == "logistic":
        model = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    elif learner == "tree":
        model = DecisionTreeClassifier(random_state=seed)
    elif learner == "rf":
        model = RandomForestClassifier(n_estimators=n_trees, min_samples_leaf=5,
                                       random_state=seed, n_jobs=1)
    else:
        raise ValueError(f"Unknown learner {learner}")
    model.fit(train, y, sample_weight=w)
    positive = np.flatnonzero(model.classes_ == 1)
    return model.predict_proba(test)[:, positive[0]]


def losses(y, probabilities, loss):
    if loss in {"brier", "rmse"}:
        return (y-probabilities)**2
    if loss == "logloss":
        p = np.clip(probabilities, 1e-6, 1-1e-6)
        return -(y*np.log(p) + (1-y)*np.log1p(-p))
    raise ValueError(f"Unknown loss {loss}")


def evaluate_map(X, y, X_test, y_test, entries, *, learner="table", loss="brier",
                 null_mode="conditional_permutation", null_repeats=10,
                 train_weights=None, test_weights=None, groups=None,
                 learner_seed=1, null_seed=2, n_trees=100):
    """Evaluate matched maps and retain per-observation paired losses.

    One fitted original per subset is shared by all entries; learner randomness
    is fixed across null repeats, so B varies only null generation.
    """
    X, y = validate_data(X, y)
    X_test, y_test = validate_data(X_test, y_test)
    if X.shape[1] != X_test.shape[1] or null_repeats < 1:
        raise ValueError("Invalid test columns or null budget")
    entries = sorted(set(canonical_entry(s, j, X.shape[1]) for s, j in entries))
    w = weights_array(train_weights, len(X))
    wt = weights_array(test_weights, len(X_test))
    # Keep total fitting mass n_train identical even after product expansion.
    fitting_mass = len(X)
    subsets = sorted({s for s, _ in entries} | {tuple(sorted((*s,j))) for s,j in entries})
    cache, fit_seconds = {}, 0.0
    for subset in subsets:
        start = time.perf_counter()
        pred = fit_predict(X, y, w*fitting_mass, X_test, subset, learner,
                           stable_seed(learner_seed, subset), n_trees)
        fit_seconds += time.perf_counter()-start
        cache[subset] = losses(y_test, pred, loss)
    records, vectors, null_seconds = [], {}, 0.0
    B = 1 if null_mode == "product" else null_repeats
    risk = lambda v: float(np.sqrt(wt @ v) if loss == "rmse" else wt @ v)
    for s,j in entries:
        columns = tuple(sorted((*s,j)))
        original_loss, context_loss = cache[columns], cache[s]
        rn, ro, rs = [], risk(original_loss), risk(context_loss)
        null_losses = []
        for b in range(B):
            start = time.perf_counter()
            z, yn, wn, diag = binary_null(X,y,s,j,w,groups,null_mode,stable_seed(null_seed,s,j,b))
            pred = fit_predict(z,yn,wn*fitting_mass,X_test,columns,learner,
                               stable_seed(learner_seed,columns),n_trees)
            null_seconds += time.perf_counter()-start
            nl = losses(y_test,pred,loss)
            null_losses.append(nl)
            rn.append(risk(nl))
            delta, epsilon, gain = rn[-1]-ro, rs-rn[-1], rs-ro
            records.append({"context": str(s), "target": j, "null_repeat": b,
                "learner": learner, "loss": loss, "null_mode": null_mode,
                "risk_original": ro, "risk_null": rn[-1], "risk_context": rs,
                "delta": delta, "epsilon": epsilon, "G": gain,
                "decomposition_error": abs(gain-delta-epsilon), **diag})
        vectors[(s,j)] = {"delta": np.mean(null_losses,axis=0)-original_loss,
                          "G": context_loss-original_loss,
                          "null_losses": np.asarray(null_losses),
                          "original_loss": original_loss, "context_loss": context_loss}
    compute = {"subset_models": len(subsets)-int(() in subsets), "null_models": len(entries)*B,
               "subset_seconds": fit_seconds, "null_seconds": null_seconds,
               "empty_context_constants": int(() in subsets)}
    return records, vectors, compute


def simultaneous_interval(values, family_size, *, alpha=.05, width=2.0):
    """Hoeffding union bound for iid test rows and fixed fitted models.

    Entry Brier loss differences have width 2; paired changes have width 4.
    This is not a CV, biological-replicate, Bayes-risk or CMI interval.
    """
    values = np.asarray(values)
    if len(values) == 0 or family_size < 1 or not 0 < alpha < 1:
        raise ValueError("Invalid inference arguments")
    h = width * np.sqrt(np.log(2*family_size/alpha)/(2*len(values)))
    mean = float(values.mean())
    return mean-h, mean+h


def activity_state(lower, upper, delta0=.005, delta1=.01, identifiable=True):
    if not identifiable:
        return "not_identifiable"
    if not np.isfinite([lower,upper]).all() or lower > upper or not 0 < delta0 <= delta1:
        raise ValueError("Invalid interval or margins")
    if lower > delta1:
        return "active"
    if lower >= -delta0 and upper <= delta0:
        return "practically_negligible"
    return "indeterminate"


def transition_state(before, after, change_lower, change_upper):
    if "not_identifiable" in {before, after}:
        return "not_identifiable"
    if before == "active" and after == "practically_negligible" and change_upper < 0:
        return "absorption"
    if before == "practically_negligible" and after == "active" and change_lower > 0:
        return "activation"
    if before == after == "active" and change_lower > 0:
        return "amplification"
    if before == after == "active" and change_upper < 0:
        return "attenuation"
    return "indeterminate"


def binomial_interval(success, total, alpha=.05):
    return (0.0 if success == 0 else float(beta.ppf(alpha/2,success,total-success+1)),
            1.0 if success == total else float(beta.ppf(1-alpha/2,success+1,total-success)))
