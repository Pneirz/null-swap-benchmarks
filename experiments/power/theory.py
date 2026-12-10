"""Closed-form power predictions for null-swap and LOCO under Gaussian OLS.

Units: sigma^2 = 1. ``eta`` is the per-dataset noncentrality n*J/sigma^2
(J = b^2 is the Bayes gain of the target under squared loss).

Rank test (package ``p_perm``; identical to permutation-calibrated LOCO):
    power = P( chi2_1(eta) beats the m-th largest of K iid chi2_1 )
Finite-sample version replaces chi2_1 by F(1, n-d) laws.

Mean-contrast t-test across M independent datasets (independent datasets):
    power = 1 - nct.cdf(t_{1-a, M-1}, M-1, sqrt(M) * mu / sqrt(V))
with the local-asymptotic moments derived in POWER_THEORY.md.
"""
from __future__ import annotations

import numpy as np
from scipy import integrate, stats


def kappa_cv(n_folds: int) -> float:
    """Per-column CV optimism of OLS in sigma^2/n units (fixed d)."""
    return (2 * n_folds - 1) / (n_folds - 1)


def power_rank_chi2(eta: float, K: int, m: int = 1) -> float:
    """P(reject) of the K-pseudo-column rank test, fixed-d limit.

    Reject when at most m-1 pseudo statistics reach the real one, i.e.
    p_perm = (1 + #wins)/(K + 1) <= m/(K + 1).
    """

    def integrand(z: float) -> float:
        u = (np.sqrt(eta) + z) ** 2
        p_win = stats.chi2.sf(u, 1)  # P(a pseudo chi2_1 >= u)
        return stats.binom.cdf(m - 1, K, p_win) * stats.norm.pdf(z)

    val, _ = integrate.quad(integrand, -np.inf, np.inf, limit=400)
    return float(val)


def power_rank_F(lam: float, df2: int, K: int, m: int = 1,
                 n_mc: int = 2_000_000, seed: int = 0) -> float:
    """Finite-sample version: real ~ ncF(1, df2, lam), pseudo ~ F(1, df2)."""
    rng = np.random.default_rng(seed)
    u = stats.ncf.rvs(1, df2, lam, size=n_mc, random_state=rng)
    p_win = stats.f.sf(u, 1, df2)
    return float(np.mean(stats.binom.cdf(m - 1, K, p_win)))


def power_ftest(lam: float, df2: int, alpha: float = 0.05) -> float:
    crit = stats.f.ppf(1 - alpha, 1, df2)
    if lam == 0:  # scipy's ncf misbehaves at nc = 0
        return float(stats.f.sf(crit, 1, df2))
    return float(stats.ncf.sf(crit, 1, df2, lam))


def power_ftest_chi2(eta: float, alpha: float = 0.05) -> float:
    return float(stats.ncx2.sf(stats.chi2.ppf(1 - alpha, 1), 1, eta))


def rate_loco_naive_chi2(eta: float, n_folds: int) -> float:
    """P(CV_S > CV_{S+j}) in the fixed-d, many-repeat limit."""
    k = kappa_cv(n_folds)
    if eta == 0:
        return float(stats.chi2.sf(k, 1))
    return float(stats.ncx2.sf(k, 1, eta))


def rate_loco_naive_F(lam: float, n: int, s: int, n_folds: int) -> float:
    """Finite-n version: the CV threshold stays kappa_F (GCV argument in
    POWER_THEORY.md); the partial statistic follows F(1, n-s-1)."""
    k = kappa_cv(n_folds)
    df2 = n - s - 1
    if lam == 0:
        return float(stats.f.sf(k, 1, df2))
    return float(stats.ncf.sf(k, 1, df2, lam))


# ---------------------------------------------------------------------------
# Mean-contrast t-test across M independent datasets (fresh test rows)
# ---------------------------------------------------------------------------

def moments_ns(eta: float, K: int, r: float, c: float = 1.0) -> tuple[float, float]:
    """Local-asymptotic mean and variance of n*Delta_K (sigma^2 = 1).

    r = n_train/n_test (0 for population risk); c = n/(n-d-1) df scale.
    """
    mu = eta * c
    var = (2 * c**2 * (1 + 1 / K) + 4 * eta * c / K
           + 4 * r * (eta + c * (1 + 1 / K)))
    return mu, var


def moments_loco(eta: float, r: float, c: float = 1.0) -> tuple[float, float]:
    """Local-asymptotic mean and variance of n*G (sigma^2 = 1)."""
    mu = eta * c - c  # zero-referenced: the capacity tax is -c
    var = 2 * c**2 + 4 * r * (eta + c)
    return mu, var


def power_t(mu: float, var: float, M: int, alpha: float = 0.05) -> float:
    lam = np.sqrt(M) * mu / np.sqrt(var)
    crit = stats.t.ppf(1 - alpha, M - 1)
    return float(stats.nct.sf(crit, M - 1, lam))


def exact_means(n: int, d: int, J: float) -> tuple[float, float]:
    """Exact E[Delta], E[G] for OLS, Gaussian design, population risk
    (supplement Eq. finite-separation), sigma^2 = 1."""
    e_delta = J * (n - 1) / (n - d - 1)
    e_gain = (n - 1) / (n - d) * (J - 1 / (n - d - 1))
    return e_delta, e_gain
