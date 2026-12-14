"""Statistics used across measures (PROTOCOL.md section 7)."""
from __future__ import annotations
import numpy as np
from scipy import stats


def bootstrap_ci(x, stat=np.mean, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    bs = np.array([stat(x[i]) for i in idx])
    return float(stat(x)), float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def paired_permutation(a, b, n_perm: int = 20000, seed: int = 0, alternative: str = "greater"):
    """Sign-flip permutation test on paired differences a - b. alternative: greater | less | two-sided."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    obs = d.mean()
    signs = rng.choice([-1.0, 1.0], size=(n_perm, d.size))
    null = (signs * d).mean(axis=1)
    if alternative == "greater":
        p = (np.sum(null >= obs) + 1) / (n_perm + 1)
    elif alternative == "less":
        p = (np.sum(null <= obs) + 1) / (n_perm + 1)
    else:
        p = (np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1)
    return float(obs), float(p)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = p.size
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def tost_paired(a, b, sesoi: float, alpha: float = 0.05):
    """Two one-sided t-tests for equivalence of paired means within +/- sesoi (raw units)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n = d.size
    se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return {"mean_diff": float(d.mean()), "p_tost": 0.0 if abs(d.mean()) < sesoi else 1.0, "equivalent": abs(d.mean()) < sesoi}
    t_lo = (d.mean() + sesoi) / se
    t_hi = (d.mean() - sesoi) / se
    p_lo = 1 - stats.t.cdf(t_lo, n - 1)
    p_hi = stats.t.cdf(t_hi, n - 1)
    p = float(max(p_lo, p_hi))
    return {"mean_diff": float(d.mean()), "p_tost": p, "equivalent": p < alpha}


def cohens_dz(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else float("nan")


def mixed_effects(df, formula: str, group: str):
    """Linear mixed model with random intercepts for group (e.g. stimulus item). Returns fitted result."""
    import statsmodels.formula.api as smf
    return smf.mixedlm(formula, df, groups=df[group]).fit(method="lbfgs")
