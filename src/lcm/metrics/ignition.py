"""M2: ignition signatures.

(a) Nonlinearity: fit a 4-parameter logistic r(s) = a + (b - a) / (1 + exp(-beta (s - s0))) to readout vs
    stimulus strength, and a linear model; report beta_norm = beta * (s_max - s_min) / 4 (the slope at s0 in
    units of the full range, relative to a straight line across the range: 1 = linear-like, >>1 = step-like)
    and delta_BIC = BIC_linear - BIC_logistic (> 10 = strong evidence for the sigmoid).
(b) Bimodality at threshold: bimodality coefficient BC = (g^2 + 1) / (k_excess + 3 (n-1)^2/((n-2)(n-3)));
    BC > 5/9 suggests bimodality. Also delta_BIC between 1- and 2-component Gaussian mixtures.
(c) Post-stimulus persistence: after the stimulus window ends, persistence = mean readout over the
    post window / mean readout during the stimulus (both baseline-subtracted); decay constant = steps until
    the baseline-subtracted readout first drops below 1/e of its in-window mean.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import skew, kurtosis


def logistic4(s, a, b, beta, s0):
    return a + (b - a) / (1.0 + np.exp(-np.clip(beta * (s - s0), -60, 60)))


def _bic(rss: float, n: int, k: int) -> float:
    rss = max(rss, 1e-300)
    return n * np.log(rss / n) + k * np.log(n)


def fit_ignition_curve(s, r) -> dict:
    s = np.asarray(s, float)
    r = np.asarray(r, float)
    n = s.size
    rng_s = s.max() - s.min()
    A = np.vstack([s, np.ones_like(s)]).T
    coef, *_ = np.linalg.lstsq(A, r, rcond=None)
    rss_lin = float(((A @ coef - r) ** 2).sum())
    best = None
    lo, hi = float(r.min()), float(r.max())
    for b0 in [1.0, 5.0, 20.0, 80.0]:
        for s0 in np.quantile(s, [0.25, 0.5, 0.75]):
            p0 = [lo, hi, b0 / max(rng_s, 1e-9), s0]
            try:
                p, _ = curve_fit(logistic4, s, r, p0=p0, maxfev=20000,
                                 bounds=([-np.inf, -np.inf, 0.0, s.min() - rng_s], [np.inf, np.inf, 1e4 / max(rng_s, 1e-9), s.max() + rng_s]))
            except Exception:
                continue
            rss = float(((logistic4(s, *p) - r) ** 2).sum())
            if best is None or rss < best[0]:
                best = (rss, p)
    if best is None:
        return {"beta": float("nan"), "beta_norm": float("nan"), "s0": float("nan"), "delta_bic": float("nan"),
                "slope_lin": float(coef[0])}
    rss_sig, p = best
    a, b, beta, s0 = p
    # slope of logistic at s0 = beta (b - a) / 4; linear-across-range slope = (b - a) / rng_s
    beta_norm = float(beta * rng_s / 4.0)
    return {"a": float(a), "b": float(b), "beta": float(beta), "beta_norm": beta_norm, "s0": float(s0),
            "delta_bic": float(_bic(rss_lin, n, 2) - _bic(rss_sig, n, 4)), "slope_lin": float(coef[0])}


def bimodality_coefficient(x) -> float:
    x = np.asarray(x, float)
    n = x.size
    if n < 4 or np.std(x) == 0:
        return float("nan")
    g = skew(x, bias=False)
    k = kurtosis(x, fisher=True, bias=False)
    return float((g ** 2 + 1) / (k + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))))


def gmm_delta_bic(x, n_iter: int = 200, seed: int = 0) -> float:
    """BIC(1 Gaussian) - BIC(2-component Gaussian mixture), 1-D EM. Positive favours 2 components."""
    x = np.asarray(x, float)
    n = x.size
    if n < 6 or np.std(x) == 0:
        return float("nan")
    mu, sd = x.mean(), x.std()
    ll1 = np.sum(-0.5 * np.log(2 * np.pi * sd ** 2) - (x - mu) ** 2 / (2 * sd ** 2))
    bic1 = -2 * ll1 + 2 * np.log(n)
    best = -np.inf
    rng = np.random.default_rng(seed)
    for _ in range(5):
        m = np.sort(rng.choice(x, 2, replace=False))
        if m[0] == m[1]:
            m = np.array([x.min(), x.max()])
        s = np.array([sd, sd]) * 0.5 + 1e-6
        w = np.array([0.5, 0.5])
        for _ in range(n_iter):
            pdf = w / np.sqrt(2 * np.pi * s ** 2) * np.exp(-(x[:, None] - m) ** 2 / (2 * s ** 2))
            tot = pdf.sum(1, keepdims=True) + 1e-300
            g = pdf / tot
            nk = g.sum(0) + 1e-12
            w = nk / n
            m = (g * x[:, None]).sum(0) / nk
            s = np.sqrt((g * (x[:, None] - m) ** 2).sum(0) / nk) + 1e-3 * sd
        pdf = w / np.sqrt(2 * np.pi * s ** 2) * np.exp(-(x[:, None] - m) ** 2 / (2 * s ** 2))
        ll2 = np.sum(np.log(pdf.sum(1) + 1e-300))
        best = max(best, ll2)
    bic2 = -2 * best + 5 * np.log(n)
    return float(bic1 - bic2)


def persistence(readout, stim_on: int, stim_off: int, post_len: int | None = None, baseline=None) -> dict:
    """readout: 1-D time course. Stimulus present on [stim_on, stim_off)."""
    r = np.asarray(readout, float)
    base = float(np.mean(r[:stim_on])) if baseline is None else float(baseline)
    during = float(np.mean(r[stim_on:stim_off]) - base)
    post = r[stim_off: (stim_off + post_len) if post_len else None] - base
    if during == 0 or post.size == 0:
        return {"persistence": float("nan"), "decay_steps": float("nan"), "during": during}
    below = np.where(post < during / np.e)[0]
    decay = float(below[0]) if below.size else float(post.size)
    return {"persistence": float(post.mean() / during), "decay_steps": decay, "during": during}
