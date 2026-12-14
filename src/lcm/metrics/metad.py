"""M4: type-2 signal detection: meta-d' by maximum likelihood (Maniscalco & Lau, 2012).

Input format (as in the reference implementation): nR_S1, nR_S2 are length-2K count vectors of responses to
stimulus S1 and S2, ordered from "S1, highest confidence" ... "S1, lowest", "S2, lowest" ... "S2, highest".
meta-d' is fitted with the type-1 criterion held at the same relative position (meta_c = c1 * meta_d / d1).
M-ratio = meta-d' / d' (1 = metacognitively ideal under SDT, < 1 = confidence carries less information).
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


def type1_sdt(nR_S1, nR_S2, pad: bool = True):
    nR_S1 = np.asarray(nR_S1, float)
    nR_S2 = np.asarray(nR_S2, float)
    K = nR_S1.size // 2
    if pad:
        nR_S1 = nR_S1 + 1.0 / (2 * K)
        nR_S2 = nR_S2 + 1.0 / (2 * K)
    hr = nR_S2[K:].sum() / nR_S2.sum()
    far = nR_S1[K:].sum() / nR_S1.sum()
    d1 = norm.ppf(hr) - norm.ppf(far)
    c1 = -0.5 * (norm.ppf(hr) + norm.ppf(far))
    return float(d1), float(c1), nR_S1, nR_S2


def fit_meta_d_mle(nR_S1, nR_S2, pad: bool = True, n_starts: int = 6, seed: int = 0) -> dict:
    d1, c1, a1, a2 = type1_sdt(nR_S1, nR_S2, pad)
    K = a1.size // 2
    ratio = c1 / d1 if abs(d1) > 1e-6 else 0.0

    def unpack(theta):
        md = theta[0]
        mc = ratio * md
        lo = mc - np.cumsum(np.exp(theta[1:K]))[::-1]      # K-1 criteria below mc, ascending
        hi = mc + np.cumsum(np.exp(theta[K:2 * K - 1]))     # K-1 criteria above mc, ascending
        return md, mc, lo, hi

    def nll(theta):
        md, mc, lo, hi = unpack(theta)
        edges_s1 = np.concatenate([[-np.inf], lo, [mc]])    # bins for "S1" responses: high conf first
        edges_s2 = np.concatenate([[mc], hi, [np.inf]])     # bins for "S2" responses: low conf first
        ll = 0.0
        for mu, counts in ((-md / 2, a1), (md / 2, a2)):
            p_s1 = norm.cdf(edges_s1[1:] - mu) - norm.cdf(edges_s1[:-1] - mu)
            p_s1 = p_s1 / max(norm.cdf(mc - mu), 1e-300)
            p_s2 = norm.cdf(edges_s2[1:] - mu) - norm.cdf(edges_s2[:-1] - mu)
            p_s2 = p_s2 / max(1 - norm.cdf(mc - mu), 1e-300)
            p = np.concatenate([p_s1, p_s2])
            ll += float(np.sum(counts * np.log(np.clip(p, 1e-300, None))))
        return -ll

    rng = np.random.default_rng(seed)
    best = None
    for i in range(n_starts):
        th0 = np.concatenate([[d1 if i == 0 else d1 * rng.uniform(0.2, 1.5)], np.log(np.full(2 * K - 2, 0.5) * (1 if i == 0 else rng.uniform(0.5, 2)))])
        res = minimize(nll, th0, method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-6, "fatol": 1e-8})
        res = minimize(nll, res.x, method="L-BFGS-B")
        if best is None or res.fun < best.fun:
            best = res
    md, mc, lo, hi = unpack(best.x)
    return {"d_prime": d1, "c": c1, "meta_d": float(md), "m_ratio": float(md / d1) if abs(d1) > 1e-6 else float("nan"),
            "nll": float(best.fun), "t2_lo": lo.tolist(), "t2_hi": hi.tolist()}


def simulate_counts(d: float, n_per_stim: int, conf_noise: float = 0.0, K: int = 4, c: float = 0.0,
                    cuts=(0.5, 1.0, 1.5), seed: int = 0):
    """Simulate 2AFC trials. Type-1 decision from evidence x; confidence from y = x + N(0, conf_noise).
    conf_noise = 0 gives an SDT-ideal observer (expected M-ratio ~ 1); larger noise lowers meta-d'."""
    rng = np.random.default_rng(seed)
    out = []
    for mu in (-d / 2, d / 2):
        x = rng.normal(mu, 1, n_per_stim)
        y = x + rng.normal(0, conf_noise, n_per_stim) if conf_noise > 0 else x
        resp_s2 = x > c
        dist = np.where(resp_s2, y - c, c - y)            # evidence for the chosen response
        conf = np.digitize(dist, cuts) + 1                  # 1..K
        counts = np.zeros(2 * K)
        for r2, cf in zip(resp_s2, conf):
            idx = (K + cf - 1) if r2 else (K - cf)
            counts[idx] += 1
        out.append(counts)
    return out[0], out[1]
