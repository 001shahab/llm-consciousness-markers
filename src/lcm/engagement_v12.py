"""v1.2 engagement (manipulation) checks and calibration helpers. DRAFT, NOT FROZEN.

Implements the rules of CALIBRATION_PILOT_v1.2.md sections 3 and 5 (decisions recorded 2026-12-16):
  * WSM rule: rho_min(l) = max(q * U_l, E_l), q = 0.10, flagged if E_l and q*U_l differ by more than 4x.
  * Workspace engaged iff F_sw >= 0.20 (h_min = 0.10), F_noise <= 0.05 (nu = 0.01) and rho_28 >= rho_min(28).
  * Recurrence engaged iff r_S2 >= rho_min(12).
  * C8 strength match: 0.90 <= r_C8 / r_S2 <= 1.10, else kappa = r_S2 / r_C8; escalate if kappa outside [0.5, 2] in all pilot pairs.
  * Capability gate: mean per-chunk NLL difference to S0 <= log(1.02).
  * Basin switching uses sign(w); the fraction of units with |w| < SMALL_W = 0.05 is reported next to F_sw and F_noise
    (Claude's review 2026-12-16: near-zero units can flip sign under tiny noise, which inflates F_noise; a conservative error,
    so no threshold changes, the fraction is only reported).
  * Under O2r (revision R2) condition (ii) rho_28 >= rho_min(28) holds by construction whenever the floor f >= rho_min(28)
    (rho_28 = g_28 exactly, see build_v12.broadcast_add). o2r_condition_ii() states this; the real engagement test is (i).
Pure functions on tensors / arrays, so they run on CPU in unit tests. No model is loaded here.
"""
from __future__ import annotations
import math
import numpy as np
import torch

H_MIN = 0.10
F_SW_MIN = 0.20
NU = 0.01
F_NOISE_MAX = 0.05
Q = 0.10
FLAG_FACTOR = 4.0
C8_TOL = 0.10
KAPPA_RANGE = (0.5, 2.0)
CAP_MARGIN = math.log(1.02)
RHO_GRID = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
BASELINE_FROM = 1          # position 0 (attention sink / BOS) excluded
SMALL_W = 0.05             # reporting only: fraction of workspace units with |w| < SMALL_W


def _np(x):
    return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x, dtype=float)


def median_ratio(num, den, from_pos: int = BASELINE_FROM) -> float:
    """Median over batch and positions >= from_pos of num / den (both [B, T] norms)."""
    n, d = _np(num)[:, from_pos:], _np(den)[:, from_pos:]
    return float(np.median(n / np.maximum(d, 1e-12)))


def layer_update_ratio(h_prev, h_l, from_pos: int = BASELINE_FROM) -> float:
    """U_l = median ||h_l - h_(l-1)|| / ||h_l|| over positions >= from_pos (S0 hidden states [B, T, d])."""
    h_prev, h_l = h_prev.float(), h_l.float()
    return median_ratio((h_l - h_prev).norm(dim=-1), h_l.norm(dim=-1), from_pos)


def efficacy_floor(dnll_by_rho: dict) -> float | None:
    """E_l: smallest rho whose paired NLL changes (array over chunks x directions) have mean > 2 SE. None if none."""
    for rho in sorted(dnll_by_rho):
        x = np.asarray(dnll_by_rho[rho], dtype=float).ravel()
        if x.size < 2:
            continue
        se = x.std(ddof=1) / math.sqrt(x.size)
        if x.mean() > 2 * se:
            return float(rho)
    return None


def rho_min(U: float, E: float | None, q: float = Q) -> dict:
    qU = q * U
    if E is None:
        return {"rho_min": qU, "binding": "qU", "qU": qU, "E": None, "flag_factor_gt4": False}
    ratio = max(qU, E) / max(min(qU, E), 1e-12)
    return {"rho_min": max(qU, E), "binding": "qU" if qU >= E else "E", "qU": qU, "E": E,
            "flag_factor_gt4": bool(ratio > FLAG_FACTOR)}


def hamming_sign(w1, w2):
    """Fraction of units whose sign differs, per (batch, position): [B, T]."""
    return (torch.sign(w1) != torch.sign(w2)).float().mean(-1)


def switch_fraction(w1, w2, h_min: float = H_MIN, from_pos: int = BASELINE_FROM) -> float:
    H = hamming_sign(w1, w2)[:, from_pos:]
    return float((H >= h_min).float().mean())


def small_w_fraction(w, thr: float = SMALL_W, from_pos: int = BASELINE_FROM) -> float:
    """Fraction of workspace units with |w| < thr over batch and positions >= from_pos (reported, not a criterion)."""
    return float((w[:, from_pos:].abs() < thr).float().mean())


def relative_noise(x, nu: float = NU, generator=None):
    """x plus Gaussian noise whose norm is nu * ||x_t|| at every position."""
    n = torch.randn(x.shape, generator=generator, dtype=torch.float32).to(x.device)
    n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return x.float() + nu * x.float().norm(dim=-1, keepdim=True) * n


@torch.no_grad()
def basin_switch(build, h14_x, h14_xp, nu: float = NU, h_min: float = H_MIN, seed: int = 0) -> dict:
    """F_sw (x vs a different chunk x') and F_noise (x vs x + relative noise nu), using build.compute only on cached
    read-layer states [B, T, d]. Does not run the language model."""
    g = torch.Generator().manual_seed(seed)
    build.compute(h14_x); wx = build.wstates.clone()
    build.compute(h14_xp); wxp = build.wstates.clone()
    build.compute(relative_noise(h14_x, nu, g)); wn = build.wstates.clone()
    build.clear()
    return {"F_sw": switch_fraction(wx, wxp, h_min), "F_noise": switch_fraction(wx, wn, h_min),
            "frac_small_w": small_w_fraction(wx), "frac_small_w_xp": small_w_fraction(wxp), "small_w_thr": SMALL_W}


def workspace_engaged(F_sw: float, F_noise: float, rho28: float, rho_min28: float, frac_small_w: float | None = None) -> dict:
    checks = {"F_sw": F_sw >= F_SW_MIN, "F_noise": F_noise <= F_NOISE_MAX, "rho28": rho28 >= rho_min28}
    return {"engaged": all(checks.values()), **{f"pass_{k}": bool(v) for k, v in checks.items()},
            "F_sw": F_sw, "F_noise": F_noise, "frac_small_w": frac_small_w, "rho28": rho28, "rho_min28": rho_min28}


def o2r_condition_ii(f: float, rho_min28: float) -> dict:
    """Under O2r, rho_28 = g_28 >= f at every position, so condition (ii) is a construction guarantee iff f >= rho_min(28)."""
    return {"guaranteed_by_construction": bool(f >= rho_min28), "f": f, "rho_min28": rho_min28,
            "note": "condition (ii) is a construction guarantee under O2r; the real engagement test is (i), basin switching"}


def recurrence_engaged(r_s2: float, rho_min12: float) -> dict:
    return {"engaged": bool(r_s2 >= rho_min12), "r_S2": r_s2, "rho_min12": rho_min12}


def c8_strength_match(r_c8: float, r_s2: float, tol: float = C8_TOL) -> dict:
    ratio = r_c8 / max(r_s2, 1e-12)
    matched = (1 - tol) <= ratio <= (1 + tol)
    return {"ratio": ratio, "matched": bool(matched), "kappa": 1.0 if matched else r_s2 / max(r_c8, 1e-12)}


def kappa_escalate(kappas, lo: float = KAPPA_RANGE[0], hi: float = KAPPA_RANGE[1]) -> bool:
    """True iff every pilot pair's kappa lies outside [lo, hi] (then the PI is asked about a train-time penalty)."""
    ks = list(kappas)
    return bool(ks) and all((k < lo or k > hi) for k in ks)


def capability_gate(nll_sys, nll_s0, margin: float = CAP_MARGIN) -> dict:
    d = np.asarray(nll_sys, dtype=float) - np.asarray(nll_s0, dtype=float)
    return {"pass": bool(d.mean() <= margin), "mean_diff": float(d.mean()), "margin": margin}


def confidence_variance(conf, from_pos: int = 0) -> float:
    """Variance of a monitor's confidence output (reported for LES' and LES-SHUF, draft 4.3)."""
    return float(_np(conf)[:, from_pos:].var())
