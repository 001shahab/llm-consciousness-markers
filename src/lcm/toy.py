"""Hand-built networks with known ground truth, used to validate M1 and M2."""
from __future__ import annotations
import numpy as np


def recurrent_W(kind: str, n: int = 64, g: float = 0.95, seed: int = 0, n_modules: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "complex":        # random dense coupling: integrated and differentiated
        return g * rng.standard_normal((n, n)) / np.sqrt(n)
    if kind == "local":          # self-coupling only: perturbation stays where it was applied
        return 0.9 * np.eye(n)
    if kind == "stereotyped":    # uniform all-to-all: every unit responds the same way
        return g * np.ones((n, n)) / n
    if kind == "modular":        # disconnected modules with random internal coupling
        W = np.zeros((n, n))
        m = n // n_modules
        for b in range(n_modules):
            sl = slice(b * m, (b + 1) * m)
            W[sl, sl] = g * rng.standard_normal((m, m)) / np.sqrt(m)
        return W
    raise ValueError(kind)


def run_recurrent(W: np.ndarray, T: int = 60, t_pulse: int | None = 10, amp: float = 2.0, pulse_units=None,
                  drive_seed: int = 1, drive_sd: float = 0.02) -> np.ndarray:
    """x_{t+1} = tanh(W x_t + u_t + pulse). Background drive u_t is fixed by drive_seed so baseline and
    perturbed runs differ only by the pulse. Returns states [n_units, T]."""
    n = W.shape[0]
    rng = np.random.default_rng(drive_seed)
    u = drive_sd * rng.standard_normal((T, n))
    x = np.zeros(n)
    out = np.zeros((n, T))
    if pulse_units is None:
        pulse_units = np.arange(min(8, n))
    for t in range(T):
        inp = W @ x + u[t]
        if t_pulse is not None and t == t_pulse:
            inp = inp.copy()
            inp[pulse_units] += amp
        x = np.tanh(inp)
        out[:, t] = x
    return out


def bistable_unit(strength: float, T: int = 40, on: int = 10, off: int = 20, w: float = 2.0,
                  noise: float = 0.15, seed: int = 0) -> np.ndarray:
    """Self-exciting unit r_{t+1} = tanh(w r_t + s * stim_t + noise). Starts in the low state.
    With w > 1 it is bistable: ignition-like (step-like, bimodal near threshold, self-sustaining)."""
    rng = np.random.default_rng(seed)
    r = -0.957
    out = np.zeros(T)
    for t in range(T):
        stim = strength if on <= t < off else 0.0
        r = np.tanh(w * r + stim + noise * rng.standard_normal())
        out[t] = r
    return out


def linear_unit(strength: float, T: int = 40, on: int = 10, off: int = 20, leak: float = 0.5,
                noise: float = 0.15, seed: int = 0) -> np.ndarray:
    """Leaky linear integrator: graded, unimodal, decays after stimulus removal."""
    rng = np.random.default_rng(seed)
    r = 0.0
    out = np.zeros(T)
    for t in range(T):
        stim = strength if on <= t < off else 0.0
        r = leak * r + stim + noise * rng.standard_normal()
        out[t] = r
    return out
