import numpy as np
from lcm.toy import bistable_unit, linear_unit
from lcm.metrics.ignition import fit_ignition_curve, bimodality_coefficient, persistence, logistic4


def test_logistic_recovery():
    s = np.linspace(0, 1, 41)
    r = logistic4(s, 0.0, 1.0, 30.0, 0.5) + np.random.default_rng(0).normal(0, 0.01, s.size)
    f = fit_ignition_curve(s, r)
    assert abs(f["s0"] - 0.5) < 0.05 and f["beta"] > 15 and f["delta_bic"] > 10


def test_linear_is_not_ignition():
    s = np.linspace(0, 1, 41)
    r = 2 * s + np.random.default_rng(0).normal(0, 0.05, s.size)
    f = fit_ignition_curve(s, r)
    assert f["beta_norm"] < 3 or f["delta_bic"] < 10


def test_bistable_vs_linear_signatures():
    s_grid = np.linspace(0, 1.5, 31)
    rb = [np.mean([bistable_unit(s, seed=k)[10:20].mean() for k in range(20)]) for s in s_grid]
    rl = [np.mean([linear_unit(s, seed=k)[10:20].mean() for k in range(20)]) for s in s_grid]
    fb, fl = fit_ignition_curve(s_grid, rb), fit_ignition_curve(s_grid, rl)
    assert fb["beta_norm"] > fl["beta_norm"]
    pb = persistence(bistable_unit(1.5, seed=0), 10, 20, post_len=15)["persistence"]
    pl = persistence(linear_unit(1.5, seed=0), 10, 20, post_len=15)["persistence"]
    assert pb > 0.8 and pl < 0.3


def test_bimodality_coefficient():
    rng = np.random.default_rng(0)
    bim = np.concatenate([rng.normal(-1, 0.2, 200), rng.normal(1, 0.2, 200)])
    uni = rng.normal(0, 1, 400)
    assert bimodality_coefficient(bim) > 5 / 9 > bimodality_coefficient(uni)
