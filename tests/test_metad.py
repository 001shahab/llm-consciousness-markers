import numpy as np
from lcm.metrics.metad import fit_meta_d_mle, simulate_counts


def test_ideal_observer_m_ratio_near_one():
    s1, s2 = simulate_counts(1.5, 20000, conf_noise=0.0, seed=0)
    f = fit_meta_d_mle(s1, s2)
    assert abs(f["d_prime"] - 1.5) < 0.1
    assert 0.9 < f["m_ratio"] < 1.1


def test_confidence_noise_lowers_meta_d():
    s1, s2 = simulate_counts(1.5, 20000, conf_noise=1.0, seed=1)
    f = fit_meta_d_mle(s1, s2)
    assert f["m_ratio"] < 0.8
