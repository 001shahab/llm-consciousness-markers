import numpy as np
from lcm.stats import holm, paired_permutation, tost_paired, bootstrap_ci


def test_holm():
    adj = holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_permutation_and_tost():
    rng = np.random.default_rng(0)
    a = rng.normal(1, 1, 50); b = rng.normal(0, 1, 50)
    assert paired_permutation(a, b)[1] < 0.01
    x = rng.normal(0, 0.1, 200)
    assert tost_paired(x, np.zeros(200), sesoi=0.1)["equivalent"]
    m, lo, hi = bootstrap_ci(rng.normal(0, 1, 100), n_boot=2000)
    assert lo < m < hi
