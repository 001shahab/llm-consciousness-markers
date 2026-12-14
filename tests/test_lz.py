import numpy as np
from lcm.metrics.lz import lz76, normalized_lz, pci_from_binary


def test_lz76_known_values():
    # Kaspar & Schuster example: 0001101001000101 -> 6 phrases (0|001|10|100|1000|101)
    assert lz76([int(c) for c in "0001101001000101"]) == 6
    assert lz76([0] * 50) == 2
    assert lz76([0, 1] * 25) == 3


def test_random_normalizes_near_one():
    rng = np.random.default_rng(0)
    for p in (0.5, 0.2):
        s = rng.random(20000) < p
        assert 0.85 < normalized_lz(s) < 1.15


def test_size_invariance_of_random_matrices():
    rng = np.random.default_rng(1)
    vals = [pci_from_binary(rng.random((n, 40)) < 0.3) for n in (64, 256, 1024)]
    assert max(vals) - min(vals) < 0.15


def test_constant_and_periodic_are_low():
    assert pci_from_binary(np.zeros((32, 20))) == 0.0
    B = np.zeros((32, 20), dtype=bool); B[:16] = True   # half the sources fully on: stereotyped
    assert pci_from_binary(B) < 0.2
