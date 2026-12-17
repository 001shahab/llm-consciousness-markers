"""R7 (2026-12-17): the v1.2 fast LZ76 must give exactly the integers / PCI values of the frozen reference."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lcm.metrics import lz_v12  # noqa: E402
from lcm.metrics.lz import lz76, normalized_lz, pci_from_binary  # noqa: E402
from lcm.metrics.pci import pci_from_z  # noqa: E402

EDGES = [[], [0], [1], [0, 0], [1, 1], [0, 1], [1, 0], [0] * 5000, [1] * 5000, [0, 1] * 7000, [1, 0] * 7000,
         [0] * 13999 + [1], [1] + [0] * 13999, [1] * 13999 + [0]]


def _seqs():
    rng = np.random.default_rng(7)
    out = []
    for n in list(range(0, 300)) + [int(x) for x in rng.integers(300, 14001, 30)]:
        out.append((rng.random(n) < rng.random()).astype(np.uint8))
    out += [np.asarray(e, dtype=np.uint8) for e in EDGES]
    return out


def test_backend_is_compiled():
    lz_v12._load()
    if lz_v12.BACKEND != "c-ctypes":
        pytest.skip(f"compiled backend unavailable: {lz_v12.BACKEND}")


def test_lz76_fast_identical_to_reference():
    for s in _seqs():
        assert lz_v12.lz76_fast(s) == lz76(s), (len(s), s[:20])
        assert isinstance(lz_v12.lz76_fast(s), int)


def test_lz76_fast_accepts_lists_and_2d():
    rng = np.random.default_rng(1)
    B = (rng.random((40, 30)) < 0.2).astype(np.uint8)
    assert lz_v12.lz76_fast(B) == lz76(B)
    assert lz_v12.lz76_fast([0, 1, 1, 0, 1] * 100) == lz76([0, 1, 1, 0, 1] * 100)


def test_known_values():
    assert lz_v12.lz76_fast([int(c) for c in "0001101001000101"]) == 6
    assert lz_v12.lz76_fast([0] * 50) == 2
    assert lz_v12.lz76_fast([0, 1] * 25) == 3


def test_pci_identical_on_calibration_shaped_matrices():
    rng = np.random.default_rng(3)
    for _ in range(30):
        B = rng.random((496, int(rng.integers(23, 30)))) < rng.choice([0.012, 0.02, 0.03, 0.1, 0.3])
        Z = np.where(B, 2.0, 0.0) * rng.choice([-1.0, 1.0], B.shape)
        assert lz_v12.pci_from_binary_fast(B) == pci_from_binary(B)
        assert lz_v12.normalized_lz_fast(B.T.ravel()) == normalized_lz(B.T.ravel())
        for tau in (1.5, 2.0, 3.0):
            a, b = pci_from_z(Z, tau), lz_v12.pci_from_z_fast(Z, tau)
            assert a.pci == b.pci and a.p_sig == b.p_sig and a.energy == b.energy


def test_fallback_to_reference(monkeypatch):
    monkeypatch.setattr(lz_v12, "_TRIED", True)
    monkeypatch.setattr(lz_v12, "_LIB", None)
    for s in _seqs()[:60]:
        assert lz_v12.lz76_fast(s) == lz76(s)


def test_v12_code_paths_use_fast_pci():
    for f in ("scripts/pilot_v12.py", "scripts/run_battery_v12.py"):
        src = (ROOT / f).read_text()
        assert "pci_from_z_fast as pci_from_z" in src, f
