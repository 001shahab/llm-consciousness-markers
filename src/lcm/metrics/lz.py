"""Lempel-Ziv (LZ76) complexity, as used for the Perturbational Complexity Index.

Kaspar & Schuster (1987) algorithm; normalisation as in Casali et al. (2013):
    PCI = c(L) * log2(L) / (L * H(p)),  H(p) binary source entropy, p = fraction of ones.
For long i.i.d. Bernoulli sequences the normalised value tends to 1.
"""
from __future__ import annotations
import math
import numpy as np


def lz76(seq) -> int:
    """Number of distinct phrases in the LZ76 parsing of a binary sequence."""
    s = np.asarray(seq).astype(np.uint8).ravel().tolist()
    n = len(s)
    if n == 0:
        return 0
    if n == 1:
        return 1
    i, k, l = 0, 1, 1
    c, k_max = 1, 1
    while True:
        if s[i + k - 1] == s[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            if k > k_max:
                k_max = k
            i += 1
            if i == l:
                c += 1
                l += k_max
                if l + 1 > n:
                    break
                i, k, k_max = 0, 1, 1
            else:
                k = 1
    return c


def binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def normalized_lz(seq) -> float:
    s = np.asarray(seq).astype(np.uint8).ravel()
    L = s.size
    if L < 2:
        return 0.0
    h = binary_entropy(float(s.mean()))
    if h == 0.0:
        return 0.0
    return lz76(s) * math.log2(L) / (L * h)


def pci_from_binary(B: np.ndarray) -> float:
    """B: binary matrix [sources, time]. Sources are sorted by their number of significant
    samples (descending), then the matrix is read time-major (all sources at t=0, then t=1, ...),
    following Casali et al. (2013)."""
    B = np.asarray(B).astype(np.uint8)
    if B.ndim != 2 or B.size == 0:
        return 0.0
    order = np.argsort(-B.sum(axis=1), kind="stable")
    return normalized_lz(B[order].T.ravel())
