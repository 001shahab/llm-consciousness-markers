"""M1: activation-PCI (perturbational complexity analog for network activations).

Operational definition (PROTOCOL.md, M1):
  1. Baseline forward pass -> states H0[layer, t, d]. Perturbed pass with a pulse added to the residual
     stream at (layer L, position p) -> H1. Sham pass: same hook, zero amplitude.
  2. Each state vector is RMS-normalised (removes depth-wise norm growth), then projected onto K fixed
     random orthonormal channels per layer ("electrodes").
  3. Response D = proj(H1n) - proj(H0n) on layers > L and positions >= p.
  4. Each channel is z-scored by its baseline SD across positions (excluding position 0 / attention sink):
     Z = D / sigma_c. Significance: |Z| > tau (primary tau = 3).
  5. B[source=(layer,channel), time=position] = |Z| > tau; PCI = normalised LZ76 of B (lz.pci_from_binary).
Also returned: fraction of significant entries (p_sig) and response energy (mean Z^2), so that PCI can be
checked against "amount of response" (norm controls).
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
from .lz import pci_from_binary


@dataclass
class PCIResult:
    pci: float
    p_sig: float
    energy: float
    n_sources: int
    n_time: int

    def as_dict(self):
        return asdict(self)


def random_channels(d: int, k: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((d, k)))
    return q[:, :k]


def rms_normalize(H: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return H / (np.sqrt((H ** 2).mean(axis=-1, keepdims=True)) + eps)


def response_z(H0: np.ndarray, H1: np.ndarray, *, t0: int, Q: np.ndarray | None,
               normalize: bool = True, baseline_from: int = 1, sigma_floor: float = 1e-6) -> np.ndarray:
    """H0, H1: [S(layers or units), T, d] (d may be 1 for toy units). Returns Z: [S*K, T - t0]."""
    H0 = np.asarray(H0, dtype=np.float64)
    H1 = np.asarray(H1, dtype=np.float64)
    if H0.ndim == 2:
        H0 = H0[..., None]
        H1 = H1[..., None]
    if normalize and H0.shape[-1] > 1:
        H0 = rms_normalize(H0)
        H1 = rms_normalize(H1)
    if Q is not None:
        P0 = H0 @ Q
        P1 = H1 @ Q
    else:
        P0, P1 = H0, H1
    S, T, K = P0.shape
    sig = P0[:, baseline_from:, :].std(axis=1)  # [S, K]
    sig = np.maximum(sig, sigma_floor)
    D = (P1 - P0)[:, t0:, :] / sig[:, None, :]
    # -> sources x time
    return D.transpose(0, 2, 1).reshape(S * K, T - t0)


MIN_P_SIG = 0.01  # pre-registered: below this fraction of significant entries the response is "absent"; PCI := 0


def pci_from_z(Z: np.ndarray, tau: float = 3.0, min_p_sig: float = MIN_P_SIG) -> PCIResult:
    B = np.abs(Z) > tau
    p = float(B.mean())
    pci = float(pci_from_binary(B)) if p >= min_p_sig else 0.0
    return PCIResult(pci=pci, p_sig=p, energy=float((Z ** 2).mean()),
                     n_sources=int(Z.shape[0]), n_time=int(Z.shape[1]))


def activation_pci(H0, H1, *, t0: int, Q=None, tau: float = 3.0, normalize: bool = True,
                   baseline_from: int = 1, min_p_sig: float = MIN_P_SIG) -> PCIResult:
    return pci_from_z(response_z(H0, H1, t0=t0, Q=Q, normalize=normalize, baseline_from=baseline_from), tau, min_p_sig)


# ---- norm-matched surrogates (validation controls) ----
def rank1_surrogate(Z: np.ndarray) -> np.ndarray:
    """Same Frobenius norm, but every source follows one shared time course (stereotyped response)."""
    u, s, vt = np.linalg.svd(Z, full_matrices=False)
    R = s[0] * np.outer(u[:, 0], vt[0])
    n = np.linalg.norm(R)
    return R * (np.linalg.norm(Z) / n) if n > 0 else R


def local_surrogate(Z: np.ndarray, keep_frac: float = 0.05, seed: int = 0) -> np.ndarray:
    """Same Frobenius norm concentrated in a small set of sources (local response)."""
    rng = np.random.default_rng(seed)
    S = Z.shape[0]
    k = max(1, int(round(keep_frac * S)))
    idx = rng.choice(S, size=k, replace=False)
    R = np.zeros_like(Z)
    R[idx] = Z[idx]
    n = np.linalg.norm(R)
    return R * (np.linalg.norm(Z) / n) if n > 0 else R
