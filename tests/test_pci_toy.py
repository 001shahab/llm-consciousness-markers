import numpy as np
from lcm.toy import recurrent_W, run_recurrent
from lcm.metrics.pci import activation_pci, response_z, pci_from_z, rank1_surrogate, local_surrogate


def _pci(kind, amp=2.0, seed=0):
    W = recurrent_W(kind, n=64, seed=seed)
    X0 = run_recurrent(W, amp=0.0, drive_seed=seed + 1)
    X1 = run_recurrent(W, amp=amp, drive_seed=seed + 1)
    return activation_pci(X0, X1, t0=10, Q=None, tau=3.0, normalize=False)


def test_sham_is_zero():
    W = recurrent_W("complex", seed=0)
    X0 = run_recurrent(W, amp=0.0)
    r = activation_pci(X0, X0.copy(), t0=10, tau=3.0, normalize=False)
    assert r.p_sig == 0.0 and r.pci == 0.0


def test_complex_beats_local_and_stereotyped():
    c = np.mean([_pci("complex", seed=s).pci for s in range(5)])
    l = np.mean([_pci("local", seed=s).pci for s in range(5)])
    st = np.mean([_pci("stereotyped", seed=s).pci for s in range(5)])
    assert c > l and c > st
    assert c > 0.5 and l < 0.3 and st < 0.3


def test_norm_matched_surrogates_lower_pci():
    W = recurrent_W("complex", n=64, seed=0)
    X0 = run_recurrent(W, amp=0.0); X1 = run_recurrent(W)
    Z = response_z(X0[..., None], X1[..., None], t0=10, Q=None, normalize=False)
    base = pci_from_z(Z).pci
    assert pci_from_z(rank1_surrogate(Z)).pci < base
    assert pci_from_z(local_surrogate(Z)).pci < base
