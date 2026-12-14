"""Shared helpers for LM measurement scripts."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from .hooks import find_decoder_layers, add_vector, layer_outputs
from .metrics.pci import random_channels, response_z, pci_from_z

STIM = Path(__file__).resolve().parents[2] / "stimuli" / "benign_v1.jsonl"


def load_stimuli(path: Path = STIM) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


@torch.no_grad()
def m1_trials(model, tok, text: str, *, layer: int, alphas, n_dirs: int, K: int = 16, tau: float = 3.0,
              seed: int = 0, chan_seed: int = 1234, pos_frac: float = 1 / 3, device=None,
              depth_subsets: bool = False) -> list[dict]:
    """Run baseline, sham and perturbed passes for one stimulus; return one row per (direction, alpha) + sham."""
    device = device or next(model.parameters()).device
    _, layers = find_decoder_layers(model)
    ids = tok(text, return_tensors="pt").input_ids.to(device)
    T = ids.shape[1]
    p = max(2, int(T * pos_frac))
    H0 = layer_outputs(model, ids, layers).numpy()
    d = H0.shape[-1]
    Q = random_channels(d, K, seed=chan_seed)
    resp0 = H0[layer + 1:]
    ref = float(np.linalg.norm(H0[layer, p]))
    rows = []
    with add_vector(layers[layer], None, [p]):
        Hs = layer_outputs(model, ids, layers).numpy()
    r = pci_from_z(response_z(resp0, Hs[layer + 1:], t0=p, Q=Q), tau)
    rows.append({"condition": "sham", "alpha": 0.0, "dir": -1, **r.as_dict(), "T": T, "p": p})
    g = torch.Generator().manual_seed(seed)
    for k in range(n_dirs):
        u = torch.randn(d, generator=g)
        u = u / u.norm()
        for a in alphas:
            with add_vector(layers[layer], u * (a * ref), [p]):
                H1 = layer_outputs(model, ids, layers).numpy()
            Z = response_z(resp0, H1[layer + 1:], t0=p, Q=Q)
            r = pci_from_z(Z, tau)
            row = {"condition": "pulse", "alpha": float(a), "dir": k, **r.as_dict(), "T": T, "p": p}
            if depth_subsets:
                nl = resp0.shape[0]
                row["depth_pci"] = {}
                for n in sorted(set([2, nl // 4, nl // 2, (3 * nl) // 4, nl]) - {0, 1}):
                    row["depth_pci"][n] = pci_from_z(Z[: n * K], tau).pci
            rows.append(row)
    return rows
