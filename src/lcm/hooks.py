"""Residual-stream access for HF decoder-only models with plain PyTorch forward hooks.

Reading uses output_hidden_states=True (hidden_states[i] = output of decoder layer i-1; [0] = embeddings).
Writing (perturbation / injection) uses a forward hook on the decoder layer that adds a vector at chosen
positions of the layer output. Works for tuple or tensor outputs.
"""
from __future__ import annotations
import contextlib
import torch
import torch.nn as nn


def find_decoder_layers(model: nn.Module) -> tuple[str, nn.ModuleList]:
    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and (name.endswith("layers") or name.endswith(".h")):
            low = name.lower()
            if any(x in low for x in ("vision", "audio", "visual", "image")):
                continue
            score = (("language_model" in low) * 1000) + len(mod)
            if best is None or score > best[0]:
                best = (score, name, mod)
    if best is None:
        raise RuntimeError("no decoder layer list found")
    return best[1], best[2]


def _add_to_output(out, vec: torch.Tensor, positions):
    h = out[0] if isinstance(out, tuple) else out
    h = h.clone()
    v = vec.to(device=h.device, dtype=h.dtype)
    if h.dim() == 3 and v.dim() == 2:   # per-batch-element vectors [B, d]
        h[:, positions, :] += v[:, None, :]
    elif h.dim() == 3:          # [B, T, d]
        h[:, positions, :] += v
    elif h.dim() == 4:        # e.g. [streams, B, T, d] (AltUp-style); perturb every stream identically
        h[:, :, positions, :] += v
    else:
        raise RuntimeError(f"unexpected hidden shape {tuple(h.shape)}")
    if isinstance(out, tuple):
        return (h,) + tuple(out[1:])
    return h


@contextlib.contextmanager
def add_vector(layer: nn.Module, vec: torch.Tensor | None, positions):
    """Adds vec at positions of the layer's output during the context. vec=None -> sham (identity hook)."""
    def hook(_m, _inp, out):
        if vec is None:
            return out
        return _add_to_output(out, vec, positions)
    h = layer.register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


@torch.no_grad()
def hidden_states(model, input_ids: torch.Tensor, **kw) -> torch.Tensor:
    """Returns [n_layers + 1, T, d] float32 on CPU for batch element 0."""
    out = model(input_ids=input_ids, output_hidden_states=True, use_cache=False, **kw)
    hs = out.hidden_states
    return torch.stack([h[0].float().cpu() for h in hs])


@torch.no_grad()
def layer_outputs(model, input_ids: torch.Tensor, layers=None, run=None, batch: bool = False, **kw) -> torch.Tensor:
    """Residual stream after each decoder layer, [n_layers, T, d] float32 CPU (batch element 0).
    Captured with our own forward hooks registered *after* any perturbation hook, so the captured output
    includes the perturbation. (HF output_hidden_states may record the pre-hook output in transformers>=5.)"""
    if layers is None:
        _, layers = find_decoder_layers(model)
    store = [None] * len(layers)
    hs = []
    for i, lay in enumerate(layers):
        def hk(_m, _i, out, i=i):
            h = out[0] if isinstance(out, tuple) else out
            if batch:
                store[i] = h.float().cpu()
            else:
                store[i] = h[0].float().cpu() if h.dim() == 3 else h[0, 0].float().cpu()
        hs.append(lay.register_forward_hook(hk))
    try:
        if run is not None:
            run(input_ids, **kw)
        else:
            model(input_ids=input_ids, use_cache=False, **kw)
    finally:
        for h in hs:
            h.remove()
    return torch.stack(store, 1 if batch else 0) if batch else torch.stack(store)


@torch.no_grad()
def probe_hook_access(model, tok, text: str = "The weather in spring is mild and pleasant.") -> dict:
    """Smoke test: hidden states readable, and an injected vector changes downstream states while a sham does not."""
    name, layers = find_decoder_layers(model)
    dev = next(model.parameters()).device
    ids = tok(text, return_tensors="pt").input_ids.to(dev)
    H0 = layer_outputs(model, ids, layers)
    L = len(layers) // 3
    d = H0.shape[-1]
    p = ids.shape[1] // 2
    with add_vector(layers[L], None, [p]):
        Hs = layer_outputs(model, ids, layers)
    vec = torch.randn(d, generator=torch.Generator().manual_seed(0))
    vec = vec / vec.norm() * H0[L, p].norm()
    with add_vector(layers[L], vec, [p]):
        H1 = layer_outputs(model, ids, layers)
    Hh = hidden_states(model, ids)
    return {"layers_path": name, "n_layers": len(layers), "n_hidden_states": int(H0.shape[0]), "d_model": int(d),
            "seq_len": int(ids.shape[1]),
            "sham_max_abs_diff": float((Hs - H0).abs().max()),
            "inject_diff_before_pos": float((H1[:, :p] - H0[:, :p]).abs().max()),
            "inject_diff_at_L_pos_rel": float((H1[L, p] - H0[L, p]).norm() / H0[L, p].norm()),
            "hf_hidden_states_match_hook_capture_max_abs": float((Hh[1:] - H0).abs().max()),
            "inject_diff_last_layer_after_pos": float((H1[-1, p:] - H0[-1, p:]).norm())}
