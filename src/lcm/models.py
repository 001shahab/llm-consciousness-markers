"""Model loading and control variants (random-init, within-matrix shuffled)."""
from __future__ import annotations
import copy
import torch


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_causal_lm(model_id: str, dtype=torch.float32, device: str | None = None, revision: str | None = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = device or pick_device()
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype)
    model.to(device).eval()
    return model, tok


def random_init_like(model_id: str, seed: int = 0, dtype=torch.float32, device: str | None = None):
    from transformers import AutoConfig, AutoModelForCausalLM
    torch.manual_seed(seed)
    cfg = AutoConfig.from_pretrained(model_id)
    m = AutoModelForCausalLM.from_config(cfg, dtype=dtype)
    return m.to(device or pick_device()).eval()


@torch.no_grad()
def shuffled_copy(model, seed: int = 0):
    """Permute entries within every weight matrix (ndim >= 2). Keeps each matrix's value distribution (and norm)
    but destroys learned structure. 1-D parameters (norm gains, biases) are kept."""
    m = copy.deepcopy(model)
    g = torch.Generator().manual_seed(seed)
    for p in m.parameters():
        if p.dim() >= 2:
            flat = p.data.flatten().cpu()
            idx = torch.randperm(flat.numel(), generator=g)
            p.data.copy_(flat[idx].view_as(p.data).to(p.device))
    return m.eval()
