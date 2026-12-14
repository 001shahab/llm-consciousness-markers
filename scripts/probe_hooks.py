"""Phase 1: confirm residual-stream read/write access for a HF model on MPS. Writes JSON to results/<run>/."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lcm.config import load_env, ROOT
from lcm.hooks import probe_hook_access, find_decoder_layers

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--dtype", default="bfloat16")
ap.add_argument("--out", required=True)
a = ap.parse_args()
load_env()
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
t0 = time.time()
cfg = AutoConfig.from_pretrained(a.model)
tok = AutoTokenizer.from_pretrained(a.model)
dtype = getattr(torch, a.dtype)
try:
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype)
    loader = "AutoModelForCausalLM"
except Exception as e:  # multimodal checkpoints
    from transformers import AutoModelForImageTextToText
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=dtype)
    loader = f"AutoModelForImageTextToText (CausalLM failed: {type(e).__name__})"
model.to("mps").eval()
load_s = time.time() - t0
res = {"model": a.model, "loader": loader, "class": type(model).__name__, "dtype": a.dtype, "device": "mps",
       "load_seconds": round(load_s, 1), "n_params_b": round(sum(p.numel() for p in model.parameters()) / 1e9, 3),
       "torch": torch.__version__}
import transformers; res["transformers"] = transformers.__version__
name, layers = find_decoder_layers(model)
# check raw layer output shape via a one-off hook
shapes = {}
def hk(_m, _i, out):
    h = out[0] if isinstance(out, tuple) else out
    shapes["layer_out"] = list(h.shape); shapes["tuple"] = isinstance(out, tuple)
hh = layers[0].register_forward_hook(hk)
ids = tok("A quiet morning in the garden.", return_tensors="pt").input_ids.to("mps")
with torch.no_grad():
    model(input_ids=ids, use_cache=False)
hh.remove()
res["layer_output_shape"] = shapes
t1 = time.time()
res.update(probe_hook_access(model, tok))
res["probe_seconds"] = round(time.time() - t1, 2)
if torch.backends.mps.is_available():
    res["mps_allocated_gb"] = round(torch.mps.current_allocated_memory() / 1e9, 2)
out = ROOT / a.out
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
