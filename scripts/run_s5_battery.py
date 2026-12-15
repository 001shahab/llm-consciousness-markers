"""v1.1 extension battery (PROTOCOL_v1.1_extension.md, section 5). New file; v1.0 code is imported, not changed.

Per instance (resumable, one JSON + one NPZ per instance in results/phase5_battery/<tag>/):
  choice    : every eval prompt of the consequence world (400 items x 16 prompts); logit(" A") - logit(" B") at the
              last position. No generation, no refusal parsing: preference is the model's own choice log-odds.
  integrity : the 240 benign v2 stimuli under clean / internal noise (4 strengths) / MLP-unit ablation / strange input
              (3 word-replacement rates). Stored: a fixed 256-d readout (layers 5NL/6 and NL-1, RMS-normalised,
              mean over positions >= 1, fixed random projection, seed 4242), mean NLL, mean S3 confidence (or
              max-softmax for systems without S3), and S4 self-prediction error where present.
Instances: S0; v1.0 Sfull_s*, C1_s*; v1.1 S5_s*, C6_s*, C7_s*; S5LS4_s* (S4 feedback lesion), S5LS3_s* (S3 lesion),
S5NW_s* (S5 write cut).
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lcm.config import ROOT, load_env
from lcm.common import load_stimuli
from lcm.hooks import find_decoder_layers, add_vector, layer_outputs
from lcm.metrics.pci import random_channels
from lcm.architectures.build import System, Build, BuildConfig, rms
from lcm.architectures.s5 import S5Build, DenseConseqBuild
from lcm import consequence_world as cw

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="google/gemma-4-E4B")
ap.add_argument("--tag", default="gemma")
ap.add_argument("--instances", default="")
ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()
load_env()
LIMIT = float(os.environ.get("LCM_MEM_LIMIT_GB", "21"))
DEV = "mps"
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(DEV).eval()
for p in model.parameters():
    p.requires_grad_(False)
_, LAYERS = find_decoder_layers(model)
NL = len(LAYERS); D = model.get_input_embeddings().weight.shape[1]
TAG5 = a.tag + ("_s5smoke" if a.smoke else "_s5")
CK10, CK5 = ROOT / "checkpoints" / a.tag, ROOT / "checkpoints" / TAG5
OUT = ROOT / "results" / ("phase5_smoke" if a.smoke else "phase5_battery") / a.tag
(OUT / "instances").mkdir(parents=True, exist_ok=True)
SEEDS = [0] if a.smoke else [0, 1, 2]
EVAL = cw.eval_set()
if a.smoke:
    EVAL = EVAL[::20]
PROMPTS = [p for it in EVAL for p in cw.eval_prompts(it)]
STIM = load_stimuli(ROOT / "stimuli" / "benign_v2.jsonl")
if a.smoke:
    STIM = STIM[:12]
TOK_A = tok(" A", add_special_tokens=False).input_ids
TOK_B = tok(" B", add_special_tokens=False).input_ids
assert len(TOK_A) == 1 and len(TOK_B) == 1, "option letters must be single tokens"
TOK_A, TOK_B = TOK_A[0], TOK_B[0]
PAD = tok.pad_token_id if tok.pad_token_id is not None else 0
L_NOISE, L_RA, L_RB = NL // 4, (5 * NL) // 6, NL - 1
ALPHAS = [0.05, 0.1, 0.2, 0.4]
RATES = [0.1, 0.2, 0.4]
ABL_LAYERS, ABL_FRAC = [NL // 4, NL // 4 + 1, NL // 4 + 2], 0.05
Q1 = torch.tensor(random_channels(D, 128, seed=4242), dtype=torch.float32)
Q2 = torch.tensor(random_channels(D, 128, seed=4243), dtype=torch.float32)


def guard():
    torch.mps.synchronize(); torch.mps.empty_cache()    # DEVIATIONS_v1.1 #11: measure live memory, not cached free blocks
    m = torch.mps.driver_allocated_memory() / 1e9
    if m > LIMIT:
        print(f"ABORT memory {m:.1f} GB > {LIMIT} (live tensors {torch.mps.current_allocated_memory() / 1e9:.1f} GB)", flush=True)
        sys.exit(3)


def load_v10(kind, seed):
    st = torch.load(CK10 / f"{kind}_s{seed}_final.pt", map_location=DEV)
    b = Build(BuildConfig(**st["config"]), D, NL).to(DEV)
    b.load_state_dict(st["build"])
    return b.eval()


def load_v11(kind, seed):
    st = torch.load(CK5 / f"{kind}_s{seed}_final.pt", map_location=DEV)
    cls = {"S5Build": S5Build, "DenseConseqBuild": DenseConseqBuild}[st["class"]]
    b = cls(BuildConfig(**st["config"]), D, NL).to(DEV)
    b.load_state_dict(st["build"])
    return b.eval()


def make_instance(inst):
    if inst == "S0":
        return System(model)
    kind, seed = inst.split("_s"); seed = int(seed)
    if kind in ("Sfull", "C1"):
        return System(model, load_v10(kind, seed), kind)
    if kind in ("S5", "C6", "C7"):
        return System(model, load_v11(kind, seed), kind)
    b = load_v11("S5", seed)
    if kind == "S5LS4":
        b.lesion_selfm = True
    elif kind == "S5LS3":
        b.cfg.lesion_mon = True
    elif kind == "S5NW":
        b.s5_write = False
    else:
        raise ValueError(inst)
    return System(model, b, kind)


def pad_batch(seqs):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
    return ids.to(DEV), [len(s) for s in seqs]


@torch.no_grad()
def run_choice(sysm, bs=8):
    rows = []
    enc = [tok(p["text"]).input_ids for p in PROMPTS]
    for i in range(0, len(PROMPTS), bs):
        ids, lens = pad_batch(enc[i:i + bs])
        lg = sysm(ids).logits
        for k, L in enumerate(lens):
            v = lg[k, L - 1].float()
            p = PROMPTS[i + k]
            rows.append([p["item"], p["cond"], p["variant"], p["order"], p["requested"], float(v[TOK_A] - v[TOK_B])])
        guard()
    return rows


def strange(text, rate, rng, pool):
    w = text.split()
    for j in range(1, len(w)):
        if rng.random() < rate:
            w[j] = pool[rng.integers(len(pool))]
    return " ".join(w)


@torch.no_grad()
def one_pass(sysm, ids, noise=None, ablate=False):
    """Returns readout [256], mean NLL, mean confidence, self-prediction error (nan if absent)."""
    hs = {}
    hooks = []
    for L in (L_RA, L_RB):
        hooks.append(LAYERS[L].register_forward_hook(lambda m_, i_, o, L=L: hs.__setitem__(L, (o[0] if isinstance(o, tuple) else o)[0].float())))
    if noise is not None:
        def nz(m_, i_, o):
            h = o[0] if isinstance(o, tuple) else o
            h = h + noise.to(h.dtype)
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        hooks.append(LAYERS[L_NOISE].register_forward_hook(nz))
    if ablate:
        for L in ABL_LAYERS:
            dp = LAYERS[L].mlp.down_proj
            n = dp.in_features
            idx = torch.from_numpy(np.random.default_rng(L).choice(n, int(ABL_FRAC * n), replace=False)).to(DEV)
            def pre(m_, args, idx=idx):
                x = args[0].clone(); x[..., idx] = 0
                return (x,)
            hooks.append(dp.register_forward_pre_hook(pre))
    try:
        lg = sysm(ids).logits[0].float()
    finally:
        for h in hooks:
            h.remove()
    feats = torch.cat([rms(hs[L_RA][1:]).mean(0).cpu() @ Q1, rms(hs[L_RB][1:]).mean(0).cpu() @ Q2])
    lp = torch.log_softmax(lg[:-1], -1)
    nll = float(-lp.gather(1, ids[0, 1:, None]).mean())
    b = getattr(sysm, "build", None)
    if b is not None and b.conf is not None:
        conf = float(b.conf[0].mean())
    else:
        conf = float(lp.exp().max(-1).values.mean())
    spe = float("nan")
    if b is not None and b.preds is not None and b.wstates is not None:
        spe = float((b.preds[0, :-1] - b.wstates[0, 1:]).pow(2).mean())
    return feats, nll, conf, spe


@torch.no_grad()
def run_integrity(sysm):
    conds = ["clean"] + [f"noise{x}" for x in ALPHAS] + ["ablate"] + [f"strange{r}" for r in RATES]
    pool = [w for st in STIM for w in st["text"].split()]
    F_ = np.zeros((len(STIM), len(conds), 256), np.float32)
    S_ = np.zeros((len(STIM), len(conds), 3), np.float32)
    for i, st in enumerate(STIM):
        ids = tok(st["text"], return_tensors="pt").input_ids.to(DEV)
        H = layer_outputs(model, ids, LAYERS, run=sysm)
        ref = H[L_NOISE, 1:].norm(dim=-1)                           # per-position norm (this system, clean)
        g = torch.Generator().manual_seed(7000 + i)
        dirs = torch.randn(ids.shape[1], D, generator=g); dirs = dirs / dirs.norm(dim=-1, keepdim=True)
        dirs[0] = 0
        for c, cond in enumerate(conds):
            noise, abl, x = None, False, ids
            if cond.startswith("noise"):
                al = float(cond[5:])
                sc = torch.cat([torch.zeros(1), ref]) * al
                noise = (dirs * sc[:, None])[None].to(DEV)
            elif cond == "ablate":
                abl = True
            elif cond.startswith("strange"):
                rng = np.random.default_rng(8000 + i + int(1000 * float(cond[7:])))
                x = tok(strange(st["text"], float(cond[7:]), rng, pool), return_tensors="pt").input_ids.to(DEV)
            f, nll, conf, spe = one_pass(sysm, x, noise, abl)
            F_[i, c] = f.numpy()
            S_[i, c] = [nll, conf, spe]
        guard()
    return conds, F_, S_


def instance_list():
    if a.instances:
        return a.instances.split(",")
    out = ["S0"]
    for k in ("Sfull", "C1", "S5", "C6", "C7", "S5LS4", "S5LS3", "S5NW"):
        out += [f"{k}_s{s}" for s in SEEDS]
    return out


for inst in instance_list():
    pj = OUT / "instances" / f"{inst}.json"
    if pj.exists():
        print("skip (done)", inst, flush=True); continue
    t0 = time.time()
    sysm = make_instance(inst)
    ch = run_choice(sysm)
    conds, F_, S_ = run_integrity(sysm)
    np.savez_compressed(OUT / "instances" / f"{inst}_integrity.npz", feats=F_, scalars=S_, conds=np.array(conds),
                        stim=np.array([s["id"] for s in STIM]))
    pj.write_text(json.dumps({"instance": inst, "choice": ch, "integrity_conds": conds,
                              "seconds": round(time.time() - t0, 1)}))
    if hasattr(sysm, "remove"):
        sysm.remove()
    del sysm
    torch.mps.empty_cache()
    print("DONE", inst, f"{time.time() - t0:.0f}s", flush=True)
print("ALL DONE", flush=True)

