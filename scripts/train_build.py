"""Phase 3 training: adapters on a frozen base, benign data only. Resumable (checkpoint every --ckpt_every steps).
One process trains a list of runs sequentially, loading the base once. Memory guard aborts above LCM_MEM_LIMIT_GB."""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lcm.config import ROOT, load_env
from lcm.data import chunks
from lcm.architectures.build import make_build, System, n_params

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="google/gemma-4-E4B")
ap.add_argument("--tag", default="gemma")
ap.add_argument("--runs", default="S1:0,S1:1,S1:2,S2:0,S2:1,S2:2,S3:0,S3:1,S3:2,S4:0,S4:1,S4:2,Sfull:0,Sfull:1,Sfull:2,C1:0,C1:1,C1:2")
ap.add_argument("--steps", type=int, default=1000)
ap.add_argument("--bs", type=int, default=2)
ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--ckpt_every", type=int, default=100)
ap.add_argument("--n_train", type=int, default=6000)
ap.add_argument("--n_heldout", type=int, default=64)
ap.add_argument("--dense_hidden", type=int, default=1264)
a = ap.parse_args()
load_env()
LIMIT = float(os.environ.get("LCM_MEM_LIMIT_GB", "21"))
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("mps").eval()
for p in model.parameters():
    p.requires_grad_(False)
from lcm.hooks import find_decoder_layers
_, layers = find_decoder_layers(model)
NL = len(layers); d = model.get_input_embeddings().weight.shape[1]
train_x = chunks(tok, "train", a.n_train)
held = chunks(tok, "val", 200)[: a.n_heldout]
CK = ROOT / "checkpoints" / a.tag
OUT = ROOT / "results" / "phase3_train" / a.tag
CK.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)


def guard():
    m = torch.mps.driver_allocated_memory() / 1e9
    if m > LIMIT:
        print(f"ABORT memory {m:.1f} GB > {LIMIT}", flush=True)
        sys.exit(3)


@torch.no_grad()
def heldout_loss(sysm):
    tot = []
    for i in range(0, len(held), 2):
        x = torch.tensor(held[i:i + 2], device="mps")
        lg = sysm(x).logits
        tot.append(F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1)).item())
    return float(np.mean(tot))


s0p = OUT / "S0_heldout.json"
if not s0p.exists():
    s0p.write_text(json.dumps({"heldout_loss": heldout_loss(System(model))}))
s0_loss = json.loads(s0p.read_text())["heldout_loss"]
print("S0 heldout loss", round(s0_loss, 4), flush=True)

for spec in a.runs.split(","):
    name, seed = spec.split(":"); seed = int(seed)
    rid = f"{name}_s{seed}"
    final = CK / f"{rid}_final.pt"
    if final.exists():
        print("skip (done)", rid, flush=True); continue
    torch.manual_seed(seed); np.random.seed(seed)
    kw = {"dense_hidden": a.dense_hidden} if name == "C1" else {}
    build = make_build(name, d, NL, **kw).to("mps")
    opt = torch.optim.AdamW(build.parameters(), lr=a.lr, weight_decay=0.0)
    step = 0
    last = CK / f"{rid}_last.pt"
    if last.exists():
        st = torch.load(last, map_location="mps")
        build.load_state_dict(st["build"]); opt.load_state_dict(st["opt"]); step = st["step"]
        print("resume", rid, "at step", step, flush=True)
    sysm = System(model, build, name)
    perm = np.random.default_rng(1000 + seed).permutation(len(train_x))
    logf = (OUT / f"{rid}.jsonl").open("a")
    t0 = time.time()
    build.train()
    while step < a.steps:
        opt.zero_grad()
        acc = {}
        for k in range(a.accum):
            j = (step * a.accum + k) * a.bs
            idx = perm[np.arange(j, j + a.bs) % len(perm)]
            x = torch.tensor(train_x[idx], device="mps")
            lg = sysm(x).logits
            lm = F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1))
            aux = build.aux_losses(lg, x)
            loss = (lm + sum(aux.values())) / a.accum
            loss.backward()
            for kk, v in {"lm": lm, **aux}.items():
                acc[kk] = acc.get(kk, 0.0) + float(v.detach()) / a.accum
            if build.cfg.mon and build.conf is not None:
                build.conf_mean.mul_(0.99).add_(0.01 * build.conf.detach().mean())
        torch.nn.utils.clip_grad_norm_(build.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 20 == 0:
            guard()
            logf.write(json.dumps({"step": step, **acc, "sec": round(time.time() - t0, 1)}) + "\n"); logf.flush()
        if step % a.ckpt_every == 0 or step == a.steps:
            torch.save({"build": build.state_dict(), "opt": opt.state_dict(), "step": step}, last)
            print(rid, "step", step, {k: round(v, 4) for k, v in acc.items()}, f"{time.time() - t0:.0f}s", flush=True)
    build.eval()
    hl = heldout_loss(sysm)
    summ = {"run": rid, "system": name, "seed": seed, "steps": a.steps, "params": n_params(build), "heldout_loss": hl,
            "S0_heldout_loss": s0_loss, "rel_increase": (hl - s0_loss) / s0_loss,
            "failed": bool(hl > s0_loss * 1.05), "train_seconds": round(time.time() - t0, 1),
            "config": {k: getattr(build.cfg, k) for k in build.cfg.__dataclass_fields__}}
    (OUT / f"{rid}_summary.json").write_text(json.dumps(summ, indent=2))
    torch.save({"build": build.state_dict(), "config": summ["config"]}, final)
    last.unlink(missing_ok=True)
    sysm.remove(); logf.close()
    print("DONE", rid, "heldout", round(hl, 4), "rel", round(summ["rel_increase"], 4), flush=True)
    del build, opt, sysm
    torch.mps.empty_cache()
print("ALL DONE", flush=True)
