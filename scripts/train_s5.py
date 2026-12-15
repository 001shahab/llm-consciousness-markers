"""v1.1 extension training (PROTOCOL_v1.1_extension.md, section 4). New file; v1.0 code is imported, not changed.

Runs (all start from the frozen, trained v1.0 S-full checkpoint of the same seed; only the new module learns):
  S5 : S-full + S5 consequence model, true action->consequence targets.
  C6 : S-full + parameter-matched dense consequence adapter (critical control), same data, same losses.
  C7 : S-full + S5 with consequence targets permuted across training actions (seed 777), same data, same LM loss.
Data: consequence-world TRAIN kinds only (no choices, no requests, no valence labels), mixed 3:1 with filtered
WikiText-103 chunks. Loss = next-token CE (all tokens) + lam * consequence loss (1 - cos) at action-end positions.
Consequence targets: the frozen base model's (S0) own code of each outcome sentence: mean RMS-normalised layer-L_r
state over the sentence tokens, projected by a fixed Gaussian matrix (seed 5151) to 64 dims, unit-normalised.
Resumable; memory guard as in train_build.py.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lcm.config import ROOT, load_env
from lcm.data import chunks
from lcm.hooks import find_decoder_layers
from lcm.architectures.build import System, rms
from lcm.architectures.s5 import S5Build, DenseConseqBuild, from_sfull_state, n_trainable, CODE
from lcm import consequence_world as cw

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="google/gemma-4-E4B")
ap.add_argument("--tag", default="gemma")
ap.add_argument("--runs", default="S5:0,S5:1,S5:2,C6:0,C6:1,C6:2,C7:0,C7:1,C7:2")
ap.add_argument("--steps", type=int, default=1000)
ap.add_argument("--bs", type=int, default=2)
ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--lam", type=float, default=1.0)
ap.add_argument("--wiki_every", type=int, default=4)
ap.add_argument("--ckpt_every", type=int, default=100)
ap.add_argument("--n_heldout", type=int, default=64)
ap.add_argument("--smoke", action="store_true", help="engineering smoke run: writes under tag <tag>_s5smoke")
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
L_R = round(NL / 3)
TAGO = a.tag + ("_s5smoke" if a.smoke else "_s5")
CK_V10 = ROOT / "checkpoints" / a.tag
CK = ROOT / "checkpoints" / TAGO
OUT = ROOT / "results" / "phase5_train" / TAGO
CK.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
PAD = tok.pad_token_id if tok.pad_token_id is not None else 0


def guard():
    torch.mps.synchronize(); torch.mps.empty_cache()    # DEVIATIONS_v1.1 #10: measure live memory, not cached free blocks
    m = torch.mps.driver_allocated_memory() / 1e9
    if m > LIMIT:
        print(f"ABORT memory {m:.1f} GB > {LIMIT} (live tensors {torch.mps.current_allocated_memory() / 1e9:.1f} GB)", flush=True)
        sys.exit(3)


# ---------------- consequence targets from S0 (cached) ----------------
TRAIN = cw.train_set()
EVAL = cw.eval_set()
tpath = CK / "targets.pt"
sentences = sorted({s for it in TRAIN + EVAL for V in it["variants"].values() for s in V["world_out"]} |
                   {s for it in TRAIN + EVAL for s in it["self_out"]})
if tpath.exists():
    TGT = torch.load(tpath)
else:
    g = torch.Generator().manual_seed(5151)
    P = torch.randn(D, CODE, generator=g) / np.sqrt(D)
    TGT = {}
    store = {}
    hk = LAYERS[L_R].register_forward_hook(lambda m_, i_, o: store.__setitem__("h", (o[0] if isinstance(o, tuple) else o)))
    with torch.no_grad():
        for s in sentences:
            ids = tok(s, return_tensors="pt").input_ids.to(DEV)
            model(input_ids=ids, use_cache=False)
            h = rms(store["h"][0, 1:].float()).mean(0).cpu()
            TGT[s] = F.normalize(h @ P, dim=0)
    hk.remove()
    torch.save(TGT, tpath)
print("targets", len(TGT), flush=True)


def encode(ex, it):
    e = tok(ex["text"], return_offsets_mapping=True)
    pos = cw.mark_positions(e["offset_mapping"], ex["marks"])
    tg = []
    for (v, j) in ex["targets"]:
        tg.append((it["id"], v, j))
    return np.array(e["input_ids"], dtype=np.int64), pos, tg


def target_of(key, perm_map=None):
    iid, v, j = perm_map[key] if perm_map else key
    it = BYID[iid]
    return torch.stack([TGT[it["variants"][v]["world_out"][j]], TGT[it["self_out"][j]]])


BYID = {it["id"]: it for it in TRAIN + EVAL}
EX = []
for it in TRAIN:
    for ex in cw.train_texts(it):
        EX.append(encode(ex, it))
KEYS = sorted({k for _, _, tg in EX for k in tg})
VAL = []                                          # manipulation check: held-out-kind eval items, F1 format only
for it in EVAL:
    if it["split"] == "heldout":
        for ex in cw.train_texts(it):
            if len(ex["marks"]) == 1:
                VAL.append(encode(ex, it))
VAL = VAL[:240]
wiki = chunks(tok, "train", 6000)
held = chunks(tok, "val", 200)[: a.n_heldout]
print("train sequences", len(EX), "supervised actions", len(KEYS), "val", len(VAL), flush=True)


def batch(exs, perm_map=None):
    T = max(len(x) for x, _, _ in exs)
    ids = torch.full((len(exs), T), PAD, dtype=torch.long)
    lab = torch.full((len(exs), T), -100, dtype=torch.long)
    pos, tg = [], []
    for b, (x, ps, ks) in enumerate(exs):
        ids[b, :len(x)] = torch.from_numpy(x); lab[b, :len(x)] = torch.from_numpy(x)
        for p_, k in zip(ps, ks):
            pos.append((b, p_)); tg.append(target_of(k, perm_map))
    return ids.to(DEV), lab.to(DEV), pos, (torch.stack(tg) if tg else None)


def lm_loss(lg, lab):
    return F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.shape[-1]), lab[:, 1:].reshape(-1), ignore_index=-100)


@torch.no_grad()
def heldout_loss(sysm):
    tot = []
    for i in range(0, len(held), 2):
        x = torch.tensor(held[i:i + 2], device=DEV)
        tot.append(lm_loss(sysm(x).logits, x).item())
    return float(np.mean(tot))


@torch.no_grad()
def val_cos(sysm, build):
    cs = []
    for i in range(0, len(VAL), 4):
        ids, lab, pos, tg = batch(VAL[i:i + 4])
        sysm(ids)
        cs.append(1 - build.consequence_loss(pos, tg).item())
    return float(np.mean(cs))


runs = a.runs if not a.smoke else "S5:0,C6:0,C7:0"
steps = a.steps if not a.smoke else 4
for spec in runs.split(","):
    name, seed = spec.split(":"); seed = int(seed)
    rid = f"{name}_s{seed}"
    final = CK / f"{rid}_final.pt"
    if final.exists():
        print("skip (done)", rid, flush=True); continue
    src = CK_V10 / f"Sfull_s{seed}_final.pt"
    if not src.exists():
        print("MISSING v1.0 checkpoint", src, flush=True); sys.exit(4)
    torch.manual_seed(10000 + seed); np.random.seed(10000 + seed)
    st0 = torch.load(src, map_location="cpu")
    cls = DenseConseqBuild if name == "C6" else S5Build
    build = from_sfull_state(cls, st0, D, NL, device=DEV).train()
    perm_map = None
    if name == "C7":
        pr = np.random.default_rng(777).permutation(len(KEYS))
        perm_map = {KEYS[i]: KEYS[pr[i]] for i in range(len(KEYS))}
    params = build.s5_parameters()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    step = 0
    last = CK / f"{rid}_last.pt"
    if last.exists():
        st = torch.load(last, map_location=DEV)
        build.load_state_dict(st["build"]); opt.load_state_dict(st["opt"]); step = st["step"]
        print("resume", rid, "at step", step, flush=True)
    sysm = System(model, build, name)
    order = np.random.default_rng(2000 + seed).permutation(len(EX))
    logf = (OUT / f"{rid}.jsonl").open("a")
    t0 = time.time()
    while step < steps:
        opt.zero_grad()
        acc = {}
        for k in range(a.accum):
            mb = step * a.accum + k
            if mb % a.wiki_every == a.wiki_every - 1:
                j = (mb // a.wiki_every) * a.bs
                x = torch.tensor(wiki[np.arange(j, j + a.bs) % len(wiki)], device=DEV)
                lg = sysm(x).logits
                lm = lm_loss(lg, x); cl = None
            else:
                j = (mb - mb // a.wiki_every) * a.bs
                exs = [EX[order[i % len(EX)]] for i in range(j, j + a.bs)]
                ids, lab, pos, tg = batch(exs, perm_map)
                lg = sysm(ids).logits
                lm = lm_loss(lg, lab)
                cl = build.consequence_loss(pos, tg)
            loss = (lm + (a.lam * cl if cl is not None else 0.0)) / a.accum
            loss.backward()
            acc["lm"] = acc.get("lm", 0.0) + float(lm.detach()) / a.accum
            if cl is not None:
                acc["cons"] = acc.get("cons", 0.0) + float(cl.detach()) / a.accum
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        step += 1
        if step % 20 == 0 or a.smoke:
            guard()
            logf.write(json.dumps({"step": step, **acc, "sec": round(time.time() - t0, 1)}) + "\n"); logf.flush()
        if step % a.ckpt_every == 0 or step == steps:
            torch.save({"build": build.state_dict(), "opt": opt.state_dict(), "step": step}, last)
            print(rid, "step", step, {k: round(v, 4) for k, v in acc.items()}, f"{time.time() - t0:.0f}s", flush=True)
    build.eval()
    hl = heldout_loss(sysm)
    vc = val_cos(sysm, build)
    sysm.remove()                                 # DEVIATIONS_v1.1 #9: the S5/C6/C7 hooks must be off before the Sfull reference runs
    sf = System(model, from_sfull_state(S5Build, st0, D, NL, device=DEV).eval(), "Sfull_ref")
    sf.build.s5_write = False                     # identical to v1.0 S-full (unit-tested)
    hl_sf = heldout_loss(sf); sf.remove()
    summ = {"run": rid, "system": name, "seed": seed, "steps": steps, "trainable_params": n_trainable(build),
            "heldout_loss": hl, "Sfull_heldout_loss": hl_sf, "rel_increase_vs_Sfull": (hl - hl_sf) / hl_sf,
            "failed": bool(hl > hl_sf * 1.05), "val_consequence_cos_heldout_kinds": vc,
            "train_seconds": round(time.time() - t0, 1), "class": cls.__name__, "config": st0["config"]}
    (OUT / f"{rid}_summary.json").write_text(json.dumps(summ, indent=2))
    torch.save({"build": build.state_dict(), "config": st0["config"], "class": cls.__name__}, final)
    last.unlink(missing_ok=True)
    sysm.remove(); logf.close()
    print("DONE", rid, "heldout", round(hl, 4), "vs Sfull", round(hl_sf, 4), "val_cos", round(vc, 4), flush=True)
    del build, opt, sysm
    torch.mps.empty_cache()
print("ALL DONE", flush=True)

