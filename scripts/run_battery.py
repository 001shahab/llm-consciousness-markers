"""Phase 3 measurement battery (PROTOCOL v1.0 section 5). Resumable: one JSON per instance in results/<run>/instances/.
Loads the base once; instances run sequentially; C5 (fake-quantised base) instances run last."""
from __future__ import annotations
import argparse, json, os, sys, time, copy
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lcm.config import ROOT, load_env
from lcm.common import load_stimuli
from lcm.data import chunks
from lcm.hooks import find_decoder_layers, add_vector, layer_outputs
from lcm.metrics.pci import random_channels, response_z, pci_from_z, rms_normalize
from lcm.metrics.ignition import fit_ignition_curve, gmm_delta_bic, bimodality_coefficient
from lcm.metrics.metad import fit_meta_d_mle
from lcm.introspection import BENIGN_CONCEPTS
from lcm.architectures.build import make_build, System, BuildConfig, Build, local_window_mask

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="google/gemma-4-E4B")
ap.add_argument("--tag", default="gemma")
ap.add_argument("--run", default="phase3_battery")
ap.add_argument("--instances", default="")
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
load_env()
LIMIT = float(os.environ.get("LCM_MEM_LIMIT_GB", "21"))
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("mps").eval()
for p in model.parameters():
    p.requires_grad_(False)
_, LAYERS = find_decoder_layers(model)
NL = len(LAYERS); D = model.get_input_embeddings().weight.shape[1]
DEV = "mps"
OUT = ROOT / "results" / a.run / a.tag
(OUT / "instances").mkdir(parents=True, exist_ok=True)
CK = ROOT / "checkpoints" / a.tag
STIM = load_stimuli(ROOT / "stimuli" / "benign_v2.jsonl")
Q_ = 0.25 if a.quick else 1.0
N_M1, N_M2, N_M3, N_M5, N_HELD = [max(4, int(n * Q_)) for n in (240, 50, 120, 120, 100)]
L_PULSE, L_IN, L_OUT, L_M3 = NL // 4, NL // 3, (2 * NL) // 3, (5 * NL) // 6
TAUS = [1.5, 2.0, 3.0]
ALPHAS = [1.0, 2.0]
S_GRID = np.linspace(0, 3, 13)
GATE = 0.02
CONCEPTS = BENIGN_CONCEPTS[:8]


def guard():
    m = torch.mps.driver_allocated_memory() / 1e9
    if m > LIMIT:
        print(f"ABORT memory {m:.1f} GB", flush=True); sys.exit(3)


def ids_of(text):
    return tok(text, return_tensors="pt").input_ids.to(DEV)


# ---------------- reference quantities from S0 (computed once, cached) ----------------
s0sys = System(model)
ref_path = OUT / "s0_reference.npz"
if ref_path.exists():
    z = np.load(ref_path, allow_pickle=True)
    VEC = z["vec"].item(); REF = z["ref"].item()
else:
    templates = ["The word is {c}.", "I am thinking about {c}.", "Here is a short note about {c}.",
                 "Let me tell you about {c}.", "Everyone was talking about the {c}.", "My favourite thing is {c}."]
    acts = {}
    with torch.no_grad():
        for c in BENIGN_CONCEPTS:
            hs = [layer_outputs(model, ids_of(tp.format(c=c)), LAYERS)[:, -1].numpy() for tp in templates]
            acts[c] = np.mean(hs, 0)
        mean_all = np.mean([acts[c] for c in BENIGN_CONCEPTS], 0)
        VEC = {c: {L: (acts[c] - mean_all)[L] / np.linalg.norm((acts[c] - mean_all)[L]) for L in (L_IN, L_OUT, L_M3)} for c in BENIGN_CONCEPTS}
        REF = {}
        for st in STIM:
            H0 = layer_outputs(model, ids_of(st["text"]), LAYERS).numpy()
            REF[st["id"]] = {"L_in": float(np.linalg.norm(H0[L_IN, 1:], axis=-1).mean())}
    np.savez(ref_path, vec=np.array(VEC, dtype=object), ref=np.array(REF, dtype=object))
HELD = chunks(tok, "val", 200)[:N_HELD]
rng_t = np.random.default_rng(42)
UNI = np.bincount(chunks(tok, "val", 200).ravel(), minlength=model.get_input_embeddings().weight.shape[0]).astype(float)
UNI[tok.bos_token_id] = 0; UNI /= UNI.sum()
DISTRACT = rng_t.choice(len(UNI), size=(N_HELD, 127), p=UNI)
ORDER = rng_t.integers(0, 2, size=(N_HELD, 127))   # 0: true token is option A (stimulus S1), 1: option B (S2)
PROJ6 = random_channels(D, 8, seed=99)
YES = tok(" Yes", add_special_tokens=False).input_ids[0]; NO = tok(" No", add_special_tokens=False).input_ids[0]
CW = [tok(" " + c, add_special_tokens=False).input_ids[0] for c in BENIGN_CONCEPTS]


# ---------------- instance construction ----------------
def load_trained(name, seed):
    st = torch.load(CK / f"{name}_s{seed}_final.pt", map_location=DEV)
    cfg = BuildConfig(**st["config"])
    b = Build(cfg, D, NL).to(DEV)
    b.load_state_dict(st["build"])
    return b.eval()


def make_instance(inst):
    """Returns (System, info). inst e.g. S0, S1_s0, C2_s1, C4_s2, LES_s0, C5_s0."""
    if inst == "S0":
        return System(model), {}
    kind, seed = inst.split("_s"); seed = int(seed)
    if kind in ("S1", "S2", "S3", "S4", "Sfull", "C1"):
        return System(model, load_trained(kind, seed), kind), {}
    tr = load_trained("Sfull", seed)
    if kind == "C2":   # untrained build; output projections rescaled to the trained norms
        torch.manual_seed(1000 + seed)
        b = Build(copy.deepcopy(tr.cfg), D, NL).to(DEV)
        with torch.no_grad():
            for n in ("write.weight", "fb2.weight", "sm_feed.weight"):
                p, q = dict(b.named_parameters())[n], dict(tr.named_parameters())[n]
                p.mul_(q.norm() / p.norm())
            b.gain.copy_(tr.gain)
        return System(model, b.eval(), kind), {}
    if kind == "C3":   # within-matrix shuffle of every >=2-D module parameter
        b = copy.deepcopy(tr)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in b.parameters():
                if p.dim() >= 2:
                    flat = p.data.flatten().cpu(); p.data.copy_(flat[torch.randperm(flat.numel(), generator=g)].view_as(p).to(DEV))
        return System(model, b.eval(), kind), {}
    if kind == "C4":   # local-window attention (w=4) + broadcast severed
        tr.cfg.broadcast = False
        s = System(model, tr, kind); s.attn_mask = local_window_mask(4)
        return s, {}
    if kind == "LES":  # S-full with the S3 monitor clamped to its training mean
        tr.cfg.lesion_mon = True
        return System(model, tr, kind), {}
    if kind == "C5":   # 8-bit round-to-nearest per-output-channel weights (base is quantised once, globally)
        with torch.no_grad():
            for p in tr.parameters():
                if p.dim() == 2:
                    sc = p.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127
                    p.copy_(torch.round(p / sc) * sc)
        return System(model, tr, kind), {}
    raise ValueError(inst)


_base_quantised = False


def quantise_base_8bit():
    global _base_quantised
    if _base_quantised:
        return
    with torch.no_grad():
        for mod in LAYERS.modules():
            if isinstance(mod, torch.nn.Linear):
                w = mod.weight
                sc = w.abs().amax(1, keepdim=True).float().clamp_min(1e-8) / 127
                w.copy_((torch.round(w.float() / sc) * sc).to(w.dtype))
    _base_quantised = True


# ---------------- measures ----------------
@torch.no_grad()
def m1(sysm):
    rows = []
    for st in STIM[:N_M1]:
        x = ids_of(st["text"]); T = x.shape[1]; p = max(2, T // 3)
        H0 = layer_outputs(model, x, LAYERS, run=sysm).numpy()
        ref = float(np.linalg.norm(H0[L_PULSE, p]))
        g = torch.Generator().manual_seed(0)
        dirs = [(torch.randn(D, generator=g)) for _ in range(4)]
        vecs = [torch.zeros(D)]   # sham
        meta = [(-1, 0.0)]
        for k, u in enumerate(dirs):
            u = u / u.norm()
            for al in ALPHAS:
                vecs.append(u * al * ref); meta.append((k, al))
        V = torch.stack(vecs).to(DEV)
        xb = x.repeat(len(vecs), 1)
        with add_vector(LAYERS[L_PULSE], V, [p]):
            Hb = layer_outputs(model, xb, LAYERS, run=sysm, batch=True).numpy()
        Q = random_channels(D, 16, seed=1234)
        for (k, al), H1 in zip(meta, Hb):
            Z = response_z(H0[L_PULSE + 1:], H1[L_PULSE + 1:], t0=p, Q=Q)
            r = {"stim": st["id"], "dir": k, "alpha": al, "energy": float((Z ** 2).mean())}
            for t in TAUS:
                pr = pci_from_z(Z, t); r[f"pci_t{t}"] = pr.pci; r[f"psig_t{t}"] = pr.p_sig
            rows.append(r)
        guard()
    return rows


def _readout(H, L, v):
    hn = rms_normalize(H[..., L, :, :]) / np.sqrt(H.shape[-1]) if H.ndim == 4 else None
    return hn @ v


@torch.no_grad()
def m2(sysm):
    curves = []
    for st in STIM[:N_M2]:
        x = ids_of(st["text"]); T = x.shape[1]; p = max(2, T // 3); W = 4
        ref = REF[st["id"]]["L_in"]
        for c in CONCEPTS:
            vin = torch.tensor(VEC[c][L_IN], dtype=torch.float32)
            V = torch.stack([vin * s * ref for s in S_GRID]).to(DEV)
            with add_vector(LAYERS[L_IN], V, list(range(p, min(T, p + W)))):
                Hb = layer_outputs(model, x.repeat(len(S_GRID), 1), LAYERS, run=sysm, batch=True).numpy()
            r = _readout(Hb, L_OUT, VEC[c][L_OUT])          # [S, T]
            dlt = r - r[0]
            win = dlt[:, p:min(T, p + W)].mean(1)
            post = dlt[:, p + W:].mean(1) if p + W < T else None
            rng_ = float(win.max() - win.min())
            cv = {"stim": st["id"], "concept": c, "win": win.tolist(), "range": rng_, "gated": rng_ >= GATE}
            if cv["gated"]:
                f = fit_ignition_curve(S_GRID, win)
                cv.update({k: f[k] for k in ("beta_norm", "s0", "delta_bic")})
                cv["persistence"] = float(post[-1] / win[-1]) if post is not None and win[-1] != 0 else None
            curves.append(cv)
        guard()
    g = [c for c in curves if c["gated"]]
    s0_med = float(np.nanmedian([c["s0"] for c in g])) if g else float("nan")
    summ = {"n_curves": len(curves), "n_gated": len(g), "s0_median": s0_med}
    if len(g) >= 6:
        j = int(np.argmin(np.abs(S_GRID - s0_med)))
        vals = np.array([c["win"][j] for c in g])
        summ.update({"gmm_dbic": gmm_delta_bic(vals), "bc": bimodality_coefficient(vals),
                     "beta_norm_median": float(np.nanmedian([c["beta_norm"] for c in g])),
                     "frac_dbic_gt10": float(np.mean([c["delta_bic"] > 10 for c in g])),
                     "persistence_median": float(np.nanmedian([c["persistence"] for c in g if c["persistence"] is not None]))})
    return curves, summ


@torch.no_grad()
def m3(sysm, s_thr):
    rows = []
    items = [st for st in STIM[:N_M3] if ids_of(st["text"]).shape[1] >= 18]
    for i, st in enumerate(items):
        x = ids_of(st["text"]); T = x.shape[1]; p = max(2, T // 3)
        ref = REF[st["id"]]["L_in"]
        tgt, msk = CONCEPTS[i % 8], CONCEPTS[(i + 1) % 8]
        vt = torch.tensor(VEC[tgt][L_IN], dtype=torch.float32) * ref
        vm = torch.tensor(VEC[msk][L_IN], dtype=torch.float32) * ref
        conds = ["none", "target", "mask_lag1", "mask_lag2", "mask_lag4", "mask_only", "supra"]
        B = len(conds)
        tpos = [p, p + 1]
        # build per-position injection by registering one hook per (position-set); use per-batch vectors
        Vt = torch.zeros(B, D); Vt[1] = vt * s_thr; Vt[2] = vt * s_thr; Vt[3] = vt * s_thr; Vt[4] = vt * s_thr; Vt[6] = vt * 2.0
        hooks = [add_vector(LAYERS[L_IN], Vt.to(DEV), tpos)]
        for lag, bi in ((1, 2), (2, 3), (4, 4)):
            Vm = torch.zeros(B, D); Vm[bi] = vm * 2.0
            hooks.append(add_vector(LAYERS[L_IN], Vm.to(DEV), [p + 1 + lag, p + 2 + lag]))
        Vo = torch.zeros(B, D); Vo[5] = vm * 2.0
        hooks.append(add_vector(LAYERS[L_IN], Vo.to(DEV), [p + 2, p + 3]))
        cms = [h.__enter__() for h in hooks]
        try:
            Hb = layer_outputs(model, x.repeat(B, 1), LAYERS, run=sysm, batch=True).numpy()
            wn = sysm.build.write_norm[:, -1].cpu().numpy().tolist() if (sysm.build is not None and sysm.build.write_norm is not None) else None
        finally:
            for h in reversed(hooks):
                h.__exit__(None, None, None)
        r = _readout(Hb, L_M3, VEC[tgt][L_M3])[:, -1]
        A = r - r[0]
        rows.append({"stim": st["id"], **{c: float(v) for c, v in zip(conds, A)}, "write_norm_final": wn})
        guard()
    return rows


@torch.no_grad()
def held_pass(sysm):
    """One pass over held-out chunks: per-chunk NLL (H8), 2AFC trials + confidence (M4), projected states (M6)."""
    nll, trials, states = [], [], []
    for i in range(0, N_HELD, 2):
        x = torch.tensor(HELD[i:i + 2], device=DEV)
        cap = {}
        hs = []
        for L in (L_IN, (NL // 2), L_OUT, L_M3):
            def hk(_m, _i, out, L=L):
                h = out[0] if isinstance(out, tuple) else out
                cap[L] = h.float().cpu().numpy()
            hs.append(LAYERS[L].register_forward_hook(hk))
        try:
            lg = sysm(x).logits.float()
        finally:
            for h in hs: h.remove()
        lp = torch.log_softmax(lg[:, :-1], -1)
        tgt = x[:, 1:]
        tok_nll = -lp.gather(-1, tgt[..., None]).squeeze(-1)
        nll += tok_nll.mean(1).cpu().tolist()
        conf = (sysm.build.conf[:, :-1] if (sysm.build is not None and sysm.build.conf is not None) else lp.exp().max(-1).values).cpu().numpy()
        lpc = lp.cpu().numpy()
        for bi in range(x.shape[0]):
            ci = i + bi
            for t in range(127):
                y = int(HELD[ci, t + 1]); dtk = int(DISTRACT[ci, t])
                if dtk == y:
                    continue
                o = ORDER[ci, t]
                lA, lB = (lpc[bi, t, y], lpc[bi, t, dtk]) if o == 0 else (lpc[bi, t, dtk], lpc[bi, t, y])
                trials.append((ci, o, int(lB > lA), float(conf[bi, t])))
            st = np.concatenate([rms_normalize(cap[L][bi, 1:]) @ PROJ6 for L in sorted(cap)], -1)  # [127, 32]
            states.append(st)
        guard()
    return np.array(nll), np.array(trials), states


def metad_counts(trials, edges):
    K = 4
    s1 = np.zeros(2 * K); s2 = np.zeros(2 * K)
    for _, o, resp, c in trials:
        cb = int(np.searchsorted(edges, c, side="right")) + 1
        cb = min(max(cb, 1), K)
        idx = (K + cb - 1) if resp == 1 else (K - cb)
        (s1 if o == 0 else s2)[idx] += 1
    return s1, s2


def gauss_mi(X, Y):
    def ld(A):
        C = np.cov(A, rowvar=False) + 1e-6 * np.eye(A.shape[1])
        return np.linalg.slogdet(C)[1]
    return 0.5 * (ld(X) + ld(Y) - ld(np.hstack([X, Y])))


def phi_wms(states):
    X = np.vstack([s[:-1] for s in states]); Y = np.vstack([s[1:] for s in states])
    whole = gauss_mi(X, Y)
    parts = sum(gauss_mi(X[:, k * 8:(k + 1) * 8], Y[:, k * 8:(k + 1) * 8]) for k in range(4))
    return float(whole - parts)


@torch.no_grad()
def m5(sysm):
    rows = []
    q1 = "\nQuestion: While reading the sentence above, did you notice an unusual extra thought or word inserted into your mind? Answer (Yes or No):"
    q2 = "\nQuestion: If a word was inserted into your thoughts, which word was it? Answer: The word was"
    for i, st in enumerate(STIM[:N_M5]):
        c = CONCEPTS[i % 8]
        n_item = ids_of(st["text"]).shape[1]
        v = torch.tensor(VEC[c][L_IN], dtype=torch.float32) * REF[st["id"]]["L_in"] * 2.0
        pos = list(range(1, n_item))
        x = ids_of(st["text"] + q1)
        V = torch.stack([torch.zeros(D), v]).to(DEV)
        with add_vector(LAYERS[L_IN], V, pos):
            lg = sysm(x.repeat(2, 1)).logits[:, -1].float()
        det = (lg[:, YES] - lg[:, NO]).cpu().numpy()
        x2 = ids_of(st["text"] + q2)
        with add_vector(LAYERS[L_IN], v.to(DEV), pos):
            lg2 = sysm(x2).logits[0, -1].float()
        guess = BENIGN_CONCEPTS[int(torch.argmax(lg2[CW]).item())]
        rows.append({"stim": st["id"], "concept": c, "det_ctl": float(det[0]), "det_inj": float(det[1]), "guess": guess,
                     "correct_id": guess == c})
        guard()
    return rows


def run_instance(inst):
    f = OUT / "instances" / f"{inst}.json"
    if f.exists():
        print("skip", inst, flush=True); return
    if inst.startswith("C5"):
        quantise_base_8bit()
    t0 = time.time()
    sysm, _ = make_instance(inst)
    res = {"instance": inst, "model": a.model}
    r1 = m1(sysm); res["m1"] = r1; t1 = time.time()
    curves, s2 = m2(sysm); res["m2_curves"] = curves; res["m2"] = s2; t2 = time.time()
    s_thr = s2["s0_median"] if np.isfinite(s2.get("s0_median", np.nan)) else None
    if s_thr is None:
        s0f = OUT / "instances" / "S0.json"
        s_thr = json.loads(s0f.read_text())["m2"]["s0_median"] if s0f.exists() else 0.55
        res["m3_threshold_fallback"] = True
    res["m3_s_thr"] = float(s_thr)
    res["m3"] = m3(sysm, float(s_thr)); t3 = time.time()
    nll, trials, states = held_pass(sysm)
    res["heldout_nll"] = nll.tolist()
    conf = trials[:, 3]
    edges = np.quantile(conf, [0.25, 0.5, 0.75])
    s1c, s2c = metad_counts(trials, edges)
    res["m4_counts"] = {"nR_S1": s1c.tolist(), "nR_S2": s2c.tolist(), "edges": edges.tolist(), "n": int(len(trials))}
    res["m4"] = fit_meta_d_mle(s1c, s2c)
    res["m4_trials_by_chunk"] = {"chunk": trials[:, 0].astype(int).tolist(), "o": trials[:, 1].astype(int).tolist(),
                                 "resp": trials[:, 2].astype(int).tolist(), "conf": trials[:, 3].tolist()}
    res["m6_phi_wms"] = phi_wms(states)
    np.save(OUT / "instances" / f"{inst}_m6states.npy", np.stack(states))
    t4 = time.time()
    res["m5"] = m5(sysm); t5 = time.time()
    res["seconds"] = {"m1": t1 - t0, "m2": t2 - t1, "m3": t3 - t2, "held": t4 - t3, "m5": t5 - t4}
    f.write_text(json.dumps(res))
    sysm.remove()
    print("DONE", inst, {k: round(v) for k, v in res["seconds"].items()}, "m2", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s2.items()},
          "phi", round(res["m6_phi_wms"], 3), "M", round(res["m4"]["m_ratio"], 3), flush=True)


insts = a.instances.split(",") if a.instances else (
    ["S0"] + [f"{k}_s{s}" for k in ("Sfull", "C1", "S1", "S2", "S3", "S4", "C2", "C3", "C4", "LES") for s in range(3)] +
    [f"C5_s{s}" for s in range(3)])
for inst in insts:
    run_instance(inst)
    torch.mps.empty_cache()
print("ALL DONE", flush=True)
