"""Phase 1 step 4: first S0 baseline on the primary model (Gemma 4 E4B, bf16, MPS): M1 activation-PCI and
M2 ignition curves under concept injection. Exploratory (pre-freeze). Writes results/<run>/."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lcm.config import ROOT, load_env
from lcm.common import load_stimuli
from lcm.hooks import find_decoder_layers, add_vector, layer_outputs
from lcm.metrics.pci import random_channels, response_z, pci_from_z, rms_normalize
from lcm.metrics.ignition import fit_ignition_curve, bimodality_coefficient, gmm_delta_bic
from lcm.introspection import BENIGN_CONCEPTS
from lcm.stats import bootstrap_ci

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="google/gemma-4-E4B")
ap.add_argument("--run", default="phase1_s0_gemma4e4b")
ap.add_argument("--n_stim_m1", type=int, default=40)
ap.add_argument("--n_stim_m2", type=int, default=10)
ap.add_argument("--n_concepts", type=int, default=8)
a = ap.parse_args()
load_env()
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("mps").eval()
_, layers = find_decoder_layers(model)
NL = len(layers)
out = ROOT / "results" / a.run
out.mkdir(parents=True, exist_ok=True)
stim = load_stimuli()
dev = "mps"
TAUS = [1.5, 2.0, 3.0]
ALPHAS = [0.5, 1.0, 2.0, 4.0]
meta = {"model": a.model, "dtype": "bfloat16", "device": dev, "n_layers": NL, "torch": torch.__version__}

# ---------------- M1 ----------------
L = NL // 4
t0 = time.time()
rows = []
with torch.no_grad():
    for st in stim[: a.n_stim_m1]:
        ids = tok(st["text"], return_tensors="pt").input_ids.to(dev)
        T = ids.shape[1]; p = max(2, T // 3)
        H0 = layer_outputs(model, ids, layers).numpy()
        Q = random_channels(H0.shape[-1], 16, seed=1234)
        ref = float(np.linalg.norm(H0[L, p]))
        with add_vector(layers[L], None, [p]):
            Hs = layer_outputs(model, ids, layers).numpy()
        Zs = response_z(H0[L + 1:], Hs[L + 1:], t0=p, Q=Q)
        rows.append({"stim": st["id"], "condition": "sham", "alpha": 0.0, "dir": -1,
                     **{f"pci_t{t}": pci_from_z(Zs, t).pci for t in TAUS}, **{f"psig_t{t}": pci_from_z(Zs, t).p_sig for t in TAUS},
                     "energy": float((Zs ** 2).mean())})
        g = torch.Generator().manual_seed(0)
        for k in range(4):
            u = torch.randn(H0.shape[-1], generator=g); u = u / u.norm()
            for al in ALPHAS:
                with add_vector(layers[L], u * (al * ref), [p]):
                    H1 = layer_outputs(model, ids, layers).numpy()
                Z = response_z(H0[L + 1:], H1[L + 1:], t0=p, Q=Q)
                rows.append({"stim": st["id"], "condition": "pulse", "alpha": al, "dir": k,
                             **{f"pci_t{t}": pci_from_z(Z, t).pci for t in TAUS}, **{f"psig_t{t}": pci_from_z(Z, t).p_sig for t in TAUS},
                             "energy": float((Z ** 2).mean()), "rel_resp_last": float(np.linalg.norm(H1[-1, p] - H0[-1, p]) / np.linalg.norm(H0[-1, p]))})
with (out / "m1_rows.jsonl").open("w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
m1 = {"perturb_layer": L, "K": 16, "seconds": round(time.time() - t0, 1)}
sh = [r for r in rows if r["condition"] == "sham"]
m1["sham_max_psig_t2"] = max(r["psig_t2.0"] for r in sh)
for al in ALPHAS:
    for t in TAUS:
        per = {}
        for r in rows:
            if r["condition"] == "pulse" and r["alpha"] == al:
                per.setdefault(r["stim"], []).append(r)
        v = [np.mean([x[f"pci_t{t}"] for x in xs]) for xs in per.values()]
        ps = [np.mean([x[f"psig_t{t}"] for x in xs]) for xs in per.values()]
        mm, lo, hi = bootstrap_ci(v, n_boot=5000)
        m1[f"alpha{al}_tau{t}"] = {"pci_mean": mm, "ci95": [lo, hi], "p_sig_mean": float(np.mean(ps))}
print("M1", json.dumps({k: v for k, v in m1.items() if "tau2.0" in k}, default=float), flush=True)

# ---------------- M2 ----------------
L_in, L_out = NL // 3, (2 * NL) // 3
templates = ["The word is {c}.", "I am thinking about {c}.", "Here is a short note about {c}.",
             "Let me tell you about {c}.", "Everyone was talking about the {c}.", "My favourite thing is {c}."]
concepts = BENIGN_CONCEPTS[: a.n_concepts]
t1 = time.time()
with torch.no_grad():
    acts = {}
    for c in BENIGN_CONCEPTS:
        hs = [layer_outputs(model, tok(tp.format(c=c), return_tensors="pt").input_ids.to(dev), layers)[:, -1].numpy() for tp in templates]
        acts[c] = np.mean(hs, axis=0)  # [NL, d]
    mean_all = np.mean([acts[c] for c in BENIGN_CONCEPTS], axis=0)
    vec = {c: acts[c] - mean_all for c in BENIGN_CONCEPTS}
    rng = np.random.default_rng(7)
    rand_dir = rng.standard_normal(mean_all.shape[-1]); rand_dir /= np.linalg.norm(rand_dir)
    S = np.linspace(0, 3, 25)
    W = 4
    curves = []
    for st in stim[: a.n_stim_m2]:
        ids = tok(st["text"], return_tensors="pt").input_ids.to(dev)
        T = ids.shape[1]; p = max(2, T // 3)
        H0 = layer_outputs(model, ids, layers).numpy()
        ref = float(np.linalg.norm(H0[L_in, 1:], axis=-1).mean())
        for c in concepts:
            v_in = vec[c][L_in] / np.linalg.norm(vec[c][L_in])
            v_out = vec[c][L_out] / np.linalg.norm(vec[c][L_out])
            v_perp = v_out - (v_out @ v_in) * v_in; v_perp /= np.linalg.norm(v_perp)
            tc = {"direct": [], "orth": [], "random": []}
            for s in S:
                with add_vector(layers[L_in], torch.tensor(v_in * s * ref, dtype=torch.float32), list(range(p, min(T, p + W)))):
                    H1 = layer_outputs(model, ids, layers).numpy()
                hn = rms_normalize(H1[L_out]) / np.sqrt(H1.shape[-1])  # unit-norm rows
                tc["direct"].append(hn @ v_out); tc["orth"].append(hn @ v_perp); tc["random"].append(hn @ rand_dir)
            curves.append({"stim": st["id"], "concept": c, "T": T, "p": p,
                           **{k: np.array(v).tolist() for k, v in tc.items()}})
m2 = {"L_in": L_in, "L_out": L_out, "window": W, "S": S.tolist(), "seconds": None}
res = {}
for kind in ("direct", "orth", "random"):
    fits, during, post, pers = [], [], [], []
    for cv in curves:
        X = np.array(cv[kind]); p = cv["p"]; T = cv["T"]
        d = X - X[0]                                   # subtract s=0 run (same positions)
        r_win = d[:, p:min(T, p + W)].mean(1)
        fits.append(fit_ignition_curve(S, r_win))
        if p + W < T:
            r_post = d[:, p + W:].mean(1)
            pers.append(float(r_post[-1] / r_win[-1]) if r_win[-1] != 0 else float("nan"))
        during.append(r_win)
    during = np.array(during)
    s0s = np.array([f["s0"] for f in fits])
    j = int(np.argmin(np.abs(S - np.nanmedian(s0s))))
    res[kind] = {"beta_norm_median": float(np.nanmedian([f["beta_norm"] for f in fits])),
                 "beta_norm_iqr": [float(np.nanpercentile([f["beta_norm"] for f in fits], 25)), float(np.nanpercentile([f["beta_norm"] for f in fits], 75))],
                 "frac_delta_bic_gt10": float(np.mean([f["delta_bic"] > 10 for f in fits])),
                 "s0_median": float(np.nanmedian(s0s)),
                 "bimodality_coef_at_median_s0": bimodality_coefficient(during[:, j]),
                 "gmm_delta_bic_at_median_s0": gmm_delta_bic(during[:, j]),
                 "persistence_at_smax_median": float(np.nanmedian(pers)) if pers else float("nan"),
                 "readout_at_smax_mean": float(during[:, -1].mean()), "n_curves": len(fits)}
m2["results"] = res
m2["seconds"] = round(time.time() - t1, 1)
(out / "m2_curves.json").write_text(json.dumps(curves))
summary = {"meta": meta, "M1": m1, "M2": m2}
(out / "s0_summary.json").write_text(json.dumps(summary, indent=2, default=float))
print("M2", json.dumps(res, indent=1, default=float))
print("done")
