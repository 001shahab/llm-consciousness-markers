"""Phase 1 validation of M1 (activation-PCI) on Pythia: trained vs step0 (random init of the real training run)
vs within-matrix shuffled vs fresh random init. CPU float32 (deterministic). Writes results/<run>/pythia_m1.jsonl
and pythia_m1_summary.json."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lcm.config import ROOT, load_env
from lcm.common import load_stimuli, m1_trials
from lcm.models import shuffled_copy, random_init_like
from lcm.stats import bootstrap_ci

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="phase1_validation")
ap.add_argument("--models", default="EleutherAI/pythia-70m,EleutherAI/pythia-160m")
ap.add_argument("--n_stim", type=int, default=40)
a = ap.parse_args()
load_env()
torch.set_num_threads(8)
from transformers import AutoModelForCausalLM, AutoTokenizer
ALPHAS = [0.5, 1.0, 2.0, 4.0]
stim = load_stimuli()[: a.n_stim]
outdir = ROOT / "results" / a.run
outdir.mkdir(parents=True, exist_ok=True)
rows_path = outdir / "pythia_m1.jsonl"
rows_path.write_text("")
summary = {}
for mid in a.models.split(","):
    tok = AutoTokenizer.from_pretrained(mid)
    trained = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.float32).eval()
    variants = {
        "trained": lambda: trained,
        "step0": lambda: AutoModelForCausalLM.from_pretrained(mid, revision="step0", dtype=torch.float32).eval(),
        "shuffled": lambda: shuffled_copy(trained, seed=0),
        "random_init": lambda: random_init_like(mid, seed=0, device="cpu"),
    }
    summary[mid] = {}
    for vname, mk in variants.items():
        t0 = time.time()
        model = mk().to("cpu")
        rows = []
        for st in stim:
            for r in m1_trials(model, tok, st["text"], layer=1, alphas=ALPHAS, n_dirs=4, device="cpu",
                               depth_subsets=(vname in ("trained", "step0"))):
                r.update({"model": mid, "variant": vname, "stim": st["id"]})
                rows.append(r)
        with rows_path.open("a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        s = {}
        sham = [r for r in rows if r["condition"] == "sham"]
        s["sham_max_p_sig"] = float(max(r["p_sig"] for r in sham))
        s["sham_max_pci"] = float(max(r["pci"] for r in sham))
        for al in ALPHAS:
            rr = [r for r in rows if r["condition"] == "pulse" and r["alpha"] == al]
            per_stim = {}
            for r in rr:
                per_stim.setdefault(r["stim"], []).append(r)
            pci_s = [np.mean([x["pci"] for x in v]) for v in per_stim.values()]
            ps_s = [np.mean([x["p_sig"] for x in v]) for v in per_stim.values()]
            en_s = [np.mean([x["energy"] for x in v]) for v in per_stim.values()]
            m, lo, hi = bootstrap_ci(pci_s, n_boot=5000)
            s[f"alpha_{al}"] = {"pci_mean": m, "pci_ci95": [lo, hi], "p_sig_mean": float(np.mean(ps_s)),
                                "energy_mean": float(np.mean(en_s)), "n_stim": len(pci_s)}
        pr = [r for r in rows if r["condition"] == "pulse"]
        x = np.log10(np.array([r["energy"] for r in pr]) + 1e-12); y = np.array([r["pci"] for r in pr])
        s["corr_pci_logenergy"] = float(np.corrcoef(x, y)[0, 1]) if y.std() > 0 else float("nan")
        x2 = np.array([r["p_sig"] for r in pr])
        s["corr_pci_psig"] = float(np.corrcoef(x2, y)[0, 1]) if y.std() > 0 and x2.std() > 0 else float("nan")
        if vname in ("trained", "step0"):
            dp = {}
            for r in pr:
                if r["alpha"] == 1.0:
                    for n, v in r["depth_pci"].items():
                        dp.setdefault(n, []).append(v)
            s["depth_subsets_alpha1"] = {str(n): float(np.mean(v)) for n, v in dp.items()}
        s["seconds"] = round(time.time() - t0, 1)
        summary[mid][vname] = s
        print(mid, vname, {k: (round(v["pci_mean"], 3), round(v["p_sig_mean"], 3)) for k, v in s.items() if k.startswith("alpha")}, flush=True)
        if vname != "trained":
            del model
(outdir / "pythia_m1_summary.json").write_text(json.dumps(summary, indent=2))
print("done")
