"""Phase 1 validation of M1, M2, M4 on hand-built systems with known ground truth.
Writes results/<run>/toy_validation.json. All numbers in VALIDATION.md come from this file."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lcm.config import ROOT
from lcm.toy import recurrent_W, run_recurrent, bistable_unit, linear_unit
from lcm.metrics.pci import response_z, pci_from_z, rank1_surrogate, local_surrogate
from lcm.metrics.lz import pci_from_binary
from lcm.metrics.ignition import fit_ignition_curve, bimodality_coefficient, gmm_delta_bic, persistence
from lcm.metrics.metad import fit_meta_d_mle, simulate_counts

ap = argparse.ArgumentParser(); ap.add_argument("--run", default="phase1_validation"); a = ap.parse_args()
out = {}
SEEDS = range(10)
KINDS = ["complex", "modular", "local", "stereotyped"]

def toy_pci(kind, seed, amp=2.0, tau=3.0):
    W = recurrent_W(kind, n=64, seed=seed)
    kw = dict(drive_seed=seed + 100, pulse_units=np.arange(8))
    X0 = run_recurrent(W, amp=0.0, **kw); X1 = run_recurrent(W, amp=amp, **kw)
    Z = response_z(X0, X1, t0=10, Q=None, normalize=False)
    return Z, pci_from_z(Z, tau)

# M1a: network classes
m1 = {}
for k in KINDS:
    rs = [toy_pci(k, s)[1] for s in SEEDS]
    m1[k] = {f: [float(getattr(r, f)) for r in rs] for f in ("pci", "p_sig", "energy")}
    m1[k]["mean_pci"] = float(np.mean(m1[k]["pci"])); m1[k]["mean_p_sig"] = float(np.mean(m1[k]["p_sig"]))
out["M1_network_classes"] = m1
# M1b: sham
W = recurrent_W("complex", seed=0); X0 = run_recurrent(W, amp=0.0)
out["M1_sham"] = pci_from_z(response_z(X0, X0.copy(), t0=10, Q=None, normalize=False)).as_dict()
# M1c: amplitude sweep
sweep = {}
for k in ["complex", "local", "stereotyped"]:
    sweep[k] = {str(amp): {"pci": float(np.mean([toy_pci(k, s, amp)[1].pci for s in SEEDS])),
                           "p_sig": float(np.mean([toy_pci(k, s, amp)[1].p_sig for s in SEEDS])),
                           "energy": float(np.mean([toy_pci(k, s, amp)[1].energy for s in SEEDS]))}
                for amp in (0.5, 1.0, 2.0, 4.0, 8.0)}
out["M1_amplitude_sweep"] = sweep
# M1d: norm-matched surrogates of the complex responses
sur = {"original": [], "rank1_same_norm": [], "local_same_norm": []}
for s in SEEDS:
    Z, r = toy_pci("complex", s)
    sur["original"].append(r.pci)
    sur["rank1_same_norm"].append(pci_from_z(rank1_surrogate(Z)).pci)
    sur["local_same_norm"].append(pci_from_z(local_surrogate(Z, seed=s)).pci)
out["M1_norm_matched_surrogates"] = {k: {"mean": float(np.mean(v)), "values": [float(x) for x in v]} for k, v in sur.items()}
# M1e: size invariance of the normaliser on random binary matrices (depth/size control)
rng = np.random.default_rng(0)
out["M1_random_binary_size"] = {str(n): float(pci_from_binary(rng.random((n, 40)) < 0.3)) for n in (32, 128, 512, 2048)}

# M2: bistable (ignition-like) vs leaky linear
s_grid = np.linspace(0, 1.5, 31)
def curve(fn):
    return np.array([np.mean([fn(s, seed=k)[10:20].mean() for k in range(40)]) for s in s_grid])
rb, rl = curve(bistable_unit), curve(linear_unit)
fb, fl = fit_ignition_curve(s_grid, rb), fit_ignition_curve(s_grid, rl)
s_thr = fb["s0"]
trials_b = np.array([bistable_unit(s_thr, seed=k)[10:20].mean() for k in range(400)])
s_thr_l = float(s_grid[np.argmin(np.abs(rl - np.median(rl)))])
trials_l = np.array([linear_unit(s_thr_l, seed=k)[10:20].mean() for k in range(400)])
out["M2"] = {
    "bistable": {**{k: fb[k] for k in ("beta_norm", "s0", "delta_bic")},
                 "bimodality_coef_at_threshold": bimodality_coefficient(trials_b),
                 "gmm_delta_bic_at_threshold": gmm_delta_bic(trials_b),
                 "persistence_at_max": float(np.mean([persistence(bistable_unit(1.5, seed=k), 10, 20, post_len=15)["persistence"] for k in range(40)]))},
    "linear": {**{k: fl[k] for k in ("beta_norm", "s0", "delta_bic")},
               "bimodality_coef_at_mid": bimodality_coefficient(trials_l),
               "gmm_delta_bic_at_mid": gmm_delta_bic(trials_l),
               "persistence_at_max": float(np.mean([persistence(linear_unit(1.5, seed=k), 10, 20, post_len=15)["persistence"] for k in range(40)]))},
}
# M4: meta-d' recovery
rec = []
for d in (1.0, 2.0):
    for cn in (0.0, 0.5, 1.0):
        for n in (200, 2000):
            fits = [fit_meta_d_mle(*simulate_counts(d, n, conf_noise=cn, seed=s)) for s in range(10)]
            rec.append({"true_d": d, "conf_noise": cn, "n_per_stim": n,
                        "d_prime_mean": float(np.mean([f["d_prime"] for f in fits])),
                        "meta_d_mean": float(np.mean([f["meta_d"] for f in fits])),
                        "m_ratio_mean": float(np.mean([f["m_ratio"] for f in fits])),
                        "m_ratio_sd": float(np.std([f["m_ratio"] for f in fits], ddof=1))})
out["M4_recovery"] = rec
p = ROOT / "results" / a.run / "toy_validation.json"
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(out, indent=2))
print(json.dumps({"M1": {k: (round(v["mean_pci"], 3), round(v["mean_p_sig"], 3)) for k, v in m1.items()},
                  "M1_surr": {k: round(v["mean"], 3) for k, v in out["M1_norm_matched_surrogates"].items()},
                  "M2": out["M2"]}, indent=1, default=float))
