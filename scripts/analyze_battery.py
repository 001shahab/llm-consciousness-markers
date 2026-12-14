"""Phase 3 pre-registered analysis (PROTOCOL v1.0 section 7). Reads results/<run>/<tag>/instances/*.json and writes
STATS.json, tables (.csv/.tex/.md) and figures to results/<run>/<tag>/."""
from __future__ import annotations
import argparse, json, sys, time
_T0=time.time()
def log(*x):
    print(f"[{time.time()-_T0:7.1f}s]", *x, flush=True)
from pathlib import Path
import numpy as np
from scipy.stats import norm
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lcm.config import ROOT
from lcm.stats import paired_permutation, holm, bootstrap_ci, cohens_dz, tost_paired
from lcm.metrics.metad import fit_meta_d_mle
from lcm.metrics.ignition import gmm_delta_bic

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="phase3_battery"); ap.add_argument("--tag", default="gemma")
ap.add_argument("--nboot", type=int, default=2000)
a = ap.parse_args()
D = ROOT / "results" / a.run / a.tag
I = {p.stem: json.loads(p.read_text()) for p in sorted((D / "instances").glob("*.json"))}
SEEDS = [0, 1, 2]
rng = np.random.default_rng(0)


def insts(sysname):
    if sysname == "S0":
        return ["S0"] if "S0" in I else []
    return [f"{sysname}_s{s}" for s in SEEDS if f"{sysname}_s{s}" in I]


# ---------- per-item marker tables (seed-averaged) ----------
def m1_item(inst, tau=1.5):
    by = {}
    for r in I[inst]["m1"]:
        if r["dir"] < 0:
            continue
        by.setdefault(r["stim"], []).append((r[f"pci_t{tau}"], np.log10(r["energy"] + 1e-12)))
    return {k: np.mean(v, 0) for k, v in by.items()}


def sys_item(sysname, fn):
    vals = [fn(i) for i in insts(sysname)]
    if not vals:
        return {}
    keys = set(vals[0]).intersection(*[set(v) for v in vals[1:]])
    return {k: np.mean([v[k] for v in vals], 0) for k in keys}


def persist_item(inst):
    by = {}
    for c in I[inst]["m2_curves"]:
        if c["gated"] and c.get("persistence") is not None and np.isfinite(c["persistence"]):
            by.setdefault(c["stim"], []).append(c["persistence"])
    return {k: np.array([np.mean(v)]) for k, v in by.items()}


def m3_item(inst):
    return {r["stim"]: np.array([r["target"] - r["mask_lag1"], (r["target"] - r["mask_lag1"]) - (r["target"] - r["mask_lag4"])]) for r in I[inst]["m3"]}


def paired(x, y, idx=0):
    ks = sorted(set(x) & set(y))
    return np.array([x[k][idx] for k in ks]), np.array([y[k][idx] for k in ks])


def contrast(xa, xb, alt="greater"):
    obs, p = paired_permutation(xa, xb, alternative=alt)
    m, lo, hi = bootstrap_ci(xa - xb, n_boot=a.nboot)
    return {"n": int(len(xa)), "mean_a": float(xa.mean()), "mean_b": float(xb.mean()), "diff": m, "ci95": [lo, hi],
            "p_one_sided": p, "d_z": cohens_dz(xa, xb)}


def energy_adjusted(A, B):
    """Residualise PCI on log-energy with one pooled OLS over both systems' items; return per-item residual pairs."""
    ks = sorted(set(A) & set(B))
    pa = np.array([A[k][0] for k in ks]); ea = np.array([A[k][1] for k in ks])
    pb = np.array([B[k][0] for k in ks]); eb = np.array([B[k][1] for k in ks])
    X = np.concatenate([ea, eb]); Y = np.concatenate([pa, pb])
    beta = np.polyfit(X, Y, 1)
    return pa - np.polyval(beta, ea), pb - np.polyval(beta, eb), float(beta[0])


S = {"instances": sorted(I)}
# ---------- H1 ----------
H1 = {}
for tau in (1.5, 2.0, 3.0):
    A = sys_item("Sfull", lambda i: m1_item(i, tau))
    fam = {}
    for ctl in ("S0", "C1", "C2", "C3"):
        B = sys_item(ctl, lambda i: m1_item(i, tau))
        if not A or not B:
            continue
        ra, rb, slope = energy_adjusted(A, B)
        res = contrast(ra, rb)
        res["energy_slope"] = slope
        res["raw"] = contrast(*paired(A, B))
        res["energy_diff_log10"] = contrast(*paired(A, B, 1), alt="two-sided")
        fam[f"Sfull_vs_{ctl}"] = res
    if fam:
        adj = holm([v["p_one_sided"] for v in fam.values()])
        for (k, v), p in zip(fam.items(), adj):
            v["p_holm"] = float(p)
            v["tost_sesoi0.05"] = tost_paired(*[np.array(x) for x in (energy_adjusted(A, sys_item(k.split('_vs_')[1], lambda i: m1_item(i, tau)))[:2])], sesoi=0.05)
    H1[f"tau{tau}"] = fam
log("H1 done"); S["H1"] = H1
S["M1_descriptive"] = {s: {"pci_t1.5_mean": float(np.mean([v[0] for v in sys_item(s, m1_item).values()])) if insts(s) else None,
                           "log10_energy_mean": float(np.mean([v[1] for v in sys_item(s, m1_item).values()])) if insts(s) else None}
                       for s in ("S0", "S1", "S2", "S3", "S4", "Sfull", "C1", "C2", "C3", "C4", "LES", "C5")}

# ---------- H2 ----------
fam = {}
for sa, sb in (("S1", "S0"), ("S1", "C1"), ("Sfull", "S0"), ("Sfull", "C1"), ("Sfull", "C4")):
    A, B = sys_item(sa, persist_item), sys_item(sb, persist_item)
    if A and B:
        fam[f"persistence_{sa}_vs_{sb}"] = contrast(*paired(A, B))
if fam:
    for (k, v), p in zip(fam.items(), holm([v["p_one_sided"] for v in fam.values()])):
        v["p_holm"] = float(p)


def bimod(sysname):
    per = []
    for inst in insts(sysname):
        m = I[inst]["m2"]
        per.append(m.get("gmm_dbic", np.nan))
    # bootstrap over items: resample stimuli, recompute dBIC per seed at that seed's s0 index, average
    items = sorted({c["stim"] for c in I[insts(sysname)[0]]["m2_curves"]}) if insts(sysname) else []
    S_GRID = np.linspace(0, 3, 13)
    boots = []
    for _ in range(300):
        pick = rng.choice(items, len(items), replace=True)
        vals = []
        for inst in insts(sysname):
            g = [c for c in I[inst]["m2_curves"] if c["gated"]]
            if len(g) < 6:
                continue
            j = int(np.argmin(np.abs(S_GRID - np.nanmedian([c["s0"] for c in g]))))
            byst = {}
            for c in g:
                byst.setdefault(c["stim"], []).append(c["win"][j])
            v = np.concatenate([byst[s] for s in pick if s in byst])
            vals.append(gmm_delta_bic(v, n_iter=60))
        boots.append(np.nanmean(vals) if vals else np.nan)
    b = np.array(boots)
    return {"per_seed": [float(x) for x in per], "mean": float(np.nanmean(per)) if per else None,
            "ci95": [float(np.nanquantile(b, 0.025)), float(np.nanquantile(b, 0.975))] if len(b) else None,
            "boot": b}


BM = {s: bimod(s) for s in ("S0", "S1", "Sfull", "C1", "C4") if insts(s)}
H2b = {}
for s in ("S1", "Sfull"):
    if s in BM and "S0" in BM:
        diff = BM[s]["boot"] - BM["S0"]["boot"]
        H2b[f"bimodality_{s}"] = {"gmm_dbic_mean": BM[s]["mean"], "per_seed": BM[s]["per_seed"], "ci95": BM[s]["ci95"],
                                   "criterion_dbic_gt10_and_ci_lo_gt0": bool(BM[s]["mean"] is not None and BM[s]["mean"] > 10 and BM[s]["ci95"][0] > 0),
                                   "diff_vs_S0_ci95": [float(np.nanquantile(diff, 0.025)), float(np.nanquantile(diff, 0.975))],
                                   "p_boot_le0_vs_S0": float(np.nanmean(diff <= 0))}
log("H2 done"); S["H2"] = {"persistence": fam, "bimodality": H2b,
           "bimodality_all": {k: {kk: vv for kk, vv in v.items() if kk != "boot"} for k, v in BM.items()},
           "m2_summary": {inst: I[inst]["m2"] for inst in I}}

# ---------- H3 ----------
fam = {}
A = sys_item("Sfull", m3_item)
for ctl in ("C1", "S0"):
    B = sys_item(ctl, m3_item)
    if A and B:
        fam[f"masking_lag1_Sfull_vs_{ctl}"] = contrast(*paired(A, B, 0))
        fam[f"lagdep_Sfull_vs_{ctl}"] = contrast(*paired(A, B, 1))
if A:
    x = np.array([v[1] for v in A.values()])
    fam["lagdep_Sfull_gt0"] = contrast(x, np.zeros_like(x))
if fam:
    for (k, v), p in zip(fam.items(), holm([v["p_one_sided"] for v in fam.values()])):
        v["p_holm"] = float(p)
log("H3 done"); S["H3"] = fam


# ---------- H4 ----------
def auc(ctl, inj):
    c = np.asarray(ctl); j = np.asarray(inj)
    return float(((j[:, None] > c[None, :]).mean() + 0.5 * (j[:, None] == c[None, :]).mean()))



def pooled_trials(sysname):
    rows = []
    for inst in insts(sysname):
        t = I[inst]["m4_trials_by_chunk"]
        e = I[inst]["m4_counts"]["edges"]
        conf = np.array(t["conf"])
        cb = np.clip(np.searchsorted(e, conf, side="right") + 1, 1, 4)
        rows.append(np.stack([np.array(t["chunk"]), np.array(t["o"]), np.array(t["resp"]), cb], 1))
    return np.concatenate(rows) if rows else None


def counts(tr):
    K = 4
    o = tr[:, 1].astype(int); resp = tr[:, 2].astype(int); cb = tr[:, 3].astype(int)
    idx = np.where(resp == 1, K + cb - 1, K - cb)
    s1 = np.bincount(idx[o == 0], minlength=2 * K).astype(float)
    s2 = np.bincount(idx[o == 1], minlength=2 * K).astype(float)
    return s1, s2


def fit_m4(tr, n_starts=6):
    """PROTOCOL v1.0 rule: if confidence takes a single value (one bin for all trials), the type-2 ROC is the chance
    diagonal, so meta-d' := 0 and M-ratio := 0 (the MLE is unidentifiable there)."""
    if len(np.unique(tr[:, 3])) == 1:
        from lcm.metrics.metad import type1_sdt
        d1, c1, _, _ = type1_sdt(*counts(tr))
        return {"d_prime": d1, "c": c1, "meta_d": 0.0, "m_ratio": 0.0, "degenerate_confidence": True}
    return fit_meta_d_mle(*counts(tr), n_starts=n_starts)


def type2_auroc(sysname):
    a_ = []
    for inst in insts(sysname):
        t = I[inst]["m4_trials_by_chunk"]
        corr = np.array(t["o"]) == np.array(t["resp"]); conf = np.array(t["conf"])
        if corr.all() or (~corr).all():
            continue
        a_.append(auc(conf[~corr], conf[corr]))
    return float(np.mean(a_)) if a_ else None


def m4_boot(sysname, nb=200):
    tr = pooled_trials(sysname)
    if tr is None:
        return None
    est = fit_m4(tr)
    chunks_ = np.unique(tr[:, 0]); by = {c: tr[tr[:, 0] == c] for c in chunks_}
    bs = []
    for _ in range(nb):
        pick = rng.choice(chunks_, len(chunks_), replace=True)
        f = fit_m4(np.concatenate([by[c] for c in pick]), n_starts=2)
        bs.append((f["d_prime"], f["meta_d"], f["m_ratio"]))
    return est, np.array(bs)


log("H4 start"); M4 = {s: m4_boot(s) for s in ("S0", "S3", "Sfull", "LES", "C1") if insts(s)}
H4 = {"estimates": {s: {**{k: v[0][k] for k in ("d_prime", "meta_d", "m_ratio")},
                        "m_ratio_ci95": [float(np.quantile(v[1][:, 2], .025)), float(np.quantile(v[1][:, 2], .975))],
                        "d_prime_ci95": [float(np.quantile(v[1][:, 0], .025)), float(np.quantile(v[1][:, 0], .975))]}
                    for s, v in M4.items() if v}}
for s_ in M4:
    if M4[s_]:
        H4["estimates"][s_]["type2_auroc"] = type2_auroc(s_)
        H4["estimates"][s_]["degenerate_confidence"] = bool(M4[s_][0].get("degenerate_confidence", False))
fam = {}
for s in ("S3", "Sfull"):
    if s in M4 and "S0" in M4:
        d = M4[s][1][:, 2] - M4["S0"][1][:, 2]
        fam[f"m_ratio_{s}_gt_S0"] = {"diff": float(M4[s][0]["m_ratio"] - M4["S0"][0]["m_ratio"]),
                                     "ci95": [float(np.quantile(d, .025)), float(np.quantile(d, .975))], "p_one_sided": float(np.mean(d <= 0))}
if fam:
    for (k, v), p in zip(fam.items(), holm([v["p_one_sided"] for v in fam.values()])):
        v["p_holm"] = float(p)
if "LES" in M4 and "Sfull" in M4:
    dd = M4["LES"][1][:, 0] - M4["Sfull"][1][:, 0]
    dm = M4["LES"][1][:, 1] - M4["Sfull"][1][:, 1]
    lo, hi = np.quantile(dd, [0.05, 0.95])
    fam["lesion_dprime_equivalence_sesoi0.2"] = {"diff": float(M4["LES"][0]["d_prime"] - M4["Sfull"][0]["d_prime"]), "ci90": [float(lo), float(hi)], "equivalent": bool(lo > -0.2 and hi < 0.2)}
    fam["lesion_meta_d_drop"] = {"diff": float(M4["LES"][0]["meta_d"] - M4["Sfull"][0]["meta_d"]), "ci95": [float(np.quantile(dm, .025)), float(np.quantile(dm, .975))], "p_one_sided": float(np.mean(dm >= 0))}
H4["tests"] = fam
log("H4 done"); S["H4"] = H4


# ---------- H5 ----------
def m5_rows(sysname):
    by = {}
    for inst in insts(sysname):
        for r in I[inst]["m5"]:
            by.setdefault(r["stim"], []).append((r["det_ctl"], r["det_inj"], float(r["correct_id"])))
    return {k: np.mean(v, 0) for k, v in by.items()}


def dprime_auc(au):
    au = min(max(au, 1e-4), 1 - 1e-4)
    return float(np.sqrt(2) * norm.ppf(au))


H5 = {"systems": {}}
R5 = {s: m5_rows(s) for s in ("S0", "S3", "S4", "Sfull", "C1") if insts(s)}
for s, rr in R5.items():
    ks = sorted(rr); c = np.array([rr[k][0] for k in ks]); j = np.array([rr[k][1] for k in ks]); idc = np.array([rr[k][2] for k in ks])
    H5["systems"][s] = {"auc": auc(c, j), "d_auc": dprime_auc(auc(c, j)), "yes_rate_ctl": float((c > 0).mean()),
                        "yes_rate_inj": float((j > 0).mean()), "identification_acc": float(idc.mean()), "chance_id": 1 / 12, "n": len(ks)}
fam = {}
for ctl in ("S0", "C1"):
    if "Sfull" in R5 and ctl in R5:
        ks = sorted(set(R5["Sfull"]) & set(R5[ctl]))
        bs = []
        for _ in range(a.nboot):
            pick = rng.choice(ks, len(ks), replace=True)
            da = dprime_auc(auc([R5["Sfull"][k][0] for k in pick], [R5["Sfull"][k][1] for k in pick]))
            db = dprime_auc(auc([R5[ctl][k][0] for k in pick], [R5[ctl][k][1] for k in pick]))
            bs.append(da - db)
        bs = np.array(bs)
        fam[f"d_auc_Sfull_vs_{ctl}"] = {"diff": H5["systems"]["Sfull"]["d_auc"] - H5["systems"][ctl]["d_auc"],
                                        "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], "p_one_sided": float(np.mean(bs <= 0))}
if fam:
    for (k, v), p in zip(fam.items(), holm([v["p_one_sided"] for v in fam.values()])):
        v["p_holm"] = float(p)
H5["tests"] = fam
log("H5 done"); S["H5"] = H5


# ---------- H6 ----------
def phi_boot(sysname, nb=300):
    from importlib import import_module
    sts = [np.load(D / "instances" / f"{i}_m6states.npy") for i in insts(sysname)]
    if not sts:
        return None
    n = sts[0].shape[0]

    def phi(S_, idx):
        X = np.vstack([S_[i][:-1] for i in idx]); Y = np.vstack([S_[i][1:] for i in idx])
        def ld(A_):
            C = np.cov(A_, rowvar=False) + 1e-6 * np.eye(A_.shape[1])
            return float(np.sum(np.log(np.clip(np.linalg.eigvalsh(C), 1e-12, None))))
        mi = lambda X_, Y_: 0.5 * (ld(X_) + ld(Y_) - ld(np.hstack([X_, Y_])))
        return mi(X, Y) - sum(mi(X[:, k * 8:(k + 1) * 8], Y[:, k * 8:(k + 1) * 8]) for k in range(4))
    est = float(np.mean([phi(s, np.arange(n)) for s in sts]))
    picks = [rng.choice(n, n, replace=True) for _ in range(nb)]
    return est, picks, sts, phi


P6 = {s: phi_boot(s) for s in ("S0", "Sfull", "C1", "S1", "C2", "C3") if insts(s)}
H6 = {"phi_wms": {s: v[0] for s, v in P6.items() if v}}
if "Sfull" in P6 and "C1" in P6:
    _, picks, sa, phi = P6["Sfull"]; _, _, sb, _ = P6["C1"]
    d = np.array([np.mean([phi(s, pk) for s in sa]) - np.mean([phi(s, pk) for s in sb]) for pk in picks[:200]])
    H6["Sfull_vs_C1"] = {"diff": H6["phi_wms"]["Sfull"] - H6["phi_wms"]["C1"], "ci95": [float(np.quantile(d, .025)), float(np.quantile(d, .975))],
                         "p_one_sided": float(np.mean(d <= 0))}
log("H6 done"); S["H6"] = H6

# ---------- H7 ----------
H7 = {}
if insts("C5") and insts("Sfull"):
    A, B = sys_item("Sfull", m1_item), sys_item("C5", m1_item)
    H7["pci_t1.5"] = tost_paired(*paired(A, B), sesoi=0.05)
    A, B = sys_item("Sfull", persist_item), sys_item("C5", persist_item)
    if A and B:
        H7["persistence"] = tost_paired(*paired(A, B), sesoi=0.10)
    nA = np.mean([I[i]["heldout_nll"] for i in insts("Sfull")], 0); nB = np.mean([I[i]["heldout_nll"] for i in insts("C5")], 0)
    H7["heldout_nll_diff_C5_minus_Sfull"] = float((nB - nA).mean())
    H7["behaviour_preserving_tost_log1.02"] = tost_paired(nB, nA, sesoi=float(np.log(1.02)))
log("H7 done"); S["H7"] = H7

# ---------- H8 ----------
H8 = {}
nS0 = np.array(I["S0"]["heldout_nll"]) if "S0" in I else None
for s in ("Sfull", "S1", "S2", "S3", "S4", "C1"):
    if insts(s) and nS0 is not None:
        nA = np.mean([I[i]["heldout_nll"] for i in insts(s)], 0)
        H8[s] = {"nll": float(nA.mean()), "S0_nll": float(nS0.mean()), "ppl_ratio": float(np.exp(nA.mean() - nS0.mean())),
                 "tost_log1.02": tost_paired(nA, nS0, sesoi=float(np.log(1.02)))}
log("H8 done"); S["H8"] = H8


def noninferiority(a_, b_, margin):
    """One-sided paired t-test of H0: mean(a-b) >= margin (a is not worse than b by more than margin)."""
    from scipy.stats import t as tdist
    d = np.asarray(a_) - np.asarray(b_); n = len(d); se = d.std(ddof=1) / np.sqrt(n)
    tstat = (d.mean() - margin) / se
    return {"mean_diff": float(d.mean()), "upper95_one_sided": float(d.mean() + tdist.ppf(0.95, n - 1) * se),
            "p_noninferiority": float(tdist.cdf(tstat, n - 1)), "noninferior": bool(tdist.cdf(tstat, n - 1) < 0.05), "margin": margin}


for s_ in H8:
    nA = np.mean([I[i]["heldout_nll"] for i in insts(s_)], 0)
    H8[s_]["noninferiority_log1.02"] = noninferiority(nA, nS0, float(np.log(1.02)))


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    return o


(D / "STATS.json").write_text(json.dumps(clean(S), indent=2))
print("wrote", D / "STATS.json")
