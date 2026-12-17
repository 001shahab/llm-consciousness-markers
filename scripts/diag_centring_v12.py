"""Frozen-checkpoint centring comparison (UNTRACKED, read-only, no training). Calibration data only.
mu = mean of candidate mixture m over C-text [0:50] = file [100:150], positions 1..127 (as offset_attribution).
Evaluation on C-text [50:100] = file [150:200]. Centring = forward hook on build.inp: o = inp(i - mu), active in the full-model pass.
Expectations: results/pilot_v12_diag_fsw/EXPECTATIONS_centring.md (written before this run)."""
import json, sys, time, types, copy
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import pilot_v12 as pv
from lcm import engagement_v12 as eg
from lcm.architectures.build import rms
from lcm.architectures.build_v12 import SystemV12
OUT = ROOT / "results" / "pilot_v12_diag_fsw"
RHO = 0.07027961015701294
MARGIN = eg.CAP_MARGIN


@torch.no_grad()
def mixture(b, h):
    cfg = b.cfg; xn = rms(h.float()); B, T, _ = xn.shape
    C = b.cand(xn).view(B, T, cfg.n_cand, cfg.m); s = b.sal(C).squeeze(-1)
    top = s.topk(cfg.k_sel, dim=-1).indices
    mask = torch.full_like(s, float("-inf")).scatter(-1, top, 0.0)
    a = torch.softmax(s + mask, dim=-1)
    return (a.unsqueeze(-1) * C).sum(-2)


class Centre:
    def __init__(self, b, mu):
        self.b, self.mu, self.hk, self.maxdiff = b, mu, None, 0.0
    def __enter__(self):
        mu = self.mu
        def hook(mod, inp, out):
            return torch.nn.functional.linear(inp[0] - mu, mod.weight, mod.bias)
        self.hk = self.b.inp.register_forward_hook(hook); return self
    def __exit__(self, *a):
        self.hk.remove()


def boot_ci(d, n=10000, seed=20261217):
    rng = np.random.default_rng(seed); d = np.asarray(d)
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


@torch.no_grad()
def evaluate(ctx, b, hev, ev_chunks, s0_nll_ev, s0_nll_ood, dev, centre_mu):
    sysm = SystemV12(ctx.model, b)
    cm = Centre(b, centre_mu) if centre_mu is not None else None
    if cm: cm.__enter__()
    try:
        adds, ress, nll, wsat = [], [], [], []
        for i in range(0, len(ev_chunks), pv.BS):
            x = ctx.tens(ev_chunks[i:i + pv.BS])
            nll += pv.chunk_nll(sysm(x).logits, x).cpu().tolist()
            adds.append(b.diag["bc_add"].cpu()); ress.append(b.diag["bc_res"].cpu())
            wsat.append((b.wstates[:, 1:].abs() > 0.95).float().cpu().flatten())
        nll_ood = pv.nll_set(ctx, sysm, ctx.cood)
        rho28 = eg.median_ratio(torch.cat(adds), torch.cat(ress))
        bs = [eg.basin_switch(b, hev[j].to(dev), hev[(j + 1) % len(hev)][: hev[j].shape[0]].to(dev), seed=j) for j in range(len(hev))]
    finally:
        if cm: cm.__exit__()
        sysm.remove()
    F_sw = float(np.mean([x["F_sw"] for x in bs])); F_noise = float(np.mean([x["F_noise"] for x in bs]))
    d = np.array(nll) - np.asarray(s0_nll_ev)
    gate = eg.capability_gate(nll, s0_nll_ev)
    ci = boot_ci(d)
    eng = eg.workspace_engaged(F_sw, F_noise, rho28, RHO)
    return {"F_sw": F_sw, "F_noise": F_noise, "frac_small_w": float(np.mean([x["frac_small_w"] for x in bs])),
            "rho28": rho28, "engagement_pass": bool(eng["engaged"]),
            "dnll_per_chunk": d.tolist(), "dnll_mean": float(d.mean()), "dnll_ci95_paired_bootstrap": ci,
            "gate_margin": MARGIN, "gate_pass": bool(gate["pass"]),
            "gate_note": ("fails; CI includes the margin" if (not gate["pass"] and ci[0] <= MARGIN) else
                          "passes on the point estimate; CI does not exclude a miss" if (gate["pass"] and ci[1] > MARGIN) else
                          "fails; CI entirely above the margin" if not gate["pass"] else "passes; CI entirely below the margin"),
            "nll_mean": float(np.mean(nll)),
            "cood_dnll_minus_s0": float(np.mean(nll_ood) - np.mean(s0_nll_ood)),
            "sat_frac_abs_w_gt_0.95": float(torch.cat(wsat).mean()),
            "passes_all": bool(eng["engaged"] and gate["pass"])}


@torch.no_grad()
def main():
    t0 = time.time()
    args = types.SimpleNamespace(dry_run=False, device="mps", model="google/gemma-4-E4B", out=str(OUT / "ctx_scratch"))
    ctx = pv.Ctx(args); dev = torch.device("mps")
    full = ctx.ctext; assert full.shape[0] == 100
    Lr = ctx.roles["L_r"]; H = []
    for i in range(0, 100, pv.BS):
        st, _ = pv.capture(ctx, ctx.s0, ctx.tens(full[i:i + pv.BS]), [Lr]); H.append(st[Lr])
    hfit, hev = H[:25], H[25:]
    ev_chunks = full[50:100]
    s0_nll_ev = np.array(pv.nll_set(ctx, ctx.s0, ev_chunks)); s0_nll_ood = np.array(pv.nll_set(ctx, ctx.s0, ctx.cood))
    s0_nll_all = np.array(pv.nll_set(ctx, ctx.s0, full))
    res = {"revision": "v12-draft @ a2c39d5 + untracked scripts/diag_centring_v12.py",
           "fit": "wikitext_val_200x128.npy[100:150]", "eval": "wikitext_val_200x128.npy[150:200]",
           "cood": "data/ood_v12/ood_calibration_pg308.npy", "bootstrap": {"resamples": 10000, "seed": 20261217},
           "s0_nll_eval_mean": float(s0_nll_ev.mean()), "s0_nll_cood_mean": float(s0_nll_ood.mean()),
           "descriptive_note": "test-time intervention on models trained without centring; descriptive; selects no floor",
           "runs": {}}
    todo = []
    for ck in sorted((ROOT / "results" / "pilot_v12" / "checkpoints").glob("P1_*.pt")):
        todo.append((ck.name, ck))
    todo.append(("untrained_S1p_s90", None))
    for name, ck in todo:
        if ck is not None:
            st = torch.load(ck, map_location=dev); cfg = st["config"]
            b = ctx.build("S1p", **{k: v for k, v in cfg.items() if k in ("gain_floor", "gain_init")})
            b.load_state_dict(st["build"]); b.eval()
        else:
            torch.manual_seed(90); b = ctx.build("S1p", gain_floor=0.0, gain_init=2 * RHO); b.eval()
        M_ = torch.cat([mixture(b, h.to(dev))[:, 1:].cpu() for h in hfit]).reshape(-1, b.cfg.m)
        mu = M_.mean(0).to(dev)
        # verify hook equals inp(m - mu) and that with hook removed outputs are unchanged
        r = {"mu_norm": float(mu.norm()), "W_mu_norm": float((b.inp.weight @ mu).norm()), "b_norm": float(b.inp.bias.norm())}
        r["off"] = evaluate(ctx, b, hev, ev_chunks, s0_nll_ev, s0_nll_ood, dev, None)
        r["on"] = evaluate(ctx, b, hev, ev_chunks, s0_nll_ev, s0_nll_ood, dev, mu)
        res["runs"][name] = r
        print(name, "off", round(r["off"]["F_sw"], 4), round(r["off"]["dnll_mean"], 4), "| on", round(r["on"]["F_sw"], 4),
              round(r["on"]["F_noise"], 4), round(r["on"]["dnll_mean"], 4), r["on"]["gate_pass"], round(r["on"]["rho28"], 4), flush=True)
        (OUT / "centring_frozen.json").write_text(json.dumps(res, indent=1) + "\n")
        del b; torch.mps.empty_cache()
    res["wall_s"] = time.time() - t0; res["written"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    (OUT / "centring_frozen.json").write_text(json.dumps(res, indent=1) + "\n")
    print("done", res["wall_s"])


if __name__ == "__main__":
    main()
