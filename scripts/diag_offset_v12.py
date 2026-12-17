"""Offset attribution (UNTRACKED, read-only, no training). Calibration C-text only.
C-text = data/wikitext_val_200x128.npy[100:200]; fit = [100:150], eval = [150:200].
Pre-threshold input to the workspace recurrence is u = inp(m), m = top-k candidate mixture of rms(h14).
inp is affine (W = inp.weight, b = inp.bias), so u = W(m - mu) + W mu + b exactly, with mu = mean of m.
Writes results/pilot_v12_diag_fsw/offset_attribution.json only.
"""
import json, sys, time, types, copy
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import pilot_v12 as pv
from lcm import engagement_v12 as eg
from lcm.architectures.build import rms
OUT = ROOT / "results" / "pilot_v12_diag_fsw"
RHO = 0.07027961015701294


def q(x, ps=(0, 5, 25, 50, 75, 95, 100)):
    x = np.asarray(x, dtype=float).ravel()
    return {f"p{p}": float(np.percentile(x, p)) for p in ps} | {"mean": float(x.mean())}


@torch.no_grad()
def mixture(b, h):
    """Replicates build_v12._compute_ws l.305-314: returns rms(h), candidate mixture m (input of inp), u."""
    cfg = b.cfg
    x = h.float(); xn = rms(x); B, T, _ = x.shape
    C = b.cand(xn).view(B, T, cfg.n_cand, cfg.m); s = b.sal(C).squeeze(-1)
    top = s.topk(cfg.k_sel, dim=-1).indices
    mask = torch.full_like(s, float("-inf")).scatter(-1, top, 0.0)
    a = torch.softmax(s + mask, dim=-1)
    m = (a.unsqueeze(-1) * C).sum(-2)
    return xn, m, b.inp(m)


def cos(a, b):
    return float(torch.dot(a, b) / (a.norm() * b.norm()).clamp_min(1e-12))


@torch.no_grad()
def attribute(b, hfit, hev, dev, name):
    Wt, bb, th = b.inp.weight.detach().cpu().float(), b.inp.bias.detach().cpu().float(), b.theta.detach().cpu().float()
    fit = {k: [] for k in ("xn", "m")}; ev = {k: [] for k in ("xn", "m", "u")}
    rep = 0.0
    for hs, store in ((hfit, fit), (hev, ev)):
        for hh in hs:
            xn, m, u = mixture(b, hh.to(dev))
            rep = max(rep, float((u - (m @ Wt.to(dev).T + bb.to(dev))).abs().max()))
            store["xn"].append(xn[:, 1:].cpu()); store["m"].append(m[:, 1:].cpu())
            if "u" in store: store["u"].append(u[:, 1:].cpu())
    XN_f = torch.cat(fit["xn"]).reshape(-1, fit["xn"][0].shape[-1]); M_f = torch.cat(fit["m"]).reshape(-1, M_w := fit["m"][0].shape[-1])
    XN_e = torch.cat(ev["xn"]).reshape(-1, XN_f.shape[-1]); M_e = torch.cat(ev["m"]).reshape(-1, M_w)
    U_e = torch.cat(ev["u"]).reshape(-1, U_e_ := ev["u"][0].shape[-1])
    mu_m, mu_h = M_f.mean(0), XN_f.mean(0)
    Wmu = Wt @ mu_m
    off = Wmu + bb
    Wc = (M_e - mu_m) @ Wt.T
    ident = float((U_e - (Wc + off)).abs().max())
    # nonlinear route: W_eff applied to rms(h14) is NOT affine; report the input-space shares for context
    def const_share(Z):
        mu = Z.mean(0); return float((mu ** 2).sum() * Z.shape[0] / (Z ** 2).sum())
    var_u = float(((U_e - U_e.mean(0)) ** 2).sum()); var_c = float(((Wc - Wc.mean(0)) ** 2).sum())
    spread = Wc.std(0); denom = (off - th).abs()
    ratio = spread / denom.clamp_min(1e-12)
    r = {"name": name, "replication_max_abs_err_u_vs_Wm_plus_b": rep, "decomposition_identity_max_abs_err": ident,
         "norms": {"||W mu||": float(Wmu.norm()), "||b||": float(bb.norm()), "||W mu + b||": float(off.norm()),
                   "||W mu + b - theta||": float((off - th).norm()), "||theta||": float(th.norm()),
                   "mean_||W(m-mu)||_over_positions": float(Wc.norm(dim=-1).mean()),
                   "median_||W(m-mu)||": float(Wc.norm(dim=-1).median()),
                   "mean_||u||_over_positions": float(U_e.norm(dim=-1).mean())},
         "cos_Wmu_b": cos(Wmu, bb), "alignment_Wmu_on_b_unit": float(torch.dot(Wmu, bb) / bb.norm()),
         "cross_term_2<Wmu,b>": float(2 * torch.dot(Wmu, bb)),
         "squared_norm_check": {"||Wmu||^2": float(Wmu.norm() ** 2), "||b||^2": float(bb.norm() ** 2),
                                "||Wmu+b||^2": float(off.norm() ** 2)},
         "across_position_variance_share_of_u_carried_by_W(m-mu)": var_c / max(var_u, 1e-30),
         "constant_energy_share": {"u_eval": const_share(U_e), "m_eval (mixture, inp input)": const_share(M_e),
                                   "rms_h14_eval": const_share(XN_e), "m_eval_mean_from_fit_share": float((mu_m ** 2).sum() * M_e.shape[0] / (M_e ** 2).sum())},
         "per_unit_spread_W(m-mu)_over_abs(Wmu+b-theta)": q(ratio),
         "frac_units_ratio_ge_1": float((ratio >= 1).float().mean()),
         "per_unit_spread_W(m-mu)": q(spread), "per_unit_abs(Wmu+b-theta)": q(denom),
         "cos_rms_h14_to_its_fit_mean_eval": float(torch.nn.functional.cosine_similarity(XN_e, mu_h[None], dim=-1).mean()),
         "a": float(b.a), "lam": float(torch.sigmoid(b.sustain_logit)), "theta_mean": float(th.mean())}
    # what-if: test-time replacement of u
    wif = {}
    for label, sub in (("as_trained_u", None), ("u_to_W(m-mu)+b", off - bb), ("u_to_W(m-mu)", off)):
        hk = None
        if sub is not None:
            s_dev = sub.to(dev)
            hk = b.inp.register_forward_hook(lambda mod, i, o, s_dev=s_dev: o - s_dev)
        try:
            bs = [eg.basin_switch(b, hev[j].to(dev), hev[(j + 1) % len(hev)][: hev[j].shape[0]].to(dev), seed=j) for j in range(len(hev))]
            Hs, aw = [], []
            for j in range(len(hev)):
                b.compute(hev[j].to(dev)); wx = b.wstates.clone().cpu()
                b.compute(hev[(j + 1) % len(hev)][: hev[j].shape[0]].to(dev)); wxp = b.wstates.clone().cpu(); b.clear()
                Hs.append(eg.hamming_sign(wx, wxp)[:, 1:].flatten()); aw.append(wx[:, 1:].flatten())
            aw = torch.cat(aw)
            wif[label] = {"F_sw": float(np.mean([x["F_sw"] for x in bs])), "F_noise": float(np.mean([x["F_noise"] for x in bs])),
                          "H_t": q(torch.cat(Hs)), "mean_w_per_unit_median": float(aw.reshape(-1, aw.shape[-1]).mean(0).median()),
                          "frac_abs_w_gt_0.95": float((aw.abs() > 0.95).float().mean()), "mean_w": float(aw.mean())}
        finally:
            if hk is not None: hk.remove()
    r["what_if_eval_set_test_time_only"] = wif
    # baseline on the full C-text (to compare with P1) using same pairing
    return r


@torch.no_grad()
def main():
    t0 = time.time()
    args = types.SimpleNamespace(dry_run=False, device="mps", model="google/gemma-4-E4B", out=str(OUT / "ctx_scratch"))
    ctx = pv.Ctx(args)
    full = ctx.ctext
    assert full.shape[0] == 100
    Lr = ctx.roles["L_r"]; H = []
    for i in range(0, 100, pv.BS):
        st, _ = pv.capture(ctx, ctx.s0, ctx.tens(full[i:i + pv.BS]), [Lr]); H.append(st[Lr])
    hfit = [H[j] for j in range(25) if j < 25]      # batches 0..24 = chunks 0..49 of C-text = file [100:150]
    hev = [H[j] for j in range(25, 50)]             # chunks 50..99 = file [150:200]
    del ctx.model; ctx.model = None; torch.mps.empty_cache(); dev = torch.device("mps")
    res = {"revision": "v12-draft @ a2c39d5 + untracked scripts/diag_offset_v12.py",
           "data": {"fit": "wikitext_val_200x128.npy[100:150] (50 chunks)", "eval": "wikitext_val_200x128.npy[150:200] (50 chunks)",
                    "positions": "1..127 (position 0 excluded, as in the metric)", "pairing": "eval batch j vs j+1 mod 25, seed j"},
           "note_linearity": "u = inp(m) is affine in m, the top-k candidate mixture; u is NOT affine in rms(h14) (top-k selection, softmax). "
                             "The decomposition is therefore done with h := m, the actual input the projection inp sees. "
                             "mu fitted on the fit set only.",
           "runs": {}}
    cks = sorted((ROOT / "results" / "pilot_v12" / "checkpoints").glob("P1_*.pt"))
    for ck in cks:
        st = torch.load(ck, map_location=dev); cfg = st["config"]
        b = ctx.build("S1p", **{k: v for k, v in cfg.items() if k in ("gain_floor", "gain_init")})
        b.load_state_dict(st["build"]); b.eval()
        r = attribute(b, hfit, hev, dev, ck.name); res["runs"][ck.name] = r
        print(ck.name, json.dumps({k: round(v, 3) for k, v in r["norms"].items()}), "cos", round(r["cos_Wmu_b"], 3),
              {k: round(v["F_sw"], 4) for k, v in r["what_if_eval_set_test_time_only"].items()}, flush=True)
        del b; torch.mps.empty_cache()
    torch.manual_seed(90)
    b = ctx.build("S1p", gain_floor=0.0, gain_init=2 * RHO); b.eval()
    r = attribute(b, hfit, hev, dev, "untrained_S1p_s90"); res["runs"]["untrained_S1p_s90"] = r
    print("untrained", json.dumps({k: round(v, 3) for k, v in r["norms"].items()}), "cos", round(r["cos_Wmu_b"], 3),
          {k: round(v["F_sw"], 4) for k, v in r["what_if_eval_set_test_time_only"].items()}, flush=True)
    res["wall_s"] = time.time() - t0; res["written"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    (OUT / "offset_attribution.json").write_text(json.dumps(res, indent=1) + "\n")
    print("done", res["wall_s"])


if __name__ == "__main__":
    main()
