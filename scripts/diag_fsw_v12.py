"""F_sw diagnostic (UNTRACKED, diagnostic only). Runs the existing engagement_v12 functions UNCHANGED.
  --controls : synthetic controls (CPU), expectations pre-registered in results/pilot_v12_diag_fsw/EXPECTATIONS.md
  --p1       : inspects saved P1 checkpoints on C-text (calibration: data/wikitext_val_200x128.npy[100:200]), same inputs and
               pairing as pilot_v12.ws_evaluate. Never loads confirmatory stimuli, confirmatory OOD or held-out data.
Writes only into results/pilot_v12_diag_fsw/.
"""
import argparse, json, sys, time, types, copy
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from lcm import engagement_v12 as eg
OUT = ROOT / "results" / "pilot_v12_diag_fsw"


def regime(seed, B=2, T=128, W=512, lo=0.5, hi=1.0):
    g = torch.Generator().manual_seed(seed)
    s = torch.randint(0, 2, (W,), generator=g).float() * 2 - 1
    m = lo + (hi - lo) * torch.rand(W, generator=g)
    return (s * m).expand(B, T, W).clone()


def noisy(w, sd, seed):
    g = torch.Generator().manual_seed(seed)
    return w + sd * torch.randn(w.shape, generator=g)


def flipped(w, n, t_from=64, t_to=None):
    w2 = w.clone(); t_to = w.shape[1] if t_to is None else t_to
    w2[:, t_from:t_to, :n] *= -1
    return w2


class Stub:
    def compute(self, h): self.wstates = h.float().clone()
    def clear(self): self.wstates = None


def controls():
    A = regime(1)
    out = {}
    w1 = noisy(A, 0.01, 2); w2 = noisy(flipped(A, 256), 0.01, 3)
    H = eg.hamming_sign(w1, w2)
    out["C1_known_switch"] = {"F_sw": eg.switch_fraction(w1, w2), "expected": 64 / 127,
                              "H_pre_max": float(H[:, 1:64].max()), "H_post_min": float(H[:, 64:].min()), "H_post_max": float(H[:, 64:].max())}
    a1, a2 = noisy(A, 0.01, 4), noisy(A, 0.01, 5)
    out["C2_no_switch"] = {"F_sw": eg.switch_fraction(a1, a2), "expected": 0.0, "H_max": float(eg.hamming_sign(a1, a2).max())}
    out["C3_boundary_51"] = {"F_sw": eg.switch_fraction(A, flipped(A, 51)), "expected": 0.0}
    out["C3_boundary_52"] = {"F_sw": eg.switch_fraction(A, flipped(A, 52)), "expected": 64 / 127}
    out["C4_pos0_only"] = {"F_sw": eg.switch_fraction(A, flipped(A, 256, 0, 1)), "expected": 0.0}
    r1 = eg.basin_switch(Stub(), w1, w2, seed=0)
    out["C5i_basin_switch_switching"] = {**r1, "expected": {"F_sw": 64 / 127, "F_noise": 0.0, "frac_small_w": 0.0}}
    r2 = eg.basin_switch(Stub(), a1, a2, seed=0)
    out["C5ii_basin_switch_stable"] = {**r2, "expected": {"F_sw": 0.0, "F_noise": 0.0, "frac_small_w": 0.0}}
    Z = regime(7, lo=0.0, hi=0.02)
    out["C6_near_zero_units"] = {"F_sw": eg.switch_fraction(Z, noisy(Z, 0.01, 8)), "frac_small_w": eg.small_w_fraction(Z),
                                 "expected": "F_sw > 0.9, frac_small_w = 1.0"}
    ok = (abs(out["C1_known_switch"]["F_sw"] - 64 / 127) < 1e-6 and out["C2_no_switch"]["F_sw"] == 0.0
          and out["C3_boundary_51"]["F_sw"] == 0.0 and abs(out["C3_boundary_52"]["F_sw"] - 64 / 127) < 1e-6
          and out["C4_pos0_only"]["F_sw"] == 0.0 and abs(r1["F_sw"] - 64 / 127) < 1e-6 and r1["F_noise"] == 0.0
          and r1["frac_small_w"] == 0.0 and r2["F_sw"] == 0.0 and r2["F_noise"] == 0.0
          and out["C6_near_zero_units"]["F_sw"] > 0.9)
    out["all_as_expected"] = bool(ok)
    out["written"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    (OUT / "controls.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def q(x, ps=(0, 1, 5, 25, 50, 75, 95, 99, 100)):
    x = np.asarray(x, dtype=float).ravel()
    return {f"p{p}": float(np.percentile(x, p)) for p in ps} | {"mean": float(x.mean())}


@torch.no_grad()
def p1(ckpts):
    import pilot_v12 as pv
    args = types.SimpleNamespace(dry_run=False, device="mps", model="google/gemma-4-E4B", out=str(OUT / "ctx_scratch"))
    t0 = time.time()
    ctx = pv.Ctx(args)
    Lr = ctx.roles["L_r"]
    h = []
    for i in range(0, len(ctx.ctext), pv.BS):
        st, _ = pv.capture(ctx, ctx.s0, ctx.tens(ctx.ctext[i:i + pv.BS]), [Lr])
        h.append(st[Lr])
    ctx.guard()
    print(f"h14 cached: {len(h)} batches, L_r={Lr}, {time.time()-t0:.0f}s", flush=True)
    del ctx.model; ctx.model = None
    torch.mps.empty_cache()
    dev = torch.device("mps")
    res = {"L_r": Lr, "n_pairs": len(h), "ctext": "data/wikitext_val_200x128.npy[100:200]", "runs": {}}
    for ck in ckpts:
        st = torch.load(ck, map_location=dev)
        cfg = st["config"]
        b = ctx.build("S1p", **{k: v for k, v in cfg.items() if k in ("gain_floor", "gain_init")})
        b.load_state_dict(st["build"]); b.eval()
        variants = {"as_trained": b}
        bc = copy.deepcopy(b); bc.cfg.carry = False; variants["test_carry_off"] = bc     # C11 test-time switch
        bl = copy.deepcopy(b); bl.cfg.kind = "C10"; variants["test_input_only_tanh(u-theta)"] = bl  # A unused, one step, no carry
        r = {"gain_floor": cfg["gain_floor"], "a": float(b.a), "theta_mean": float(b.theta.mean()), "theta_sd": float(b.theta.std()),
             "lam": float(torch.sigmoid(b.sustain_logit)), "V_norm": float(b.V.norm()), "U_norm": float(b.U.norm())}
        for vn, bb in variants.items():
            F_sw, F_no, H_all, absw, Ht_mean, temporal, constsign, cosd, udiff, urel, um = [], [], [], [], [], [], [], [], [], [], []
            Hnoise = []
            for j in range(len(h)):
                hx = h[j].to(dev); hxp = h[(j + 1) % len(h)][: h[j].shape[0]].to(dev)
                bs = eg.basin_switch(bb, hx, hxp, seed=j)          # unchanged metric, same pairing as ws_evaluate
                F_sw.append(bs["F_sw"]); F_no.append(bs["F_noise"])
                bb.compute(hx); wx = bb.wstates.clone().cpu()
                bb.compute(hxp); wxp = bb.wstates.clone().cpu()
                g = torch.Generator().manual_seed(j)
                bb.compute(eg.relative_noise(hx, eg.NU, g)); wn = bb.wstates.clone().cpu(); bb.clear()
                H = eg.hamming_sign(wx, wxp)[:, 1:]; H_all.append(H.flatten()); Ht_mean.append(H)
                Hnoise.append(eg.hamming_sign(wx, wn)[:, 1:].flatten())
                absw.append(wx[:, 1:].abs().flatten())
                temporal.append((torch.sign(wx[:, 2:]) != torch.sign(wx[:, 1:-1])).float().mean(-1).flatten())
                constsign.append((torch.sign(wx[:, 1:]) == torch.sign(wx[:, 1:2])).all(1).float().mean())
                cosd.append(torch.nn.functional.cosine_similarity(wx[:, 1:], wxp[:, 1:], dim=-1).flatten())
                if vn == "as_trained":
                    # (a) input separation at the workspace input: u(x) vs u(x') via the build's own input path (C10: w = tanh(u - theta))
                    pass
            H_all = torch.cat(H_all); absw = torch.cat(absw); temporal = torch.cat(temporal)
            Ht = torch.cat(Ht_mean).mean(0)
            r[vn] = {"F_sw_mean": float(np.mean(F_sw)), "F_noise_mean": float(np.mean(F_no)),
                     "H_t_x_vs_xprime": q(H_all), "frac_positions_H_ge_hmin": float((H_all >= eg.H_MIN).float().mean()),
                     "H_t_noise": q(torch.cat(Hnoise)),
                     "H_by_position_mean": {"t1-4": float(Ht[:4].mean()), "t5-16": float(Ht[4:16].mean()), "t17-64": float(Ht[16:64].mean()), "t65-127": float(Ht[64:].mean())},
                     "abs_w": q(absw), "frac_abs_w_lt_0.05": float((absw < 0.05).float().mean()), "frac_abs_w_gt_0.95": float((absw > 0.95).float().mean()),
                     "temporal_signflip_t_vs_tminus1": q(temporal), "frac_positions_temporal_flip_ge_hmin": float((temporal >= eg.H_MIN).float().mean()),
                     "frac_units_sign_constant_over_t1_127": float(np.mean([float(c) for c in constsign])),
                     "cos_w_x_vs_xprime": q(torch.cat(cosd))}
            print(ck.name, vn, "F_sw", round(r[vn]["F_sw_mean"], 4), "H med", round(r[vn]["H_t_x_vs_xprime"]["p50"], 4), flush=True)
        # per-unit sign stats across ALL positions and chunks, and relation of sign to -theta (input-independent basin?)
        W = []
        for j in range(len(h)):
            b.compute(h[j].to(dev)); W.append(b.wstates[:, 1:].cpu()); b.clear()
        W = torch.cat(W).reshape(-1, b.cfg.W)
        pos = (W > 0).float().mean(0)
        r["unit_sign_bias"] = {"frac_units_same_sign_in_99pct_of_positions": float(((pos > 0.99) | (pos < 0.01)).float().mean()),
                               "frac_units_same_sign_always": float(((pos == 1) | (pos == 0)).float().mean()),
                               "frac_positive_overall": float((W > 0).float().mean())}
        r["input_path"] = u_analysis(b, h, dev)
        print(ck.name, "input_path", json.dumps(r["input_path"]["u"]), flush=True)
        res["runs"][ck.name] = r
        (OUT / "p1_diag.json").write_text(json.dumps(res, indent=1) + "\n")
        del b, variants; torch.mps.empty_cache()
    res["wall_s"] = time.time() - t0
    res["written"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    (OUT / "p1_diag.json").write_text(json.dumps(res, indent=1) + "\n")
    print("done", res["wall_s"])


@torch.no_grad()
def u_analysis(b, h, dev):
    """(a) separation at each stage of the workspace INPUT path. Replicates the first lines of BuildV12._compute_ws read-only
    (verified against the build's own C10 output tanh(u - theta)). Stages: h14 -> rms(h14) -> u."""
    from lcm.architectures.build import rms
    cfg = b.cfg
    def u_of(x):
        x = x.float(); xn = rms(x); B, T, _ = x.shape
        C = b.cand(xn).view(B, T, cfg.n_cand, cfg.m); s = b.sal(C).squeeze(-1)
        top = s.topk(cfg.k_sel, dim=-1).indices
        mask = torch.full_like(s, float("-inf")).scatter(-1, top, 0.0)
        a = torch.softmax(s + mask, dim=-1)
        return xn, b.inp((a.unsqueeze(-1) * C).sum(-2))
    XN, U = [], []
    for j in range(len(h)):
        xn, u = u_of(h[j].to(dev)); XN.append(xn[:, 1:].cpu()); U.append(u[:, 1:].cpu())
    # check replication vs build's own C10 path
    bl = copy.deepcopy(b); bl.cfg.kind = "C10"; bl.compute(h[0].to(dev))
    rep_err = float((bl.wstates[:, 1:].cpu() - torch.tanh(U[0] - b.theta.cpu())).abs().max())
    XN = torch.cat(XN).reshape(-1, XN[0].shape[-1]); U = torch.cat(U).reshape(-1, U[0].shape[-1])
    def sep(Z):
        mu = Z.mean(0); R = Z - mu
        return {"norm_of_mean_over_mean_norm": float(mu.norm() / Z.norm(dim=-1).mean()),
                "var_fraction_explained_by_constant": float((mu ** 2).sum() * Z.shape[0] / (Z ** 2).sum()),
                "per_unit_sd_over_abs_mean_median": float((R.std(0) / mu.abs().clamp_min(1e-9)).median()),
                "mean_cos_to_global_mean": float(torch.nn.functional.cosine_similarity(Z, mu[None], dim=-1).mean())}
    th = b.theta.cpu()
    pre = U - th
    mu = U.mean(0)
    flip_possible = ((U.min(0).values - th) < 0) & ((U.max(0).values - th) > 0)
    return {"replication_max_abs_err_vs_C10": rep_err,
            "rms_h14": sep(XN), "u": sep(U),
            "abs_u": q(U.abs()), "abs_u_minus_theta": q(pre.abs()),
            "u_bias_inp_norm": float(b.inp.bias.norm()), "u_mean_norm": float(mu.norm()),
            "u_resid_sd_median_per_unit": float((U - mu).std(0).median()),
            "frac_units_where_u_minus_theta_ever_changes_sign": float(flip_possible.float().mean()),
            "frac_entries_abs_u_minus_theta_lt_0.5": float((pre.abs() < 0.5).float().mean()),
            "recurrent_hold_term_a_lam": float(b.a * torch.sigmoid(b.sustain_logit))}


@torch.no_grad()
def untrained():
    """Untrained S1' (as pilot_v12.untrained_reference: torch.manual_seed(seed), build at init) - input-path separation at init."""
    import pilot_v12 as pv
    args = types.SimpleNamespace(dry_run=False, device="mps", model="google/gemma-4-E4B", out=str(OUT / "ctx_scratch"))
    t0 = time.time(); ctx = pv.Ctx(args); Lr = ctx.roles["L_r"]; h = []
    for i in range(0, len(ctx.ctext), pv.BS):
        st, _ = pv.capture(ctx, ctx.s0, ctx.tens(ctx.ctext[i:i + pv.BS]), [Lr]); h.append(st[Lr])
    del ctx.model; torch.mps.empty_cache(); dev = torch.device("mps"); res = {}
    rho = 0.07027961015701294
    for f in (0.0, 2 * rho):
        torch.manual_seed(90)
        b = ctx.build("S1p", gain_floor=f, gain_init=2 * f if f > 0 else 2 * rho); b.eval()
        bs = [eg.basin_switch(b, h[j].to(dev), h[(j + 1) % len(h)][: h[j].shape[0]].to(dev), seed=j) for j in range(len(h))]
        res[f"untrained_f{f:.4f}_s90"] = {"F_sw": float(np.mean([r["F_sw"] for r in bs])), "input_path": u_analysis(b, h, dev)}
        print(f, json.dumps(res[f"untrained_f{f:.4f}_s90"]["F_sw"]), json.dumps(res[f"untrained_f{f:.4f}_s90"]["input_path"]["u"]), flush=True)
    res["wall_s"] = time.time() - t0
    (OUT / "untrained_diag.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--p1", nargs="*", default=None)
    ap.add_argument("--untrained", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.controls:
        controls()
    if a.untrained:
        untrained()
    if a.p1 is not None:
        d = ROOT / "results" / "pilot_v12" / "checkpoints"
        p1([d / n for n in a.p1])
