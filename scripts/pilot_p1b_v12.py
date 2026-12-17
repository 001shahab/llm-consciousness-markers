"""P1b driver: v1.2 pilot P1 repeated with R10 mixture centring (docs/R10_P1b_PREREG.md). Calibration data only.

Trains S1' with centre_mixture=True on the same grid, seeds and settings as P1:
  * one detached causal EMA update after each micro-batch's backward pass (exactly 600 per run, asserted);
  * after training, mu is refitted on the fit subset [100,150) and frozen; evaluation uses the frozen mu only;
  * evaluation on [150,200) with ctx.cache['s0'] rebuilt for exactly that slice; paired chunk IDs and order asserted;
  * F_sw uses P1's adjacent-batch estimator including wraparound (pairing v2 on 25 batches);
  * capability gate: unchanged point estimate; chunk-bootstrap CIs descriptive, with an article-cluster sensitivity check;
  * descriptive uncentred replay of the saved P1 checkpoints on the same [150,200) items (no EMA update, no optimiser step).
Writes only to --out (default results/pilot_v12_p1b). Reads P0/P1 records from results/pilot_v12 without writing there.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import pilot_v12 as pv  # noqa: E402
from lcm import engagement_v12 as eg  # noqa: E402
from lcm.architectures.build import rms  # noqa: E402
from lcm.architectures.build_v12 import SystemV12, config_dict  # noqa: E402

TAG = "pilot_v12_p1b"
P1_DIR = ROOT / "results" / "pilot_v12"
FIT_SLICE, EVAL_SLICE = (0, 50), (50, 100)          # indices within C-text = file [100,150) and [150,200)
FIT_IDS, EVAL_IDS = list(range(100, 150)), list(range(150, 200))
BOOT_N, BOOT_SEED = 10000, 20261217
EXPECTED_UPDATES = pv.STEPS * pv.ACCUM               # 600


# ------------------------------------------------------------------ centring helpers
@torch.no_grad()
def mixture(b, h):
    """Candidate mixture m, replicating BuildV12._compute_ws up to the inp projection (read-only)."""
    cfg = b.cfg
    xn = rms(h.float()); B, T, _ = xn.shape
    C = b.cand(xn).view(B, T, cfg.n_cand, cfg.m); s = b.sal(C).squeeze(-1)
    top = s.topk(cfg.k_sel, dim=-1).indices
    mask = torch.full_like(s, float("-inf")).scatter(-1, top, 0.0)
    a = torch.softmax(s + mask, dim=-1)
    return (a.unsqueeze(-1) * C).sum(-2)


@torch.no_grad()
def fit_mu(b, h_fit):
    """Exact mean of m over the fit subset, positions 1..T-1, in evaluation mode. Reads only the fit slice."""
    was_training = b.training
    b.eval()
    dev = next(b.cand.parameters()).device          # capture() returns CPU tensors; the build may be on MPS
    ms = [mixture(b, h.to(dev))[:, 1:].cpu().reshape(-1, b.cfg.m) for h in h_fit]
    if was_training:
        b.train()
    return torch.cat(ms).mean(0)


def train_centred(ctx, build, steps, seed, lr_ign=None):
    """pv.train for S1' (no task), plus one detached EMA update after each micro-batch's backward pass."""
    torch.manual_seed(seed); np.random.seed(seed)
    groups = [{"params": build.other_parameters(), "lr": pv.LR}]
    if build.ignition_parameters():
        groups.append({"params": build.ignition_parameters(), "lr": lr_ign or pv.LR})
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    sysm = SystemV12(ctx.model, build)
    n_train = len(ctx.train)
    perm = np.random.default_rng(1000 + seed).permutation(n_train)
    log, t0, updates, opt_steps = [], time.time(), 0, 0
    build.train()
    for step in range(steps):
        opt.zero_grad(); acc = {}
        for k in range(pv.ACCUM):
            j = (step * pv.ACCUM + k) * pv.BS
            x = ctx.tens(ctx.train[perm[np.arange(j, j + pv.BS) % n_train]])
            lg = sysm(x).logits
            lm = F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1))
            aux = build.aux_losses(lg, x)
            loss = (lm + sum(aux.values())) / pv.ACCUM
            loss.backward()
            updates = build.mix_ema_update()          # after this micro-batch's backward, independent of optimiser steps
            for kk, v in {"lm": lm, **aux}.items():
                acc[kk] = acc.get(kk, 0.0) + float(v.detach()) / pv.ACCUM
        torch.nn.utils.clip_grad_norm_(build.parameters(), 1.0)
        opt.step(); opt_steps += 1
        if (step + 1) % 20 == 0 or step + 1 == steps:
            ctx.guard()
            c = int(build.mix_count)
            mu_hat = build.mix_mean / (1.0 - (1.0 - build.cfg.mix_beta) ** c)
            log.append({"step": step + 1, **acc, "ema_updates": c, "ema_mu_hat_norm": float(mu_hat.norm()),
                        "W_mu_hat_norm": float((build.inp.weight.detach() @ mu_hat).norm()), "b_norm": float(build.inp.bias.detach().norm()),
                        "sec": round(time.time() - t0, 1)})
            print(f"    step {step + 1} updates {c} lm {acc.get('lm', float('nan')):.4f} {time.time() - t0:.0f}s", flush=True)
    build.eval(); sysm.remove()
    finite = all(torch.isfinite(p).all() for p in build.parameters())
    expected = steps * pv.ACCUM
    assert updates == expected and int(build.mix_count) == expected, f"EMA updates {updates} != {expected}"
    return {"steps": steps, "seed": seed, "lr_ign": lr_ign, "train_seconds": time.time() - t0, "finite": bool(finite),
            "ema_updates": updates, "optimiser_steps": opt_steps, "log": log}


# ------------------------------------------------------------------ evaluation slice and S0 reference
def expected_eval_tokens(ctx):
    """The evaluation tokens straight from the calibration file: data/wikitext_val_200x128.npy[150:200]."""
    if ctx.dry:
        return ctx.ctext_full[EVAL_SLICE[0]:EVAL_SLICE[1]]
    return pv.load_npy(ROOT / "data" / "wikitext_val_200x128.npy")[150:200]


def set_eval_slice(ctx):
    """Restrict C-text to [150,200) and rebuild ctx.cache['s0'] for exactly that slice."""
    full = ctx.ctext_full
    ctx.ctext = full[EVAL_SLICE[0]:EVAL_SLICE[1]]
    ctx.cache.pop("s0", None)
    s0 = pv.s0_reference(ctx)
    exp = expected_eval_tokens(ctx)
    assert ctx.ctext.shape == exp.shape and np.array_equal(ctx.ctext, exp), "evaluation tokens != file [150:200]"
    assert len(ctx.ctext) == 50 or ctx.dry
    assert sum(h.shape[0] for h in s0["h14"]) == len(exp) and len(s0["nll_ctext"]) == len(exp)
    # S0 NLL of the cached slice must equal S0 NLL recomputed directly on the file slice
    direct = np.array(pv.nll_set(ctx, ctx.s0, exp))
    assert np.allclose(direct, s0["nll_ctext"], atol=1e-6), "S0 cache does not match the evaluation slice"
    return s0


def check_pairs(ctx, s0, pairs):
    """Each pair's x' batch must be the intended neighbour in the file slice, wraparound included."""
    exp = expected_eval_tokens(ctx)
    n = len(pairs)
    assert len(s0["h14"]) == n
    for j, jp in pairs:
        assert jp == (j + 1) % n, (j, jp)
        x_j = exp[j * pv.BS:(j + 1) * pv.BS]
        x_jp = exp[jp * pv.BS:(jp + 1) * pv.BS]
        assert len(x_j) == pv.BS and len(x_jp) == pv.BS
        assert np.array_equal(ctx.ctext[j * pv.BS:(j + 1) * pv.BS], x_j)
        assert np.array_equal(ctx.ctext[jp * pv.BS:(jp + 1) * pv.BS], x_jp)
        assert s0["h14"][jp].shape[0] == pv.BS
    assert pairs[-1] == (n - 1, 0)


def pair_ids(n_batches):
    """Adjacent-batch pairing with wraparound: batch j vs (j + 1) mod n_batches."""
    return [(j, (j + 1) % n_batches) for j in range(n_batches)]


def chunk_boot(d, n=BOOT_N, seed=BOOT_SEED):
    rng = np.random.default_rng(seed); d = np.asarray(d, float)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def cluster_boot(d, labels, n=BOOT_N, seed=BOOT_SEED):
    rng = np.random.default_rng(seed); d = np.asarray(d, float); labels = np.asarray(labels)
    arts = np.unique(labels); groups = [d[labels == a] for a in arts]
    out = []
    for _ in range(n):
        pick = rng.integers(0, len(arts), len(arts))
        out.append(np.concatenate([groups[i] for i in pick]).mean())
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def article_labels_eval(tok):
    """Article index per eval chunk [150,200), rebuilt exactly as src/lcm/data.py chunks() (read-only). None if unavailable."""
    try:
        import pandas as pd
        from huggingface_hub import hf_hub_download
        from lcm import data as D
        path = Path(hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/validation-00000-of-00001.parquet",
                                    repo_type="dataset", local_files_only=True))
        txt = pd.read_parquet(path)["text"].tolist()
        art, cur, owner = [], -1, []
        for t in txt:
            s_ = t.strip()
            if s_.startswith("=") and not s_.startswith("= =") and s_.endswith("="):
                cur += 1
            art.append(cur)
        n = 0
        for row, t in enumerate(txt):
            t = t.strip()
            if len(t) < 200 or t.startswith("=") or D.BLOCK.search(t):
                continue
            ids = tok(t, add_special_tokens=False).input_ids
            for i in range(0, len(ids) - 127 + 1, 127):
                owner.append(art[row]); n += 1
                if n >= 200:
                    break
            if n >= 200:
                break
        cached = np.load(pv.check_path(ROOT / "data" / "wikitext_val_200x128.npy"))
        return owner[150:200] if len(owner) == 200 and cached.shape[0] == 200 else None
    except Exception as e:  # diagnostic only
        print("article labels unavailable:", e, flush=True)
        return None



@torch.no_grad()
def evaluate(ctx, b, s0, rho_min28, articles=None):
    """Engagement, capability gate, C-OOD on the eval slice. No EMA update and no optimiser step (asserted)."""
    c_before = int(b.mix_count) if hasattr(b, "mix_count") else None
    b.eval()
    sysm = SystemV12(ctx.model, b)
    adds, ress, nll, wsat, wid = [], [], [], [], []
    ids = EVAL_IDS if not ctx.dry else list(range(len(ctx.ctext)))
    pos = 0
    for i in range(0, len(ctx.ctext), pv.BS):
        x = ctx.tens(ctx.ctext[i:i + pv.BS])
        nll += pv.chunk_nll(sysm(x).logits, x).cpu().tolist()
        wid += ids[pos:pos + x.shape[0]]; pos += x.shape[0]
        adds.append(b.diag["bc_add"].cpu()); ress.append(b.diag["bc_res"].cpu())
        wsat.append((b.wstates[:, 1:].abs() > 0.95).float().cpu().flatten())
    nll_ood = pv.nll_set(ctx, sysm, ctx.cood)
    # no-writeback / S0 sanity check (broadcast=False removes the adapter write-back entirely)
    b.cfg.broadcast = False
    nll_nob = []
    for i in range(0, len(ctx.ctext), pv.BS):
        x = ctx.tens(ctx.ctext[i:i + pv.BS])
        nll_nob += pv.chunk_nll(sysm(x).logits, x).cpu().tolist()
    b.cfg.broadcast = True
    sysm.remove()
    assert wid == ids, "paired chunk IDs / order differ from the evaluation slice"
    rho28 = eg.median_ratio(torch.cat(adds), torch.cat(ress))
    h = s0["h14"]; dev = next(b.parameters()).device
    pairs = pair_ids(len(h))
    check_pairs(ctx, s0, pairs)
    assert np.array_equal(ctx.ctext, expected_eval_tokens(ctx)), "evaluation tokens changed before evaluation"
    bs, Hs = [], []
    for j, jp in pairs:
        hx, hxp = h[j].to(dev), h[jp][: h[j].shape[0]].to(dev)
        bs.append(eg.basin_switch(b, hx, hxp, seed=j))
    F_sw = float(np.mean([r["F_sw"] for r in bs])); F_noise = float(np.mean([r["F_noise"] for r in bs]))
    small = float(np.mean([r["frac_small_w"] for r in bs]))
    eng = eg.workspace_engaged(F_sw, F_noise, rho28, rho_min28, frac_small_w=small)
    gate = eg.capability_gate(nll, s0["nll_ctext"])
    failed = bool(np.mean(nll) > np.mean(s0["nll_ctext"]) * (1 + pv.FAIL_REL))
    d = np.array(nll) - np.asarray(s0["nll_ctext"])
    if c_before is not None:
        assert int(b.mix_count) == c_before, "EMA update during evaluation"
    out = {"eval_chunk_ids": wid, "s0_chunk_ids": ids, "pairing": {"version": "v2", "n_batches": len(h), "pairs": pairs,
                                                                   "wraparound_pair": list(pairs[-1])},
           "engagement": eng, "capability_gate": gate, "training_failure_rule_5pct": failed,
           "dnll_per_chunk": d.tolist(),
           "dnll_ci95_chunk_bootstrap_descriptive": chunk_boot(d),
           "nll_cood_minus_s0": float(np.mean(nll_ood) - np.mean(s0["nll_cood"])),
           "no_writeback_S0_sanity_check": {"max_abs_dnll_vs_s0": float(np.max(np.abs(np.array(nll_nob) - np.asarray(s0["nll_ctext"]))))},
           "sat_frac_abs_w_gt_0.95": float(torch.cat(wsat).mean()),
           "gains": b.gains().tolist(),
           "param_movement": {"a": float(b.a), "theta_mean": float(b.theta.mean()),
                              "sustain": float(torch.sigmoid(b.sustain_logit)), "V_norm": float(b.V.norm())},
           "passes": bool(eng["engaged"] and gate["pass"] and not failed)}
    if articles is not None:
        out["dnll_ci95_article_cluster_sensitivity_descriptive"] = cluster_boot(d, articles)
    return out


def save_json(ctx, name, obj):
    obj = {"tag": TAG, "dry_run": ctx.dry, "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), **obj}
    (ctx.out / f"{name}.json").write_text(json.dumps(obj, indent=1, default=pv._js) + "\n")
    return obj


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--allow-gpu", action="store_true")
    ap.add_argument("--model", default="google/gemma-4-E4B")
    ap.add_argument("--out", default=str(ROOT / "results" / "pilot_v12_p1b"))
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--n-ctext", type=int, default=100)
    ap.add_argument("--n-cstim", type=int, default=6)
    ap.add_argument("--n-task", type=int, default=24)
    a = ap.parse_args(argv)
    if a.device != "cpu" and not a.allow_gpu:
        raise SystemExit("--device other than cpu requires --allow-gpu")
    if not a.dry_run and pv.s5_running():
        raise SystemExit("the S5 battery is running: one heavy job at a time")
    out = Path(a.out)
    if out.resolve() == P1_DIR.resolve():
        raise SystemExit("P1b must not write into results/pilot_v12")
    out.mkdir(parents=True, exist_ok=True); (out / "checkpoints").mkdir(exist_ok=True)
    t_all = time.time()
    ctx = pv.Ctx(a)
    steps = a.steps or pv.STEPS
    p0 = json.loads((P1_DIR / "P0_s0_calibration.json").read_text()) if not a.dry_run else None
    if a.dry_run:
        global FIT_SLICE, EVAL_SLICE
        n = len(ctx.ctext); FIT_SLICE, EVAL_SLICE = (0, n // 2), (n // 2, n)
    ctx.ctext_full = ctx.ctext
    r28 = p0["rho_min28"] if p0 else None
    if r28 is None:
        raise SystemExit("dry-run P1b needs rho_min28 from a dry P0; not supported in this driver")
    grid = pv.floor_grid(r28)
    print(f"P1b start {time.strftime('%H:%M:%S')} rho_min28 {r28} grid {grid} steps {steps}", flush=True)

    # fit-subset S0 layer-14 states (fit only)
    h_fit = []
    fit_chunks = ctx.ctext_full[FIT_SLICE[0]:FIT_SLICE[1]]
    with torch.no_grad():
        for i in range(0, len(fit_chunks), pv.BS):
            st, _ = pv.capture(ctx, ctx.s0, ctx.tens(fit_chunks[i:i + pv.BS]), [ctx.roles["L_r"]])
            h_fit.append(st[ctx.roles["L_r"]])

    articles = None if a.dry_run else article_labels_eval(ctx.tok)
    print(f"article labels for [150,200): {sorted(set(articles)) if articles else None}", flush=True)
    runs, passed = [], {}
    for f in [0.0] + grid:
        for seed in pv.PILOT_SEEDS:
            name = f"P1b_f{f:.6g}_s{seed}"
            print(f"  run {name} start {time.strftime('%H:%M:%S')}", flush=True)
            torch.manual_seed(seed)
            gi = None if f > 0 else 2 * grid[0]
            b = ctx.build("S1p", gain_floor=f, gain_init=gi, centre_mixture=True)
            tr = train_centred(ctx, b, steps, seed)
            ema_mu = b.mix_mean.clone(); ema_count = int(b.mix_count)
            mu = fit_mu(b, h_fit)
            b.freeze_mix(mu.to(b.mix_frozen_value.device))
            s0 = set_eval_slice(ctx)
            ev = evaluate(ctx, b, s0, r28, articles)
            ck = out / "checkpoints" / f"{name}.pt"
            torch.save({"build": b.state_dict(), "config": config_dict(b), "tag": TAG, "fit_subset": "[100,150)",
                        "mu_frozen": b.mix_frozen_value.cpu()}, ck)
            # save / restore / frozen assertions
            st = torch.load(ck, map_location=next(b.parameters()).device)
            b2 = ctx.build("S1p", gain_floor=f, gain_init=gi, centre_mixture=True)
            b2.load_state_dict(st["build"]); b2.eval()
            assert bool(b2.mix_frozen) and torch.equal(b2.mix_frozen_value, b.mix_frozen_value)
            assert int(b2.mix_count) == ema_count == steps * pv.ACCUM
            del b2
            runs.append({"f": f, "gain_init": b.g_init, "seed": seed, "train": tr, "eval": ev, "checkpoint": str(ck),
                         "mu": {"ema_count": ema_count, "ema_mean_norm": float(ema_mu.norm()), "refit_mu_norm": float(mu.norm()),
                                "W_refit_mu_norm": float((b.inp.weight.cpu() @ mu).norm()), "fit_subset": "[100,150)",
                                "frozen": bool(b.mix_frozen), "restore_checked": True}})
            if f > 0:
                passed.setdefault(f, []).append(ev["passes"] and tr["finite"])
            print(f"  run {name} done {time.strftime('%H:%M:%S')} F_sw {ev['engagement']['F_sw']:.4f} "
                  f"dNLL {ev['capability_gate']['mean_diff']:.4f} passes {ev['passes']}", flush=True)
            del b
            save_json(ctx, "P1b_progress", {"runs": runs})

    chosen = pv.smallest_passing(grid, passed)

    # untrained reference (seed 90, 91), centring on with the same fit-subset mu procedure
    ref = {}
    for seed in pv.PILOT_SEEDS:
        torch.manual_seed(seed)
        b = ctx.build("S1p", gain_floor=grid[0], centre_mixture=True); b.eval()
        b.freeze_mix(fit_mu(b, h_fit).to(b.mix_frozen_value.device))
        s0 = set_eval_slice(ctx)
        e = evaluate(ctx, b, s0, r28)
        ref[str(seed)] = {"F_sw": e["engagement"]["F_sw"], "F_noise": e["engagement"]["F_noise"],
                          "dnll_mean": e["capability_gate"]["mean_diff"]}
        del b

    # descriptive uncentred replay of saved P1 checkpoints on the same items
    replay = []
    for f in [0.0] + grid:
        for seed in pv.PILOT_SEEDS:
            ck = P1_DIR / "checkpoints" / f"P1_f{f:.6g}_s{seed}.pt"
            if not ck.exists():
                continue
            st = torch.load(ck, map_location=ctx.dev)
            b = ctx.build("S1p", **{k: v for k, v in st["config"].items() if k in ("gain_floor", "gain_init")})
            b.load_state_dict(st["build"]); b.eval()
            s0 = set_eval_slice(ctx)
            e = evaluate(ctx, b, s0, r28, articles)
            replay.append({"checkpoint": ck.name, "f": f, "seed": seed, "F_sw": e["engagement"]["F_sw"],
                           "F_noise": e["engagement"]["F_noise"], "dnll_mean": e["capability_gate"]["mean_diff"],
                           "dnll_ci95_chunk_bootstrap_descriptive": e["dnll_ci95_chunk_bootstrap_descriptive"],
                           "dnll_ci95_article_cluster_sensitivity_descriptive": e.get("dnll_ci95_article_cluster_sensitivity_descriptive"),
                           "gate_pass": e["capability_gate"]["pass"], "nll_cood_minus_s0": e["nll_cood_minus_s0"]})
            del b

    res = {"stage": "P1b", "prereg": "docs/R10_P1b_PREREG.md", "write_mode": "rel (O2r)", "rho_min28": r28, "grid": grid,
           "fit_subset": "[100,150)", "eval_subset": "[150,200)", "pairing_version": "v2 (25 batches, wraparound (24, 0))",
           "runs": runs, "passed": {str(k): v for k, v in passed.items()}, "chosen_f": chosen,
           "untrained_S1p_reference_centred": ref, "uncentred_P1_replay_eval_slice_descriptive": replay,
           "P1_recorded_peak_F_sw": 0.0194, "wall_seconds": time.time() - t_all}
    if chosen is None:
        res["note"] = "no positive grid f meets the joint gates in both seeds"
    save_json(ctx, "P1b_floor", res)
    print(f"P1b done {time.strftime('%H:%M:%S')} chosen_f {chosen} wall {time.time() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
