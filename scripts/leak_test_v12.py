"""v1.2 calibration pilot, P0 sub-stage P0_leak: plan item 8c.1 (mask integrity) on the real model, with the R5 A1
positive control. DRAFT, NOT FROZEN.

Plan (docs/CALIBRATION_PILOT_v1.2.md 8c.1, R2 point 8a, R5 A1): for the 200 calibration segment-break task items, change the
concept in segment A and compare the system's outputs at all segment-B positions under the segment-break mask with the same
input re-run. No difference beyond re-run noise = no leak. This must run on real Gemma-4-E4B because of its shared-KV layers
and its sliding/global attention split. A1: in the same run the mask block is deliberately removed for one segment pair
(segment-B queries may attend to segment-A keys again), and a "no leak" verdict counts only if that positive control is
flagged with a clear margin above tolerance.

Checks (each item, batch of 1, as the pilot runs the task):
  S0            intact mask, no build installed: logits and the output of every decoder layer at all B positions,
                original vs changed A.
  S1p_carry     intact mask, untrained S1' (O2r): descriptive. The workspace carry is the one permitted cross-break path
                (plan 8b), so A is expected to reach B here; it shows the measurement sees the permitted path.
  S1p_cut       intact mask, untrained S1' with the carry cut at the break (carry_cut): A must not reach B.
  S1p_nocarry   intact mask, untrained S1' with carry off (C11 setting): A must not reach B.
  positive ctrl S0_broken and S1p_cut_broken: the block removed for the (B queries, A keys) pair; the change of A must reach B.
Required checks for the verdict: S0, S1p_cut, S1p_nocarry.
Tolerance (plan 8c.1): the re-run difference of the identical input on the same quantity and positions. Leak = any item
whose difference (logits, or the output of any decoder layer) exceeds its own re-run difference. The tolerance reported per
check is the largest re-run difference over items.
Clear margin for the positive control (implementation choice, R5): the logit difference and the difference of at least one
layer exceed max(ABS_FLOOR, MARGIN x the largest tolerance of the required checks), and the logit difference does so on at
least POS_MIN_FRAC of the items.
Gradient form (supplementary, not part of the verdict; the plan does not require it): for a fixed subset of items,
max |d sum(logits at B) / d input embeddings at A (non-BOS)| and the same for the token-identity per-layer embeddings (PLE).
Data: only calibration files, loaded through pilot_v12's guard (confirmatory, held-out, arm eval and phase5 paths refused).
Nothing else of P0 is run.

Implementation note (review of an earlier untracked draft): the S0 checks run before any S1' hooks are installed, and S1'
gets the break position through SystemV12.set_break (otherwise carry_cut has no break to act on). The earlier draft measured
"S0" with the S1' hooks still installed and never told the build where the break was, so its dry run reported a false leak.
"""
from __future__ import annotations
import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pilot_v12 as P  # noqa: E402
from lcm.architectures.build_v12 import SystemV12, segment_break_allowed, segment_break_mask  # noqa: E402

MARGIN = 100.0
ABS_FLOOR = 1e-3
POS_MIN_FRAC = 0.9
GRAD_ITEMS = 8
S1P_GAIN_INIT = 0.1     # untrained S1' with floor 0 (O2r needs an explicit gain_init when f = 0); leak test only
S1P_SEED = 0
REQUIRED = ("S0", "S1p_cut", "S1p_nocarry")


# ------------------------------------------------------------------ masks
def intact_mask(brk):
    """The segment-break mask exactly as the arm uses it (build_v12.segment_break_mask)."""
    return segment_break_mask(brk)


def broken_mask(brk):
    """Positive control: the segment-break mask with the block removed for the pair (segment-B queries, segment-A keys).
    B positions may again attend to every earlier position, as without any break; A positions are unchanged."""
    brk = torch.as_tensor(brk, dtype=torch.long).view(-1)

    def mk(input_ids):
        B, T = input_ids.shape
        bb = brk.to(input_ids.device)
        if bb.numel() == 1 and B > 1:
            bb = bb.expand(B)
        m = segment_break_allowed(T, bb).clone()
        i = torch.arange(T, device=m.device)
        causal = i[None, :] <= i[:, None]
        inB = i[None, :] >= bb[:, None]                       # query row in segment B
        m = m | (inB[:, :, None] & causal[None])
        return {"full_attention": m[:, None], "sliding_attention": m[:, None]}
    return mk


def ple_lookup(model, x):
    """Token-identity part of the per-layer embeddings (before projection), or None if the model has none."""
    lm = _text_model(model)
    emb = getattr(lm, "embed_tokens_per_layer", None)
    cfg = getattr(lm, "config", None)
    if emb is None or not getattr(cfg, "hidden_size_per_layer_input", 0):
        return None
    with torch.no_grad():
        return emb(x).reshape(*x.shape, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input)


class _NoIds:
    """Proxy that drops input_ids so the model uses the given inputs_embeds (and per_layer_inputs)."""
    def __init__(self, model):
        object.__setattr__(self, "_m", model)

    def __call__(self, input_ids=None, **kw):
        return self._m(input_ids=None, **kw)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_m"), name)


def _text_model(model):
    mm = model.model if hasattr(model, "model") else model
    return mm.language_model if hasattr(mm, "language_model") else mm


def n_layer_hooks(ctx):
    """Number of forward / pre-forward hooks on the decoder layers (0 = plain S0)."""
    return int(sum(len(l._forward_hooks) + len(l._forward_pre_hooks) for l in ctx.layers))


def model_info(ctx):
    lm = _text_model(ctx.model)
    cfg = getattr(lm, "config", None)
    if cfg is None or not hasattr(cfg, "layer_types"):
        return {"n_layers": ctx.NL}
    nl, ns = cfg.num_hidden_layers, getattr(cfg, "num_kv_shared_layers", 0) or 0
    return {"n_layers": nl, "layer_types": list(cfg.layer_types[:nl]), "num_kv_shared_layers": ns,
            "first_kv_shared_layer": nl - ns, "sliding_window": getattr(cfg, "sliding_window", None),
            "attn_implementation": getattr(cfg, "_attn_implementation", None)}


# ------------------------------------------------------------------ forward with capture
def run_capture(ctx, sysm, x, embeds=None, ple=None):
    """Logits and every decoder-layer output ([T, .] CPU float32), batch of 1. The capture hooks are registered last, so
    they see each layer's output after any build hook (the S1' broadcast) has been added."""
    store, hs = {}, []
    for l, layer in enumerate(ctx.layers):
        def hk(_m, _i, out, l=l):
            h = out[0] if isinstance(out, tuple) else out
            store[l] = h[0].detach().float().cpu()
        hs.append(layer.register_forward_hook(hk))
    try:
        if embeds is None:
            with torch.no_grad():
                out = sysm(x)
        else:
            # SystemV12 always passes input_ids, and Gemma 4 refuses per_layer_inputs when input_ids is given.
            # For the gradient pass, call the model without input_ids (restored afterwards).
            orig = sysm.model
            kw = {"inputs_embeds": embeds}
            if ple is not None:
                kw["per_layer_inputs"] = ple
            sysm.model = _NoIds(orig)
            try:
                out = sysm(x, **kw)
            finally:
                sysm.model = orig
    finally:
        for h in hs:
            h.remove()
    return out.logits[0], store


def _b_diff(a_logits, a_h, b_logits, b_h, brk):
    dl = float((a_logits[brk:].float() - b_logits[brk:].float()).abs().max())
    per_layer = {l: float((a_h[l][brk:] - b_h[l][brk:]).abs().max()) for l in a_h}
    return dl, per_layer


def _set(sysm, brk, mask_fn):
    """Break position for the build (carry_cut / capacity act at brk) and the attention mask to test."""
    sysm.set_break(torch.tensor([brk]))
    sysm.attn_mask = mask_fn(torch.tensor([brk]))


def compare_item(ctx, sysm, seq, seq2, brk, mask_fn):
    """Change-vs-original and re-run differences (logits, per layer) at B positions."""
    _set(sysm, brk, mask_fn)
    try:
        x, x2 = ctx.tens([seq]), ctx.tens([seq2])
        y, h = run_capture(ctx, sysm, x)
        yr, hr = run_capture(ctx, sysm, x)
        y2, h2 = run_capture(ctx, sysm, x2)
    finally:
        sysm.set_break(None)
    y, yr, y2 = y.float().cpu(), yr.float().cpu(), y2.float().cpu()
    dl, pl = _b_diff(y, h, y2, h2, brk)
    rl, pr = _b_diff(y, h, yr, hr, brk)
    scale = float(y[brk:].abs().max().clamp_min(1e-12))
    return {"logit_diff": dl, "logit_rerun": rl, "logit_rel_diff": dl / scale, "logit_rel_rerun": rl / scale,
            "layer_diff": pl, "layer_rerun": pr}


# ------------------------------------------------------------------ gradient form (supplementary)
def gradient_leak(ctx, sysm, seq, brk, mask_fn):
    _set(sysm, brk, mask_fn)
    try:
        x = ctx.tens([seq])
        e = ctx.model.get_input_embeddings()(x).detach().clone().requires_grad_(True)
        p0 = ple_lookup(ctx.model, x)
        ple = None if p0 is None else p0.detach().clone().requires_grad_(True)
        logits, _ = run_capture(ctx, sysm, x, embeds=e, ple=ple)
        grads = torch.autograd.grad(logits[brk:].float().sum(), [e] + ([ple] if ple is not None else []),
                                    allow_unused=True)
    finally:
        sysm.set_break(None)
    ge = grads[0]
    out = {"emb_grad_A": None if ge is None else float(ge[0, 1:brk].abs().max()),
           "emb_grad_B": None if ge is None else float(ge[0, brk:].abs().max())}
    if ple is not None:
        gp = grads[1]
        out["ple_grad_A"] = None if gp is None else float(gp[0, 1:brk].abs().max())
        out["ple_grad_B"] = None if gp is None else float(gp[0, brk:].abs().max())
    return out


# ------------------------------------------------------------------ summary and verdict (pure logic, unit-tested)
def summarise(rows):
    """rows: list of compare_item dicts. Leak = any item with diff > its own re-run difference (logits or any layer)."""
    n = len(rows)
    layers = sorted(rows[0]["layer_diff"]) if n else []
    lay_d = {str(l): max(r["layer_diff"][l] for r in rows) for l in layers}
    lay_t = {str(l): max(r["layer_rerun"][l] for r in rows) for l in layers}
    n_leak_logits = sum(r["logit_diff"] > r["logit_rerun"] for r in rows)
    n_leak_layers = sum(any(r["layer_diff"][l] > r["layer_rerun"][l] for l in layers) for r in rows)
    n_leak_rel = sum(r["logit_rel_diff"] > r["logit_rel_rerun"] for r in rows)
    leak_layers = [str(l) for l in layers if any(r["layer_diff"][l] > r["layer_rerun"][l] for r in rows)]
    first = None
    for l in layers:
        if any(r["layer_diff"][l] > r["layer_rerun"][l] for r in rows):
            first = l
            break
    return {"n_items": n, "max_abs_logit_diff": max(r["logit_diff"] for r in rows),
            "logit_tolerance_rerun": max(r["logit_rerun"] for r in rows),
            "max_rel_logit_diff": max(r["logit_rel_diff"] for r in rows),
            "rel_logit_tolerance_rerun": max(r["logit_rel_rerun"] for r in rows),
            "max_abs_layer_diff": lay_d, "layer_tolerance_rerun": lay_t,
            "max_abs_hidden_diff_any_layer": max(lay_d.values()) if lay_d else None,
            "hidden_tolerance_any_layer": max(lay_t.values()) if lay_t else None,
            "min_item_logit_diff": min(r["logit_diff"] for r in rows),
            "n_items_logit_leak": int(n_leak_logits), "n_items_hidden_leak": int(n_leak_layers),
            "n_items_rel_logit_leak": int(n_leak_rel), "layers_with_leak": leak_layers,
            "first_layer_with_leak": None if first is None else int(first),
            "leak": bool(n_leak_logits or n_leak_layers)}


def positive_flagged(pos_rows, tol_logit, tol_hidden, margin=MARGIN, floor=ABS_FLOOR, min_frac=POS_MIN_FRAC):
    """Positive control flagged with a clear margin: the max logit difference and the max difference of at least one
    layer exceed max(floor, margin x tolerance), and the logit difference exceeds it on at least min_frac of the items."""
    s = summarise(pos_rows)
    need_l = max(floor, margin * tol_logit)
    need_h = max(floor, margin * tol_hidden)
    n_above = sum(r["logit_diff"] > need_l for r in pos_rows)
    frac = n_above / len(pos_rows)
    ok_l = s["max_abs_logit_diff"] > need_l and frac >= min_frac
    ok_h = (s["max_abs_hidden_diff_any_layer"] or 0.0) > need_h
    return {"flagged": bool(ok_l and ok_h and s["leak"]), "logit_threshold": need_l, "hidden_threshold": need_h,
            "max_abs_logit_diff": s["max_abs_logit_diff"], "min_item_logit_diff": s["min_item_logit_diff"],
            "max_abs_hidden_diff_any_layer": s["max_abs_hidden_diff_any_layer"],
            "n_items_logit_above_threshold": int(n_above), "frac_items_logit_above_threshold": frac,
            "margin_over_logit_threshold": s["max_abs_logit_diff"] / need_l, "min_frac": min_frac}


def verdict(required_leak: bool, positives_ok: bool) -> str:
    if required_leak:
        return "leak"
    return "no leak" if positives_ok else "test insensitive"


def decide(summ: dict, pos_rows: dict, required=REQUIRED):
    """Verdict from the check summaries and the positive-control rows."""
    tol_l = max(summ[k]["logit_tolerance_rerun"] for k in required)
    tol_h = max(summ[k]["hidden_tolerance_any_layer"] or 0.0 for k in required)
    flags = {k: positive_flagged(v, tol_l, tol_h) for k, v in pos_rows.items()}
    required_leak = any(summ[k]["leak"] for k in required)
    positives_ok = bool(flags) and all(f["flagged"] for f in flags.values())
    return {"tolerance_logit_required": tol_l, "tolerance_hidden_required": tol_h, "flags": flags,
            "required_leak": bool(required_leak), "positive_controls_flagged": positives_ok,
            "verdict": verdict(required_leak, positives_ok)}


# ------------------------------------------------------------------ stage
def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:
        return None


def make_pairs(ctx):
    pairs, skipped = [], []
    for it in ctx.task_items:
        seq, brk, _ = P.task_seq(ctx, it)
        others = [c for c in ctx.concepts16 if c not in it["concepts"]]
        alt = [others[0]] if it["M"] == 1 else [others[0], others[1]]
        seq2, brk2, _ = P.task_seq(ctx, it, alt_concepts=alt)
        diff_pos = [i for i, (p, q) in enumerate(zip(seq, seq2)) if p != q]
        if brk2 != brk or len(seq2) != len(seq) or not diff_pos or max(diff_pos) >= brk or min(diff_pos) < 1:
            skipped.append(it["id"]); continue
        pairs.append((it, seq, seq2, brk))
    return pairs, skipped


def leak_test(ctx, grad_items=GRAD_ITEMS, log=print):
    t0 = time.time()
    pairs, skipped = make_pairs(ctx)
    if not pairs:
        raise SystemExit("no usable item pairs")
    rows = {k: [] for k in ("S0", "S1p_carry", "S1p_cut", "S1p_nocarry")}
    pos = {"S0_broken": [], "S1p_cut_broken": []}
    gidx = [] if ctx.dry else [int(i) for i in np.linspace(0, len(pairs) - 1, min(grad_items, len(pairs))).round()]
    grads = {"S0": [], "S0_broken": [], "S1p_cut": []}
    grad_errors = []

    # ---- phase 1: plain S0 (no build hooks on the model)
    hooks_s0 = n_layer_hooks(ctx)
    if hooks_s0:
        raise RuntimeError(f"{hooks_s0} hooks on the decoder layers before the S0 phase")
    unmasked = []
    for n, (it, seq, seq2, brk) in enumerate(pairs):
        rows["S0"].append({"id": it["id"], "brk": brk, "T": len(seq), **compare_item(ctx, ctx.s0, seq, seq2, brk, intact_mask)})
        pos["S0_broken"].append({"id": it["id"], **compare_item(ctx, ctx.s0, seq, seq2, brk, broken_mask)})
        ctx.s0.set_break(None)
        y, h = run_capture(ctx, ctx.s0, ctx.tens([seq]))
        y2, h2 = run_capture(ctx, ctx.s0, ctx.tens([seq2]))
        unmasked.append(_b_diff(y.float().cpu(), h, y2.float().cpu(), h2, brk)[0])
        ctx.guard()
        if n % 20 == 0:
            log(f"  S0 item {n + 1}/{len(pairs)} ({time.time() - t0:.0f}s)", flush=True)
    for k in gidx:
        it, seq, seq2, brk = pairs[k]
        for name, fn in (("S0", intact_mask), ("S0_broken", broken_mask)):
            try:
                grads[name].append({"id": it["id"], **gradient_leak(ctx, ctx.s0, seq, brk, fn)})
            except Exception as ex:                       # supplementary; record and go on
                grad_errors.append(f"{name} {it['id']}: {type(ex).__name__}: {ex}"[:300])
        ctx.guard()
    t_s0 = time.time() - t0

    # ---- phase 2: untrained S1' installed
    torch.manual_seed(S1P_SEED)
    s1p = ctx.build("S1p", gain_floor=0.0, gain_init=S1P_GAIN_INIT)
    s1 = SystemV12(ctx.model, s1p, "S1p")
    hooks_s1 = n_layer_hooks(ctx)
    conds = {"S1p_carry": dict(carry_cut=False, carry=True), "S1p_cut": dict(carry_cut=True, carry=True),
             "S1p_nocarry": dict(carry_cut=False, carry=False)}
    try:
        for n, (it, seq, seq2, brk) in enumerate(pairs):
            for name, fl in conds.items():
                s1p.cfg.carry_cut, s1p.cfg.carry = fl["carry_cut"], fl["carry"]
                rows[name].append({"id": it["id"], **compare_item(ctx, s1, seq, seq2, brk, intact_mask)})
            s1p.cfg.carry_cut, s1p.cfg.carry = True, True
            pos["S1p_cut_broken"].append({"id": it["id"], **compare_item(ctx, s1, seq, seq2, brk, broken_mask)})
            ctx.guard()
            if n % 20 == 0:
                log(f"  S1' item {n + 1}/{len(pairs)} ({time.time() - t0:.0f}s)", flush=True)
        for k in gidx:
            it, seq, seq2, brk = pairs[k]
            s1p.cfg.carry_cut, s1p.cfg.carry = True, True
            try:
                grads["S1p_cut"].append({"id": it["id"], **gradient_leak(ctx, s1, seq, brk, intact_mask)})
            except Exception as ex:
                grad_errors.append(f"S1p_cut {it['id']}: {type(ex).__name__}: {ex}"[:300])
            ctx.guard()
    finally:
        s1.remove()
        ctx.s0.set_break(None)
    hooks_after = n_layer_hooks(ctx)

    summ = {k: summarise(v) for k, v in rows.items()}
    psum = {k: summarise(v) for k, v in pos.items()}
    dec = decide(summ, pos)
    gsum = {}
    for k, v in grads.items():
        if not v:
            gsum[k] = {"n_items": 0, "note": "not run (dry-run toy ignores inputs_embeds)" if ctx.dry else "failed, see errors"}
            continue
        keys = [kk for kk in ("emb_grad_A", "emb_grad_B", "ple_grad_A", "ple_grad_B") if kk in v[0]]
        gsum[k] = {kk: (None if any(r[kk] is None for r in v) else max(r[kk] for r in v)) for kk in keys}
        gsum[k]["n_items"] = len(v)
    lens = [len(p[1]) for p in pairs]
    brks = [p[3] for p in pairs]
    return {
        "stage": "P0_leak",
        "plan_item": "8c.1 mask integrity on the real model (R2 8a) with positive control (R5 A1)",
        "seconds": time.time() - t0, "seconds_s0_phase": t_s0,
        "device": str(ctx.dev), "dtype": str(next(ctx.model.parameters()).dtype),
        "model_id": "tiny random toy (dry run)" if ctx.dry else ctx.args.model,
        "model_info": model_info(ctx),
        "torch_version": torch.__version__,
        "git_commit": _git_commit(), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "inputs": {"file": "stimuli/v12/segbreak_task_calibration_v1.2.jsonl", "n_items_in_file": len(ctx.task_items),
                   "n_items_compared": len(pairs), "skipped": skipped,
                   "seq_len_min_max": [min(lens), max(lens)], "brk_min_max": [min(brks), max(brks)],
                   "change": "concept(s) in segment A replaced by the first concept word(s) of the 16 not in the item; "
                             "every changed position lies in segment A (1 <= pos < brk)"},
        "compared": f"logits and the output of every decoder layer (0..{ctx.NL - 1}) at all segment-B positions (brk..end)",
        "tolerance_rule": "per item: difference must not exceed the re-run difference of the identical input on the same "
                          "quantity and positions (plan 8c.1); reported tolerance = largest re-run difference over items",
        "positive_control": {"definition": "segment-break mask with the block removed for the pair (segment-B queries, "
                                           "segment-A keys); segment-A rows unchanged",
                             "margin_factor": MARGIN, "abs_floor": ABS_FLOOR, "min_frac_items": POS_MIN_FRAC},
        "s1p_untrained": {"gain_floor": 0.0, "gain_init": S1P_GAIN_INIT, "write_mode": "rel", "seed": S1P_SEED},
        "hooks_on_layers": {"S0_phase": hooks_s0, "S1p_phase": hooks_s1, "after": hooks_after},
        "required_checks": list(REQUIRED),
        "checks": summ, "positive_control_results": psum,
        "S0_unmasked_reference": {"max_abs_logit_diff": max(unmasked), "min_abs_logit_diff": min(unmasked)},
        "gradient_form": gsum, "gradient_errors": grad_errors,
        **dec,
        "per_item": {**rows, **pos},
    }


def stage_p0_leak(ctx, grad_items=GRAD_ITEMS):
    res = leak_test(ctx, grad_items)
    ctx.save("P0_leak", res)
    print(f"P0_leak verdict: {res['verdict']}", flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--allow-gpu", action="store_true")
    ap.add_argument("--model", default="google/gemma-4-E4B")
    ap.add_argument("--out", default=None)
    ap.add_argument("--grad-items", type=int, default=GRAD_ITEMS)
    ap.add_argument("--n-task", type=int, default=24, help="dry run only")
    ap.add_argument("--n-ctext", type=int, default=6, help="dry run only")
    ap.add_argument("--n-cstim", type=int, default=6, help="dry run only")
    a = ap.parse_args(argv)
    P.check_device(a.device, a.allow_gpu, a.dry_run)
    a.out = a.out or str(ROOT / "results" / ("pilot_v12_dryrun" if a.dry_run else "pilot_v12"))
    P.check_path(a.out)
    if not a.dry_run and P.s5_running():
        raise SystemExit("the S5 battery is running: one heavy job at a time")
    ctx = P.Ctx(a)
    return stage_p0_leak(ctx, a.grad_items)


if __name__ == "__main__":
    main()
