#!/usr/bin/env python3
"""C8 Control — Option A (Prospective H12 Test, Fresh Seeds 10–14).

Implements the frozen pre-registration:
  docs/C8_OPTION_A_H12_PREREG_FROZEN.md
  SHA-256: 395137e0db3155d5773faefe74562a4eac2073856db6aeaee68a4caf6f5b8ea1

Leaves all frozen v1.0 / v1.1 / v1.2 files and prior results completely untouched.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lcm.architectures.build_v12 import BuildV12, SystemV12, config_dict, make_build_v12, make_c9, n_params
from lcm.engagement_v12 import c8_strength_match, capability_gate, recurrence_engaged
from lcm.hooks import find_decoder_layers
from lcm.metrics.pci import random_channels

PREREG_PATH = ROOT / "docs/C8_OPTION_A_H12_PREREG_FROZEN.md"
PREREG_EXPECTED_SHA256 = "395137e0db3155d5773faefe74562a4eac2073856db6aeaee68a4caf6f5b8ea1"
MODEL_ID = "google/gemma-4-E4B"
SEEDS = (10, 11, 12, 13, 14)
STEPS_FULL = 1000
BS = 2
ACCUM = 2
LR = 1e-3
WEIGHT_DECAY = 0.0
GRAD_CLIP = 1.0
CKPT_EVERY = 100
LOG_EVERY = 50
DATA_SEED_PERM = 1000
FAIL_REL = 0.05
MAX_RETRAINS = 1
C8_TOL = 0.10
CAP_MARGIN = float(math.log(1.02))
RHO_MIN12 = 0.044351989030838014  # from results/pilot_v12/P0_s0_calibration.json
M6_LAYERS = (14, 21, 28, 35)
BOOT_B = 2000
BOOT_SEED = 20261218


def now_eet() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def atomic_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def mps_guard(dev: str, limit_gb: float = 24.0) -> None:
    if dev == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()
        m = torch.mps.driver_allocated_memory() / 1e9
        if m > limit_gb:
            raise RuntimeError(f"MPS driver memory {m:.2f} GB exceeded guard {limit_gb} GB")


def gauss_mi(X: np.ndarray, Y: np.ndarray) -> float:
    def ld(A: np.ndarray) -> float:
        C = np.cov(A, rowvar=False) + 1e-6 * np.eye(A.shape[1])
        return float(np.sum(np.log(np.clip(np.linalg.eigvalsh(C), 1e-12, None))))
    return 0.5 * (ld(X) + ld(Y) - ld(np.hstack([X, Y])))


def phi_wms_from_states(states: np.ndarray, idx: np.ndarray | None = None) -> float:
    if idx is None:
        X = np.vstack([s[:-1] for s in states])
        Y = np.vstack([s[1:] for s in states])
    else:
        X = np.vstack([states[i][:-1] for i in idx])
        Y = np.vstack([states[i][1:] for i in idx])
    return gauss_mi(X, Y) - sum(gauss_mi(X[:, k * 8:(k + 1) * 8], Y[:, k * 8:(k + 1) * 8]) for k in range(4))


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=float)
    prev = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[i]))
        val = max(prev, val)
        adj[i] = val
        prev = val
    return [float(x) for x in adj]


@torch.no_grad()
def eval_nll_and_fb(model, layers, sysm: SystemV12, build: BuildV12 | None, chunks: np.ndarray, dev: str, bs: int = 2) -> dict:
    nll_list = []
    fb_a, fb_r = [], []
    for i in range(0, len(chunks), bs):
        x = torch.as_tensor(chunks[i:i + bs], dtype=torch.long, device=dev)
        out = sysm(x)
        lg = out.logits
        lp = torch.log_softmax(lg[:, :-1].float(), dim=-1)
        tok_nll = -lp.gather(-1, x[:, 1:, None]).squeeze(-1)
        nll_list.extend(tok_nll.mean(dim=1).cpu().tolist())
        if build is not None and "fb_add" in build.diag and "fb_res" in build.diag:
            fb_a.append(build.diag["fb_add"].detach().float().cpu())
            fb_r.append(build.diag["fb_res"].detach().float().cpu())
    nll_arr = np.asarray(nll_list, dtype=np.float64)
    res = {"nll": nll_arr, "nll_mean": float(nll_arr.mean())}
    if fb_a:
        A = torch.cat(fb_a, dim=0)[:, 1:]  # positions 1..127 per calibration plan 5b
        R = torch.cat(fb_r, dim=0)[:, 1:]
        q = A / R.clamp_min(1e-12)
        res["fb_ratio"] = {
            "median": float(q.median().item()),
            "mean": float(q.mean().item()),
            "rms": float(q.pow(2).mean().sqrt().item()),
        }
    return res


@torch.no_grad()
def eval_heldout_phi_and_nll(model, layers, sysm: SystemV12, chunks: np.ndarray, proj: np.ndarray, dev: str, bs: int = 2) -> dict:
    nll_list = []
    states_list = []
    proj_t = torch.as_tensor(proj, dtype=torch.float32)  # (d, 8)
    for i in range(0, len(chunks), bs):
        x = torch.as_tensor(chunks[i:i + bs], dtype=torch.long, device=dev)
        buf = {}
        hooks = []
        for L in M6_LAYERS:
            def _mk(layer_idx=L):
                def hk(_m, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    buf[layer_idx] = h.detach().float().cpu()
                return hk
            hooks.append(layers[L].register_forward_hook(_mk()))
        try:
            lg = sysm(x).logits
        finally:
            for hk in hooks:
                hk.remove()
        lp = torch.log_softmax(lg[:, :-1].float(), dim=-1)
        tok_nll = -lp.gather(-1, x[:, 1:, None]).squeeze(-1)
        nll_list.extend(tok_nll.mean(dim=1).cpu().tolist())
        # Project each layer to 8 dims and concatenate -> (B, T, 32)
        parts = [torch.matmul(buf[L], proj_t).numpy() for L in M6_LAYERS]
        cat = np.concatenate(parts, axis=-1)  # (B, T, 32)
        for bi in range(cat.shape[0]):
            states_list.append(cat[bi])
    states_arr = np.asarray(states_list, dtype=np.float64)  # (N, T, 32)
    nll_arr = np.asarray(nll_list, dtype=np.float64)
    phi_val = phi_wms_from_states(states_arr)
    return {
        "nll": nll_arr,
        "nll_mean": float(nll_arr.mean()),
        "phi_wms": float(phi_val),
        "states": states_arr,
    }


def train_one_build(
    model,
    layers,
    d: int,
    NL: int,
    roles: dict,
    kind: str,
    seed: int,
    train_x: np.ndarray,
    ctext: np.ndarray,
    s0_ctext_nll: np.ndarray,
    steps: int,
    dev: str,
    ckpt_dir: Path,
    log_fn,
) -> tuple[BuildV12, dict]:
    final_path = ckpt_dir / f"{kind}_s{seed}_final.pt"
    last_path = ckpt_dir / f"{kind}_s{seed}_last.pt"

    if final_path.exists():
        st = torch.load(final_path, map_location="cpu", weights_only=False)
        if st.get("steps") == steps and st.get("kind") == kind and st.get("seed") == seed:
            b = make_build_v12(kind, d, NL, **roles).to(dev)
            b.load_state_dict(st["build"])
            b.eval()
            log_fn(f"  [RESUME] Loaded completed checkpoint {final_path.name} (train_sec={st.get('train_seconds', 0):.1f}s)")
            return b, st["meta"]

    attempt = 0
    attempts_log = []
    while True:
        torch.manual_seed(seed + 100 * attempt)
        np.random.seed(seed)
        b = make_build_v12(kind, d, NL, **roles).to(dev)
        opt = torch.optim.AdamW(list(b.parameters()), lr=LR, weight_decay=WEIGHT_DECAY)
        step = 0
        elapsed_prev = 0.0

        if last_path.exists() and attempt == 0:
            st = torch.load(last_path, map_location=dev, weights_only=False)
            if st.get("attempt", 0) == attempt and st.get("steps_total") == steps:
                b.load_state_dict(st["build"])
                opt.load_state_dict(st["opt"])
                step = int(st["step"])
                elapsed_prev = float(st.get("elapsed", 0.0))
                log_fn(f"  [RESUME] {kind}_s{seed} from step {step}/{steps} (elapsed={elapsed_prev:.1f}s)")

        sysm = SystemV12(model, b, kind)
        perm = np.random.default_rng(DATA_SEED_PERM + seed).permutation(len(train_x))
        b.train()
        t0 = time.time()
        last_lm = float("nan")
        try:
            while step < steps:
                opt.zero_grad()
                lm_acc = 0.0
                for k in range(ACCUM):
                    j = (step * ACCUM + k) * BS
                    idx = perm[np.arange(j, j + BS) % len(perm)]
                    x = torch.as_tensor(train_x[idx], dtype=torch.long, device=dev)
                    lg = sysm(x).logits
                    lm = F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1))
                    if not torch.isfinite(lm):
                        raise RuntimeError(f"Non-finite loss at {kind}_s{seed} step {step}")
                    (lm / ACCUM).backward()
                    lm_acc += float(lm.detach().item()) / ACCUM
                torch.nn.utils.clip_grad_norm_(b.parameters(), GRAD_CLIP)
                opt.step()
                step += 1
                last_lm = lm_acc
                if step % LOG_EVERY == 0 or step == steps:
                    mps_guard(dev)
                    el = elapsed_prev + (time.time() - t0)
                    log_fn(f"  {kind}_s{seed} attempt={attempt} step={step}/{steps} lm={lm_acc:.4f} elapsed={el:.1f}s ({el/step:.3f}s/step)")
                if step % CKPT_EVERY == 0 and step < steps:
                    atomic_save(
                        {
                            "build": {k: v.cpu() for k, v in b.state_dict().items()},
                            "opt": opt.state_dict(),
                            "step": step,
                            "attempt": attempt,
                            "steps_total": steps,
                            "elapsed": elapsed_prev + (time.time() - t0),
                        },
                        last_path,
                    )
            train_sec = elapsed_prev + (time.time() - t0)
            b.eval()
            ev = eval_nll_and_fb(model, layers, sysm, b, ctext, dev)
        finally:
            sysm.remove()

        failed_5pct = bool(ev["nll_mean"] > float(s0_ctext_nll.mean()) * (1.0 + FAIL_REL))
        attempts_log.append({
            "attempt": attempt,
            "nll_ctext_mean": ev["nll_mean"],
            "training_failure_rule_5pct": failed_5pct,
            "train_seconds": round(train_sec, 2),
        })
        if not failed_5pct or attempt >= MAX_RETRAINS:
            meta = {
                "kind": kind,
                "seed": seed,
                "steps": steps,
                "params": int(n_params(b)),
                "train_seconds": round(train_sec, 2),
                "sec_per_step": round(train_sec / max(steps, 1), 4),
                "final_train_lm": round(last_lm, 5),
                "nll_ctext_mean": ev["nll_mean"],
                "fb_ratio_ctext": ev.get("fb_ratio"),
                "capability_gate_ctext": capability_gate(ev["nll"], s0_ctext_nll, margin=CAP_MARGIN),
                "training_failure_rule_5pct": failed_5pct,
                "retrained": len(attempts_log) > 1,
                "attempts": attempts_log,
                "config": config_dict(b),
            }
            atomic_save(
                {
                    "kind": kind,
                    "seed": seed,
                    "steps": steps,
                    "train_seconds": round(train_sec, 2),
                    "build": {k: v.cpu() for k, v in b.state_dict().items()},
                    "meta": meta,
                },
                final_path,
            )
            last_path.unlink(missing_ok=True)
            meta["checkpoint_sha256"] = sha256_file(final_path)
            b.eval()
            return b, meta

        attempt += 1
        last_path.unlink(missing_ok=True)
        log_fn(f"  [RETRAIN] {kind}_s{seed} triggered 5% training-failure rule (ctext NLL={ev['nll_mean']:.4f}); starting attempt {attempt}")


def bootstrap_contrast(states_a: list[np.ndarray], states_b: list[np.ndarray], picks: np.ndarray) -> dict:
    # Seed-averaged Phi_WMS across seeds for each chunk resample
    n = states_a[0].shape[0]
    full_idx = np.arange(n)
    est_a = float(np.mean([phi_wms_from_states(s, full_idx) for s in states_a]))
    est_b = float(np.mean([phi_wms_from_states(s, full_idx) for s in states_b]))
    diff_est = est_a - est_b
    diffs = np.empty(len(picks), dtype=np.float64)
    for bi, pk in enumerate(picks):
        pa = np.mean([phi_wms_from_states(s, pk) for s in states_a])
        pb = np.mean([phi_wms_from_states(s, pk) for s in states_b])
        diffs[bi] = pa - pb
    ci95 = [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))]
    p_one_sided_raw = float(np.mean(diffs <= 0.0))
    p_one_sided = float((1 + int(np.sum(diffs <= 0.0))) / (len(diffs) + 1))
    p_placement = float((1 + int(np.sum(diffs >= 0.0))) / (len(diffs) + 1))
    return {
        "mean_a": est_a,
        "mean_b": est_b,
        "diff": diff_est,
        "ci95": ci95,
        "p_one_sided": p_one_sided,
        "p_one_sided_raw": p_one_sided_raw,
        "p_placement_one_sided": p_placement,
        "boot_sd": float(np.std(diffs, ddof=1)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast 1-seed smoke check (20 steps, 10 cal/held chunks)")
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"])
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / "results/c8_option_a_h12")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / ("smoke_run.log" if args.smoke else "run.log")
    ckpt_dir = out_dir / ("smoke_checkpoints" if args.smoke else "checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    log_lines = []
    def log_fn(msg: str) -> None:
        line = f"[{now_eet()}] {msg}"
        print(line, flush=True)
        log_lines.append(line)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    t_start = time.time()
    prereg_sha = sha256_file(PREREG_PATH)
    if prereg_sha != PREREG_EXPECTED_SHA256:
        raise RuntimeError(f"Frozen prereg SHA mismatch! got={prereg_sha} expected={PREREG_EXPECTED_SHA256}")

    seeds = (10,) if args.smoke else SEEDS
    steps = 20 if args.smoke else STEPS_FULL
    boot_b = 100 if args.smoke else BOOT_B

    log_fn(f"=== C8 Option A (Prospective H12) {'SMOKE' if args.smoke else 'FULL'} START ===")
    log_fn(f"HEAD={git_head()} prereg_sha256={prereg_sha} device={args.device} seeds={seeds} steps={steps}")

    # Load data
    train_x = np.load(ROOT / "data/wikitext_train_6000x128.npy")
    val_all = np.load(ROOT / "data/wikitext_val_200x128.npy")
    ctext = val_all[100:200]
    held_path = ROOT / "data/heldout_v12/heldout_confirmatory_wikitext103_test_100x128.npy"
    held_sha = sha256_file(held_path)
    held_x = np.load(held_path)

    if args.smoke:
        ctext = ctext[:10]
        held_x = held_x[:10]

    log_fn(f"Data loaded: train={train_x.shape}, ctext={ctext.shape}, held={held_x.shape} (held_sha={held_sha})")

    # Load frozen base model
    from transformers import AutoModelForCausalLM
    dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
    log_fn(f"Loading {MODEL_ID} ({dtype}) on {args.device}...")
    t_load = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(args.device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    _, layers = find_decoder_layers(model)
    NL = len(layers)
    d = int(model.get_input_embeddings().weight.shape[1])
    roles = dict(L_r=NL // 3, L_b=(2 * NL) // 3, L_lo=round(12 * NL / 42), L_hi=round(20 * NL / 42), L_mon=(5 * NL) // 6)
    proj = random_channels(d, 8, seed=99)
    log_fn(f"Model loaded in {time.time() - t_load:.1f}s: NL={NL}, d={d}, roles={roles}, M6_layers={M6_LAYERS}")

    # S0 baseline on C-text and fresh held-out
    s0_sys = SystemV12(model, None, "S0")
    s0_ctext = eval_nll_and_fb(model, layers, s0_sys, None, ctext, args.device)
    s0_held = eval_heldout_phi_and_nll(model, layers, s0_sys, held_x, proj, args.device)
    s0_sys.remove()
    log_fn(f"S0 baseline: ctext_nll={s0_ctext['nll_mean']:.5f}, held_nll={s0_held['nll_mean']:.5f}, held_phi_wms={s0_held['phi_wms']:.6f}")

    # Train S2 and C8 for each seed, run C-text manipulation checks & strength matching, then evaluate on fresh held-out
    per_seed = {}
    states_by_sys = {"S2": [], "C8_unscaled": [], "C8_matched": [], "C9": [], "LES-R": []}

    for seed in seeds:
        log_fn(f"--- Seed {seed}: Training S2 and C8 ---")
        b_s2, meta_s2 = train_one_build(
            model, layers, d, NL, roles, "S2", seed, train_x, ctext, s0_ctext["nll"], steps, args.device, ckpt_dir, log_fn
        )
        b_c8, meta_c8 = train_one_build(
            model, layers, d, NL, roles, "C8", seed, train_x, ctext, s0_ctext["nll"], steps, args.device, ckpt_dir, log_fn
        )
        assert meta_s2["params"] == meta_c8["params"] == 1313536, f"Param mismatch: S2={meta_s2['params']}, C8={meta_c8['params']}"

        # Calibration checks on C-text
        r_s2 = meta_s2["fb_ratio_ctext"]["median"]
        r_c8 = meta_c8["fb_ratio_ctext"]["median"]
        rec_eng = recurrence_engaged(r_s2, RHO_MIN12)
        sm = c8_strength_match(r_c8, r_s2, tol=C8_TOL)
        kappa = float(sm["kappa"])

        # Build C8_matched, C9, LES-R
        b_c8_m = copy.deepcopy(b_c8).to(args.device).eval()
        b_c8_m.cfg.c8_kappa = kappa
        b_c9 = make_c9(b_s2, seed=2000 + seed).to(args.device).eval()
        b_lesr = copy.deepcopy(b_s2).to(args.device).eval()
        b_lesr.cfg.rec_off = True

        # Verify C-text metrics for C8_matched, C9, LES-R
        sys_c8m = SystemV12(model, b_c8_m, "C8_matched")
        ct_c8m = eval_nll_and_fb(model, layers, sys_c8m, b_c8_m, ctext, args.device)
        sys_c8m.remove()

        sys_c9 = SystemV12(model, b_c9, "C9")
        ct_c9 = eval_nll_and_fb(model, layers, sys_c9, b_c9, ctext, args.device)
        sys_c9.remove()

        sys_lesr = SystemV12(model, b_lesr, "LES-R")
        ct_lesr = eval_nll_and_fb(model, layers, sys_lesr, b_lesr, ctext, args.device)
        sys_lesr.remove()

        r_c8m = ct_c8m["fb_ratio"]["median"]
        post_match_ratio = r_c8m / max(r_s2, 1e-12)
        c8m_cap_ctext = capability_gate(ct_c8m["nll"], s0_ctext["nll"], margin=CAP_MARGIN)
        log_fn(
            f"  Seed {seed} C-text checks: r_S2={r_s2:.5f} (engaged={rec_eng['engaged']}), "
            f"r_C8={r_c8:.5f}, ratio={sm['ratio']:.4f}, matched_raw={sm['matched']}, kappa={kappa:.5f}, "
            f"post_ratio={post_match_ratio:.4f}, C8m_ctext_cap_pass={c8m_cap_ctext['pass']}"
        )

        # Evaluate all 5 systems on fresh held-out text
        held_res = {}
        for name, bld in [
            ("S2", b_s2),
            ("C8_unscaled", b_c8),
            ("C8_matched", b_c8_m),
            ("C9", b_c9),
            ("LES-R", b_lesr),
        ]:
            sysm = SystemV12(model, bld, name)
            hr = eval_heldout_phi_and_nll(model, layers, sysm, held_x, proj, args.device)
            sysm.remove()
            cap_h = capability_gate(hr["nll"], s0_held["nll"], margin=CAP_MARGIN)
            held_res[name] = {
                "phi_wms": hr["phi_wms"],
                "nll_mean": hr["nll_mean"],
                "nll_diff_vs_S0": float((hr["nll"] - s0_held["nll"]).mean()),
                "capability_gate_heldout": cap_h,
            }
            states_by_sys[name].append(hr["states"])

        lesr_nll_diff = float(np.max(np.abs(ct_lesr["nll"] - s0_ctext["nll"])))
        lesr_phi_diff = float(abs(held_res["LES-R"]["phi_wms"] - s0_held["phi_wms"]))
        log_fn(
            f"  Seed {seed} Held-out Phi_WMS: S2={held_res['S2']['phi_wms']:.6f}, "
            f"C8m={held_res['C8_matched']['phi_wms']:.6f}, C8u={held_res['C8_unscaled']['phi_wms']:.6f}, "
            f"C9={held_res['C9']['phi_wms']:.6f}, LES-R={held_res['LES-R']['phi_wms']:.6f} (|LESR-S0|={lesr_phi_diff:.2e})"
        )

        per_seed[str(seed)] = {
            "S2_train": meta_s2,
            "C8_train": meta_c8,
            "recurrence_engagement": rec_eng,
            "c8_strength_match": {
                **sm,
                "r_S2": r_s2,
                "r_C8_unscaled": r_c8,
                "r_C8_matched": r_c8m,
                "post_scale_ratio": post_match_ratio,
                "post_scale_within_10pct": bool(0.90 <= post_match_ratio <= 1.10),
                "c8_matched_ctext_nll": ct_c8m["nll_mean"],
                "c8_matched_capability_gate_ctext": c8m_cap_ctext,
                "c8_strength_matchable": bool(
                    (0.90 <= post_match_ratio <= 1.10)
                    and c8m_cap_ctext["pass"]
                    and held_res["C8_matched"]["capability_gate_heldout"]["pass"]
                ),
            },
            "c9_ctext_capability_gate": capability_gate(ct_c9["nll"], s0_ctext["nll"], margin=CAP_MARGIN),
            "lesr_sanity": {
                "max_abs_ctext_nll_diff_vs_S0": lesr_nll_diff,
                "abs_held_phi_diff_vs_S0": lesr_phi_diff,
                "pass": bool(lesr_nll_diff < 1e-5 and lesr_phi_diff < 1e-5),
            },
            "heldout": held_res,
        }
        del b_s2, b_c8, b_c8_m, b_c9, b_lesr
        gc.collect()
        mps_guard(args.device)

    # Bootstrap analysis
    log_fn(f"Running paired chunk bootstrap (B={boot_b}, seed={BOOT_SEED})...")
    rng = np.random.default_rng(BOOT_SEED)
    n_chunks = len(held_x)
    picks = rng.integers(0, n_chunks, size=(boot_b, n_chunks))

    primary_pairs = [
        ("S2_vs_C8_matched", "S2", "C8_matched"),
        ("S2_vs_C9", "S2", "C9"),
        ("S2_vs_LES-R", "S2", "LES-R"),
    ]
    primary_contrasts = {}
    p_raw_list = []
    for cname, sa, sb in primary_pairs:
        c = bootstrap_contrast(states_by_sys[sa], states_by_sys[sb], picks)
        # Per-seed contrasts
        per_s = {}
        pos_count = 0
        neg_count = 0
        for idx_s, seed in enumerate(seeds):
            sc = bootstrap_contrast([states_by_sys[sa][idx_s]], [states_by_sys[sb][idx_s]], picks)
            per_s[str(seed)] = sc
            if sc["diff"] > 0:
                pos_count += 1
            elif sc["diff"] < 0:
                neg_count += 1
        c["per_seed"] = per_s
        c["n_seeds_positive"] = pos_count
        c["n_seeds_negative"] = neg_count
        c["all_seeds_positive"] = bool(pos_count == len(seeds))
        c["all_seeds_negative"] = bool(neg_count == len(seeds))
        primary_contrasts[cname] = c
        p_raw_list.append(c["p_one_sided"])

    holm_ps = holm_adjust(p_raw_list)
    for (cname, _, _), ph in zip(primary_pairs, holm_ps):
        primary_contrasts[cname]["p_holm"] = ph
        primary_contrasts[cname]["pass_contrast"] = bool(
            ph < 0.05
            and primary_contrasts[cname]["ci95"][0] > 0.0
            and primary_contrasts[cname]["all_seeds_positive"]
        )

    # Sensitivity contrasts
    s0_states_rep = [s0_held["states"] for _ in seeds]
    sensitivity_contrasts = {
        "S2_vs_C8_unscaled": bootstrap_contrast(states_by_sys["S2"], states_by_sys["C8_unscaled"], picks),
        "S2_vs_S0": bootstrap_contrast(states_by_sys["S2"], s0_states_rep, picks),
        "C8_matched_vs_S0": bootstrap_contrast(states_by_sys["C8_matched"], s0_states_rep, picks),
        "C8_unscaled_vs_S0": bootstrap_contrast(states_by_sys["C8_unscaled"], s0_states_rep, picks),
        "C9_vs_S0": bootstrap_contrast(states_by_sys["C9"], s0_states_rep, picks),
    }

    # Manipulation checks aggregate
    all_s2_engaged = all(per_seed[str(s)]["recurrence_engagement"]["engaged"] for s in seeds)
    all_c8_matchable = all(per_seed[str(s)]["c8_strength_match"]["c8_strength_matchable"] for s in seeds)
    all_lesr_ok = all(per_seed[str(s)]["lesr_sanity"]["pass"] for s in seeds)
    manip_ok = bool(all_s2_engaged and all_c8_matchable and all_lesr_ok)

    # Pre-registered decision rule
    c_c8 = primary_contrasts["S2_vs_C8_matched"]
    c_c9 = primary_contrasts["S2_vs_C9"]
    c_lesr = primary_contrasts["S2_vs_LES-R"]

    if not manip_ok:
        h12_verdict = "INCONCLUSIVE_MANIPULATION_CHECK_FAILED"
        h6_status = "stays preliminary (manipulation check or strength-match failure)"
    elif c_c8["pass_contrast"] and c_c9["pass_contrast"] and c_lesr["pass_contrast"]:
        h12_verdict = "PASS"
        h6_status = "stays a pass; C8 control run (Option A / H12 passed): adapter-placement explanation not supported"
    elif (c_c8["ci95"][1] < 0.0) or (c_c8["all_seeds_negative"] and c_c8["p_placement_one_sided"] < 0.05):
        h12_verdict = "FAIL_PLACEMENT_DIRECTION"
        h6_status = "downgraded: recorded pass against C1, but explained by adapter placement at layer 12"
    else:
        h12_verdict = "INCONCLUSIVE"
        h6_status = "stays preliminary (inconclusive: H12 pass/downgrade criteria not met)"

    # Aggregate Phi_WMS & NLL tables
    agg = {}
    for sys_name in ("S2", "C8_matched", "C8_unscaled", "C9", "LES-R"):
        phis = [per_seed[str(s)]["heldout"][sys_name]["phi_wms"] for s in seeds]
        nlls = [per_seed[str(s)]["heldout"][sys_name]["nll_mean"] for s in seeds]
        agg[sys_name] = {
            "phi_wms_mean": float(np.mean(phis)),
            "phi_wms_sd": float(np.std(phis, ddof=1)) if len(phis) > 1 else 0.0,
            "nll_mean": float(np.mean(nlls)),
            "nll_sd": float(np.std(nlls, ddof=1)) if len(nlls) > 1 else 0.0,
        }
    agg["S0"] = {"phi_wms_mean": s0_held["phi_wms"], "phi_wms_sd": 0.0, "nll_mean": s0_held["nll_mean"], "nll_sd": 0.0}

    wall_total = round(time.time() - t_start, 2)
    summary = {
        "mode": "smoke" if args.smoke else "full",
        "completed_eet": now_eet(),
        "wall_seconds": wall_total,
        "git_head": git_head(),
        "prereg_path": str(PREREG_PATH.relative_to(ROOT)),
        "prereg_sha256": prereg_sha,
        "heldout_path": str(held_path.relative_to(ROOT)),
        "heldout_sha256": held_sha,
        "model_id": MODEL_ID,
        "device": args.device,
        "dtype": str(dtype),
        "seeds": list(seeds),
        "steps": steps,
        "bootstrap_B": boot_b,
        "bootstrap_seed": BOOT_SEED,
        "rho_min12": RHO_MIN12,
        "parameter_parity": {"S2": 1313536, "C8": 1313536, "C9": 1313536, "LES-R": 1313536, "S0": 0},
        "manipulation_checks": {
            "all_s2_engaged": all_s2_engaged,
            "all_c8_strength_matchable": all_c8_matchable,
            "all_lesr_sanity_pass": all_lesr_ok,
            "all_passed": manip_ok,
        },
        "aggregate": agg,
        "primary_contrasts_h12": primary_contrasts,
        "sensitivity_contrasts": sensitivity_contrasts,
        "verdict": {
            "h12_verdict": h12_verdict,
            "h6_status": h6_status,
            "frozen_v10_h6_unchanged": {
                "Sfull": 0.420948,
                "C1": 0.369502,
                "diff": 0.051446,
                "ci95": [0.030077, 0.072533],
            },
        },
        "per_seed": per_seed,
    }

    sum_path = out_dir / ("smoke_summary.json" if args.smoke else "summary.json")
    atomic_write(sum_path, json.dumps(summary, indent=2) + "\n")
    log_fn(f"Wrote {sum_path.name} in {wall_total:.1f}s | H12 verdict={h12_verdict} | H6={h6_status}")

    if not args.smoke:
        integ = [
            f"Integrity check: {now_eet()}",
            f"git_head: {git_head()}",
            f"prereg_sha256: {prereg_sha} (matches frozen: {prereg_sha == PREREG_EXPECTED_SHA256})",
            f"heldout_sha256: {held_sha}",
            f"summary_sha256: {sha256_file(sum_path)}",
            f"wall_seconds: {wall_total}",
            f"h12_verdict: {h12_verdict}",
            f"h6_status: {h6_status}",
        ]
        atomic_write(out_dir / "integrity_check.txt", "\n".join(integ) + "\n")


if __name__ == "__main__":
    main()
