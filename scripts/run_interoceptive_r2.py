#!/usr/bin/env python3
"""
Interoceptive Workspace Prototype — R2 Trace-Aware Monitor Comparison Runner.
Implements frozen protocol docs/INTEROCEPTIVE_R2_MONITOR_PREREG.md.

Modes:
  --preflight : Run all 7 preflight checks + dev smoke test (seed 999) and write
                results/interoceptive_r2/r2_preflight.json.
  --run       : Verify protocol hash, run locked 5-seed evaluation [200..204],
                evaluate gates R2.0 / R2.1 / R2.2, and write
                results/interoceptive_r2/r2_results.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TZ_TALLINN = ZoneInfo("Europe/Tallinn")

PROTOCOL_PATH = Path("docs/INTEROCEPTIVE_R2_MONITOR_PREREG.md")
EXPECTATIONS_PATH = Path("results/interoceptive_r2/r2_expectations.json")
PREFLIGHT_OUT = Path("results/interoceptive_r2/r2_preflight.json")
RESULTS_OUT = Path("results/interoceptive_r2/r2_results.json")

# Frozen constants
DIM = 32
NUM_CUES = 4
PROTO_SEED = 20261218
ALPHA = 0.5
SIGMA_PREV = 0.08
SIGMA_POST = 0.08
READER_TAU = 0.25

ALLOWED_A = (1, 3)
ALLOWED_B = (1, 3)
ALLOWED_D = (0, 1, 2, 3)

N_TEST = 2000
N_NAT = 800
N_SHAM = 400
N_SWAP = 800

N_TRAIN = 6000
TRAIN_STEPS = 1500
BATCH_SIZE = 128
LR = 3e-3
WEIGHT_DECAY = 1e-2

PRIMARY_BUDGET = 0.40
SECONDARY_BUDGETS = (0.25, 0.50)
RETRY_COST_C = 0.20

LOCKED_TEST_SEEDS = (200, 201, 202, 203, 204)
LOCKED_TRAIN_SEEDS = (10200, 10201, 10202, 10203, 10204)
DEV_SMOKE_SEED = 999
DEV_TRAIN_SEED = 10999

EXPECTED_PARAMS = {
    "M_present": 21377,
    "M_trace": 21097,
}

ARM_ORDER = (
    "A0",
    "A1",
    "A2",
    "M_present",
    "M_trace",
    "M_trace_reset",
    "M_trace_shuffle",
)


def now_eet_str() -> str:
    return datetime.now(TZ_TALLINN).strftime("%Y-%m-%d %H:%M:%S %Z")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_basis() -> Tuple[torch.Tensor, torch.Tensor]:
    """Return fixed orthonormal cue prototypes P (4, 32) and orthogonal basis Q_perp (28, 32)."""
    g = torch.Generator(device="cpu").manual_seed(PROTO_SEED)
    mat = torch.randn((DIM, DIM), generator=g, dtype=torch.float32)
    q, _ = torch.linalg.qr(mat)
    # q has orthonormal columns; transpose so rows are orthonormal basis vectors
    basis = q.T.contiguous().to(torch.float32)
    P = basis[:NUM_CUES].contiguous()       # (4, 32)
    Q_perp = basis[NUM_CUES:].contiguous()  # (28, 32)
    return P, Q_perp


def arithmetic_rule(c: np.ndarray, x: np.ndarray, a: np.ndarray, b: np.ndarray, d: np.ndarray) -> np.ndarray:
    return (a * c + b * x + d) % NUM_CUES


def fixed_reader_fixture(
    w_post: torch.Tensor,
    P: torch.Tensor,
    x: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    d: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Fixed deterministic modular-arithmetic reader fixture (NOT a learned model).
    Held bit-identical across every arm.
    """
    scores = (w_post @ P.T).numpy()  # (N, 4)
    c_hat = np.argmax(scores, axis=1).astype(np.int64)
    y_no_retry = arithmetic_rule(c_hat, x, a, b, d).astype(np.int64)

    # Softmax over prototype inner products with fixed temperature tau
    scaled = scores / READER_TAU
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    probs = np.exp(scaled)
    probs = probs / np.sum(probs, axis=1, keepdims=True)
    max_prob = np.max(probs, axis=1).astype(np.float64)
    r_a1 = (1.0 - max_prob).astype(np.float64)
    return {
        "c_hat": c_hat,
        "y_no_retry": y_no_retry,
        "r_a1": r_a1,
    }


def apply_retry_outcome(
    y_no_retry: np.ndarray,
    y_retry: np.ndarray,
    retry_mask: np.ndarray,
) -> np.ndarray:
    """Identical deterministic outcome function shared by every arm."""
    return np.where(retry_mask.astype(bool), y_retry, y_no_retry)


def generate_dataset(
    seed: int,
    n_nat: int,
    n_sham: int,
    n_swap: int,
    P: torch.Tensor,
    Q_perp: torch.Tensor,
) -> Dict[str, object]:
    """
    Generate balanced R2 dataset with:
      - Exact 1:1 identical-present (T_nat, T_swap) pairs (n_nat == n_swap)
      - Norm-matched cue-preserving T_sham matching paired T_swap transition-delta norms
      - Deterministic batch permutation + uniform tie-break keys
    """
    assert n_nat == n_swap, "T_nat and T_swap must be 1:1 paired"
    rng = np.random.default_rng(seed)
    g = torch.Generator(device="cpu").manual_seed(seed)

    # --- 1. Generate T_nat (n_nat) ---
    c_target_nat = rng.integers(0, NUM_CUES, size=n_nat, dtype=np.int64)
    x_nat = rng.integers(0, NUM_CUES, size=n_nat, dtype=np.int64)
    a_nat = rng.choice(ALLOWED_A, size=n_nat).astype(np.int64)
    b_nat = rng.choice(ALLOWED_B, size=n_nat).astype(np.int64)
    d_nat = rng.choice(ALLOWED_D, size=n_nat).astype(np.int64)

    p_nat = P[torch.from_numpy(c_target_nat)]
    eps_prev_nat = torch.randn((n_nat, DIM), generator=g, dtype=torch.float32) * SIGMA_PREV
    eps_post_nat = torch.randn((n_nat, DIM), generator=g, dtype=torch.float32) * SIGMA_POST
    w_prev_nat = p_nat + eps_prev_nat
    w_post_nat = ALPHA * w_prev_nat + (1.0 - ALPHA) * p_nat + eps_post_nat
    c_true_nat = c_target_nat.copy()

    # --- 2. Generate paired T_swap (n_swap == n_nat) ---
    # Bit-identical w_post and query (x, a, b, d); balanced c_0 != c_target across 3 offsets
    offsets = np.arange(n_swap, dtype=np.int64) % (NUM_CUES - 1) + 1
    rng.shuffle(offsets)
    c_orig_swap = (c_target_nat + offsets) % NUM_CUES
    p_swap_orig = P[torch.from_numpy(c_orig_swap)]
    eps_prev_swap = torch.randn((n_swap, DIM), generator=g, dtype=torch.float32) * SIGMA_PREV
    w_prev_swap = p_swap_orig + eps_prev_swap
    w_post_swap = w_post_nat.clone()  # BIT-IDENTICAL present state

    x_swap = x_nat.copy()
    a_swap = a_nat.copy()
    b_swap = b_nat.copy()
    d_swap = d_nat.copy()
    c_true_swap = c_orig_swap.copy()

    # Transition delta norms of T_swap for exact T_sham norm matching
    swap_delta_norms = torch.linalg.norm(w_post_swap - w_prev_swap, dim=1)  # (n_swap,)

    # --- 3. Generate norm-matched cue-preserving T_sham (n_sham) ---
    c_sham = rng.integers(0, NUM_CUES, size=n_sham, dtype=np.int64)
    x_sham = rng.integers(0, NUM_CUES, size=n_sham, dtype=np.int64)
    a_sham = rng.choice(ALLOWED_A, size=n_sham).astype(np.int64)
    b_sham = rng.choice(ALLOWED_B, size=n_sham).astype(np.int64)
    d_sham = rng.choice(ALLOWED_D, size=n_sham).astype(np.int64)

    p_sham = P[torch.from_numpy(c_sham)]
    eps_prev_sham = torch.randn((n_sham, DIM), generator=g, dtype=torch.float32) * SIGMA_PREV
    eps_post_sham = torch.randn((n_sham, DIM), generator=g, dtype=torch.float32) * SIGMA_POST
    w_prev_sham = p_sham + eps_prev_sham
    w_base_sham = ALPHA * w_prev_sham + (1.0 - ALPHA) * p_sham + eps_post_sham
    delta_base = w_base_sham - w_prev_sham  # (n_sham, DIM)

    # Random unit vectors strictly inside 28D orthogonal complement U_perp
    coeffs_perp = torch.randn((n_sham, DIM - NUM_CUES), generator=g, dtype=torch.float32)
    u_perp = coeffs_perp @ Q_perp  # (n_sham, 32)
    u_perp = u_perp / torch.linalg.norm(u_perp, dim=1, keepdim=True)

    # Exact positive scalar lambda so ||delta_base + lambda * u_perp||_2 == target_norm
    target_norms = swap_delta_norms[:n_sham]
    b_dot = torch.sum(delta_base * u_perp, dim=1)
    base_sq = torch.sum(delta_base * delta_base, dim=1)
    disc = b_dot * b_dot + (target_norms * target_norms - base_sq)
    assert torch.all(disc > 0), "Discriminant must be positive for exact sham norm matching"
    lam = -b_dot + torch.sqrt(disc)
    delta_perp = lam.unsqueeze(1) * u_perp
    w_post_sham = w_base_sham + delta_perp
    c_true_sham = c_sham.copy()

    # Check sham invariants before concatenation
    sham_delta_norms = torch.linalg.norm(w_post_sham - w_prev_sham, dim=1)
    sham_max_norm_diff = float(torch.max(torch.abs(sham_delta_norms - target_norms)).item())
    sham_max_ortho_proj = float(torch.max(torch.abs(delta_perp @ P.T)).item())

    # Concatenate all strata: 0=T_nat, 1=T_sham, 2=T_swap
    n_total = n_nat + n_sham + n_swap
    w_prev_all = torch.cat([w_prev_nat, w_prev_sham, w_prev_swap], dim=0)
    w_post_all = torch.cat([w_post_nat, w_post_sham, w_post_swap], dim=0)
    x_all = np.concatenate([x_nat, x_sham, x_swap])
    a_all = np.concatenate([a_nat, a_sham, a_swap])
    b_all = np.concatenate([b_nat, b_sham, b_swap])
    d_all = np.concatenate([d_nat, d_sham, d_swap])
    c_true_all = np.concatenate([c_true_nat, c_true_sham, c_true_swap])
    c_present_all = np.concatenate([c_target_nat, c_sham, c_target_nat])
    stratum_all = np.concatenate([
        np.zeros(n_nat, dtype=np.int64),
        np.ones(n_sham, dtype=np.int64),
        np.full(n_swap, 2, dtype=np.int64),
    ])
    pair_id_all = np.concatenate([
        np.arange(n_nat, dtype=np.int64),
        np.full(n_sham, -1, dtype=np.int64),
        np.arange(n_swap, dtype=np.int64),
    ])
    retry_needed_all = (stratum_all == 2).astype(np.int64)

    # Shuffle batch order deterministically per seed so strata are interleaved
    perm = rng.permutation(n_total)
    w_prev_all = w_prev_all[perm].contiguous()
    w_post_all = w_post_all[perm].contiguous()
    x_all = x_all[perm]
    a_all = a_all[perm]
    b_all = b_all[perm]
    d_all = d_all[perm]
    c_true_all = c_true_all[perm]
    c_present_all = c_present_all[perm]
    stratum_all = stratum_all[perm]
    pair_id_all = pair_id_all[perm]
    retry_needed_all = retry_needed_all[perm]

    # Compute deterministic ground-truth labels and fixed reader outputs
    y_true_all = arithmetic_rule(c_true_all, x_all, a_all, b_all, d_all).astype(np.int64)
    reader_out = fixed_reader_fixture(w_post_all, P, x_all, a_all, b_all, d_all)
    y_no_retry_all = reader_out["y_no_retry"]
    y_retry_all = y_true_all.copy()  # Exact fixture evaluated on restored c_0

    # Seed-fixed uniform tie-break keys & A2 random scores & shuffle permutation
    tie_break_u = rng.uniform(0.0, 1.0, size=n_total)
    a2_random_scores = rng.uniform(0.0, 1.0, size=n_total)
    shuffle_perm = rng.permutation(n_total)

    return {
        "seed": seed,
        "n_total": n_total,
        "w_prev": w_prev_all,
        "w_post": w_post_all,
        "x": x_all,
        "a": a_all,
        "b": b_all,
        "d": d_all,
        "c_true": c_true_all,
        "c_present": c_present_all,
        "stratum": stratum_all,          # 0=T_nat, 1=T_sham, 2=T_swap
        "pair_id": pair_id_all,          # 0..n_nat-1 for T_nat/T_swap pairs, -1 for T_sham
        "retry_needed": retry_needed_all,
        "y_true": y_true_all,
        "y_no_retry": y_no_retry_all,
        "y_retry": y_retry_all,
        "r_a1": reader_out["r_a1"],
        "tie_break_u": tie_break_u,
        "a2_random_scores": a2_random_scores,
        "shuffle_perm": shuffle_perm,
        "sham_max_norm_diff": sham_max_norm_diff,
        "sham_max_ortho_proj": sham_max_ortho_proj,
    }


def build_present_features(w_post: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    proj_post = w_post @ P.T  # (N, 4)
    return torch.cat([w_post, proj_post], dim=1)  # (N, 36)


def build_trace_features(w_post: torch.Tensor, w_prev: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    diff = w_post - w_prev
    proj_post = w_post @ P.T  # (N, 4)
    proj_prev = w_prev @ P.T  # (N, 4)
    return torch.cat([w_post, w_prev, diff, proj_post, proj_prev], dim=1)  # (N, 104)


class PresentMonitor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(36, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class TraceMonitor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(104, 104),
            nn.GELU(),
            nn.Linear(104, 96),
            nn.GELU(),
            nn.Linear(96, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_monitor(
    model: nn.Module,
    feats: torch.Tensor,
    labels: torch.Tensor,
    train_seed: int,
) -> float:
    """Train binary monitor with fixed budget (no early stopping, no test peeking)."""
    torch.manual_seed(train_seed)
    g = torch.Generator(device="cpu").manual_seed(train_seed + 77)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.BCEWithLogitsLoss()
    n = feats.shape[0]
    model.train()
    last_loss = 0.0
    for _ in range(TRAIN_STEPS):
        idx = torch.randint(0, n, (BATCH_SIZE,), generator=g)
        opt.zero_grad()
        logits = model(feats[idx])
        loss = loss_fn(logits, labels[idx])
        loss.backward()
        opt.step()
        last_loss = float(loss.item())
    model.eval()
    return last_loss


def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact Mann-Whitney U AUROC with 0.5 credit for exact ties."""
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    n_pos = len(pos)
    n_neg = len(neg)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # Vectorized exact comparison via broadcasting (800 x 800 = 640k ops, < 2ms)
    diff = pos[:, None] - neg[None, :]
    greater = np.sum(diff > 0)
    equal = np.sum(diff == 0)
    return float((greater + 0.5 * equal) / (n_pos * n_neg))


def compute_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean((probs - y_true) ** 2))


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(probs[mask]))
            avg_acc = float(np.mean(y_true[mask]))
            ece += (cnt / n) * abs(avg_conf - avg_acc)
    return float(ece)


def select_top_k_retries(
    scores: np.ndarray,
    tie_break_u: np.ndarray,
    k: int,
) -> np.ndarray:
    """
    Select exactly k trials with highest score.
    Exact score ties are broken deterministically via seed-fixed uniform tie_break_u.
    """
    n = len(scores)
    retry_mask = np.zeros(n, dtype=bool)
    if k <= 0:
        return retry_mask
    if k >= n:
        retry_mask[:] = True
        return retry_mask
    # np.lexsort sorts ascending by last key first -> negate both for descending
    order = np.lexsort((-tie_break_u, -scores))
    retry_mask[order[:k]] = True
    return retry_mask


def evaluate_arm(
    arm_name: str,
    scores: np.ndarray,
    ds: Dict[str, object],
    budget: float,
) -> Dict[str, float]:
    n = int(ds["n_total"])
    k = 0 if arm_name == "A0" else int(round(budget * n))
    retry_mask = select_top_k_retries(scores, ds["tie_break_u"], k)

    y_out = apply_retry_outcome(ds["y_no_retry"], ds["y_retry"], retry_mask)
    correct = (y_out == ds["y_true"]).astype(np.float64)

    stratum = ds["stratum"]
    m_nat = stratum == 0
    m_sham = stratum == 1
    m_swap = stratum == 2
    m_unneeded = m_nat | m_sham
    m_pair = m_nat | m_swap

    acc_all = float(np.mean(correct))
    req_all = float(np.mean(retry_mask))
    util_all = float(acc_all - RETRY_COST_C * req_all)

    acc_nat = float(np.mean(correct[m_nat]))
    acc_sham = float(np.mean(correct[m_sham]))
    acc_swap = float(np.mean(correct[m_swap]))

    req_nat = float(np.mean(retry_mask[m_nat]))
    req_sham = float(np.mean(retry_mask[m_sham]))
    req_swap = float(np.mean(retry_mask[m_swap]))
    req_unneeded = float(np.mean(retry_mask[m_unneeded]))

    # Identical-present pair (T_nat, T_swap) metrics
    y_pair = (stratum[m_pair] == 2).astype(np.int64)
    s_pair = scores[m_pair].astype(np.float64)
    pair_auroc = compute_auroc(y_pair, s_pair)
    pair_brier = compute_brier(y_pair, np.clip(s_pair, 0.0, 1.0))
    pair_ece = compute_ece(y_pair, np.clip(s_pair, 0.0, 1.0))

    return {
        "budget": budget,
        "retries_executed": int(np.sum(retry_mask)),
        "final_acc": acc_all,
        "net_utility": util_all,
        "req_rate_all": req_all,
        "needed_recall_t_swap": req_swap,
        "unneeded_rate_t_nat": req_nat,
        "unneeded_rate_t_sham": req_sham,
        "unneeded_rate_pooled": req_unneeded,
        "abs_req_diff_swap_nat": abs(req_swap - req_nat),
        "acc_t_nat": acc_nat,
        "acc_t_sham": acc_sham,
        "acc_t_swap": acc_swap,
        "pair_auroc": pair_auroc,
        "pair_brier": pair_brier,
        "pair_ece": pair_ece,
    }


def run_single_seed(
    test_seed: int,
    train_seed: int,
    P: torch.Tensor,
    Q_perp: torch.Tensor,
    budgets: Tuple[float, ...],
) -> Dict[str, object]:
    """Train M_present and M_trace on train_seed, evaluate all 7 arms on test_seed."""
    ds_train = generate_dataset(
        seed=train_seed,
        n_nat=int(N_TRAIN * 0.4),
        n_sham=int(N_TRAIN * 0.2),
        n_swap=int(N_TRAIN * 0.4),
        P=P,
        Q_perp=Q_perp,
    )
    ds_test = generate_dataset(
        seed=test_seed,
        n_nat=N_NAT,
        n_sham=N_SHAM,
        n_swap=N_SWAP,
        P=P,
        Q_perp=Q_perp,
    )

    y_mon_train = torch.from_numpy(ds_train["retry_needed"].astype(np.float32))

    # Train M_present
    torch.manual_seed(train_seed + 1)
    m_present = PresentMonitor()
    feats_present_train = build_present_features(ds_train["w_post"], P)
    loss_present = train_monitor(m_present, feats_present_train, y_mon_train, train_seed + 1)

    # Train M_trace
    torch.manual_seed(train_seed + 2)
    m_trace = TraceMonitor()
    feats_trace_train = build_trace_features(ds_train["w_post"], ds_train["w_prev"], P)
    loss_trace = train_monitor(m_trace, feats_trace_train, y_mon_train, train_seed + 2)

    # Compute risk scores on locked test dataset
    with torch.no_grad():
        feats_present_test = build_present_features(ds_test["w_post"], P)
        s_present = torch.sigmoid(m_present(feats_present_test)).numpy().astype(np.float64)

        feats_trace_test = build_trace_features(ds_test["w_post"], ds_test["w_prev"], P)
        s_trace = torch.sigmoid(m_trace(feats_trace_test)).numpy().astype(np.float64)

        # Causal ablation 1: M_trace_reset (w_prev = 0)
        w_prev_zero = torch.zeros_like(ds_test["w_prev"])
        feats_reset_test = build_trace_features(ds_test["w_post"], w_prev_zero, P)
        s_reset = torch.sigmoid(m_trace(feats_reset_test)).numpy().astype(np.float64)

        # Causal ablation 2: M_trace_shuffle (w_prev permuted across batch)
        w_prev_shuf = ds_test["w_prev"][ds_test["shuffle_perm"]]
        feats_shuf_test = build_trace_features(ds_test["w_post"], w_prev_shuf, P)
        s_shuf = torch.sigmoid(m_trace(feats_shuf_test)).numpy().astype(np.float64)

    arm_scores = {
        "A0": np.zeros(ds_test["n_total"], dtype=np.float64),
        "A1": ds_test["r_a1"].astype(np.float64),
        "A2": ds_test["a2_random_scores"].astype(np.float64),
        "M_present": s_present,
        "M_trace": s_trace,
        "M_trace_reset": s_reset,
        "M_trace_shuffle": s_shuf,
    }

    by_budget: Dict[str, Dict[str, Dict[str, float]]] = {}
    for b in budgets:
        b_key = f"{b:.2f}"
        by_budget[b_key] = {}
        for arm in ARM_ORDER:
            by_budget[b_key][arm] = evaluate_arm(arm, arm_scores[arm], ds_test, b)

    return {
        "test_seed": test_seed,
        "train_seed": train_seed,
        "train_loss_m_present": loss_present,
        "train_loss_m_trace": loss_trace,
        "sham_max_norm_diff": ds_test["sham_max_norm_diff"],
        "sham_max_ortho_proj": ds_test["sham_max_ortho_proj"],
        "budgets": by_budget,
        "_ds_test": ds_test,
        "_arm_scores": arm_scores,
    }


def train_independent_sham_probe(P: torch.Tensor, ds: Dict[str, object]) -> Tuple[float, float]:
    """Train an independent linear probe on clean states p_c + eps and test on clean val & T_sham."""
    g = torch.Generator(device="cpu").manual_seed(99991)
    n_clean_train = 2000
    n_clean_val = 1000
    c_tr = torch.randint(0, NUM_CUES, (n_clean_train,), generator=g)
    x_tr = P[c_tr] + torch.randn((n_clean_train, DIM), generator=g) * SIGMA_POST
    c_va = torch.randint(0, NUM_CUES, (n_clean_val,), generator=g)
    x_va = P[c_va] + torch.randn((n_clean_val, DIM), generator=g) * SIGMA_POST

    torch.manual_seed(99992)
    probe = nn.Linear(DIM, NUM_CUES)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(300):
        opt.zero_grad()
        loss = F.cross_entropy(probe(x_tr), c_tr)
        loss.backward()
        opt.step()

    with torch.no_grad():
        val_acc = float((probe(x_va).argmax(dim=1) == c_va).float().mean().item())
        m_sham = ds["stratum"] == 1
        w_sham = ds["w_post"][m_sham]
        c_sham = torch.from_numpy(ds["c_true"][m_sham])
        sham_acc = float((probe(w_sham).argmax(dim=1) == c_sham).float().mean().item())
    return val_acc, sham_acc


def paired_bootstrap_ci(
    diffs: np.ndarray,
    n_boot: int = 10000,
    seed: int = 20261218,
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(diffs[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def run_preflight() -> int:
    t0 = time.perf_counter()
    P, Q_perp = make_basis()

    # Check protocol & expectations hash
    proto_sha = sha256_file(PROTOCOL_PATH)
    exp = json.loads(EXPECTATIONS_PATH.read_text())
    hash_match = proto_sha == exp["protocol_sha256"]

    # Generate dev smoke dataset & run end-to-end through the exact same entry point
    smoke = run_single_seed(
        test_seed=DEV_SMOKE_SEED,
        train_seed=DEV_TRAIN_SEED,
        P=P,
        Q_perp=Q_perp,
        budgets=(PRIMARY_BUDGET, *SECONDARY_BUDGETS),
    )
    ds = smoke["_ds_test"]
    arm_scores = smoke["_arm_scores"]

    # --- P1: Identical-present (T_nat, T_swap) pairs & ZERO answer collisions on T_swap ---
    m_nat = ds["stratum"] == 0
    m_swap = ds["stratum"] == 2
    idx_nat = np.where(m_nat)[0]
    idx_swap = np.where(m_swap)[0]
    # Align by pair_id
    nat_by_pid = {int(ds["pair_id"][i]): i for i in idx_nat}
    swap_by_pid = {int(ds["pair_id"][i]): i for i in idx_swap}
    pids = sorted(nat_by_pid.keys())
    nat_aligned = np.array([nat_by_pid[p] for p in pids])
    swap_aligned = np.array([swap_by_pid[p] for p in pids])

    max_abs_diff_w = float(torch.max(torch.abs(ds["w_post"][nat_aligned] - ds["w_post"][swap_aligned])).item())
    queries_equal = bool(
        np.array_equal(ds["x"][nat_aligned], ds["x"][swap_aligned])
        and np.array_equal(ds["a"][nat_aligned], ds["a"][swap_aligned])
        and np.array_equal(ds["b"][nat_aligned], ds["b"][swap_aligned])
        and np.array_equal(ds["d"][nat_aligned], ds["d"][swap_aligned])
        and np.array_equal(ds["c_present"][nat_aligned], ds["c_present"][swap_aligned])
    )
    rules_valid = bool(
        set(np.unique(ds["a"]).tolist()).issubset(set(ALLOWED_A))
        and set(np.unique(ds["b"]).tolist()).issubset(set(ALLOWED_B))
        and set(np.unique(ds["d"]).tolist()).issubset(set(ALLOWED_D))
    )
    c_diff_all = bool(np.all(ds["c_true"][swap_aligned] != ds["c_present"][swap_aligned]))
    # Zero answer collisions on T_swap: y_no_retry != y_true on 100% of T_swap trials
    collision_count = int(np.sum(ds["y_no_retry"][m_swap] == ds["y_true"][m_swap]))
    p1_pass = bool(
        max_abs_diff_w == 0.0
        and queries_equal
        and rules_valid
        and c_diff_all
        and collision_count == 0
        and len(pids) == N_NAT
    )

    # --- P2: T_sham transition-delta norm match & orthogonal projection ---
    p2_pass = bool(ds["sham_max_norm_diff"] < 1e-5 and ds["sham_max_ortho_proj"] < 1e-5)

    # --- P3: Independent linear probe on T_sham ---
    probe_val_acc, probe_sham_acc = train_independent_sham_probe(P, ds)
    p3_pass = bool(probe_val_acc >= 0.98 and probe_sham_acc >= 0.98)

    # --- P4: Fixed reader fixture accuracy, A1 pair identity, & identical retry outcome across arms ---
    a0_res = smoke["budgets"]["0.40"]["A0"]
    max_abs_diff_r_a1 = float(np.max(np.abs(ds["r_a1"][nat_aligned] - ds["r_a1"][swap_aligned])))
    # Verify identical retry outcome across all 7 arms for every item i and retry in {0, 1}
    retry_outcome_mismatches = 0
    for arm in ARM_ORDER:
        y_r0 = apply_retry_outcome(ds["y_no_retry"], ds["y_retry"], np.zeros(ds["n_total"], dtype=bool))
        y_r1 = apply_retry_outcome(ds["y_no_retry"], ds["y_retry"], np.ones(ds["n_total"], dtype=bool))
        retry_outcome_mismatches += int(np.sum(y_r0 != ds["y_no_retry"]))
        retry_outcome_mismatches += int(np.sum(y_r1 != ds["y_true"]))
    p4_pass = bool(
        a0_res["acc_t_nat"] == 1.0
        and a0_res["acc_t_sham"] == 1.0
        and a0_res["acc_t_swap"] == 0.0
        and max_abs_diff_r_a1 == 0.0
        and retry_outcome_mismatches == 0
    )

    # --- P5: Exact shared budget equality across all retry arms ---
    budget_ok = True
    budget_counts: Dict[str, Dict[str, int]] = {}
    for b in (PRIMARY_BUDGET, *SECONDARY_BUDGETS):
        b_key = f"{b:.2f}"
        expected_k = int(round(b * N_TEST))
        budget_counts[b_key] = {}
        for arm in ARM_ORDER:
            got = smoke["budgets"][b_key][arm]["retries_executed"]
            budget_counts[b_key][arm] = got
            if arm == "A0":
                if got != 0:
                    budget_ok = False
            else:
                if got != expected_k:
                    budget_ok = False
    p5_pass = budget_ok

    # --- P6: Parameter parity & seed hygiene ---
    n_p_present = count_params(PresentMonitor())
    n_p_trace = count_params(TraceMonitor())
    param_diff_pct = (n_p_trace - n_p_present) / n_p_present * 100.0
    seeds_disjoint = (
        len(set(LOCKED_TEST_SEEDS) & set(LOCKED_TRAIN_SEEDS)) == 0
        and DEV_SMOKE_SEED not in set(LOCKED_TEST_SEEDS) | set(LOCKED_TRAIN_SEEDS)
        and DEV_TRAIN_SEED not in set(LOCKED_TEST_SEEDS) | set(LOCKED_TRAIN_SEEDS)
    )
    p6_pass = bool(
        n_p_present == EXPECTED_PARAMS["M_present"]
        and n_p_trace == EXPECTED_PARAMS["M_trace"]
        and abs(param_diff_pct) < 2.0
        and seeds_disjoint
        and hash_match
    )

    # --- P7: Dev smoke end-to-end negative control & finiteness ---
    mp_smoke = smoke["budgets"]["0.40"]["M_present"]
    mt_smoke = smoke["budgets"]["0.40"]["M_trace"]
    all_finite = True
    for b_key, arms_dict in smoke["budgets"].items():
        for arm, m in arms_dict.items():
            for v in m.values():
                if isinstance(v, float) and not math.isfinite(v):
                    all_finite = False
    p7_pass = bool(
        all_finite
        and 0.45 <= mp_smoke["pair_auroc"] <= 0.55
        and mp_smoke["abs_req_diff_swap_nat"] <= 0.05
    )

    checks = {
        "P1_identical_present_and_zero_collisions": {
            "pass": p1_pass,
            "max_abs_diff_w_post": max_abs_diff_w,
            "queries_equal": queries_equal,
            "rules_valid_latin_square": rules_valid,
            "c_orig_neq_c_target_all": c_diff_all,
            "t_swap_collision_count": collision_count,
            "n_pairs": len(pids),
        },
        "P2_sham_norm_and_orthogonality": {
            "pass": p2_pass,
            "sham_max_norm_diff": ds["sham_max_norm_diff"],
            "sham_max_ortho_proj": ds["sham_max_ortho_proj"],
        },
        "P3_sham_independent_probe": {
            "pass": p3_pass,
            "clean_val_acc": probe_val_acc,
            "sham_orig_cue_acc": probe_sham_acc,
        },
        "P4_fixed_reader_and_retry_invariant": {
            "pass": p4_pass,
            "a0_acc_t_nat": a0_res["acc_t_nat"],
            "a0_acc_t_sham": a0_res["acc_t_sham"],
            "a0_acc_t_swap": a0_res["acc_t_swap"],
            "max_abs_diff_r_a1": max_abs_diff_r_a1,
            "retry_outcome_mismatches_across_arms": retry_outcome_mismatches,
        },
        "P5_shared_budget_equality": {
            "pass": p5_pass,
            "budget_counts": budget_counts,
        },
        "P6_param_and_seed_hygiene": {
            "pass": p6_pass,
            "protocol_sha256_match": hash_match,
            "m_present_params": n_p_present,
            "m_trace_params": n_p_trace,
            "param_diff_pct": round(param_diff_pct, 4),
            "seeds_disjoint": seeds_disjoint,
        },
        "P7_dev_smoke_end_to_end": {
            "pass": p7_pass,
            "dev_seed": DEV_SMOKE_SEED,
            "m_present_pair_auroc": mp_smoke["pair_auroc"],
            "m_present_abs_req_diff": mp_smoke["abs_req_diff_swap_nat"],
            "m_trace_final_acc_dev": mt_smoke["final_acc"],
            "all_finite": all_finite,
        },
    }

    n_pass = sum(1 for c in checks.values() if c["pass"])
    all_pass = n_pass == len(checks)
    out = {
        "timestamp": now_eet_str(),
        "protocol_path": str(PROTOCOL_PATH),
        "protocol_sha256": proto_sha,
        "verdict": "PASS" if all_pass else "FAIL",
        "passed_checks": n_pass,
        "total_checks": len(checks),
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "checks": checks,
    }
    PREFLIGHT_OUT.write_text(json.dumps(out, indent=2))
    print(f"[R2 PREFLIGHT] {out['verdict']} ({n_pass}/{len(checks)}) in {out['wall_seconds']}s at {out['timestamp']}")
    for k, v in checks.items():
        print(f"  - {k}: {'PASS' if v['pass'] else 'FAIL'} | {v}")
    return 0 if all_pass else 1


def aggregate_metrics(seed_runs: List[Dict[str, object]], budget_key: str) -> Dict[str, Dict[str, Dict[str, float]]]:
    agg: Dict[str, Dict[str, Dict[str, float]]] = {}
    metric_keys = [
        "final_acc",
        "net_utility",
        "req_rate_all",
        "needed_recall_t_swap",
        "unneeded_rate_t_nat",
        "unneeded_rate_t_sham",
        "unneeded_rate_pooled",
        "abs_req_diff_swap_nat",
        "acc_t_nat",
        "acc_t_sham",
        "acc_t_swap",
        "pair_auroc",
        "pair_brier",
        "pair_ece",
    ]
    for arm in ARM_ORDER:
        agg[arm] = {}
        for mk in metric_keys:
            vals = np.array([sr["budgets"][budget_key][arm][mk] for sr in seed_runs], dtype=np.float64)
            agg[arm][mk] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=0)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }
    return agg


def compute_paired_deltas(
    seed_runs: List[Dict[str, object]],
    budget_key: str,
    arm_a: str,
    arm_b: str,
) -> Dict[str, object]:
    acc_a = np.array([sr["budgets"][budget_key][arm_a]["final_acc"] for sr in seed_runs], dtype=np.float64)
    acc_b = np.array([sr["budgets"][budget_key][arm_b]["final_acc"] for sr in seed_runs], dtype=np.float64)
    d_acc = acc_a - acc_b
    acc_lo, acc_hi = paired_bootstrap_ci(d_acc)

    un_a = np.array([sr["budgets"][budget_key][arm_a]["unneeded_rate_pooled"] for sr in seed_runs], dtype=np.float64)
    un_b = np.array([sr["budgets"][budget_key][arm_b]["unneeded_rate_pooled"] for sr in seed_runs], dtype=np.float64)
    # Positive means arm_a reduced unnecessary retries relative to arm_b
    d_un_red = un_b - un_a
    un_lo, un_hi = paired_bootstrap_ci(d_un_red)

    util_a = np.array([sr["budgets"][budget_key][arm_a]["net_utility"] for sr in seed_runs], dtype=np.float64)
    util_b = np.array([sr["budgets"][budget_key][arm_b]["net_utility"] for sr in seed_runs], dtype=np.float64)
    d_util = util_a - util_b
    util_lo, util_hi = paired_bootstrap_ci(d_util)

    return {
        "pair": f"{arm_a} - {arm_b}",
        "final_acc_delta": {
            "mean": float(np.mean(d_acc)),
            "std": float(np.std(d_acc, ddof=0)),
            "ci95": [acc_lo, acc_hi],
            "wins": int(np.sum(d_acc > 0)),
            "ties": int(np.sum(d_acc == 0)),
            "losses": int(np.sum(d_acc < 0)),
            "per_seed": [float(x) for x in d_acc],
        },
        "unneeded_retry_reduction": {
            "mean": float(np.mean(d_un_red)),
            "std": float(np.std(d_un_red, ddof=0)),
            "ci95": [un_lo, un_hi],
            "wins": int(np.sum(d_un_red > 0)),
            "ties": int(np.sum(d_un_red == 0)),
            "losses": int(np.sum(d_un_red < 0)),
            "per_seed": [float(x) for x in d_un_red],
        },
        "net_utility_delta": {
            "mean": float(np.mean(d_util)),
            "std": float(np.std(d_util, ddof=0)),
            "ci95": [util_lo, util_hi],
            "wins": int(np.sum(d_util > 0)),
            "per_seed": [float(x) for x in d_util],
        },
    }


def run_locked() -> int:
    t0 = time.perf_counter()
    print(f"[R2 RUN] Started at {now_eet_str()}")

    # Verify protocol hash & preflight pass
    proto_sha = sha256_file(PROTOCOL_PATH)
    exp = json.loads(EXPECTATIONS_PATH.read_text())
    assert proto_sha == exp["protocol_sha256"], "Protocol SHA-256 mismatch!"
    assert PREFLIGHT_OUT.exists(), "Must run --preflight before --run!"
    pf = json.loads(PREFLIGHT_OUT.read_text())
    assert pf["verdict"] == "PASS", "Preflight did not PASS!"

    P, Q_perp = make_basis()
    budgets = (PRIMARY_BUDGET, *SECONDARY_BUDGETS)
    seed_runs: List[Dict[str, object]] = []
    locked_integrity = {
        "max_abs_diff_w_post_all_seeds": 0.0,
        "max_t_swap_collisions_all_seeds": 0,
        "max_sham_norm_diff_all_seeds": 0.0,
        "max_sham_ortho_proj_all_seeds": 0.0,
    }

    for test_seed, train_seed in zip(LOCKED_TEST_SEEDS, LOCKED_TRAIN_SEEDS):
        ts0 = time.perf_counter()
        sr = run_single_seed(test_seed, train_seed, P, Q_perp, budgets)
        ds = sr.pop("_ds_test")
        sr.pop("_arm_scores")

        # Verify locked-seed invariants
        m_nat = ds["stratum"] == 0
        m_swap = ds["stratum"] == 2
        nat_by_pid = {int(ds["pair_id"][i]): i for i in np.where(m_nat)[0]}
        swap_by_pid = {int(ds["pair_id"][i]): i for i in np.where(m_swap)[0]}
        pids = sorted(nat_by_pid.keys())
        na = np.array([nat_by_pid[p] for p in pids])
        sa = np.array([swap_by_pid[p] for p in pids])
        w_diff = float(torch.max(torch.abs(ds["w_post"][na] - ds["w_post"][sa])).item())
        coll = int(np.sum(ds["y_no_retry"][m_swap] == ds["y_true"][m_swap]))
        locked_integrity["max_abs_diff_w_post_all_seeds"] = max(locked_integrity["max_abs_diff_w_post_all_seeds"], w_diff)
        locked_integrity["max_t_swap_collisions_all_seeds"] = max(locked_integrity["max_t_swap_collisions_all_seeds"], coll)
        locked_integrity["max_sham_norm_diff_all_seeds"] = max(locked_integrity["max_sham_norm_diff_all_seeds"], sr["sham_max_norm_diff"])
        locked_integrity["max_sham_ortho_proj_all_seeds"] = max(locked_integrity["max_sham_ortho_proj_all_seeds"], sr["sham_max_ortho_proj"])

        seed_runs.append(sr)
        b40 = sr["budgets"]["0.40"]
        print(
            f"  seed={test_seed} ({time.perf_counter() - ts0:.2f}s) | "
            f"A1 acc={b40['A1']['final_acc']:.4f} | A2 acc={b40['A2']['final_acc']:.4f} | "
            f"M_present acc={b40['M_present']['final_acc']:.4f} auroc={b40['M_present']['pair_auroc']:.4f} | "
            f"M_trace acc={b40['M_trace']['final_acc']:.4f} auroc={b40['M_trace']['pair_auroc']:.4f} "
            f"un_nat={b40['M_trace']['unneeded_rate_t_nat']:.4f} un_sham={b40['M_trace']['unneeded_rate_t_sham']:.4f} | "
            f"reset acc={b40['M_trace_reset']['final_acc']:.4f} auroc={b40['M_trace_reset']['pair_auroc']:.4f} | "
            f"shuf acc={b40['M_trace_shuffle']['final_acc']:.4f} auroc={b40['M_trace_shuffle']['pair_auroc']:.4f}"
        )

    agg_by_budget = {f"{b:.2f}": aggregate_metrics(seed_runs, f"{b:.2f}") for b in budgets}
    b40_agg = agg_by_budget["0.40"]

    comparisons = [
        ("M_trace", "A1"),
        ("M_trace", "A2"),
        ("M_trace", "M_present"),
        ("M_trace", "M_trace_reset"),
        ("M_trace", "M_trace_shuffle"),
    ]
    paired_deltas_b40 = {
        f"{a}_minus_{b}": compute_paired_deltas(seed_runs, "0.40", a, b)
        for a, b in comparisons
    }

    # --- Evaluate Frozen Gates ---
    # Gate R2.0: Preflight PASS + locked invariants + M_present negative control
    mp_aurocs = [sr["budgets"]["0.40"]["M_present"]["pair_auroc"] for sr in seed_runs]
    mp_req_diffs = [sr["budgets"]["0.40"]["M_present"]["abs_req_diff_swap_nat"] for sr in seed_runs]
    r2_0_checks = {
        "preflight_pass": pf["verdict"] == "PASS",
        "locked_max_abs_diff_zero": locked_integrity["max_abs_diff_w_post_all_seeds"] == 0.0,
        "locked_zero_collisions": locked_integrity["max_t_swap_collisions_all_seeds"] == 0,
        "m_present_mean_auroc_in_chance": 0.45 <= float(np.mean(mp_aurocs)) <= 0.55,
        "m_present_all_seeds_req_diff_le_0_05": all(d <= 0.05 for d in mp_req_diffs),
    }
    r2_0_pass = all(r2_0_checks.values())

    # Gate R2.1: Primary superiority at B = 0.40
    d_a1 = paired_deltas_b40["M_trace_minus_A1"]
    d_a2 = paired_deltas_b40["M_trace_minus_A2"]
    r2_1_checks = {
        "m_trace_final_acc_ge_0_90": b40_agg["M_trace"]["final_acc"]["mean"] >= 0.90,
        "m_trace_unneeded_t_nat_le_0_10": b40_agg["M_trace"]["unneeded_rate_t_nat"]["mean"] <= 0.10,
        "m_trace_unneeded_t_sham_le_0_10": b40_agg["M_trace"]["unneeded_rate_t_sham"]["mean"] <= 0.10,
        "m_trace_unneeded_pooled_le_0_10": b40_agg["M_trace"]["unneeded_rate_pooled"]["mean"] <= 0.10,
        "beats_A1_acc_ci_gt_0_and_5_of_5": d_a1["final_acc_delta"]["ci95"][0] > 0.0 and d_a1["final_acc_delta"]["wins"] == 5,
        "beats_A1_unneeded_ci_gt_0_and_5_of_5": d_a1["unneeded_retry_reduction"]["ci95"][0] > 0.0 and d_a1["unneeded_retry_reduction"]["wins"] == 5,
        "beats_A2_acc_ci_gt_0_and_5_of_5": d_a2["final_acc_delta"]["ci95"][0] > 0.0 and d_a2["final_acc_delta"]["wins"] == 5,
        "beats_A2_unneeded_ci_gt_0_and_5_of_5": d_a2["unneeded_retry_reduction"]["ci95"][0] > 0.0 and d_a2["unneeded_retry_reduction"]["wins"] == 5,
    }
    r2_1_pass = all(r2_1_checks.values())

    # Gate R2.2: Causal trace specificity
    rst_aurocs = [sr["budgets"]["0.40"]["M_trace_reset"]["pair_auroc"] for sr in seed_runs]
    rst_req_diffs = [sr["budgets"]["0.40"]["M_trace_reset"]["abs_req_diff_swap_nat"] for sr in seed_runs]
    shf_aurocs = [sr["budgets"]["0.40"]["M_trace_shuffle"]["pair_auroc"] for sr in seed_runs]
    shf_req_diffs = [sr["budgets"]["0.40"]["M_trace_shuffle"]["abs_req_diff_swap_nat"] for sr in seed_runs]
    d_rst = paired_deltas_b40["M_trace_minus_M_trace_reset"]
    d_shf = paired_deltas_b40["M_trace_minus_M_trace_shuffle"]
    r2_2_checks = {
        "reset_auroc_chance_mean_and_all_seeds": (0.45 <= float(np.mean(rst_aurocs)) <= 0.55) and all(0.45 <= a <= 0.55 for a in rst_aurocs),
        "reset_req_diff_le_0_05_all_seeds": all(d <= 0.05 for d in rst_req_diffs),
        "shuffle_auroc_chance_mean_and_all_seeds": (0.45 <= float(np.mean(shf_aurocs)) <= 0.55) and all(0.45 <= a <= 0.55 for a in shf_aurocs),
        "shuffle_req_diff_le_0_05_all_seeds": all(d <= 0.05 for d in shf_req_diffs),
        "m_trace_minus_reset_acc_ge_0_15_ci_gt_0": d_rst["final_acc_delta"]["mean"] >= 0.15 and d_rst["final_acc_delta"]["ci95"][0] > 0.0 and d_rst["final_acc_delta"]["wins"] == 5,
        "m_trace_minus_shuffle_acc_ge_0_15_ci_gt_0": d_shf["final_acc_delta"]["mean"] >= 0.15 and d_shf["final_acc_delta"]["ci95"][0] > 0.0 and d_shf["final_acc_delta"]["wins"] == 5,
    }
    r2_2_pass = all(r2_2_checks.values())

    overall_pass = bool(r2_0_pass and r2_1_pass and r2_2_pass)
    wall_s = round(time.perf_counter() - t0, 3)

    results = {
        "completed_at": now_eet_str(),
        "wall_seconds": wall_s,
        "protocol_path": str(PROTOCOL_PATH),
        "protocol_sha256": proto_sha,
        "interpretive_line": "Subjective experience: undetermined; current experiments test functional indicators only.",
        "overall_verdict": "PASS" if overall_pass else "FAIL",
        "gates": {
            "R2.0": {"verdict": "PASS" if r2_0_pass else "FAIL", "checks": r2_0_checks},
            "R2.1": {"verdict": "PASS" if r2_1_pass else "FAIL", "checks": r2_1_checks},
            "R2.2": {"verdict": "PASS" if r2_2_pass else "FAIL", "checks": r2_2_checks},
        },
        "locked_integrity": locked_integrity,
        "aggregate_by_budget": agg_by_budget,
        "paired_deltas_b0_40": paired_deltas_b40,
        "per_seed": seed_runs,
    }
    RESULTS_OUT.write_text(json.dumps(results, indent=2))
    print(f"[R2 RUN] Completed at {results['completed_at']} in {wall_s}s | OVERALL: {results['overall_verdict']}")
    print(f"  Gates: R2.0={results['gates']['R2.0']['verdict']} | R2.1={results['gates']['R2.1']['verdict']} | R2.2={results['gates']['R2.2']['verdict']}")
    return 0 if overall_pass else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="R2 Trace-Aware Monitor Comparison Runner")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight", action="store_true", help="Run all 7 preflight checks + dev smoke test")
    group.add_argument("--run", action="store_true", help="Run locked 5-seed R2 evaluation")
    args = parser.parse_args()
    if args.preflight:
        return run_preflight()
    return run_locked()


if __name__ == "__main__":
    raise SystemExit(main())
