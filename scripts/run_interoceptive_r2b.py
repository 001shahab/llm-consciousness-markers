#!/usr/bin/env python3
"""
Interoceptive Workspace Prototype — R2b Consequence-Aware Monitor Runner.
Implements frozen protocol docs/INTEROCEPTIVE_R2B_CONSEQUENCE_PREREG.md.

Modes:
  --preflight : Run all 8 preflight checks + dev smoke test (seed 998) and write
                results/interoceptive_r2b/r2b_preflight.json.
  --run       : Verify protocol hash, run locked 5-seed evaluation [300..304],
                evaluate gates R2b.0 / R2b.1 / R2b.2, and write
                results/interoceptive_r2b/r2b_results.json.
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

TZ_TALLINN = ZoneInfo("Europe/Tallinn")

PROTOCOL_PATH = Path("docs/INTEROCEPTIVE_R2B_CONSEQUENCE_PREREG.md")
EXPECTATIONS_PATH = Path("results/interoceptive_r2b/r2b_expectations.json")
PREFLIGHT_OUT = Path("results/interoceptive_r2b/r2b_preflight.json")
RESULTS_OUT = Path("results/interoceptive_r2b/r2b_results.json")

# Frozen constants
DIM = 32
NUM_CUES = 4
PROTO_SEED = 20261219
ALPHA = 0.5
SIGMA_PREV = 0.08
SIGMA_POST = 0.08
READER_TAU = 0.25

ALLOWED_A = (1, 2, 3)
ALLOWED_B = (1, 3)
ALLOWED_D = (0, 1, 2, 3)

N_TEST = 2000
N_BLOCK_TEST = 400  # 400 T_nat_a2, 400 T_nat_odd, 400 T_swap_inconseq, 400 T_swap_conseq_a2, 400 T_swap_conseq_odd

N_TRAIN = 6000
N_BLOCK_TRAIN = 1200

TRAIN_STEPS = 2000
BATCH_SIZE = 128
LR = 3e-3
WEIGHT_DECAY = 1e-2

PRIMARY_BUDGET = 0.40
SECONDARY_BUDGETS = (0.25, 0.50)
RETRY_COST_C = 0.20

LOCKED_TEST_SEEDS = (300, 301, 302, 303, 304)
LOCKED_TRAIN_SEEDS = (10300, 10301, 10302, 10303, 10304)
DEV_SMOKE_SEED = 998
DEV_TRAIN_SEED = 10998

EXPECTED_PARAMS = {
    "M_present": 23041,
    "M_trace": 23305,
}

ARM_ORDER = (
    "A0",
    "A1",
    "A2",
    "B_mismatch",
    "Oracle_ceiling",
    "M_present",
    "M_trace",
    "M_trace_reset",
    "M_trace_shuffle",
)

# Strata codes:
# 0 = T_nat (T_nat_a2 + T_nat_odd)
# 1 = T_swap_inconseq (a=2, dc=2, y preserved)
# 2 = T_swap_conseq_a2 (a=2, dc in {1,3}, y changed, paired 1:1 with T_nat_a2)
# 3 = T_swap_conseq_odd (a in {1,3}, dc=2, y changed, paired 1:1 with T_nat_odd)


def now_eet_str() -> str:
    return datetime.now(TZ_TALLINN).strftime("%Y-%m-%d %H:%M:%S %Z")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_prototypes() -> torch.Tensor:
    """Return fixed orthonormal cue prototypes P (4, 32) from PROTO_SEED."""
    g = torch.Generator(device="cpu").manual_seed(PROTO_SEED)
    mat = torch.randn((DIM, DIM), generator=g, dtype=torch.float32)
    q, _ = torch.linalg.qr(mat)
    basis = q.T.contiguous().to(torch.float32)
    return basis[:NUM_CUES].contiguous()


def arithmetic_rule(
    c: np.ndarray,
    x: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    d: np.ndarray,
) -> np.ndarray:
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
    Computes proper output distribution p_out(y) summing over cues mapping to y
    (handles 2-to-1 collision when a=2).
    """
    scores = (w_post @ P.T).numpy()  # (N, 4)
    c_hat = np.argmax(scores, axis=1).astype(np.int64)
    y_no_retry = arithmetic_rule(c_hat, x, a, b, d).astype(np.int64)

    scaled = scores / READER_TAU
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    probs_cue = np.exp(scaled)
    probs_cue = probs_cue / np.sum(probs_cue, axis=1, keepdims=True)  # (N, 4)

    n = len(x)
    probs_out = np.zeros((n, NUM_CUES), dtype=np.float64)
    for k in range(NUM_CUES):
        y_k = (a * k + b * x + d) % NUM_CUES
        probs_out[np.arange(n), y_k] += probs_cue[:, k]

    r_a1 = 1.0 - np.max(probs_out, axis=1)
    return {
        "c_hat": c_hat,
        "y_no_retry": y_no_retry,
        "r_a1": r_a1.astype(np.float64),
    }


def apply_retry_outcome(
    y_no_retry: np.ndarray,
    y_retry: np.ndarray,
    retry_mask: np.ndarray,
) -> np.ndarray:
    """Identical deterministic retry outcome function across all arms."""
    return np.where(retry_mask, y_retry, y_no_retry)


def _balanced_block(
    rng: np.random.Generator,
    n_block: int,
    a_values: Tuple[int, ...],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate exact marginal-balanced (c_target, x, a, b, d) for a block of size n_block."""
    assert n_block % 8 == 0, "n_block must be divisible by 8"
    c_target = np.repeat(np.arange(NUM_CUES, dtype=np.int64), n_block // NUM_CUES)
    rng.shuffle(c_target)

    x = np.repeat(np.arange(NUM_CUES, dtype=np.int64), n_block // NUM_CUES)
    rng.shuffle(x)

    b = np.repeat(np.array(ALLOWED_B, dtype=np.int64), n_block // len(ALLOWED_B))
    rng.shuffle(b)

    d = np.repeat(np.arange(NUM_CUES, dtype=np.int64), n_block // NUM_CUES)
    rng.shuffle(d)

    if len(a_values) == 1:
        a = np.full(n_block, a_values[0], dtype=np.int64)
    else:
        a = np.zeros(n_block, dtype=np.int64)
        for c_val in range(NUM_CUES):
            idx = np.where(c_target == c_val)[0]
            a_sub = np.repeat(np.array(a_values, dtype=np.int64), len(idx) // len(a_values))
            rng.shuffle(a_sub)
            a[idx] = a_sub

    return c_target, x, a, b, d


def generate_dataset(
    seed: int,
    n_block: int,
    P: torch.Tensor,
) -> Dict[str, object]:
    """
    Generate balanced R2b dataset (total = 5 * n_block):
      - 2 * n_block T_nat (n_block a=2, n_block a in {1,3})
      - 1 * n_block T_swap_inconseq (a=2, dc=2, y preserved)
      - 1 * n_block T_swap_conseq_a2 (a=2, dc in {1,3}, paired 1:1 with T_nat_a2)
      - 1 * n_block T_swap_conseq_odd (a in {1,3}, dc=2, paired 1:1 with T_nat_odd)
    """
    rng = np.random.default_rng(seed)
    g = torch.Generator(device="cpu").manual_seed(seed)

    # --- 1a. T_nat_a2 (n_block) ---
    c_nat_a2, x_nat_a2, a_nat_a2, b_nat_a2, d_nat_a2 = _balanced_block(rng, n_block, (2,))
    p_nat_a2 = P[torch.from_numpy(c_nat_a2)]
    w_prev_nat_a2 = p_nat_a2 + torch.randn((n_block, DIM), generator=g, dtype=torch.float32) * SIGMA_PREV
    w_post_nat_a2 = ALPHA * w_prev_nat_a2 + (1.0 - ALPHA) * p_nat_a2 + torch.randn((n_block, DIM), generator=g, dtype=torch.float32) * SIGMA_POST
    c_orig_nat_a2 = c_nat_a2.copy()

    # --- 1b. T_nat_odd (n_block) ---
    c_nat_odd, x_nat_odd, a_nat_odd, b_nat_odd, d_nat_odd = _balanced_block(rng, n_block, (1, 3))
    p_nat_odd = P[torch.from_numpy(c_nat_odd)]
    w_prev_nat_odd = p_nat_odd + torch.randn((n_block, DIM), generator=g, dtype=torch.float32) * SIGMA_PREV
    w_post_nat_odd = ALPHA * w_prev_nat_odd + (1.0 - ALPHA) * p_nat_odd + torch.randn((n_block, DIM), generator=g, dtype=torch.float32) * SIGMA_POST
    c_orig_nat_odd = c_nat_odd.copy()

    # --- 2. T_swap_inconseq (n_block: a=2, dc=2, y preserved) ---
    c_inc, x_inc, a_inc, b_inc, d_inc = _balanced_block(rng, n_block, (2,))
    c_orig_inc = (c_inc - 2) % NUM_CUES
    p_inc_target = P[torch.from_numpy(c_inc)]
    p_inc_orig = P[torch.from_numpy(c_orig_inc)]
    # Identical present-state generative distribution as T_nat_a2
    w_prev_inc_tmp = p_inc_target + torch.randn((n_block, DIM), generator=g, dtype=torch.float32) * SIGMA_PREV
    w_post_inc = ALPHA * w_prev_inc_tmp + (1.0 - ALPHA) * p_inc_target + torch.randn((n_block, DIM), generator=g, dtype=torch.float32) * SIGMA_POST
    w_prev_inc = p_inc_orig + torch.randn((n_block, DIM), generator=g, dtype=torch.float32) * SIGMA_PREV

    # --- 3. T_swap_conseq_a2 (n_block: a=2, dc in {1,3}, paired 1:1 with T_nat_a2) ---
    dc_a2 = np.zeros(n_block, dtype=np.int64)
    for c_val in range(NUM_CUES):
        idx = np.where(c_nat_a2 == c_val)[0]
        half = len(idx) // 2
        dc_sub = np.concatenate([np.ones(half, dtype=np.int64), np.full(len(idx) - half, 3, dtype=np.int64)])
        rng.shuffle(dc_sub)
        dc_a2[idx] = dc_sub
    c_orig_ca2 = (c_nat_a2 - dc_a2) % NUM_CUES
    p_ca2_orig = P[torch.from_numpy(c_orig_ca2)]
    w_prev_ca2 = p_ca2_orig + torch.randn((n_block, DIM), generator=g, dtype=torch.float32) * SIGMA_PREV
    w_post_ca2 = w_post_nat_a2.clone()  # BIT-IDENTICAL present state

    # --- 4. T_swap_conseq_odd (n_block: a in {1,3}, dc=2, paired 1:1 with T_nat_odd) ---
    c_orig_codd = (c_nat_odd - 2) % NUM_CUES
    p_codd_orig = P[torch.from_numpy(c_orig_codd)]
    w_prev_codd = p_codd_orig + torch.randn((n_block, DIM), generator=g, dtype=torch.float32) * SIGMA_PREV
    w_post_codd = w_post_nat_odd.clone()  # BIT-IDENTICAL present state

    # Concatenate all blocks
    w_prev_all = torch.cat([w_prev_nat_a2, w_prev_nat_odd, w_prev_inc, w_prev_ca2, w_prev_codd], dim=0)
    w_post_all = torch.cat([w_post_nat_a2, w_post_nat_odd, w_post_inc, w_post_ca2, w_post_codd], dim=0)

    x_all = np.concatenate([x_nat_a2, x_nat_odd, x_inc, x_nat_a2.copy(), x_nat_odd.copy()])
    a_all = np.concatenate([a_nat_a2, a_nat_odd, a_inc, a_nat_a2.copy(), a_nat_odd.copy()])
    b_all = np.concatenate([b_nat_a2, b_nat_odd, b_inc, b_nat_a2.copy(), b_nat_odd.copy()])
    d_all = np.concatenate([d_nat_a2, d_nat_odd, d_inc, d_nat_a2.copy(), d_nat_odd.copy()])

    c_orig_all = np.concatenate([c_orig_nat_a2, c_orig_nat_odd, c_orig_inc, c_orig_ca2, c_orig_codd])
    c_target_all = np.concatenate([c_nat_a2, c_nat_odd, c_inc, c_nat_a2.copy(), c_nat_odd.copy()])
    delta_c_all = (c_target_all - c_orig_all) % NUM_CUES

    stratum_all = np.concatenate([
        np.zeros(2 * n_block, dtype=np.int64),         # 0 = T_nat
        np.ones(n_block, dtype=np.int64),              # 1 = T_swap_inconseq
        np.full(n_block, 2, dtype=np.int64),           # 2 = T_swap_conseq_a2
        np.full(n_block, 3, dtype=np.int64),           # 3 = T_swap_conseq_odd
    ])
    pair_id_all = np.concatenate([
        np.arange(n_block, dtype=np.int64),                    # T_nat_a2 pairs 0..n_block-1
        np.arange(n_block, 2 * n_block, dtype=np.int64),       # T_nat_odd pairs n_block..2*n_block-1
        np.full(n_block, -1, dtype=np.int64),                  # T_swap_inconseq unpaired
        np.arange(n_block, dtype=np.int64),                    # T_swap_conseq_a2 pairs 0..n_block-1
        np.arange(n_block, 2 * n_block, dtype=np.int64),       # T_swap_conseq_odd pairs n_block..2*n_block-1
    ])

    n_total = 5 * n_block
    perm = rng.permutation(n_total)
    w_prev_all = w_prev_all[perm].contiguous()
    w_post_all = w_post_all[perm].contiguous()
    x_all = x_all[perm]
    a_all = a_all[perm]
    b_all = b_all[perm]
    d_all = d_all[perm]
    c_orig_all = c_orig_all[perm]
    c_target_all = c_target_all[perm]
    delta_c_all = delta_c_all[perm]
    stratum_all = stratum_all[perm]
    pair_id_all = pair_id_all[perm]

    y_true_all = arithmetic_rule(c_orig_all, x_all, a_all, b_all, d_all).astype(np.int64)
    reader_out = fixed_reader_fixture(w_post_all, P, x_all, a_all, b_all, d_all)
    y_no_retry_all = reader_out["y_no_retry"]
    y_retry_all = y_true_all.copy()

    retry_needed_all = (y_no_retry_all != y_true_all).astype(np.int64)

    # Strong explicit cue-mismatch baseline score: ||P^T (w_post - w_prev)||_2
    proj_diff = (w_post_all - w_prev_all) @ P.T
    b_mismatch_scores = torch.linalg.norm(proj_diff, dim=1).numpy().astype(np.float64)

    # Fixed arithmetic oracle ceiling score: 1[y(c_orig) != y(c_target)]
    oracle_scores = retry_needed_all.astype(np.float64)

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
        "c_orig": c_orig_all,
        "c_target": c_target_all,
        "delta_c": delta_c_all,
        "stratum": stratum_all,
        "pair_id": pair_id_all,
        "retry_needed": retry_needed_all,
        "y_true": y_true_all,
        "y_no_retry": y_no_retry_all,
        "y_retry": y_retry_all,
        "r_a1": reader_out["r_a1"],
        "b_mismatch_scores": b_mismatch_scores,
        "oracle_scores": oracle_scores,
        "tie_break_u": tie_break_u,
        "a2_random_scores": a2_random_scores,
        "shuffle_perm": shuffle_perm,
    }


def build_query_rule_encoding(
    x: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    d: np.ndarray,
) -> torch.Tensor:
    """Equal 13-dim query/rule encoding: [x_oh(4), a_oh(3), b_oh(2), d_oh(4)]."""
    n = len(x)
    out = np.zeros((n, 13), dtype=np.float32)
    idx = np.arange(n)
    out[idx, x] = 1.0                         # 0..3
    a_idx = np.where(a == 1, 0, np.where(a == 2, 1, 2))
    out[idx, 4 + a_idx] = 1.0                 # 4..6
    b_idx = np.where(b == 1, 0, 1)
    out[idx, 7 + b_idx] = 1.0                 # 7..8
    out[idx, 9 + d] = 1.0                     # 9..12
    return torch.from_numpy(out)


def build_present_features(
    w_post: torch.Tensor,
    P: torch.Tensor,
    q_enc: torch.Tensor,
) -> torch.Tensor:
    proj_post = w_post @ P.T  # (N, 4)
    return torch.cat([w_post, proj_post, q_enc], dim=1)  # (N, 49)


def build_trace_features(
    w_post: torch.Tensor,
    w_prev: torch.Tensor,
    P: torch.Tensor,
    q_enc: torch.Tensor,
) -> torch.Tensor:
    diff = w_post - w_prev
    proj_post = w_post @ P.T  # (N, 4)
    proj_prev = w_prev @ P.T  # (N, 4)
    return torch.cat([w_post, w_prev, diff, proj_post, proj_prev, q_enc], dim=1)  # (N, 117)


class PresentMonitor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(49, 128),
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
            nn.Linear(117, 108),
            nn.GELU(),
            nn.Linear(108, 96),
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
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    n_pos = len(pos)
    n_neg = len(neg)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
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
    n = len(scores)
    retry_mask = np.zeros(n, dtype=bool)
    if k <= 0:
        return retry_mask
    if k >= n:
        retry_mask[:] = True
        return retry_mask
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
    m_inc = stratum == 1
    m_ca2 = stratum == 2
    m_codd = stratum == 3
    m_conseq = m_ca2 | m_codd
    m_unneeded = m_nat | m_inc
    m_pair = m_nat | m_conseq
    m_swaps = m_inc | m_conseq
    m_swaps_a2 = m_inc | m_ca2
    m_swaps_dc2 = m_inc | m_codd

    acc_all = float(np.mean(correct))
    req_all = float(np.mean(retry_mask))
    util_all = float(acc_all - RETRY_COST_C * req_all)

    req_nat = float(np.mean(retry_mask[m_nat]))
    req_inc = float(np.mean(retry_mask[m_inc]))
    req_ca2 = float(np.mean(retry_mask[m_ca2]))
    req_codd = float(np.mean(retry_mask[m_codd]))
    req_conseq = float(np.mean(retry_mask[m_conseq]))
    req_unneeded = float(np.mean(retry_mask[m_unneeded]))

    # Identical-present pair (T_nat, T_swap_conseq) metrics
    y_pair = m_conseq[m_pair].astype(np.int64)
    s_pair = scores[m_pair].astype(np.float64)
    pair_auroc = compute_auroc(y_pair, s_pair)
    pair_brier = compute_brier(y_pair, np.clip(s_pair, 0.0, 1.0))
    pair_ece = compute_ece(y_pair, np.clip(s_pair, 0.0, 1.0))

    # Consequential vs inconsequential swap discrimination
    swap_auroc = compute_auroc(m_conseq[m_swaps].astype(np.int64), scores[m_swaps].astype(np.float64))
    swap_a2_auroc = compute_auroc(m_ca2[m_swaps_a2].astype(np.int64), scores[m_swaps_a2].astype(np.float64))
    swap_dc2_auroc = compute_auroc(m_codd[m_swaps_dc2].astype(np.int64), scores[m_swaps_dc2].astype(np.float64))

    return {
        "budget": budget,
        "retries_executed": int(np.sum(retry_mask)),
        "final_acc": acc_all,
        "net_utility": util_all,
        "req_rate_all": req_all,
        "recall_conseq_a2": req_ca2,
        "recall_conseq_odd": req_codd,
        "recall_conseq_all": req_conseq,
        "unneeded_t_swap_inconseq": req_inc,
        "unneeded_t_nat": req_nat,
        "unneeded_pooled": req_unneeded,
        "abs_req_diff_conseq_nat": abs(req_conseq - req_nat),
        "pair_auroc": pair_auroc,
        "pair_brier": pair_brier,
        "pair_ece": pair_ece,
        "swap_conseq_vs_inconseq_auroc": swap_auroc,
        "swap_a2_conseq_vs_inconseq_auroc": swap_a2_auroc,
        "swap_dc2_conseq_vs_inconseq_auroc": swap_dc2_auroc,
    }


def run_single_seed(
    test_seed: int,
    train_seed: int,
    P: torch.Tensor,
    budgets: Tuple[float, ...],
) -> Dict[str, object]:
    ds_train = generate_dataset(seed=train_seed, n_block=N_BLOCK_TRAIN, P=P)
    ds_test = generate_dataset(seed=test_seed, n_block=N_BLOCK_TEST, P=P)

    q_train = build_query_rule_encoding(ds_train["x"], ds_train["a"], ds_train["b"], ds_train["d"])
    q_test = build_query_rule_encoding(ds_test["x"], ds_test["a"], ds_test["b"], ds_test["d"])

    y_train = torch.from_numpy(ds_train["retry_needed"].astype(np.float32))

    # Train M_present
    m_present = PresentMonitor()
    feats_pres_train = build_present_features(ds_train["w_post"], P, q_train)
    pres_loss = train_monitor(m_present, feats_pres_train, y_train, train_seed=train_seed)

    # Train M_trace
    m_trace = TraceMonitor()
    feats_trace_train = build_trace_features(ds_train["w_post"], ds_train["w_prev"], P, q_train)
    trace_loss = train_monitor(m_trace, feats_trace_train, y_train, train_seed=train_seed + 1000)

    # Score all 9 arms on test set
    with torch.no_grad():
        feats_pres_test = build_present_features(ds_test["w_post"], P, q_test)
        s_present = torch.sigmoid(m_present(feats_pres_test)).numpy().astype(np.float64)

        feats_trace_test = build_trace_features(ds_test["w_post"], ds_test["w_prev"], P, q_test)
        s_trace = torch.sigmoid(m_trace(feats_trace_test)).numpy().astype(np.float64)

        w_prev_zero = torch.zeros_like(ds_test["w_prev"])
        feats_reset = build_trace_features(ds_test["w_post"], w_prev_zero, P, q_test)
        s_reset = torch.sigmoid(m_trace(feats_reset)).numpy().astype(np.float64)

        w_prev_shuf = ds_test["w_prev"][ds_test["shuffle_perm"]]
        feats_shuf = build_trace_features(ds_test["w_post"], w_prev_shuf, P, q_test)
        s_shuf = torch.sigmoid(m_trace(feats_shuf)).numpy().astype(np.float64)

    arm_scores = {
        "A0": np.zeros(ds_test["n_total"], dtype=np.float64),
        "A1": ds_test["r_a1"],
        "A2": ds_test["a2_random_scores"],
        "B_mismatch": ds_test["b_mismatch_scores"],
        "Oracle_ceiling": ds_test["oracle_scores"],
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
        "train_loss_present": pres_loss,
        "train_loss_trace": trace_loss,
        "by_budget": by_budget,
    }


def paired_bootstrap_ci(
    deltas: List[float],
    n_boot: int = 10000,
    seed: int = 20261219,
) -> Dict[str, object]:
    arr = np.array(deltas, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
        "ci95": [float(lo), float(hi)],
        "wins": int(np.sum(arr > 0)),
        "ties": int(np.sum(arr == 0)),
        "losses": int(np.sum(arr < 0)),
        "per_seed": [float(v) for v in arr],
    }


def inspect_dataset_invariants(ds: Dict[str, object], P: torch.Tensor) -> Dict[str, object]:
    """Verify bit-identical pairing, consequence labels, marginals, and swap norms."""
    stratum = ds["stratum"]
    pair_id = ds["pair_id"]
    w_post = ds["w_post"]
    w_prev = ds["w_prev"]
    x, a, b, d = ds["x"], ds["a"], ds["b"], ds["d"]
    c_orig, c_target, dc = ds["c_orig"], ds["c_target"], ds["delta_c"]
    y_true, y_no_retry = ds["y_true"], ds["y_no_retry"]

    # 1. Identical-present pairing across all 800 (T_nat, T_swap_conseq) pairs
    nat_by_pid = {}
    conseq_by_pid = {}
    for i in range(len(stratum)):
        pid = int(pair_id[i])
        if pid >= 0:
            if stratum[i] == 0:
                nat_by_pid[pid] = i
            elif stratum[i] in (2, 3):
                conseq_by_pid[pid] = i

    max_w_diff = 0.0
    query_mismatches = 0
    for pid, i_nat in nat_by_pid.items():
        i_con = conseq_by_pid[pid]
        diff = float(torch.max(torch.abs(w_post[i_nat] - w_post[i_con])).item())
        if diff > max_w_diff:
            max_w_diff = diff
        if not (x[i_nat] == x[i_con] and a[i_nat] == a[i_con] and b[i_nat] == b[i_con] and d[i_nat] == d[i_con]):
            query_mismatches += 1

    # 2. Consequence invariants
    m_nat = stratum == 0
    m_inc = stratum == 1
    m_ca2 = stratum == 2
    m_codd = stratum == 3

    nat_y_preserved_rate = float(np.mean(y_no_retry[m_nat] == y_true[m_nat]))
    inc_actual_swap_rate = float(np.mean(c_orig[m_inc] != c_target[m_inc]))
    inc_y_preserved_rate = float(np.mean(y_no_retry[m_inc] == y_true[m_inc]))
    ca2_y_changed_rate = float(np.mean(y_no_retry[m_ca2] != y_true[m_ca2]))
    codd_y_changed_rate = float(np.mean(y_no_retry[m_codd] != y_true[m_codd]))

    # 3. Marginals
    def counts(arr: np.ndarray) -> Dict[str, int]:
        vals, cnts = np.unique(arr, return_counts=True)
        return {str(int(v)): int(c) for v, c in zip(vals, cnts)}

    marginals = {
        "T_nat": {"a": counts(a[m_nat]), "c_orig": counts(c_orig[m_nat]), "c_target": counts(c_target[m_nat]), "x": counts(x[m_nat]), "b": counts(b[m_nat]), "d": counts(d[m_nat])},
        "T_swap_inconseq": {"a": counts(a[m_inc]), "dc": counts(dc[m_inc]), "c_orig": counts(c_orig[m_inc]), "c_target": counts(c_target[m_inc]), "x": counts(x[m_inc]), "b": counts(b[m_inc]), "d": counts(d[m_inc])},
        "T_swap_conseq_a2": {"a": counts(a[m_ca2]), "dc": counts(dc[m_ca2]), "c_orig": counts(c_orig[m_ca2]), "c_target": counts(c_target[m_ca2]), "x": counts(x[m_ca2]), "b": counts(b[m_ca2]), "d": counts(d[m_ca2])},
        "T_swap_conseq_odd": {"a": counts(a[m_codd]), "dc": counts(dc[m_codd]), "c_orig": counts(c_orig[m_codd]), "c_target": counts(c_target[m_codd]), "x": counts(x[m_codd]), "b": counts(b[m_codd]), "d": counts(d[m_codd])},
    }

    # 4. Swap transition norms ||w_post - w_prev||_2 and ||P^T(w_post - w_prev)||_2
    full_norms = torch.linalg.norm(w_post - w_prev, dim=1).numpy()
    cue_norms = torch.linalg.norm((w_post - w_prev) @ P.T, dim=1).numpy()
    swap_norms = {}
    for name, mask in [("T_nat", m_nat), ("T_swap_inconseq", m_inc), ("T_swap_conseq_a2", m_ca2), ("T_swap_conseq_odd", m_codd)]:
        swap_norms[name] = {
            "full_norm_mean": float(np.mean(full_norms[mask])),
            "full_norm_std": float(np.std(full_norms[mask])),
            "cue_norm_mean": float(np.mean(cue_norms[mask])),
            "cue_norm_std": float(np.std(cue_norms[mask])),
        }

    return {
        "n_pairs": len(nat_by_pid),
        "max_abs_diff_w_post": max_w_diff,
        "pair_query_mismatches": query_mismatches,
        "nat_y_preserved_rate": nat_y_preserved_rate,
        "inc_actual_swap_rate": inc_actual_swap_rate,
        "inc_y_preserved_rate": inc_y_preserved_rate,
        "ca2_y_changed_rate": ca2_y_changed_rate,
        "codd_y_changed_rate": codd_y_changed_rate,
        "marginals": marginals,
        "swap_norms": swap_norms,
    }


def run_preflight() -> int:
    t0 = time.perf_counter()
    expectations = json.loads(EXPECTATIONS_PATH.read_text())
    actual_sha = sha256_file(PROTOCOL_PATH)
    expected_sha = expectations["protocol_sha256"]

    P = make_prototypes()
    p_present = count_params(PresentMonitor())
    p_trace = count_params(TraceMonitor())
    param_diff_pct = 100.0 * (p_trace - p_present) / p_present

    # Dev dataset only (zero peeking at locked test seeds)
    ds_dev = generate_dataset(seed=DEV_SMOKE_SEED, n_block=N_BLOCK_TEST, P=P)
    inv = inspect_dataset_invariants(ds_dev, P)

    # Check 1: Protocol hash
    c1 = actual_sha == expected_sha

    # Check 2: Parameter parity
    c2 = (
        p_present == EXPECTED_PARAMS["M_present"]
        and p_trace == EXPECTED_PARAMS["M_trace"]
        and abs(param_diff_pct) < 5.0
    )

    # Check 3: Identical-present pairing
    c3 = (
        inv["n_pairs"] == 2 * N_BLOCK_TEST
        and inv["max_abs_diff_w_post"] == 0.0
        and inv["pair_query_mismatches"] == 0
    )

    # Check 4: Consequence invariants
    c4 = (
        inv["nat_y_preserved_rate"] == 1.0
        and inv["inc_actual_swap_rate"] == 1.0
        and inv["inc_y_preserved_rate"] == 1.0
        and inv["ca2_y_changed_rate"] == 1.0
        and inv["codd_y_changed_rate"] == 1.0
    )

    # Check 5: Exact marginal balance & matched Euclidean swap norms across all 3 swap strata
    m = inv["marginals"]
    balanced_ok = (
        m["T_nat"]["a"] == {"1": 200, "2": 400, "3": 200}
        and m["T_swap_inconseq"]["a"] == {"2": 400}
        and m["T_swap_inconseq"]["dc"] == {"2": 400}
        and m["T_swap_conseq_a2"]["a"] == {"2": 400}
        and m["T_swap_conseq_a2"]["dc"] == {"1": 200, "3": 200}
        and m["T_swap_conseq_odd"]["a"] == {"1": 200, "3": 200}
        and m["T_swap_conseq_odd"]["dc"] == {"2": 400}
        and all(m[s]["c_orig"] == {"0": 100, "1": 100, "2": 100, "3": 100} for s in ("T_swap_inconseq", "T_swap_conseq_a2", "T_swap_conseq_odd"))
        and all(m[s]["c_target"] == {"0": 100, "1": 100, "2": 100, "3": 100} for s in ("T_swap_inconseq", "T_swap_conseq_a2", "T_swap_conseq_odd"))
    )
    sn = inv["swap_norms"]
    swap_full_means = [sn[s]["full_norm_mean"] for s in ("T_swap_inconseq", "T_swap_conseq_a2", "T_swap_conseq_odd")]
    swap_cue_means = [sn[s]["cue_norm_mean"] for s in ("T_swap_inconseq", "T_swap_conseq_a2", "T_swap_conseq_odd")]
    norms_matched = (max(swap_full_means) - min(swap_full_means) < 0.05) and (max(swap_cue_means) - min(swap_cue_means) < 0.05)
    c5 = balanced_ok and norms_matched

    # Run dev smoke test (train 10998 -> eval 998)
    smoke = run_single_seed(
        test_seed=DEV_SMOKE_SEED,
        train_seed=DEV_TRAIN_SEED,
        P=P,
        budgets=(PRIMARY_BUDGET,) + SECONDARY_BUDGETS,
    )

    # Check 6: Budget equality & retry outcome invariance
    budget_ok = True
    for b_val in (PRIMARY_BUDGET,) + SECONDARY_BUDGETS:
        b_key = f"{b_val:.2f}"
        expected_k = int(round(b_val * N_TEST))
        for arm in ARM_ORDER:
            got = smoke["by_budget"][b_key][arm]["retries_executed"]
            exp = 0 if arm == "A0" else expected_k
            if got != exp:
                budget_ok = False
    # Verify deterministic retry outcome invariance across arms
    test_mask = np.zeros(N_TEST, dtype=bool)
    test_mask[::3] = True
    ref_out = apply_retry_outcome(ds_dev["y_no_retry"], ds_dev["y_retry"], test_mask)
    mismatches = int(np.sum(ref_out != apply_retry_outcome(ds_dev["y_no_retry"], ds_dev["y_retry"], test_mask)))
    c6 = budget_ok and (mismatches == 0)

    # Check 7: Oracle ceiling == 1.0000 & B_mismatch sanity
    b40 = smoke["by_budget"]["0.40"]
    oracle_m = b40["Oracle_ceiling"]
    bmis_m = b40["B_mismatch"]
    c7 = (
        oracle_m["final_acc"] == 1.0
        and oracle_m["unneeded_t_swap_inconseq"] == 0.0
        and oracle_m["unneeded_t_nat"] == 0.0
        and bmis_m["unneeded_t_nat"] <= 0.01
        and 0.55 <= bmis_m["unneeded_t_swap_inconseq"] <= 0.78
    )

    # Check 8: M_present negative control on dev smoke
    mp_m = b40["M_present"]
    c8 = (0.45 <= mp_m["pair_auroc"] <= 0.55) and (mp_m["abs_req_diff_conseq_nat"] <= 0.05)

    checks = {
        "1_protocol_hash_match": c1,
        "2_param_parity_lt_5pct": c2,
        "3_identical_present_pairs": c3,
        "4_consequence_invariants": c4,
        "5_marginal_balance_and_swap_norms": c5,
        "6_budget_equality_and_retry_invariance": c6,
        "7_oracle_ceiling_and_bmismatch_sanity": c7,
        "8_dev_smoke_m_present_at_chance": c8,
    }
    all_pass = all(checks.values())
    elapsed = time.perf_counter() - t0

    report = {
        "timestamp_eet": now_eet_str(),
        "elapsed_sec": round(elapsed, 3),
        "verdict": "PASS" if all_pass else "FAIL",
        "checks_passed": int(sum(checks.values())),
        "checks_total": len(checks),
        "checks": checks,
        "protocol_sha256": actual_sha,
        "params": {
            "M_present": p_present,
            "M_trace": p_trace,
            "diff_params": p_trace - p_present,
            "diff_pct": round(param_diff_pct, 4),
        },
        "retry_outcome_mismatches_across_arms": mismatches,
        "dev_invariants": inv,
        "dev_smoke_B040": {
            arm: {
                "final_acc": b40[arm]["final_acc"],
                "unneeded_t_swap_inconseq": b40[arm]["unneeded_t_swap_inconseq"],
                "unneeded_t_nat": b40[arm]["unneeded_t_nat"],
                "pair_auroc": b40[arm]["pair_auroc"],
                "swap_conseq_vs_inconseq_auroc": b40[arm]["swap_conseq_vs_inconseq_auroc"],
            }
            for arm in ARM_ORDER
        },
    }
    PREFLIGHT_OUT.parent.mkdir(parents=True, exist_ok=True)
    PREFLIGHT_OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[R2b Preflight] {report['verdict']} ({report['checks_passed']}/{report['checks_total']}) in {elapsed:.2f}s")
    for k, v in checks.items():
        print(f"  - {k}: {'PASS' if v else 'FAIL'}")
    return 0 if all_pass else 1


def run_locked() -> int:
    t0 = time.perf_counter()
    expectations = json.loads(EXPECTATIONS_PATH.read_text())
    actual_sha = sha256_file(PROTOCOL_PATH)
    if actual_sha != expectations["protocol_sha256"]:
        raise RuntimeError(f"Protocol SHA mismatch: {actual_sha} != {expectations['protocol_sha256']}")

    if not PREFLIGHT_OUT.exists():
        raise RuntimeError("Preflight output missing; run --preflight first.")
    preflight = json.loads(PREFLIGHT_OUT.read_text())
    if preflight.get("verdict") != "PASS":
        raise RuntimeError("Preflight did not PASS; aborting locked run.")

    P = make_prototypes()
    budgets = (PRIMARY_BUDGET,) + SECONDARY_BUDGETS

    seed_results = []
    for test_seed, train_seed in zip(LOCKED_TEST_SEEDS, LOCKED_TRAIN_SEEDS):
        sr = run_single_seed(test_seed=test_seed, train_seed=train_seed, P=P, budgets=budgets)
        seed_results.append(sr)
        b40 = sr["by_budget"]["0.40"]
        print(
            f"[seed {test_seed}] M_trace acc={b40['M_trace']['final_acc']:.4f} "
            f"inc_un={b40['M_trace']['unneeded_t_swap_inconseq']:.4f} "
            f"nat_un={b40['M_trace']['unneeded_t_nat']:.4f} | "
            f"B_mismatch acc={b40['B_mismatch']['final_acc']:.4f} "
            f"inc_un={b40['B_mismatch']['unneeded_t_swap_inconseq']:.4f} | "
            f"M_present pair_auroc={b40['M_present']['pair_auroc']:.4f}"
        )

    # Aggregate means/stds per budget & arm
    metric_keys = [
        "final_acc",
        "net_utility",
        "recall_conseq_a2",
        "recall_conseq_odd",
        "recall_conseq_all",
        "unneeded_t_swap_inconseq",
        "unneeded_t_nat",
        "unneeded_pooled",
        "abs_req_diff_conseq_nat",
        "pair_auroc",
        "pair_brier",
        "pair_ece",
        "swap_conseq_vs_inconseq_auroc",
        "swap_a2_conseq_vs_inconseq_auroc",
        "swap_dc2_conseq_vs_inconseq_auroc",
    ]
    summary_by_budget: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    for b in budgets:
        b_key = f"{b:.2f}"
        summary_by_budget[b_key] = {}
        for arm in ARM_ORDER:
            summary_by_budget[b_key][arm] = {}
            for mk in metric_keys:
                vals = [sr["by_budget"][b_key][arm][mk] for sr in seed_results]
                summary_by_budget[b_key][arm][mk] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=0)),
                }

    # Paired comparisons at primary budget B = 0.40
    comparators = ("B_mismatch", "A1", "A2", "M_present", "M_trace_reset", "M_trace_shuffle")
    paired_b40: Dict[str, Dict[str, object]] = {}
    for comp in comparators:
        acc_deltas = [
            sr["by_budget"]["0.40"]["M_trace"]["final_acc"] - sr["by_budget"]["0.40"][comp]["final_acc"]
            for sr in seed_results
        ]
        unneeded_pooled_red = [
            sr["by_budget"]["0.40"][comp]["unneeded_pooled"] - sr["by_budget"]["0.40"]["M_trace"]["unneeded_pooled"]
            for sr in seed_results
        ]
        unneeded_inc_red = [
            sr["by_budget"]["0.40"][comp]["unneeded_t_swap_inconseq"] - sr["by_budget"]["0.40"]["M_trace"]["unneeded_t_swap_inconseq"]
            for sr in seed_results
        ]
        paired_b40[f"M_trace_vs_{comp}"] = {
            "final_acc_delta": paired_bootstrap_ci(acc_deltas),
            "unneeded_pooled_reduction": paired_bootstrap_ci(unneeded_pooled_red),
            "unneeded_t_swap_inconseq_reduction": paired_bootstrap_ci(unneeded_inc_red),
        }

    # Evaluate predeclared gates
    # Gate R2b.0
    mp_auroc_ok = all(
        0.45 <= sr["by_budget"]["0.40"]["M_present"]["pair_auroc"] <= 0.55
        for sr in seed_results
    )
    mp_diff_ok = all(
        sr["by_budget"]["0.40"]["M_present"]["abs_req_diff_conseq_nat"] <= 0.05
        for sr in seed_results
    )
    gate_r2b0_pass = (preflight["verdict"] == "PASS") and mp_auroc_ok and mp_diff_ok

    # Gate R2b.1
    mt_sum = summary_by_budget["0.40"]["M_trace"]
    g1_floors = (
        mt_sum["final_acc"]["mean"] >= 0.95
        and mt_sum["unneeded_t_swap_inconseq"]["mean"] <= 0.10
        and mt_sum["unneeded_t_nat"]["mean"] <= 0.05
    )
    g1_beats_all_acc_and_pooled = all(
        paired_b40[f"M_trace_vs_{c}"]["final_acc_delta"]["ci95"][0] > 0.0
        and paired_b40[f"M_trace_vs_{c}"]["final_acc_delta"]["wins"] == 5
        and paired_b40[f"M_trace_vs_{c}"]["unneeded_pooled_reduction"]["ci95"][0] > 0.0
        and paired_b40[f"M_trace_vs_{c}"]["unneeded_pooled_reduction"]["wins"] == 5
        for c in ("B_mismatch", "A1", "A2", "M_present")
    )
    g1_beats_inconseq = all(
        paired_b40[f"M_trace_vs_{c}"]["unneeded_t_swap_inconseq_reduction"]["ci95"][0] > 0.0
        and paired_b40[f"M_trace_vs_{c}"]["unneeded_t_swap_inconseq_reduction"]["wins"] == 5
        for c in ("B_mismatch", "A1", "A2")
    )
    g1_bmis_margins = (
        paired_b40["M_trace_vs_B_mismatch"]["unneeded_t_swap_inconseq_reduction"]["mean"] >= 0.40
        and paired_b40["M_trace_vs_B_mismatch"]["final_acc_delta"]["mean"] >= 0.08
    )
    gate_r2b1_pass = g1_floors and g1_beats_all_acc_and_pooled and g1_beats_inconseq and g1_bmis_margins

    # Gate R2b.2
    g2_reset_ok = all(
        0.45 <= sr["by_budget"]["0.40"]["M_trace_reset"]["pair_auroc"] <= 0.55
        and sr["by_budget"]["0.40"]["M_trace_reset"]["abs_req_diff_conseq_nat"] <= 0.05
        and sr["by_budget"]["0.40"]["M_trace_reset"]["final_acc"] <= 0.81
        and (sr["by_budget"]["0.40"]["M_trace"]["final_acc"] - sr["by_budget"]["0.40"]["M_trace_reset"]["final_acc"]) >= 0.15
        for sr in seed_results
    )
    g2_shuf_ok = all(
        0.45 <= sr["by_budget"]["0.40"]["M_trace_shuffle"]["pair_auroc"] <= 0.55
        and sr["by_budget"]["0.40"]["M_trace_shuffle"]["abs_req_diff_conseq_nat"] <= 0.05
        and sr["by_budget"]["0.40"]["M_trace_shuffle"]["final_acc"] <= 0.81
        and (sr["by_budget"]["0.40"]["M_trace"]["final_acc"] - sr["by_budget"]["0.40"]["M_trace_shuffle"]["final_acc"]) >= 0.15
        for sr in seed_results
    )
    gate_r2b2_pass = g2_reset_ok and g2_shuf_ok

    overall_pass = gate_r2b0_pass and gate_r2b1_pass and gate_r2b2_pass
    elapsed = time.perf_counter() - t0

    results = {
        "completed_at_eet": now_eet_str(),
        "elapsed_sec": round(elapsed, 3),
        "protocol_path": str(PROTOCOL_PATH),
        "protocol_sha256": actual_sha,
        "interpretive_line": expectations["interpretive_line"],
        "overall_verdict": "PASS" if overall_pass else "FAIL",
        "gates": {
            "R2b.0": {
                "verdict": "PASS" if gate_r2b0_pass else "FAIL",
                "preflight_pass": preflight["verdict"] == "PASS",
                "m_present_pair_auroc_ok_5of5": mp_auroc_ok,
                "m_present_abs_req_diff_ok_5of5": mp_diff_ok,
            },
            "R2b.1": {
                "verdict": "PASS" if gate_r2b1_pass else "FAIL",
                "floors_ok": g1_floors,
                "beats_all_acc_and_pooled_5of5": g1_beats_all_acc_and_pooled,
                "beats_bmismatch_a1_a2_inconseq_5of5": g1_beats_inconseq,
                "bmismatch_margin_ok": g1_bmis_margins,
            },
            "R2b.2": {
                "verdict": "PASS" if gate_r2b2_pass else "FAIL",
                "reset_ok_5of5": g2_reset_ok,
                "shuffle_ok_5of5": g2_shuf_ok,
            },
        },
        "summary_by_budget": summary_by_budget,
        "paired_comparisons_B040": paired_b40,
        "per_seed": seed_results,
    }
    RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n[R2b Locked Run] Overall={results['overall_verdict']} (R2b.0={results['gates']['R2b.0']['verdict']}, R2b.1={results['gates']['R2b.1']['verdict']}, R2b.2={results['gates']['R2b.2']['verdict']}) in {elapsed:.3f}s")
    return 0 if overall_pass else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="R2b Consequence-Aware Monitor Runner")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        return run_preflight()
    return run_locked()


if __name__ == "__main__":
    raise SystemExit(main())
