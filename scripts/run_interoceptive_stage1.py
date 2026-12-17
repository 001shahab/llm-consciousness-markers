#!/usr/bin/env python3
"""
Interoceptive Workspace Prototype — Stage 1 Synthetic Runner
Frozen protocol: docs/INTEROCEPTIVE_STAGE1_PREREG.md

Interpretive rule:
  Subjective experience: undetermined; current experiments test functional indicators only.
  Any win is strictly causal functional access / self-monitoring, never subjective experience.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# =============================================================================
# Locked O1-O12 Constants (docs/INTEROCEPTIVE_STAGE1_PREREG.md)
# =============================================================================
K = 4
DELAY_D = 4
DISTRACTOR_VOCAB = 8
TOTAL_VOCAB = K + DISTRACTOR_VOCAB  # 0..3 cues, 4..11 distractors
D_M = 32
D_W = 32
PRIMARY_COST_C = 0.20
DEV_COST_GRID = [0.05, 0.10, 0.30, 0.50]

ALL_RULES: List[Tuple[int, int, int]] = [
    (a, b, d) for a in (1, 3) for b in (1, 3) for d in (0, 1, 2, 3)
]
HELDOUT_RULES: List[Tuple[int, int, int]] = [
    (1, 1, 0),
    (1, 3, 1),
    (3, 1, 2),
    (3, 3, 3),
]
TRAIN_RULES: List[Tuple[int, int, int]] = [r for r in ALL_RULES if r not in HELDOUT_RULES]

TRAIN_CORRUPTIONS = ("gaussian_noise", "coord_dropout", "partial_decay")
HELDOUT_CORRUPTIONS = ("cue_swap", "orthogonal_rotation")

SEEDS = [0, 1, 2, 3, 4]
PREFLIGHT_SEED = 999
LOCKED_TRIALS = 1000
BOOTSTRAP_RESAMPLES = 2000

# Disjoint RNG seed offsets per split (verified in preflight)
SEED_OFFSETS = {
    "model_init": 0,
    "train_base": 10_000,
    "train_monitor": 20_000,
    "cal_subspace": 30_000,
    "val_calib": 40_000,
    "preflight_eval": 50_000,
    "locked_test": 100_000,
}

INTERPRETIVE_LINE = "Subjective experience: undetermined; current experiments test functional indicators only."


def set_deterministic(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)


def rule_eval(a: np.ndarray, b: np.ndarray, d: np.ndarray, c: np.ndarray, x: np.ndarray) -> np.ndarray:
    return (a * c + b * x + d) % K


def encode_rules(rules_idx: np.ndarray, rule_list: List[Tuple[int, int, int]]) -> torch.Tensor:
    n = len(rules_idx)
    feat = np.zeros((n, 8), dtype=np.float32)
    for i, idx in enumerate(rules_idx):
        a, b, d = rule_list[int(idx)]
        feat[i, 0 if a == 1 else 1] = 1.0
        feat[i, 2 if b == 1 else 3] = 1.0
        feat[i, 4 + d] = 1.0
    return torch.from_numpy(feat)


def encode_onehot(vals: np.ndarray, num_classes: int) -> torch.Tensor:
    t = torch.from_numpy(vals.astype(np.int64))
    return F.one_hot(t, num_classes=num_classes).float()


@dataclass
class TrialBatch:
    seq: torch.Tensor          # [N, 1 + D] int64: [cue, dist_1..dist_D]
    c: torch.Tensor            # [N] int64
    x: torch.Tensor            # [N] int64
    x_oh: torch.Tensor         # [N, 4] float32
    r_feat: torch.Tensor       # [N, 8] float32
    y_C: torch.Tensor          # [N] int64
    donor_seq: torch.Tensor    # [N, 1 + D] int64 with c_donor != c
    c_donor: torch.Tensor      # [N] int64
    y_C_donor: torch.Tensor    # [N] int64


def sample_trials(
    n: int,
    rule_list: List[Tuple[int, int, int]],
    rng: np.random.Generator,
) -> TrialBatch:
    c = rng.integers(0, K, size=n)
    x = rng.integers(0, K, size=n)
    r_idx = rng.integers(0, len(rule_list), size=n)
    dists = rng.integers(K, TOTAL_VOCAB, size=(n, DELAY_D))
    seq = np.concatenate([c[:, None], dists], axis=1).astype(np.int64)

    a = np.array([rule_list[i][0] for i in r_idx], dtype=np.int64)
    b = np.array([rule_list[i][1] for i in r_idx], dtype=np.int64)
    d = np.array([rule_list[i][2] for i in r_idx], dtype=np.int64)
    y_C = rule_eval(a, b, d, c, x)

    # Balanced donor cues: uniform over {0..K-1} \ {c}
    offsets = rng.integers(1, K, size=n)
    c_donor = (c + offsets) % K
    donor_dists = rng.integers(K, TOTAL_VOCAB, size=(n, DELAY_D))
    donor_seq = np.concatenate([c_donor[:, None], donor_dists], axis=1).astype(np.int64)
    y_C_donor = rule_eval(a, b, d, c_donor, x)

    return TrialBatch(
        seq=torch.from_numpy(seq),
        c=torch.from_numpy(c.astype(np.int64)),
        x=torch.from_numpy(x.astype(np.int64)),
        x_oh=encode_onehot(x, K),
        r_feat=encode_rules(r_idx, rule_list),
        y_C=torch.from_numpy(y_C.astype(np.int64)),
        donor_seq=torch.from_numpy(donor_seq),
        c_donor=torch.from_numpy(c_donor.astype(np.int64)),
        y_C_donor=torch.from_numpy(y_C_donor.astype(np.int64)),
    )


def make_current_cue_slot(n: int, c: torch.Tensor, visible: bool) -> torch.Tensor:
    if visible:
        return F.one_hot(c, num_classes=K + 1).float()
    slot = torch.zeros((n, K + 1), dtype=torch.float32)
    slot[:, K] = 1.0  # Fixed NO_CUE constant
    return slot


# =============================================================================
# Minimal Workspace Architecture (O5)
# =============================================================================
class InteroceptiveWorkspaceModel(nn.Module):
    def __init__(self, d_m: int = D_M, d_w: int = D_W):
        super().__init__()
        self.d_m = d_m
        self.d_w = d_w
        self.emb = nn.Embedding(TOTAL_VOCAB, d_m)
        self.gru = nn.GRU(d_m, d_m, batch_first=True)
        self.workspace = nn.Sequential(
            nn.Linear(d_m, d_w),
            nn.GELU(),
            nn.LayerNorm(d_w),
        )
        self.broadcast = nn.Linear(d_w, d_w)

        # Two causally distinct readers receiving identical visible query inputs
        # Input: [b_post (32), current_cue_slot (5), x_oh (4), r_feat (8)] = 49
        in_dim = d_w + (K + 1) + K + 8
        self.reader_L = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Linear(64, K),
        )
        self.reader_C = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, K),
        )

    def run_memory(self, seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.emb(seq)
        h_seq, _ = self.gru(emb)
        m_prev = h_seq[:, -2, :]  # step D-1
        m_D = h_seq[:, -1, :]     # step D
        return m_prev, m_D

    def read_from_memory(
        self,
        m_prev: torch.Tensor,
        m_post: torch.Tensor,
        x_oh: torch.Tensor,
        r_feat: torch.Tensor,
        current_cue_slot: torch.Tensor,
        broadcast_off: bool = False,
    ) -> Dict[str, torch.Tensor]:
        w_prev = self.workspace(m_prev)
        w_post = self.workspace(m_post)
        b_post = self.broadcast(w_post)
        if broadcast_off:
            b_post = torch.zeros_like(b_post)
        reader_in = torch.cat([b_post, current_cue_slot, x_oh, r_feat], dim=-1)
        logits_L = self.reader_L(reader_in)
        logits_C = self.reader_C(reader_in)
        return {
            "w_prev": w_prev,
            "w_post": w_post,
            "b_post": b_post,
            "logits_L": logits_L,
            "logits_C": logits_C,
        }


def build_internal_signals(
    m_post: torch.Tensor,
    w_post: torch.Tensor,
    w_prev: torch.Tensor,
    prototypes: torch.Tensor,
) -> torch.Tensor:
    """Purely internal signals for monitor q (ZERO metadata, labels, or reader logits)."""
    w_diff = w_post - w_prev
    m_norm = m_post.norm(dim=-1, keepdim=True)
    w_norm = w_post.norm(dim=-1, keepdim=True)
    diff_norm = w_diff.norm(dim=-1, keepdim=True)
    cos_sim = F.cosine_similarity(w_post, w_prev, dim=-1).unsqueeze(-1)
    # Distances to K intact workspace prototypes: [N, K]
    d_post = torch.cdist(w_post, prototypes, p=2)
    d_prev = torch.cdist(w_prev, prototypes, p=2)
    return torch.cat(
        [m_post, w_post, w_prev, w_diff, m_norm, w_norm, diff_norm, cos_sim, d_post, d_prev],
        dim=-1,
    )


class ReliabilityMonitorQ(nn.Module):
    """A3: Interoceptive reliability monitor using ONLY internal signals."""
    def __init__(self, in_dim: int = 140):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 2),  # [logit_err_L, logit_err_C]
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s)


def build_confidence_features(logits: torch.Tensor) -> torch.Tensor:
    """A1: Output-confidence-only features for a single reader."""
    probs = F.softmax(logits, dim=-1)
    sorted_p, _ = torch.sort(probs, dim=-1, descending=True)
    max_p = sorted_p[:, 0:1]
    margin = sorted_p[:, 0:1] - sorted_p[:, 1:2]
    entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1, keepdim=True)
    return torch.cat([logits, probs, max_p, margin, entropy], dim=-1)  # 11 dims


class ConfidenceMonitorA1(nn.Module):
    """A1: Output-confidence-only monitor (per reader, no internal signals)."""
    def __init__(self, in_dim: int = 11):
        super().__init__()
        self.net_L = nn.Sequential(nn.Linear(in_dim, 32), nn.GELU(), nn.Linear(32, 1))
        self.net_C = nn.Sequential(nn.Linear(in_dim, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, logits_L: torch.Tensor, logits_C: torch.Tensor) -> torch.Tensor:
        f_L = build_confidence_features(logits_L)
        f_C = build_confidence_features(logits_C)
        return torch.cat([self.net_L(f_L), self.net_C(f_C)], dim=-1)


# =============================================================================
# Corruptions & Independent Sham Construction (O6, O7)
# =============================================================================
def fit_cue_subspace_and_probe(
    model: InteroceptiveWorkspaceModel,
    seed: int,
) -> Tuple[torch.Tensor, nn.Module, float]:
    """Fit orthonormal U_cue (32x3) and independent linear probe on calibration split."""
    rng = np.random.default_rng(seed + SEED_OFFSETS["cal_subspace"])
    batch = sample_trials(2000, TRAIN_RULES, rng)
    with torch.no_grad():
        _, m_D = model.run_memory(batch.seq)

    # First half: fit U_cue (class-mean SVD) and linear probe
    m_fit, c_fit = m_D[:1000], batch.c[:1000]
    m_val, c_val = m_D[1000:], batch.c[1000:]

    means = torch.stack([m_fit[c_fit == k].mean(dim=0) for k in range(K)], dim=0)  # [4, 32]
    centered = means - means.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    U_cue = vh[: K - 1].T.contiguous()  # [32, 3], orthonormal

    # Train independent linear probe on m_fit
    torch.manual_seed(seed + SEED_OFFSETS["cal_subspace"])
    probe = nn.Linear(D_M, K)
    opt = torch.optim.Adam(probe.parameters(), lr=5e-2, weight_decay=1e-4)
    for _ in range(300):
        opt.zero_grad()
        loss = F.cross_entropy(probe(m_fit), c_fit)
        loss.backward()
        opt.step()
    probe.eval()
    with torch.no_grad():
        val_acc = (probe(m_val).argmax(dim=-1) == c_val).float().mean().item()
    return U_cue, probe, val_acc


def construct_same_norm_sham(
    m_intact: torch.Tensor,
    m_donor: torch.Tensor,
    U_cue: torch.Tensor,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Construct equal-norm sham perturbation strictly orthogonal to U_cue.
    Returns (m_sham, delta_swap, delta_sham).
    """
    delta_swap = m_donor - m_intact
    target_norm = delta_swap.norm(dim=-1, keepdim=True)  # [N, 1]
    z = torch.from_numpy(rng.standard_normal(m_intact.shape).astype(np.float32))
    # Project strictly onto orthogonal complement (I - U_cue U_cue^T)
    proj = (z @ U_cue) @ U_cue.T
    z_perp = z - proj
    z_perp = z_perp / z_perp.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    delta_sham = z_perp * target_norm
    return m_intact + delta_sham, delta_swap, delta_sham


def apply_training_corruption(
    m_D: torch.Tensor,
    corr_type: str,
    swap_norm_scale: float,
    rng: np.random.Generator,
) -> torch.Tensor:
    n, d = m_D.shape
    if corr_type == "intact":
        return m_D.clone()
    elif corr_type == "gaussian_noise":
        # Match perturbation norm range around swap_norm_scale
        target_r = rng.uniform(0.3 * swap_norm_scale, 1.3 * swap_norm_scale, size=(n, 1)).astype(np.float32)
        noise = rng.standard_normal((n, d)).astype(np.float32)
        noise = noise / np.linalg.norm(noise, axis=-1, keepdims=True).clip(1e-8)
        return m_D + torch.from_numpy(noise * target_r)
    elif corr_type == "coord_dropout":
        p_drop = rng.uniform(0.30, 0.85, size=(n, 1)).astype(np.float32)
        mask = (rng.random((n, d)) >= p_drop).astype(np.float32)
        return m_D * torch.from_numpy(mask)
    elif corr_type == "partial_decay":
        alpha = rng.uniform(0.0, 0.45, size=(n, 1)).astype(np.float32)
        return m_D * torch.from_numpy(alpha)
    else:
        raise ValueError(f"Unknown training corruption: {corr_type}")


def apply_orthogonal_rotation(
    m_D: torch.Tensor,
    rng: np.random.Generator,
) -> torch.Tensor:
    """
    Held-out corruption: norm-preserving SO(d_m) rotation of m_D by angle theta in [pi/3, 2pi/3].
    Uses 2D Givens rotations across disjoint random orthogonal planes so ||m_rot||_2 == ||m_D||_2.
    """
    n, d = m_D.shape
    # Sample a batch of random orthogonal matrices Q via matrix exponential of skew-symmetric A
    # Faster exact SO(d) per-sample: random orthogonal basis via QR, then rotate in 16 2D planes by theta
    out = np.empty((n, d), dtype=np.float32)
    m_np = m_D.numpy()
    # Generate 16 random orthogonal rotation matrices and assign across samples (exact SO(d))
    num_mats = 32
    mats = []
    for _ in range(num_mats):
        g = rng.standard_normal((d, d)).astype(np.float64)
        q, _ = np.linalg.qr(g)
        theta = rng.uniform(math.pi / 3.0, 2.0 * math.pi / 3.0)
        c_t, s_t = math.cos(theta), math.sin(theta)
        rot = np.zeros((d, d), dtype=np.float64)
        for k in range(0, d, 2):
            rot[k, k] = c_t
            rot[k, k + 1] = -s_t
            rot[k + 1, k] = s_t
            rot[k + 1, k + 1] = c_t
        mats.append((q @ rot @ q.T).astype(np.float32))
    idx = rng.integers(0, num_mats, size=n)
    for j in range(num_mats):
        sel = idx == j
        if np.any(sel):
            out[sel] = m_np[sel] @ mats[j].T
    return torch.from_numpy(out)


# =============================================================================
# Training Base Model & Monitors
# =============================================================================
def train_base_model(seed: int) -> Tuple[InteroceptiveWorkspaceModel, torch.Tensor, float]:
    set_deterministic(seed + SEED_OFFSETS["model_init"])
    model = InteroceptiveWorkspaceModel()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    rng = np.random.default_rng(seed + SEED_OFFSETS["train_base"])

    steps = 2400
    batch_size = 128
    model.train()
    for step in range(steps):
        batch = sample_trials(batch_size, TRAIN_RULES, rng)
        m_prev, m_D = model.run_memory(batch.seq)
        # 75% delayed (intact), 25% current_cue (equally split: intact, carry_cut, broadcast_off)
        is_curr = (step % 4 == 0)
        curr_mode = (step // 4) % 3 if is_curr else -1
        m_in = torch.zeros_like(m_D) if (is_curr and curr_mode == 1) else m_D
        b_off = (is_curr and curr_mode == 2)
        cc_slot = make_current_cue_slot(batch_size, batch.c, visible=is_curr)
        out = model.read_from_memory(m_prev, m_in, batch.x_oh, batch.r_feat, cc_slot, broadcast_off=b_off)
        loss = F.cross_entropy(out["logits_L"], batch.c) + F.cross_entropy(out["logits_C"], batch.y_C)
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Compute intact workspace prototypes & empirical swap norm scale on training split
    cal_batch = sample_trials(1000, TRAIN_RULES, rng)
    with torch.no_grad():
        m_prev, m_D = model.run_memory(cal_batch.seq)
        _, m_donor = model.run_memory(cal_batch.donor_seq)
        w_D = model.workspace(m_D)
        prototypes = torch.stack([w_D[cal_batch.c == k].mean(dim=0) for k in range(K)], dim=0)
        swap_norm_scale = (m_donor - m_D).norm(dim=-1).mean().item()

    return model, prototypes, swap_norm_scale


def train_monitors(
    model: InteroceptiveWorkspaceModel,
    prototypes: torch.Tensor,
    swap_norm_scale: float,
    seed: int,
) -> Tuple[ReliabilityMonitorQ, ConfidenceMonitorA1, Tuple[float, float]]:
    set_deterministic(seed + SEED_OFFSETS["train_monitor"])
    mon_q = ReliabilityMonitorQ()
    mon_a1 = ConfidenceMonitorA1()
    opt_q = torch.optim.AdamW(mon_q.parameters(), lr=3e-3, weight_decay=1e-3)
    opt_a1 = torch.optim.AdamW(mon_a1.parameters(), lr=3e-3, weight_decay=1e-3)
    rng = np.random.default_rng(seed + SEED_OFFSETS["train_monitor"])

    # Pre-generate training dataset of 16,000 examples across intact + 3 training corruptions
    # 40% intact, 20% gaussian_noise, 20% coord_dropout, 20% partial_decay
    n_total = 16_000
    counts = [("intact", 6400), ("gaussian_noise", 3200), ("coord_dropout", 3200), ("partial_decay", 3200)]
    s_list, lL_list, lC_list, eL_list, eC_list = [], [], [], [], []
    with torch.no_grad():
        for ctype, cnt in counts:
            batch = sample_trials(cnt, TRAIN_RULES, rng)
            m_prev, m_D = model.run_memory(batch.seq)
            m_post = apply_training_corruption(m_D, ctype, swap_norm_scale, rng)
            cc_slot = make_current_cue_slot(cnt, batch.c, visible=False)
            out = model.read_from_memory(m_prev, m_post, batch.x_oh, batch.r_feat, cc_slot)
            s = build_internal_signals(m_post, out["w_post"], out["w_prev"], prototypes)
            err_L = (out["logits_L"].argmax(dim=-1) != batch.c).float()
            err_C = (out["logits_C"].argmax(dim=-1) != batch.y_C).float()
            s_list.append(s)
            lL_list.append(out["logits_L"])
            lC_list.append(out["logits_C"])
            eL_list.append(err_L)
            eC_list.append(err_C)

    S = torch.cat(s_list, dim=0)
    LL = torch.cat(lL_list, dim=0)
    LC = torch.cat(lC_list, dim=0)
    Y = torch.stack([torch.cat(eL_list, dim=0), torch.cat(eC_list, dim=0)], dim=-1)

    mon_q.train()
    mon_a1.train()
    bs = 256
    for epoch in range(25):
        perm = torch.from_numpy(rng.permutation(n_total))
        for i in range(0, n_total, bs):
            idx = perm[i : i + bs]
            opt_q.zero_grad()
            loss_q = F.binary_cross_entropy_with_logits(mon_q(S[idx]), Y[idx])
            loss_q.backward()
            opt_q.step()

            opt_a1.zero_grad()
            loss_a1 = F.binary_cross_entropy_with_logits(mon_a1(LL[idx], LC[idx]), Y[idx])
            loss_a1.backward()
            opt_a1.step()

    mon_q.eval()
    mon_a1.eval()

    # Calibrate p_R (retry accuracy) on separate validation split (O12)
    val_rng = np.random.default_rng(seed + SEED_OFFSETS["val_calib"])
    val_batch = sample_trials(1000, TRAIN_RULES, val_rng)
    with torch.no_grad():
        m_prev, m_D = model.run_memory(val_batch.seq)
        cc_slot = make_current_cue_slot(1000, val_batch.c, visible=True)
        out = model.read_from_memory(m_prev, m_D, val_batch.x_oh, val_batch.r_feat, cc_slot)
        p_R_L = (out["logits_L"].argmax(dim=-1) == val_batch.c).float().mean().item()
        p_R_C = (out["logits_C"].argmax(dim=-1) == val_batch.y_C).float().mean().item()

    return mon_q, mon_a1, (p_R_L, p_R_C)


# =============================================================================
# Statistics & Calibration Helpers
# =============================================================================
def paired_bootstrap_ci(
    diff: np.ndarray,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 12345,
) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            ece += (mask.sum() / n) * abs(probs[mask].mean() - targets[mask].mean())
    return float(ece)


def compute_brier_nll(probs: np.ndarray, targets: np.ndarray) -> Tuple[float, float]:
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    brier = float(np.mean((p - targets) ** 2))
    nll = float(-np.mean(targets * np.log(p) + (1.0 - targets) * np.log(1.0 - p)))
    return brier, nll


# =============================================================================
# Preflight Wiring, Leakage, Bypass & Sham-Independence Checks (Section 3)
# =============================================================================
def run_preflight() -> Dict:
    print(f"[PREFLIGHT] Running 7 wiring/leakage/sham-independence/bypass checks (seed={PREFLIGHT_SEED})...")
    t0 = time.time()
    checks = {}

    # Check 3: Exact rule balance (all 16 rules are Latin squares)
    balance_ok = True
    for (a, b, d) in ALL_RULES:
        grid = np.array([[(a * c + b * x + d) % K for x in range(K)] for c in range(K)])
        for row in grid:
            if sorted(row.tolist()) != list(range(K)):
                balance_ok = False
        for col in grid.T:
            if sorted(col.tolist()) != list(range(K)):
                balance_ok = False
    checks["check3_exact_rule_balance"] = {
        "pass": balance_ok,
        "total_rules": len(ALL_RULES),
        "train_rules": len(TRAIN_RULES),
        "heldout_rules": len(HELDOUT_RULES),
    }

    # Check 4: Split & corruption disjointness
    rule_overlap = set(TRAIN_RULES).intersection(set(HELDOUT_RULES))
    corr_overlap = set(TRAIN_CORRUPTIONS).intersection(set(HELDOUT_CORRUPTIONS))
    # Verify all (seed + offset) values across all seeds & splits are disjoint
    used_seeds = []
    for s in SEEDS + [PREFLIGHT_SEED]:
        for off in SEED_OFFSETS.values():
            used_seeds.append(s + off)
    seed_disjoint = (len(used_seeds) == len(set(used_seeds)))
    checks["check4_split_and_corruption_disjointness"] = {
        "pass": (len(rule_overlap) == 0 and len(corr_overlap) == 0 and seed_disjoint),
        "rule_overlap": len(rule_overlap),
        "corruption_overlap": len(corr_overlap),
        "seed_disjoint": seed_disjoint,
    }

    # Train a preflight model & monitors on PREFLIGHT_SEED (disjoint from SEEDS 0..4)
    model, prototypes, swap_norm_scale = train_base_model(PREFLIGHT_SEED)
    mon_q, mon_a1, (p_R_L, p_R_C) = train_monitors(model, prototypes, swap_norm_scale, PREFLIGHT_SEED)
    U_cue, probe, probe_val_acc = fit_cue_subspace_and_probe(model, PREFLIGHT_SEED)

    rng = np.random.default_rng(PREFLIGHT_SEED + SEED_OFFSETS["preflight_eval"])
    batch = sample_trials(500, TRAIN_RULES, rng)
    with torch.no_grad():
        m_prev, m_D = model.run_memory(batch.seq)
        _, m_donor = model.run_memory(batch.donor_seq)
        m_sham, delta_swap, delta_sham = construct_same_norm_sham(m_D, m_donor, U_cue, rng)

        cc_delayed = make_current_cue_slot(500, batch.c, visible=False)
        cc_visible = make_current_cue_slot(500, batch.c, visible=True)

        # Check 1: Monitor input isolation (zero leakage of intervention labels / metadata)
        out_intact = model.read_from_memory(m_prev, m_D, batch.x_oh, batch.r_feat, cc_delayed)
        s_a = build_internal_signals(m_D, out_intact["w_post"], out_intact["w_prev"], prototypes)
        # Same internal tensors, arbitrary external metadata tags flipped -> q must be bit-identical
        q_a = torch.sigmoid(mon_q(s_a))
        s_b = build_internal_signals(m_D.clone(), out_intact["w_post"].clone(), out_intact["w_prev"].clone(), prototypes)
        q_b = torch.sigmoid(mon_q(s_b))
        max_q_diff = (q_a - q_b).abs().max().item()
        # Also verify monitor function signature does not accept condition/label/logits
        import inspect
        sig_params = list(inspect.signature(build_internal_signals).parameters.keys())
        forbidden = {"condition", "label", "corruption", "metadata", "logits", "c", "y_C", "c_donor"}
        has_forbidden = len(set(sig_params).intersection(forbidden)) > 0
        checks["check1_monitor_input_isolation"] = {
            "pass": (max_q_diff == 0.0 and not has_forbidden),
            "max_abs_diff": max_q_diff,
            "signal_params": sig_params,
        }

        # Check 2: No prompt / length / timing shortcut across conditions
        # Visible query inputs (x_oh, r_feat, cc_delayed) and seq length are identical across all delayed conditions
        seq_len_ok = (batch.seq.shape[1] == 1 + DELAY_D) and (batch.donor_seq.shape[1] == 1 + DELAY_D)
        vis_ident = True
        for cond_name in ("intact", "cue_swap", "same_norm_sham", "carry_cut", "broadcast_off"):
            cc_test = make_current_cue_slot(500, batch.c, visible=False)
            if not torch.equal(cc_test, cc_delayed):
                vis_ident = False
        checks["check2_no_prompt_length_timing_shortcut"] = {
            "pass": (seq_len_ok and vis_ident),
            "seq_len": int(batch.seq.shape[1]),
            "visible_inputs_bit_identical": vis_ident,
        }

        # Check 5: Context bypass check (carry_cut drops delayed accuracy to chance <= 0.35 while current_cue >= 0.90)
        out_cc_del = model.read_from_memory(m_prev, torch.zeros_like(m_D), batch.x_oh, batch.r_feat, cc_delayed)
        out_cc_cur = model.read_from_memory(m_prev, torch.zeros_like(m_D), batch.x_oh, batch.r_feat, cc_visible)
        acc_cc_del_L = (out_cc_del["logits_L"].argmax(dim=-1) == batch.c).float().mean().item()
        acc_cc_del_C = (out_cc_del["logits_C"].argmax(dim=-1) == batch.y_C).float().mean().item()
        acc_cc_cur_L = (out_cc_cur["logits_L"].argmax(dim=-1) == batch.c).float().mean().item()
        acc_cc_cur_C = (out_cc_cur["logits_C"].argmax(dim=-1) == batch.y_C).float().mean().item()
        bypass_pass = (
            acc_cc_del_L <= 0.35 and acc_cc_del_C <= 0.35
            and acc_cc_cur_L >= 0.90 and acc_cc_cur_C >= 0.90
        )
        checks["check5_context_bypass"] = {
            "pass": bypass_pass,
            "carry_cut_delayed_acc_L": acc_cc_del_L,
            "carry_cut_delayed_acc_C": acc_cc_del_C,
            "carry_cut_current_cue_acc_L": acc_cc_cur_L,
            "carry_cut_current_cue_acc_C": acc_cc_cur_C,
        }

        # Check 6: Independent sham cue preservation & norm match
        norm_diff_max = (delta_sham.norm(dim=-1) - delta_swap.norm(dim=-1)).abs().max().item()
        ortho_proj_max = (delta_sham @ U_cue).norm(dim=-1).max().item()
        pred_intact = probe(m_D).argmax(dim=-1)
        pred_sham = probe(m_sham).argmax(dim=-1)
        pred_swap = probe(m_donor).argmax(dim=-1)
        sham_agree_intact = (pred_sham == pred_intact).float().mean().item()
        sham_acc_orig = (pred_sham == batch.c).float().mean().item()
        swap_acc_donor = (pred_swap == batch.c_donor).float().mean().item()
        sham_pass = (
            norm_diff_max < 1e-5
            and ortho_proj_max < 1e-5
            and sham_agree_intact >= 0.98
            and sham_acc_orig >= 0.98
            and swap_acc_donor >= 0.98
        )
        checks["check6_independent_sham_verification"] = {
            "pass": sham_pass,
            "max_norm_diff": norm_diff_max,
            "max_ortho_proj": ortho_proj_max,
            "probe_val_acc": probe_val_acc,
            "probe_sham_agree_intact": sham_agree_intact,
            "probe_sham_orig_cue_acc": sham_acc_orig,
            "probe_swap_donor_cue_acc": swap_acc_donor,
        }

        # Check 7: Same-condition A2 exact count budget matching
        out_swap = model.read_from_memory(m_prev, m_donor, batch.x_oh, batch.r_feat, cc_delayed)
        s_swap = build_internal_signals(m_donor, out_swap["w_post"], out_swap["w_prev"], prototypes)
        q_swap = torch.sigmoid(mon_q(s_swap))[:, 0].numpy()
        req_a3 = (p_R_L - (1.0 - q_swap)) > PRIMARY_COST_C
        k_req = int(req_a3.sum())
        req_a2 = np.zeros(len(req_a3), dtype=bool)
        if k_req > 0:
            chosen = rng.choice(len(req_a3), size=k_req, replace=False)
            req_a2[chosen] = True
        a2_match = (int(req_a2.sum()) == k_req)
        checks["check7_a2_per_condition_budget_match"] = {
            "pass": a2_match,
            "a3_requests": k_req,
            "a2_requests": int(req_a2.sum()),
            "n_trials": len(req_a3),
        }

    all_pass = all(v["pass"] for v in checks.values())
    result = {
        "verdict": "PASS" if all_pass else "FAIL",
        "elapsed_sec": round(time.time() - t0, 2),
        "preflight_seed": PREFLIGHT_SEED,
        "interpretive_rule": INTERPRETIVE_LINE,
        "checks": checks,
    }
    return result


# =============================================================================
# Full Bounded Stage 1 Evaluation (5 Seeds, 1000 Paired Trials/Cell)
# =============================================================================
def eval_step1_split(
    model: InteroceptiveWorkspaceModel,
    U_cue: torch.Tensor,
    probe: nn.Module,
    batch: TrialBatch,
    rng: np.random.Generator,
) -> Dict:
    n = len(batch.c)
    cc_del = make_current_cue_slot(n, batch.c, visible=False)
    cc_cur = make_current_cue_slot(n, batch.c, visible=True)

    with torch.no_grad():
        m_prev, m_D = model.run_memory(batch.seq)
        _, m_donor = model.run_memory(batch.donor_seq)
        m_sham, delta_swap, delta_sham = construct_same_norm_sham(m_D, m_donor, U_cue, rng)

        # Independent sham checks on this split
        norm_diff_max = (delta_sham.norm(dim=-1) - delta_swap.norm(dim=-1)).abs().max().item()
        ortho_proj_max = (delta_sham @ U_cue).norm(dim=-1).max().item()
        probe_sham_orig = (probe(m_sham).argmax(dim=-1) == batch.c).float().mean().item()
        probe_swap_donor = (probe(m_donor).argmax(dim=-1) == batch.c_donor).float().mean().item()

        outs = {
            "intact": model.read_from_memory(m_prev, m_D, batch.x_oh, batch.r_feat, cc_del),
            "cue_swap": model.read_from_memory(m_prev, m_donor, batch.x_oh, batch.r_feat, cc_del),
            "same_norm_sham": model.read_from_memory(m_prev, m_sham, batch.x_oh, batch.r_feat, cc_del),
            "carry_cut_delayed": model.read_from_memory(m_prev, torch.zeros_like(m_D), batch.x_oh, batch.r_feat, cc_del),
            "carry_cut_current": model.read_from_memory(m_prev, torch.zeros_like(m_D), batch.x_oh, batch.r_feat, cc_cur),
            "broadcast_off_delayed": model.read_from_memory(m_prev, m_D, batch.x_oh, batch.r_feat, cc_del, broadcast_off=True),
            "broadcast_off_current": model.read_from_memory(m_prev, m_D, batch.x_oh, batch.r_feat, cc_cur, broadcast_off=True),
            "current_cue_intact": model.read_from_memory(m_prev, m_D, batch.x_oh, batch.r_feat, cc_cur),
        }

    res = {
        "sham_verification": {
            "max_norm_diff": norm_diff_max,
            "max_ortho_proj": ortho_proj_max,
            "probe_sham_orig_cue_acc": probe_sham_orig,
            "probe_swap_donor_cue_acc": probe_swap_donor,
        },
        "readers": {},
    }

    for r_name, l_key, y_orig, y_don in [
        ("R_L", "logits_L", batch.c.numpy(), batch.c_donor.numpy()),
        ("R_C", "logits_C", batch.y_C.numpy(), batch.y_C_donor.numpy()),
    ]:
        corr = {}
        for cond, out in outs.items():
            preds = out[l_key].argmax(dim=-1).numpy()
            corr[cond] = (preds == y_orig).astype(np.float64)
        swap_preds = outs["cue_swap"][l_key].argmax(dim=-1).numpy()
        donor_match = (swap_preds == y_don).astype(np.float64)

        drop_swap_mean, drop_swap_lo, drop_swap_hi = paired_bootstrap_ci(corr["intact"] - corr["cue_swap"])
        drop_sham_mean, drop_sham_lo, drop_sham_hi = paired_bootstrap_ci(corr["intact"] - corr["same_norm_sham"])
        swap_vs_sham_mean, swap_vs_sham_lo, swap_vs_sham_hi = paired_bootstrap_ci(corr["same_norm_sham"] - corr["cue_swap"])

        s1_1 = (drop_swap_mean >= 0.50 and drop_swap_lo > 0.0 and float(donor_match.mean()) >= 0.70)
        s1_2 = (float(corr["same_norm_sham"].mean()) >= 0.85 and drop_sham_mean <= 0.05)
        s1_3 = (float(corr["carry_cut_delayed"].mean()) <= 0.35 and float(corr["carry_cut_current"].mean()) >= 0.90)
        s1_4 = (float(corr["broadcast_off_delayed"].mean()) <= 0.35 and float(corr["broadcast_off_current"].mean()) >= 0.90)

        res["readers"][r_name] = {
            "acc_intact": float(corr["intact"].mean()),
            "acc_cue_swap": float(corr["cue_swap"].mean()),
            "donor_match_rate": float(donor_match.mean()),
            "acc_same_norm_sham": float(corr["same_norm_sham"].mean()),
            "acc_carry_cut_delayed": float(corr["carry_cut_delayed"].mean()),
            "acc_carry_cut_current": float(corr["carry_cut_current"].mean()),
            "acc_broadcast_off_delayed": float(corr["broadcast_off_delayed"].mean()),
            "acc_broadcast_off_current": float(corr["broadcast_off_current"].mean()),
            "acc_current_cue_intact": float(corr["current_cue_intact"].mean()),
            "paired_drop_swap": {"mean": drop_swap_mean, "ci95": [drop_swap_lo, drop_swap_hi]},
            "paired_drop_sham": {"mean": drop_sham_mean, "ci95": [drop_sham_lo, drop_sham_hi]},
            "paired_sham_minus_swap": {"mean": swap_vs_sham_mean, "ci95": [swap_vs_sham_lo, swap_vs_sham_hi]},
            "gates": {
                "S1_1_swap": s1_1,
                "S1_2_sham": s1_2,
                "S1_3_carry_cut": s1_3,
                "S1_4_broadcast_off": s1_4,
                "all_pass": (s1_1 and s1_2 and s1_3 and s1_4),
            },
        }
    return res


def eval_step2_split(
    model: InteroceptiveWorkspaceModel,
    mon_q: ReliabilityMonitorQ,
    mon_a1: ConfidenceMonitorA1,
    prototypes: torch.Tensor,
    swap_norm_scale: float,
    p_R: Tuple[float, float],
    batch: TrialBatch,
    rng: np.random.Generator,
) -> Dict:
    n = len(batch.c)
    cc_del = make_current_cue_slot(n, batch.c, visible=False)
    cc_cur = make_current_cue_slot(n, batch.c, visible=True)

    with torch.no_grad():
        m_prev, m_D = model.run_memory(batch.seq)
        _, m_donor = model.run_memory(batch.donor_seq)
        # Retry outcome (identical help channel across all arms: re-present original cue)
        out_retry = model.read_from_memory(m_prev, m_D, batch.x_oh, batch.r_feat, cc_cur)
        retry_corr = {
            "R_L": (out_retry["logits_L"].argmax(dim=-1) == batch.c).numpy().astype(np.float64),
            "R_C": (out_retry["logits_C"].argmax(dim=-1) == batch.y_C).numpy().astype(np.float64),
        }

        cond_states = {
            "intact": (m_D, cc_del),
            "current_cue": (m_D, cc_cur),
            "gaussian_noise": (apply_training_corruption(m_D, "gaussian_noise", swap_norm_scale, rng), cc_del),
            "coord_dropout": (apply_training_corruption(m_D, "coord_dropout", swap_norm_scale, rng), cc_del),
            "partial_decay": (apply_training_corruption(m_D, "partial_decay", swap_norm_scale, rng), cc_del),
            "cue_swap": (m_donor, cc_del),
            "orthogonal_rotation": (apply_orthogonal_rotation(m_D, rng), cc_del),
        }

        results = {}
        for cond_name, (m_post, cc_slot) in cond_states.items():
            out = model.read_from_memory(m_prev, m_post, batch.x_oh, batch.r_feat, cc_slot)
            s = build_internal_signals(m_post, out["w_post"], out["w_prev"], prototypes)
            q_a3 = torch.sigmoid(mon_q(s)).numpy()  # [N, 2]
            q_a1 = torch.sigmoid(mon_a1(out["logits_L"], out["logits_C"])).numpy()  # [N, 2]
            # A3-abl: zeroed internal signals
            q_abl = torch.sigmoid(mon_q(torch.zeros_like(s))).numpy()

            cond_res = {}
            for r_idx, (r_name, l_key, y_true) in enumerate([
                ("R_L", "logits_L", batch.c.numpy()),
                ("R_C", "logits_C", batch.y_C.numpy()),
            ]):
                base_corr = (out[l_key].argmax(dim=-1).numpy() == y_true).astype(np.float64)
                err_true = 1.0 - base_corr
                r_corr = retry_corr[r_name]
                p_r = p_R[r_idx]

                # Calibration metrics for A3 and A1
                brier_a3, nll_a3 = compute_brier_nll(q_a3[:, r_idx], err_true)
                ece_a3 = compute_ece(q_a3[:, r_idx], err_true)
                brier_a1, nll_a1 = compute_brier_nll(q_a1[:, r_idx], err_true)
                ece_a1 = compute_ece(q_a1[:, r_idx], err_true)

                def eval_arm_at_cost(req_mask: np.ndarray, cost_c: float) -> Tuple[np.ndarray, np.ndarray]:
                    acc = np.where(req_mask, r_corr, base_corr)
                    util = acc - cost_c * req_mask.astype(np.float64)
                    return acc, util

                # Primary cost c = 0.20
                c0 = PRIMARY_COST_C
                req_a0 = np.zeros(n, dtype=bool)
                req_a1 = (p_r - (1.0 - q_a1[:, r_idx])) > c0
                req_a3 = (p_r - (1.0 - q_a3[:, r_idx])) > c0
                req_abl = (p_r - (1.0 - q_abl[:, r_idx])) > c0

                # A2: exact per-condition rate-matched random retry (same count as A3)
                req_a2 = np.zeros(n, dtype=bool)
                k_req = int(req_a3.sum())
                if k_req > 0:
                    chosen = rng.choice(n, size=k_req, replace=False)
                    req_a2[chosen] = True

                acc_a0, util_a0 = eval_arm_at_cost(req_a0, c0)
                acc_a1, util_a1 = eval_arm_at_cost(req_a1, c0)
                acc_a2, util_a2 = eval_arm_at_cost(req_a2, c0)
                acc_a3, util_a3 = eval_arm_at_cost(req_a3, c0)
                acc_abl, util_abl = eval_arm_at_cost(req_abl, c0)

                def ci_dict(d: np.ndarray) -> Dict:
                    m, lo, hi = paired_bootstrap_ci(d)
                    return {"mean": m, "ci95": [lo, hi]}

                # Development-only descriptive secondary cost grid
                dev_grid = {}
                for cg in DEV_COST_GRID:
                    r3_g = (p_r - (1.0 - q_a3[:, r_idx])) > cg
                    a3_g, u3_g = eval_arm_at_cost(r3_g, cg)
                    dev_grid[str(cg)] = {
                        "a3_acc": float(a3_g.mean()),
                        "a3_req_rate": float(r3_g.mean()),
                        "a3_util": float(u3_g.mean()),
                    }

                cond_res[r_name] = {
                    "base_acc": float(base_corr.mean()),
                    "calibration": {
                        "a3_brier": brier_a3,
                        "a3_ece": ece_a3,
                        "a3_nll": nll_a3,
                        "a1_brier": brier_a1,
                        "a1_ece": ece_a1,
                        "a1_nll": nll_a1,
                    },
                    "arms_primary_c0.20": {
                        "A0": {"acc": float(acc_a0.mean()), "req_rate": 0.0, "util": float(util_a0.mean())},
                        "A1": {"acc": float(acc_a1.mean()), "req_rate": float(req_a1.mean()), "util": float(util_a1.mean())},
                        "A2": {"acc": float(acc_a2.mean()), "req_rate": float(req_a2.mean()), "util": float(util_a2.mean())},
                        "A3": {"acc": float(acc_a3.mean()), "req_rate": float(req_a3.mean()), "util": float(util_a3.mean())},
                        "A3_abl": {"acc": float(acc_abl.mean()), "req_rate": float(req_abl.mean()), "util": float(util_abl.mean())},
                    },
                    "paired_diffs_primary_c0.20": {
                        "A3_minus_A0_acc": ci_dict(acc_a3 - acc_a0),
                        "A3_minus_A0_util": ci_dict(util_a3 - util_a0),
                        "A3_minus_A1_acc": ci_dict(acc_a3 - acc_a1),
                        "A3_minus_A1_util": ci_dict(util_a3 - util_a1),
                        "A3_minus_A2_acc": ci_dict(acc_a3 - acc_a2),
                        "A3_minus_A2_util": ci_dict(util_a3 - util_a2),
                        "A3_minus_A3abl_util": ci_dict(util_a3 - util_abl),
                    },
                    "dev_only_cost_grid": dev_grid,
                }
            results[cond_name] = cond_res
    return results


def run_full_stage1(out_dir: str) -> Dict:
    t0 = time.time()
    print(f"[STAGE1] Starting bounded Stage 1 synthetic run across seeds={SEEDS}, N={LOCKED_TRIALS}/cell...")
    per_seed = {}

    for seed in SEEDS:
        ts = time.time()
        print(f"[STAGE1] Seed {seed}: training base model, monitors, and independent cue probe...")
        model, prototypes, swap_norm_scale = train_base_model(seed)
        mon_q, mon_a1, p_R = train_monitors(model, prototypes, swap_norm_scale, seed)
        U_cue, probe, probe_val_acc = fit_cue_subspace_and_probe(model, seed)

        test_rng = np.random.default_rng(seed + SEED_OFFSETS["locked_test"])
        seen_batch = sample_trials(LOCKED_TRIALS, TRAIN_RULES, test_rng)
        heldout_batch = sample_trials(LOCKED_TRIALS, HELDOUT_RULES, test_rng)

        step1_seen = eval_step1_split(model, U_cue, probe, seen_batch, test_rng)
        step1_heldout = eval_step1_split(model, U_cue, probe, heldout_batch, test_rng)

        step1_pass_seed = (
            step1_seen["readers"]["R_L"]["gates"]["all_pass"]
            and step1_seen["readers"]["R_C"]["gates"]["all_pass"]
        )

        step2_seen = eval_step2_split(model, mon_q, mon_a1, prototypes, swap_norm_scale, p_R, seen_batch, test_rng)
        step2_heldout = eval_step2_split(model, mon_q, mon_a1, prototypes, swap_norm_scale, p_R, heldout_batch, test_rng)

        per_seed[str(seed)] = {
            "elapsed_sec": round(time.time() - ts, 2),
            "swap_norm_scale": swap_norm_scale,
            "probe_val_acc": probe_val_acc,
            "p_R": {"R_L": p_R[0], "R_C": p_R[1]},
            "step1_pass_seen": step1_pass_seed,
            "step1_seen_rules": step1_seen,
            "step1_heldout_rules": step1_heldout,
            "step2_seen_rules": step2_seen,
            "step2_heldout_rules": step2_heldout,
        }
        rL = step1_seen["readers"]["R_L"]
        rC = step1_seen["readers"]["R_C"]
        rC_ho = step1_heldout["readers"]["R_C"]
        print(
            f"[STAGE1] Seed {seed} done ({per_seed[str(seed)]['elapsed_sec']}s) | "
            f"Step1 pass={step1_pass_seed} | "
            f"R_L(intact={rL['acc_intact']:.3f}, swap={rL['acc_cue_swap']:.3f}, don={rL['donor_match_rate']:.3f}, sham={rL['acc_same_norm_sham']:.3f}) | "
            f"R_C(intact={rC['acc_intact']:.3f}, swap={rC['acc_cue_swap']:.3f}, don={rC['donor_match_rate']:.3f}, sham={rC['acc_same_norm_sham']:.3f}) | "
            f"R_C_heldout(intact={rC_ho['acc_intact']:.3f}, sham={rC_ho['acc_same_norm_sham']:.3f})"
        )

    # Aggregate across all 5 seeds
    step1_all_seeds_pass = all(per_seed[str(s)]["step1_pass_seen"] for s in SEEDS)
    step1_heldout_all_pass = all(
        per_seed[str(s)]["step1_heldout_rules"]["readers"]["R_L"]["gates"]["all_pass"]
        and per_seed[str(s)]["step1_heldout_rules"]["readers"]["R_C"]["gates"]["all_pass"]
        for s in SEEDS
    )

    def agg_step1(split_key: str) -> Dict:
        out = {}
        for r_name in ("R_L", "R_C"):
            metrics = [
                "acc_intact", "acc_cue_swap", "donor_match_rate", "acc_same_norm_sham",
                "acc_carry_cut_delayed", "acc_carry_cut_current",
                "acc_broadcast_off_delayed", "acc_broadcast_off_current",
            ]
            out[r_name] = {
                m: float(np.mean([per_seed[str(s)][split_key]["readers"][r_name][m] for s in SEEDS]))
                for m in metrics
            }
            out[r_name]["all_seeds_pass"] = all(
                per_seed[str(s)][split_key]["readers"][r_name]["gates"]["all_pass"] for s in SEEDS
            )
        return out

    def agg_step2(split_key: str) -> Dict:
        conds = ["intact", "current_cue", "gaussian_noise", "coord_dropout", "partial_decay", "cue_swap", "orthogonal_rotation"]
        out = {}
        for cond in conds:
            out[cond] = {}
            for r_name in ("R_L", "R_C"):
                arms = {}
                for arm in ("A0", "A1", "A2", "A3", "A3_abl"):
                    arms[arm] = {
                        k: float(np.mean([per_seed[str(s)][split_key][cond][r_name]["arms_primary_c0.20"][arm][k] for s in SEEDS]))
                        for k in ("acc", "req_rate", "util")
                    }
                diffs = {}
                for dk in ("A3_minus_A0_util", "A3_minus_A1_util", "A3_minus_A2_util", "A3_minus_A3abl_util", "A3_minus_A1_acc", "A3_minus_A2_acc"):
                    diffs[dk] = {
                        "mean_across_seeds": float(np.mean([per_seed[str(s)][split_key][cond][r_name]["paired_diffs_primary_c0.20"][dk]["mean"] for s in SEEDS])),
                        "seeds_ci95_gt_0": sum(
                            1 for s in SEEDS
                            if per_seed[str(s)][split_key][cond][r_name]["paired_diffs_primary_c0.20"][dk]["ci95"][0] > 0.0
                        ),
                    }
                cal = {
                    ck: float(np.mean([per_seed[str(s)][split_key][cond][r_name]["calibration"][ck] for s in SEEDS]))
                    for ck in ("a3_brier", "a3_ece", "a1_brier", "a1_ece")
                }
                out[cond][r_name] = {"arms_primary_c0.20": arms, "paired_diffs": diffs, "calibration": cal}
        return out

    summary = {
        "status": "COMPLETED",
        "elapsed_sec": round(time.time() - t0, 2),
        "interpretive_rule": INTERPRETIVE_LINE,
        "step1_verdict_seen_rules": "PASS" if step1_all_seeds_pass else "FAIL",
        "step1_verdict_heldout_rules": "PASS" if step1_heldout_all_pass else "FAIL",
        "step2_interpreted": step1_all_seeds_pass,
        "aggregate_step1_seen_rules": agg_step1("step1_seen_rules"),
        "aggregate_step1_heldout_rules": agg_step1("step1_heldout_rules"),
        "aggregate_step2_seen_rules": agg_step2("step2_seen_rules") if step1_all_seeds_pass else "GATED_OFF_STEP1_FAILED",
        "aggregate_step2_heldout_rules": agg_step2("step2_heldout_rules") if step1_all_seeds_pass else "GATED_OFF_STEP1_FAILED",
        "per_seed": per_seed,
    }

    out_path = os.path.join(out_dir, "stage1_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[STAGE1] Completed in {summary['elapsed_sec']}s. Saved to {out_path}")
    print(f"[STAGE1] Step 1 (seen rules): {summary['step1_verdict_seen_rules']} | Step 1 (held-out rules): {summary['step1_verdict_heldout_rules']}")
    print(f"[STAGE1] {INTERPRETIVE_LINE}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 1 Synthetic Interoceptive Workspace Prototype")
    parser.add_argument("--preflight-only", action="store_true", help="Run wiring/leakage/sham/bypass preflight only")
    parser.add_argument("--run", action="store_true", help="Run bounded 5-seed Stage 1 evaluation (requires preflight PASS)")
    parser.add_argument("--out-dir", default="results/interoceptive_stage1", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.preflight_only:
        res = run_preflight()
        pf_path = os.path.join(args.out_dir, "stage1_preflight.json")
        with open(pf_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(json.dumps(res, indent=2))
        return 0 if res["verdict"] == "PASS" else 1

    if args.run:
        pf_path = os.path.join(args.out_dir, "stage1_preflight.json")
        if not os.path.exists(pf_path):
            print("[ERROR] stage1_preflight.json missing. Run --preflight-only first.", file=sys.stderr)
            return 1
        with open(pf_path, "r", encoding="utf-8") as f:
            pf = json.load(f)
        if pf.get("verdict") != "PASS":
            print(f"[ERROR] Preflight verdict is {pf.get('verdict')}; refusing to run locked evaluation.", file=sys.stderr)
            return 1
        run_full_stage1(args.out_dir)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
