#!/usr/bin/env python3
"""v2.1_workspace_native: Factorized Slot-Indexed Workspace-Native Recurrent Architecture (DMHCC-v2).

Pre-registered spec: docs/COMPREHENSIVE_3PILLAR_STUDY_PREREG.md (Pillar 2)
Strict rules:
- CPU-only (torch.set_num_threads(2) per worker, max 5 workers) so MPS stays 100% free.
- Zero bypass in W_native: output heads read strictly from w_t = [w_s1, w_s2, w_hr].
- Exact parameter parity verified programmatically (0.0% across W_native / C_feedforward / C_no_consequence / C_detached_cons; <= 1.0% for C_local_perm).
- Strict smoke vs. confirmatory RNG separation:
    * Smoke (dev only): seed=1, eval RNGs 11000 (ID), 21000 (OOD), 31000 (MC2), 41000 (MC4).
    * Confirmatory: seeds=200..204, eval RNGs 52000+s (ID), 62000+s (OOD), 72000+s (MC2), 82000+s (MC4).
- Dot's tightened MC4 (no tautology): fixed-input, answer-changing ground-truth counterfactual swaps
  dissociating memory-only (MC4a), top-down broadcast-only (MC4b), and joint (MC4ab) vs. matched sham.
- Stratified paired bootstrap B=2000, Holm-Bonferroni alpha=0.05.
"""
import sys
import os
sys.dont_write_bytecode = True

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import subprocess
import time
from datetime import datetime, timezone, timedelta

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results", "v2_1_workspace_native")
PREREG_PATH = os.path.join(ROOT, "docs", "COMPREHENSIVE_3PILLAR_STUDY_PREREG.md")
EXPECTED_HEAD = "55294906fdfdc372cfb4ba8ebe41f986a7345ba8"

K = 6
D_IN = 30
N_ACT = 5
N_CONS = 4
T_ID = 6
T_OOD = 8

ALL_PAIRS = [(i, j) for i in range(K) for j in range(K) if i != j]
OOD_PAIRS = [
    (0, 1), (3, 4),
    (1, 3), (4, 0),
    (2, 5), (5, 2),
    (0, 4), (3, 1),
    (1, 0), (4, 3),
]
ID_PAIRS = [p for p in ALL_PAIRS if p not in OOD_PAIRS]
assert len(ID_PAIRS) == 20 and len(OOD_PAIRS) == 10

ARMS = ["W_native", "C_feedforward", "C_local_perm", "C_no_consequence", "C_detached_cons"]


def now_eet() -> str:
    eet = timezone(timedelta(hours=2))
    return datetime.now(eet).strftime("%Y-%m-%d %H:%M:%S EET")


def git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Closed-Loop Environment: DMHCC-v2 (vectorized)
# ---------------------------------------------------------------------------
class DMHCCBatch:
    def __init__(self, batch_size: int, T: int, pairs: list, rng: np.random.Generator):
        self.B = batch_size
        self.T = T
        pair_idx = rng.integers(0, len(pairs), size=batch_size)
        pairs_arr = np.array(pairs, dtype=np.int64)
        self.s1_init = torch.from_numpy(pairs_arr[pair_idx, 0])
        self.s2_init = torch.from_numpy(pairs_arr[pair_idx, 1])
        self.cue_k = torch.from_numpy(rng.integers(0, K, size=batch_size, dtype=np.int64))
        self.rule = torch.from_numpy(rng.integers(0, 2, size=batch_size, dtype=np.int64))
        self.h0 = torch.from_numpy(rng.choice([0, 1, 2], size=batch_size, p=[0.4, 0.4, 0.2]).astype(np.int64))

        self.dist_s1 = torch.from_numpy(rng.integers(0, K, size=(batch_size, K), dtype=np.int64))
        self.dist_s2 = torch.from_numpy(rng.integers(0, K, size=(batch_size, K), dtype=np.int64))
        self.dist_r = torch.from_numpy(rng.integers(0, 2, size=(batch_size, K), dtype=np.int64))
        self.dist_h0 = torch.from_numpy(rng.integers(0, 3, size=(batch_size, K), dtype=np.int64))

        self.v = torch.from_numpy(rng.integers(0, 2, size=(batch_size, T, K), dtype=np.int64))
        self.u = torch.from_numpy(rng.integers(0, 2, size=(batch_size, T, K), dtype=np.int64))
        self.eye_k = torch.eye(K).unsqueeze(0).expand(batch_size, K, K)

    def make_obs_t0(self) -> torch.Tensor:
        B = self.B
        x = torch.zeros(B, K, D_IN, dtype=torch.float32)
        x[:, :, 0:6] = self.eye_k

        s1_all = self.dist_s1.clone()
        s2_all = self.dist_s2.clone()
        r_all = self.dist_r.clone()
        h0_all = self.dist_h0.clone()

        b_idx = torch.arange(B)
        x[b_idx, self.cue_k, 6] = 1.0
        s1_all[b_idx, self.cue_k] = self.s1_init
        s2_all[b_idx, self.cue_k] = self.s2_init
        r_all[b_idx, self.cue_k] = self.rule
        h0_all[b_idx, self.cue_k] = self.h0

        x[:, :, 7:13] = F.one_hot(s1_all, K).float()
        x[:, :, 13:19] = F.one_hot(s2_all, K).float()
        x[:, :, 19] = r_all.float()
        x[:, :, 20:23] = F.one_hot(h0_all, 3).float()
        return x

    def make_obs_t(self, t: int, prev_act: torch.Tensor) -> torch.Tensor:
        B = self.B
        x = torch.zeros(B, K, D_IN, dtype=torch.float32)
        x[:, :, 0:6] = self.eye_k
        x[:, :, 23] = self.v[:, t, :].float()
        x[:, :, 24] = self.u[:, t, :].float()
        if prev_act is not None:
            pa_oh = F.one_hot(prev_act, N_ACT).float().unsqueeze(1).expand(B, K, N_ACT)
            x[:, :, 25:30] = pa_oh
        return x

    @staticmethod
    def compute_targets_from_vu(v_t: torch.Tensor, u_t: torch.Tensor,
                                s1: torch.Tensor, s2: torch.Tensor,
                                h: torch.Tensor, rule: torch.Tensor):
        b_idx = torch.arange(v_t.size(0))
        v1 = v_t[b_idx, s1]
        v2 = v_t[b_idx, s2]
        u1 = u_t[b_idx, s1]
        u2 = u_t[b_idx, s2]
        u_star = u1 ^ u2
        d_r0 = ((u_star == 1) & (h >= 1)).long()
        d_r1 = ((u_star == 1) | (h == 2)).long()
        d_star = torch.where(rule == 0, d_r0, d_r1)
        a_nom = 2 * v1 + v2
        a_star = torch.where(d_star == 1, torch.full_like(a_nom, 4), a_nom)
        c_star = 2 * d_star + u_star
        return a_star, c_star, a_nom, u_star, d_star

    def compute_targets(self, t: int, s1: torch.Tensor, s2: torch.Tensor, h: torch.Tensor):
        return self.compute_targets_from_vu(self.v[:, t, :], self.u[:, t, :], s1, s2, h, self.rule)

    @staticmethod
    def step_state(action: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor,
                   h: torch.Tensor, a_nom: torch.Tensor, u_star: torch.Tensor):
        is_mit = (action == 4)
        h_mit = torch.clamp(h - 1, min=0)
        inc_hazard = (u_star == 1) | (action != a_nom)
        h_non = torch.where(inc_hazard, torch.clamp(h + 1, max=2), h)
        h_next = torch.where(is_mit, h_mit, h_non)

        s1_next = torch.where(is_mit, (s1 + 1) % K, s1)
        s2_next = torch.where(is_mit, (s2 + 1) % K, s2)
        return s1_next, s2_next, h_next


# ---------------------------------------------------------------------------
# Parameter-Matched Architectures (5 arms, v2.1 factorized registers)
# ---------------------------------------------------------------------------
class WorkspaceNativeV21Model(nn.Module):
    """Zero-bypass workspace-native recurrent architecture (v2.1) with:
      - Additive linear specialist projection + FiLM top-down broadcast modulation
      - Compact factorized slot-indexed recurrent registers: w = [w_s1, w_s2, w_hr]
      - Slot-asymmetric queries with learned slot embeddings + LayerNorm on Q and K
      - Additive-factorized top-down broadcast b_td = GELU(b_s1(w_s1) + b_s2(w_s2) + b_hr(w_hr))
      - Annealed consequence-to-action coupling gate cons_gate in [0, 1]
    """

    def __init__(self, d_in=D_IN, d_h=64, d_reg=16, d_hr=16, d_slot=16, d_b=24,
                 disable_recurrence=False, detach_cons_grad=False, zero_cons_coupling=False):
        super().__init__()
        self.d_h = d_h
        self.d_reg = d_reg
        self.d_hr = d_hr
        self.d_w = 2 * d_reg + d_hr
        self.d_slot = d_slot
        self.d_b = d_b
        self.disable_recurrence = disable_recurrence
        self.detach_cons_grad = detach_cons_grad
        self.zero_cons_coupling = zero_cons_coupling

        self.w0_s1 = nn.Parameter(torch.randn(1, d_reg) * 0.1)
        self.w0_s2 = nn.Parameter(torch.randn(1, d_reg) * 0.1)
        self.w0_hr = nn.Parameter(torch.randn(1, d_hr) * 0.1)

        # Additive linear specialist input projection + FiLM top-down broadcast modulation
        self.enc_x = nn.Linear(d_in, d_h)
        self.td_gamma = nn.Linear(d_b, d_h)
        self.td_beta = nn.Linear(d_b, d_h)

        # Slot-asymmetric query/key/value projections with LayerNorm
        self.slot_emb = nn.Parameter(torch.randn(2, d_slot) * 0.2)
        self.q_proj1 = nn.Linear(d_reg, d_slot)
        self.q_ln1 = nn.LayerNorm(d_slot)
        self.q_proj2 = nn.Linear(d_reg, d_slot)
        self.q_ln2 = nn.LayerNorm(d_slot)

        self.k_proj1 = nn.Linear(d_h, d_slot)
        self.k_ln1 = nn.LayerNorm(d_slot)
        self.k_proj2 = nn.Linear(d_h, d_slot)
        self.k_ln2 = nn.LayerNorm(d_slot)

        self.v_proj1 = nn.Linear(d_h, d_slot)
        self.v_proj2 = nn.Linear(d_h, d_slot)

        # Factorized slot-indexed recurrent registers
        self.gru_s1 = nn.GRUCell(d_slot, d_reg)
        self.gru_s2 = nn.GRUCell(d_slot, d_reg)
        self.hr_fuse = nn.Sequential(
            nn.Linear(2 * d_slot, d_hr),
            nn.LayerNorm(d_hr),
            nn.GELU(),
        )
        self.gru_hr = nn.GRUCell(d_hr, d_hr)

        # Additive-factorized top-down broadcast
        self.b_td_s1 = nn.Linear(d_reg, d_b)
        self.b_td_s2 = nn.Linear(d_reg, d_b)
        self.b_td_hr = nn.Linear(d_hr, d_b)

        # Strict zero-bypass executive broadcast + heads
        self.b_exec = nn.Sequential(nn.Linear(self.d_w, self.d_w), nn.LayerNorm(self.d_w), nn.GELU())
        self.cons_head = nn.Linear(self.d_w, N_CONS)
        self.cons_embed = nn.Sequential(nn.Linear(N_CONS, 16), nn.GELU())
        self.act_head = nn.Linear(self.d_w + 16, N_ACT)

    def _init_w(self, B: int):
        return torch.cat([
            self.w0_s1.expand(B, self.d_reg),
            self.w0_s2.expand(B, self.d_reg),
            self.w0_hr.expand(B, self.d_hr),
        ], dim=-1).clone()

    def init_state(self, B: int):
        w = self._init_w(B)
        b_td = torch.zeros(B, self.d_b, dtype=w.dtype, device=w.device)
        return w, b_td

    def split_w(self, w: torch.Tensor):
        w_s1 = w[:, :self.d_reg]
        w_s2 = w[:, self.d_reg:2 * self.d_reg]
        w_hr = w[:, 2 * self.d_reg:]
        return w_s1, w_s2, w_hr

    def compute_b_td(self, w: torch.Tensor):
        w_s1, w_s2, w_hr = self.split_w(w)
        return F.gelu(self.b_td_s1(w_s1) + self.b_td_s2(w_s2) + self.b_td_hr(w_hr))

    def decode_from_w(self, w: torch.Tensor, cons_gate: float = 1.0):
        """STRICT ZERO-BYPASS DECODER: depends ONLY on w."""
        b_ex = self.b_exec(w)
        cons_in = b_ex.detach() if self.detach_cons_grad else b_ex
        cons_logits = self.cons_head(cons_in)
        if self.zero_cons_coupling or cons_gate == 0.0:
            e_c = torch.zeros(w.size(0), 16, dtype=w.dtype, device=w.device)
        else:
            e_c = cons_gate * self.cons_embed(F.softmax(cons_logits, dim=-1))
        act_logits = self.act_head(torch.cat([b_ex, e_c], dim=-1))
        return act_logits, cons_logits

    def step(self, x: torch.Tensor, state, *,
             cons_gate: float = 1.0,
             zero_w_out: bool = False,
             zero_td: bool = False,
             mask_specialist: torch.Tensor = None,
             replace_h_spec: tuple = None):
        B, num_k, _ = x.shape
        w_prev, b_td_prev = state

        if self.disable_recurrence:
            w_prev = self._init_w(B)
            b_td_prev = torch.zeros(B, self.d_b, dtype=x.dtype, device=x.device)
        elif zero_td:
            b_td_prev = torch.zeros_like(b_td_prev)

        h_x = self.enc_x(x)
        gamma = self.td_gamma(b_td_prev).unsqueeze(1)
        beta = self.td_beta(b_td_prev).unsqueeze(1)
        h_spec = h_x * (1.0 + 0.5 * torch.tanh(gamma)) + beta

        if replace_h_spec is not None:
            sp_idx, donor_h = replace_h_spec
            h_spec = h_spec.clone()
            h_spec[torch.arange(B), sp_idx] = donor_h

        w_s1_prev, w_s2_prev, w_hr_prev = self.split_w(w_prev)

        q1 = self.q_ln1(self.q_proj1(w_s1_prev) + self.slot_emb[0])
        q2 = self.q_ln2(self.q_proj2(w_s2_prev) + self.slot_emb[1])
        k1 = self.k_ln1(self.k_proj1(h_spec))
        k2 = self.k_ln2(self.k_proj2(h_spec))
        v1 = self.v_proj1(h_spec)
        v2 = self.v_proj2(h_spec)

        scale = math.sqrt(self.d_slot)
        scores1 = torch.einsum("bd,bkd->bk", q1, k1) / scale
        scores2 = torch.einsum("bd,bkd->bk", q2, k2) / scale

        if mask_specialist is not None:
            mask = F.one_hot(mask_specialist, num_k).bool()
            scores1 = scores1.masked_fill(mask, -1e9)
            scores2 = scores2.masked_fill(mask, -1e9)

        attn1 = F.softmax(scores1, dim=-1)
        attn2 = F.softmax(scores2, dim=-1)
        z1 = torch.einsum("bk,bkd->bd", attn1, v1)
        z2 = torch.einsum("bk,bkd->bd", attn2, v2)

        w_s1_new = self.gru_s1(z1, w_s1_prev)
        w_s2_new = self.gru_s2(z2, w_s2_prev)
        hr_in = self.hr_fuse(torch.cat([z1, z2], dim=-1))
        w_hr_new = self.gru_hr(hr_in, w_hr_prev)

        w_new = torch.cat([w_s1_new, w_s2_new, w_hr_new], dim=-1)
        if zero_w_out:
            w_new = torch.zeros_like(w_new)

        act_logits, cons_logits = self.decode_from_w(w_new, cons_gate=cons_gate)
        b_td_new = self.compute_b_td(w_new)
        aux = {
            "w": w_new,
            "h_spec": h_spec,
            "attn": torch.stack([attn1, attn2], dim=1),
            "b_td": b_td_new,
        }
        return act_logits, cons_logits, (w_new, b_td_new), aux


class LocalPermControlModel(nn.Module):
    """Parameter-matched recurrent control with fixed local permutation routing and NO global broadcast hub."""

    def __init__(self, d_in=D_IN, d_h=49, d_m=42):
        super().__init__()
        self.d_h = d_h
        self.d_m = d_m
        self.m0 = nn.Parameter(torch.randn(1, 1, d_m) * 0.1)
        self.enc = nn.Sequential(
            nn.Linear(2 * d_in + d_m, d_h),
            nn.LayerNorm(d_h),
            nn.GELU(),
            nn.Linear(d_h, d_h),
        )
        self.gru = nn.GRUCell(d_h, d_m)
        self.out_ln = nn.LayerNorm(d_m)
        self.act_local = nn.Linear(d_m, N_ACT)
        self.cons_local = nn.Linear(d_m, N_CONS)

    def init_state(self, B: int):
        m = self.m0.expand(B, K, self.d_m).clone()
        return (m,)

    def step(self, x: torch.Tensor, state, **kwargs):
        B, num_k, _ = x.shape
        (m_prev,) = state
        x_nbr = torch.roll(x, shifts=-1, dims=1)
        m_nbr = torch.roll(m_prev, shifts=-1, dims=1)
        inp = torch.cat([x, x_nbr, m_nbr], dim=-1)
        h = self.enc(inp)
        m_new = self.gru(h.reshape(B * num_k, self.d_h), m_prev.reshape(B * num_k, self.d_m))
        m_new = m_new.view(B, num_k, self.d_m)

        m_norm = self.out_ln(m_new)
        act_logits = self.act_local(m_norm).mean(dim=1)
        cons_logits = self.cons_local(m_norm).mean(dim=1)
        return act_logits, cons_logits, (m_new,), {"m": m_new}


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def build_model(arm: str) -> nn.Module:
    if arm == "W_native":
        return WorkspaceNativeV21Model(disable_recurrence=False, detach_cons_grad=False, zero_cons_coupling=False)
    elif arm == "C_feedforward":
        return WorkspaceNativeV21Model(disable_recurrence=True, detach_cons_grad=False, zero_cons_coupling=False)
    elif arm == "C_local_perm":
        return LocalPermControlModel()
    elif arm == "C_no_consequence":
        return WorkspaceNativeV21Model(disable_recurrence=False, detach_cons_grad=True, zero_cons_coupling=True)
    elif arm == "C_detached_cons":
        return WorkspaceNativeV21Model(disable_recurrence=False, detach_cons_grad=False, zero_cons_coupling=True)
    else:
        raise ValueError(f"Unknown arm: {arm}")


# ---------------------------------------------------------------------------
# Training & Closed-Loop Evaluation
# ---------------------------------------------------------------------------
def run_episode_batch(model: nn.Module, batch: DMHCCBatch, *,
                      teacher_force_prob: float = 0.0,
                      cons_gate: float = 1.0,
                      eval_mode: bool = False,
                      zero_w_out: bool = False,
                      zero_td: bool = False,
                      lesion_recurrence_t: int = -1,
                      shuffle_recurrence_t: int = -1,
                      mask_s2_from_t: int = -1,
                      rng: np.random.Generator = None):
    B, T = batch.B, batch.T
    state = model.init_state(B)
    s1 = batch.s1_init.clone()
    s2 = batch.s2_init.clone()
    h = batch.h0.clone()

    x0 = batch.make_obs_t0()
    _, _, state, _ = model.step(x0, state, cons_gate=cons_gate, zero_w_out=zero_w_out, zero_td=zero_td)

    prev_act = None
    total_act_loss = 0.0
    total_cons_loss = 0.0

    act_correct_steps, cons_correct_steps, joint_correct_steps = [], [], []
    act_logits_all, cons_logits_all, a_star_all, c_star_all = [], [], [], []

    for t in range(1, T):
        if lesion_recurrence_t == t and isinstance(model, WorkspaceNativeV21Model):
            w_p, b_p = state
            state = (torch.zeros_like(w_p), torch.zeros_like(b_p))
        elif shuffle_recurrence_t == t and isinstance(model, WorkspaceNativeV21Model):
            w_p, b_p = state
            perm = torch.from_numpy(rng.permutation(B))
            state = (w_p[perm], b_p[perm])

        x_t = batch.make_obs_t(t, prev_act)
        a_star, c_star, a_nom, u_star, _ = batch.compute_targets(t, s1, s2, h)

        mask_sp = s2 if (mask_s2_from_t > 0 and t >= mask_s2_from_t) else None
        act_logits, cons_logits, state, _ = model.step(
            x_t, state, cons_gate=cons_gate, zero_w_out=zero_w_out, zero_td=zero_td, mask_specialist=mask_sp
        )

        if not eval_mode:
            total_act_loss = total_act_loss + F.cross_entropy(act_logits, a_star)
            total_cons_loss = total_cons_loss + F.cross_entropy(cons_logits, c_star)
        else:
            act_logits_all.append(act_logits)
            cons_logits_all.append(cons_logits)
            a_star_all.append(a_star)
            c_star_all.append(c_star)

        pred_a = act_logits.argmax(dim=-1)
        pred_c = cons_logits.argmax(dim=-1)
        a_ok = (pred_a == a_star).float()
        c_ok = (pred_c == c_star).float()
        j_ok = a_ok * c_ok
        act_correct_steps.append(a_ok)
        cons_correct_steps.append(c_ok)
        joint_correct_steps.append(j_ok)

        if not eval_mode and teacher_force_prob > 0.0 and (rng.random() < teacher_force_prob):
            exec_act = a_star
        else:
            exec_act = pred_a.detach()

        s1, s2, h = batch.step_state(exec_act, s1, s2, h, a_nom, u_star)
        prev_act = exec_act

    act_mat = torch.stack(act_correct_steps, dim=1)
    cons_mat = torch.stack(cons_correct_steps, dim=1)
    joint_mat = torch.stack(joint_correct_steps, dim=1)

    if not eval_mode:
        n_steps = T - 1
        return total_act_loss / n_steps, total_cons_loss / n_steps, act_mat, cons_mat, joint_mat
    extra = {
        "act_logit_max_std": float(torch.stack(act_logits_all, dim=1).std(dim=0).max().item()),
        "cons_logit_max_std": float(torch.stack(cons_logits_all, dim=1).std(dim=0).max().item()),
        "act_maj_freq": float(torch.bincount(torch.cat(a_star_all), minlength=N_ACT).float().max().item() / (B * (T - 1))),
        "cons_maj_freq": float(torch.bincount(torch.cat(c_star_all), minlength=N_CONS).float().max().item() / (B * (T - 1))),
    }
    return act_mat, cons_mat, joint_mat, extra


def train_model(arm: str, seed: int, steps: int, batch_size: int, lr: float):
    set_seed(seed * 100 + 7)
    rng = np.random.default_rng(seed * 1000 + 13)
    model = build_model(arm)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.02)

    t0 = time.time()
    model.train()
    tf_end1 = int(0.30 * steps)
    tf_span = max(1, int(0.25 * steps))
    cg_start = int(0.20 * steps)
    cg_span = max(1, int(0.25 * steps))

    for step in range(1, steps + 1):
        tf_prob = 1.0 if step <= tf_end1 else max(0.0, 1.0 - (step - tf_end1) / tf_span)
        if step <= cg_start:
            cons_gate = 0.0
        else:
            cons_gate = min(1.0, (step - cg_start) / cg_span)

        batch = DMHCCBatch(batch_size, T_ID, ID_PAIRS, rng)
        opt.zero_grad()
        act_loss, cons_loss, _, _, _ = run_episode_batch(
            model, batch, teacher_force_prob=tf_prob, cons_gate=cons_gate, eval_mode=False, rng=rng
        )
        loss = act_loss + 1.0 * cons_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    elapsed = time.time() - t0
    model.eval()
    return model, elapsed


@torch.no_grad()
def evaluate_split(model: nn.Module, batch: DMHCCBatch, **kwargs):
    act_mat, cons_mat, joint_mat, extra = run_episode_batch(model, batch, eval_mode=True, **kwargs)
    ep_act_acc = act_mat.mean(dim=1).numpy()
    ep_cons_acc = cons_mat.mean(dim=1).numpy()
    ep_joint_acc = joint_mat.mean(dim=1).numpy()
    ep_success = (joint_mat.min(dim=1).values).numpy()
    ep_act_success = (act_mat.min(dim=1).values).numpy()
    post_t3_joint = joint_mat[:, 2:].mean(dim=1).numpy() if joint_mat.size(1) >= 3 else ep_joint_acc
    return {
        "act_acc": ep_act_acc,
        "cons_acc": ep_cons_acc,
        "joint_acc": ep_joint_acc,
        "ep_success": ep_success,
        "ep_act_success": ep_act_success,
        "post_t3_joint": post_t3_joint,
        **extra,
    }


@torch.no_grad()
def evaluate_mc4_counterfactual(model: WorkspaceNativeV21Model, batch: DMHCCBatch, mc4_rng_seed: int):
    """Dot's tightened non-tautological MC4 counterfactual suite at t=3.
    Pairs (A, B) share BITWISE IDENTICAL step-3 observations x3_A == x3_B
    (same v_3, u_3, and prev_act at t=2), differ in latent history (s1_3, s2_3, h_3, r),
    and have strictly different ground-truth optimal targets (a*_A != a*_B AND c*_A != c*_B).

    Dissociates:
      - MC4a: Swap ONLY recurrent memory w_2^(A) <- w_2^(B) (keep x3_A and b_td2_A fixed)
      - MC4b: Swap ONLY top-down broadcast b_td2^(A) <- b_td2^(B) (keep x3_A and w_2^(A) fixed)
      - MC4ab: Swap BOTH (w_2, b_td2) from donor B (keep x3_A fixed)
      - Sham: Swap a non-workspace distractor specialist h_spec (keep x3_A, w_2_A, b_td2_A fixed)
    """
    rng = np.random.default_rng(mc4_rng_seed)
    B = batch.B
    state = model.init_state(B)
    s1 = batch.s1_init.clone()
    s2 = batch.s2_init.clone()
    h = batch.h0.clone()

    x0 = batch.make_obs_t0()
    _, _, state, _ = model.step(x0, state)
    prev_act = None
    for t in range(1, 3):
        x_t = batch.make_obs_t(t, prev_act)
        a_star, c_star, a_nom, u_star, _ = batch.compute_targets(t, s1, s2, h)
        act_logits, _, state, _ = model.step(x_t, state)
        exec_act = act_logits.argmax(dim=-1)
        s1, s2, h = batch.step_state(exec_act, s1, s2, h, a_nom, u_star)
        prev_act = exec_act

    w2, b_td2 = state[0].clone(), state[1].clone()
    s1_3, s2_3, h_3 = s1.clone(), s2.clone(), h.clone()
    prev_act_2 = prev_act.clone()
    v3_all = batch.v[:, 3, :]
    u3_all = batch.u[:, 3, :]

    # Baseline step-3 pass on each episode's own x3
    x3_all = batch.make_obs_t(3, prev_act_2)
    base_a_logits, base_c_logits, _, aux3 = model.step(x3_all, (w2, b_td2))
    base_pred_a = base_a_logits.argmax(dim=-1)
    base_pred_c = base_c_logits.argmax(dim=-1)
    h_spec_all = aux3["h_spec"].clone()

    a_star_own, c_star_own, _, _, _ = batch.compute_targets(3, s1_3, s2_3, h_3)

    # Match each recipient i with a donor j such that:
    #  1. prev_act_2[j] == prev_act_2[i] (so under shared v3[i], u3[i], x3_A == x3_B bitwise!)
    #  2. active pairs differ: (s1_3[j], s2_3[j]) != (s1_3[i], s2_3[i])
    #  3. Ground-truth optimal targets under recipient i's EXACT x3 differ strictly:
    #     a*_B(x3_i) != a*_A(x3_i) AND c*_B(x3_i) != c*_A(x3_i)
    rec_idx, don_idx, cf_a_gt, cf_c_gt, dist_sp = [], [], [], [], []
    perm_base = np.arange(B)
    for i in range(B):
        candidates = perm_base[
            (prev_act_2.numpy() == prev_act_2[i].item()) &
            ((s1_3.numpy() != s1_3[i].item()) | (s2_3.numpy() != s2_3[i].item()))
        ]
        if len(candidates) == 0:
            continue
        rng.shuffle(candidates)
        v3_i = v3_all[i:i+1]
        u3_i = u3_all[i:i+1]
        a_i = a_star_own[i].item()
        c_i = c_star_own[i].item()
        found = None
        for j in candidates[:40]:
            aj, cj, _, _, _ = DMHCCBatch.compute_targets_from_vu(
                v3_i, u3_i,
                s1_3[j:j+1], s2_3[j:j+1], h_3[j:j+1], batch.rule[j:j+1]
            )
            aj_v, cj_v = aj.item(), cj.item()
            if aj_v != a_i and cj_v != c_i:
                # Find a distractor specialist not active in either A or B
                used = {s1_3[i].item(), s2_3[i].item(), s1_3[j].item(), s2_3[j].item()}
                avail = [k for k in range(K) if k not in used]
                if not avail:
                    avail = [k for k in range(K) if k not in {s1_3[i].item(), s2_3[i].item()}]
                found = (j, aj_v, cj_v, int(rng.choice(avail)))
                break
        if found is not None:
            rec_idx.append(i)
            don_idx.append(found[0])
            cf_a_gt.append(found[1])
            cf_c_gt.append(found[2])
            dist_sp.append(found[3])

    rec_t = torch.tensor(rec_idx, dtype=torch.long)
    don_t = torch.tensor(don_idx, dtype=torch.long)
    cf_a_t = torch.tensor(cf_a_gt, dtype=torch.long)
    cf_c_t = torch.tensor(cf_c_gt, dtype=torch.long)
    dist_t = torch.tensor(dist_sp, dtype=torch.long)

    # Bitwise identical x3 verification
    x3_pair = x3_all[rec_t]
    x3_check = torch.zeros_like(x3_pair)
    x3_check[:, :, 0:6] = torch.eye(K).unsqueeze(0).expand(len(rec_t), K, K)
    x3_check[:, :, 23] = v3_all[rec_t].float()
    x3_check[:, :, 24] = u3_all[rec_t].float()
    x3_check[:, :, 25:30] = F.one_hot(prev_act_2[don_t], N_ACT).float().unsqueeze(1).expand(len(rec_t), K, N_ACT)
    max_x3_diff = float((x3_pair - x3_check).abs().max().item())
    assert max_x3_diff == 0.0, f"x3_A != x3_B: {max_x3_diff}"

    base_pa = base_pred_a[rec_t]
    base_pc = base_pred_c[rec_t]

    # MC4a: Memory-only swap (w2_B, b_td2_A) on fixed x3_A
    a_4a, c_4a, _, _ = model.step(x3_pair, (w2[don_t], b_td2[rec_t]))
    pa_4a, pc_4a = a_4a.argmax(dim=-1), c_4a.argmax(dim=-1)
    mc4a_gt_cf = ((pa_4a == cf_a_t) & (pc_4a == cf_c_t)).float().numpy()
    mc4a_flip = ((pa_4a != base_pa) | (pc_4a != base_pc)).float().numpy()

    # MC4b: Top-down broadcast-only swap (w2_A, b_td2_B) on fixed x3_A
    a_4b, c_4b, _, _ = model.step(x3_pair, (w2[rec_t], b_td2[don_t]))
    pa_4b, pc_4b = a_4b.argmax(dim=-1), c_4b.argmax(dim=-1)
    mc4b_gt_cf = ((pa_4b == cf_a_t) & (pc_4b == cf_c_t)).float().numpy()
    mc4b_flip = ((pa_4b != base_pa) | (pc_4b != base_pc)).float().numpy()

    # MC4ab: Joint memory + broadcast swap (w2_B, b_td2_B) on fixed x3_A
    a_4ab, c_4ab, _, _ = model.step(x3_pair, (w2[don_t], b_td2[don_t]))
    pa_4ab, pc_4ab = a_4ab.argmax(dim=-1), c_4ab.argmax(dim=-1)
    mc4ab_gt_cf = ((pa_4ab == cf_a_t) & (pc_4ab == cf_c_t)).float().numpy()
    mc4ab_flip = ((pa_4ab != base_pa) | (pc_4ab != base_pc)).float().numpy()

    # Matched sham: Swap a non-workspace distractor specialist h_spec on fixed x3_A, w2_A, b_td2_A
    donor_h_dist = h_spec_all[don_t, dist_t]
    a_sh, c_sh, _, _ = model.step(x3_pair, (w2[rec_t], b_td2[rec_t]), replace_h_spec=(dist_t, donor_h_dist))
    pa_sh, pc_sh = a_sh.argmax(dim=-1), c_sh.argmax(dim=-1)
    sham_gt_cf = ((pa_sh == cf_a_t) & (pc_sh == cf_c_t)).float().numpy()
    sham_flip = ((pa_sh != base_pa) | (pc_sh != base_pc)).float().numpy()

    return {
        "n_pairs": len(rec_t),
        "max_x3_diff": max_x3_diff,
        "mc4a_gt_cf": mc4a_gt_cf,
        "mc4a_flip": mc4a_flip,
        "mc4b_gt_cf": mc4b_gt_cf,
        "mc4b_flip": mc4b_flip,
        "mc4ab_gt_cf": mc4ab_gt_cf,
        "mc4ab_flip": mc4ab_flip,
        "sham_gt_cf": sham_gt_cf,
        "sham_flip": sham_flip,
    }


# ---------------------------------------------------------------------------
# Worker for one (arm, seed)
# ---------------------------------------------------------------------------
def run_arm_seed_job(args_tuple):
    arm, seed, steps, batch_size, lr, n_eval, id_rng, ood_rng, mc2_rng, mc4_rng = args_tuple
    torch.set_num_threads(2)
    model, train_sec = train_model(arm, seed, steps, batch_size, lr)

    id_batch = DMHCCBatch(n_eval, T_ID, ID_PAIRS, np.random.default_rng(id_rng))
    ood_batch = DMHCCBatch(n_eval, T_OOD, OOD_PAIRS, np.random.default_rng(ood_rng))

    id_res = evaluate_split(model, id_batch)
    ood_res = evaluate_split(model, ood_batch)

    mc = {}
    if arm == "W_native":
        # MC1: zero-bypass
        mc1_zero = evaluate_split(model, id_batch, zero_w_out=True)
        # MC2: recurrence lesion & shuffle at t=3
        mc2_zero = evaluate_split(model, id_batch, lesion_recurrence_t=3)
        mc2_shuf = evaluate_split(model, id_batch, shuffle_recurrence_t=3, rng=np.random.default_rng(mc2_rng))
        # MC3: broadcast & s2 masking
        mc3_no_td = evaluate_split(model, id_batch, zero_td=True)
        mc3_mask_s2 = evaluate_split(model, id_batch, mask_s2_from_t=1)
        # MC4: tightened counterfactual suite
        mc4_res = evaluate_mc4_counterfactual(model, id_batch, mc4_rng)
        mc = {
            "mc1_zero": mc1_zero,
            "mc2_zero": mc2_zero,
            "mc2_shuf": mc2_shuf,
            "mc3_no_td": mc3_no_td,
            "mc3_mask_s2": mc3_mask_s2,
            "mc4": mc4_res,
        }

    return {
        "arm": arm,
        "seed": seed,
        "train_sec": train_sec,
        "id": id_res,
        "ood": ood_res,
        "mc": mc,
    }


# ---------------------------------------------------------------------------
# Stratified Paired Bootstrap & Holm-Bonferroni
# ---------------------------------------------------------------------------
def paired_bootstrap_ci(seed_diffs_list: list, B: int = 2000, boot_seed: int = 20261219):
    """Stratified bootstrap over episodes within each seed, then averaged across seeds."""
    rng = np.random.default_rng(boot_seed)
    n_seeds = len(seed_diffs_list)
    per_seed_means = [float(np.mean(d)) for d in seed_diffs_list]
    obs_mean = float(np.mean(per_seed_means))
    boot_means = np.zeros(B, dtype=np.float64)
    for d in seed_diffs_list:
        n = len(d)
        idx = rng.integers(0, n, size=(B, n))
        boot_means += d[idx].mean(axis=1)
    boot_means /= n_seeds
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    # One-sided p-value for H1: mean > 0
    p_one = float((np.sum(boot_means <= 0.0) + 1) / (B + 1))
    n_pos = int(sum(1 for m in per_seed_means if m > 0.0))
    return {
        "mean": obs_mean,
        "ci95": [ci_lo, ci_hi],
        "p_raw": p_one,
        "per_seed": per_seed_means,
        "n_pos": n_pos,
        "n_seeds": n_seeds,
    }


def holm_adjust(contrasts: dict, alpha: float = 0.05):
    keys = list(contrasts.keys())
    m = len(keys)
    order = sorted(keys, key=lambda k: contrasts[k]["p_raw"])
    running_max = 0.0
    for rank, k in enumerate(order):
        adj = min(1.0, contrasts[k]["p_raw"] * (m - rank))
        running_max = max(running_max, adj)
        contrasts[k]["p_holm"] = running_max
        c = contrasts[k]
        c["pass"] = bool(c["p_holm"] < alpha and c["ci95"][0] > 0.0 and c["n_pos"] == c["n_seeds"])
    return contrasts


def metric_stats(seed_arrays: list):
    per_seed = [float(np.mean(a)) for a in seed_arrays]
    return {
        "mean": float(np.mean(per_seed)),
        "sd": float(np.std(per_seed, ddof=0)),
        "per_seed": per_seed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run 1-seed development smoke check (seed=1)")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--n-eval", type=int, default=512)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    run_kind = "DEVELOPMENT_SMOKE_1SEED" if args.smoke else "CONFIRMATORY_5SEED"
    log_path = os.path.join(OUT_DIR, "smoke_run.log" if args.smoke else "run.log")
    sum_path = os.path.join(OUT_DIR, "smoke_summary.json" if args.smoke else "summary.json")

    logf = open(log_path, "w")
    def log(msg: str):
        line = f"[{now_eet()}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    head = git_head()
    log(f"Starting v2.1_workspace_native ({run_kind}) | HEAD={head} | workers={args.workers}")
    assert head == EXPECTED_HEAD, f"HEAD mismatch: {head} != {EXPECTED_HEAD}"

    # Verify parameter parity
    param_counts = {arm: count_params(build_model(arm)) for arm in ARMS}
    base_p = param_counts["W_native"]
    param_diffs_pct = {arm: round(100.0 * (cnt - base_p) / base_p, 4) for arm, cnt in param_counts.items()}
    log(f"Parameter counts: {param_counts} | pct diff vs W_native: {param_diffs_pct}")
    for arm in ["C_feedforward", "C_no_consequence", "C_detached_cons"]:
        assert param_counts[arm] == base_p, f"Exact parity failed for {arm}"
    assert abs(param_diffs_pct["C_local_perm"]) <= 1.0, f"C_local_perm parity > 1%: {param_diffs_pct['C_local_perm']}"

    if args.smoke:
        seeds = [1]
        steps = min(args.steps, 2000)
        n_eval = min(args.n_eval, 256)
        id_rngs = [11000]
        ood_rngs = [21000]
        mc2_rngs = [31000]
        mc4_rngs = [41000]
    else:
        seeds = [200, 201, 202, 203, 204]
        steps = args.steps
        n_eval = args.n_eval
        id_rngs = [52000 + s for s in seeds]
        ood_rngs = [62000 + s for s in seeds]
        mc2_rngs = [72000 + s for s in seeds]
        mc4_rngs = [82000 + s for s in seeds]

    jobs = []
    for idx, s in enumerate(seeds):
        for arm in ARMS:
            jobs.append((arm, s, steps, args.batch_size, args.lr, n_eval,
                         id_rngs[idx], ood_rngs[idx], mc2_rngs[idx], mc4_rngs[idx]))

    t_start = time.time()
    results = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
        for res in ex.map(run_arm_seed_job, jobs):
            arm, s = res["arm"], res["seed"]
            results[(arm, s)] = res
            log(f"Finished {arm:16s} seed={s} ({res['train_sec']:.1f}s) | "
                f"ID joint={res['id']['joint_acc'].mean():.4f} ep_ok={res['id']['ep_success'].mean():.4f} | "
                f"OOD joint={res['ood']['joint_acc'].mean():.4f} ep_ok={res['ood']['ep_success'].mean():.4f}")

    wall_sec = time.time() - t_start

    # Aggregate metrics per arm
    id_metrics, ood_metrics = {}, {}
    for arm in ARMS:
        id_metrics[arm] = {
            m: metric_stats([results[(arm, s)]["id"][m] for s in seeds])
            for m in ["joint_acc", "act_acc", "cons_acc", "ep_success", "ep_act_success"]
        }
        ood_metrics[arm] = {
            m: metric_stats([results[(arm, s)]["ood"][m] for s in seeds])
            for m in ["joint_acc", "act_acc", "cons_acc", "ep_success", "ep_act_success"]
        }

    # Primary contrasts (Holm-Bonferroni across 4 controls)
    controls = ["C_feedforward", "C_local_perm", "C_no_consequence", "C_detached_cons"]
    contrasts_id_joint = {}
    contrasts_ood_joint = {}
    for i, ctrl in enumerate(controls):
        diffs_id = [results[("W_native", s)]["id"]["joint_acc"] - results[(ctrl, s)]["id"]["joint_acc"] for s in seeds]
        diffs_ood = [results[("W_native", s)]["ood"]["joint_acc"] - results[(ctrl, s)]["ood"]["joint_acc"] for s in seeds]
        contrasts_id_joint[f"W_native_vs_{ctrl}"] = paired_bootstrap_ci(diffs_id, B=2000, boot_seed=20261219 + i)
        contrasts_ood_joint[f"W_native_vs_{ctrl}"] = paired_bootstrap_ci(diffs_ood, B=2000, boot_seed=20261319 + i)
    holm_adjust(contrasts_id_joint, alpha=0.05)
    holm_adjust(contrasts_ood_joint, alpha=0.05)

    # Manipulation checks (W_native)
    w_res = [results[("W_native", s)] for s in seeds]

    # MC1: Zero-bypass
    mc1_act_drop = paired_bootstrap_ci([r["id"]["act_acc"] - r["mc"]["mc1_zero"]["act_acc"] for r in w_res], B=2000, boot_seed=20261401)
    mc1_cons_drop = paired_bootstrap_ci([r["id"]["cons_acc"] - r["mc"]["mc1_zero"]["cons_acc"] for r in w_res], B=2000, boot_seed=20261402)
    mc1_max_std = max(max(r["mc"]["mc1_zero"]["act_logit_max_std"], r["mc"]["mc1_zero"]["cons_logit_max_std"]) for r in w_res)
    mc1_pass = bool(
        mc1_max_std == 0.0
        and mc1_act_drop["ci95"][0] >= 0.45
        and mc1_cons_drop["ci95"][0] >= 0.45
        and all(v >= 0.45 for v in mc1_act_drop["per_seed"])
        and all(v >= 0.45 for v in mc1_cons_drop["per_seed"])
    )

    # MC2: Recurrence engagement at t=3
    mc2_z_drop = paired_bootstrap_ci([r["id"]["post_t3_joint"] - r["mc"]["mc2_zero"]["post_t3_joint"] for r in w_res], B=2000, boot_seed=20261403)
    mc2_s_drop = paired_bootstrap_ci([r["id"]["post_t3_joint"] - r["mc"]["mc2_shuf"]["post_t3_joint"] for r in w_res], B=2000, boot_seed=20261404)
    mc2_pass = bool(
        mc2_z_drop["mean"] >= 0.25 and mc2_z_drop["ci95"][0] > 0.0 and mc2_z_drop["n_pos"] == len(seeds)
        and mc2_s_drop["mean"] >= 0.25 and mc2_s_drop["ci95"][0] > 0.0 and mc2_s_drop["n_pos"] == len(seeds)
    )

    # MC3: Broadcast & multi-specialist binding
    mc3_s2_drop = paired_bootstrap_ci([r["id"]["joint_acc"] - r["mc"]["mc3_mask_s2"]["joint_acc"] for r in w_res], B=2000, boot_seed=20261405)
    mc3_td_drop = paired_bootstrap_ci([r["id"]["joint_acc"] - r["mc"]["mc3_no_td"]["joint_acc"] for r in w_res], B=2000, boot_seed=20261406)
    mc3_pass = bool(
        mc3_s2_drop["mean"] >= 0.20 and mc3_s2_drop["ci95"][0] > 0.0 and mc3_s2_drop["n_pos"] == len(seeds)
        and mc3_td_drop["mean"] >= 0.05 and mc3_td_drop["ci95"][0] > 0.0 and mc3_td_drop["n_pos"] == len(seeds)
    )

    # MC4: Tightened counterfactual suite (no tautology)
    mc4_list = [r["mc"]["mc4"] for r in w_res]
    mc4a_gt = paired_bootstrap_ci([m["mc4a_gt_cf"] for m in mc4_list], B=2000, boot_seed=20261407)
    mc4a_vs_sham = paired_bootstrap_ci([m["mc4a_gt_cf"] - m["sham_gt_cf"] for m in mc4_list], B=2000, boot_seed=20261408)
    mc4b_gt = paired_bootstrap_ci([m["mc4b_gt_cf"] for m in mc4_list], B=2000, boot_seed=20261409)
    mc4b_flip = paired_bootstrap_ci([m["mc4b_flip"] for m in mc4_list], B=2000, boot_seed=20261410)
    mc4b_flip_vs_sham = paired_bootstrap_ci([m["mc4b_flip"] - m["sham_flip"] for m in mc4_list], B=2000, boot_seed=20261411)
    mc4ab_gt = paired_bootstrap_ci([m["mc4ab_gt_cf"] for m in mc4_list], B=2000, boot_seed=20261412)
    sham_gt = paired_bootstrap_ci([m["sham_gt_cf"] for m in mc4_list], B=2000, boot_seed=20261413)
    sham_flip = paired_bootstrap_ci([m["sham_flip"] for m in mc4_list], B=2000, boot_seed=20261414)

    mc4a_pass = bool(
        mc4a_gt["ci95"][0] >= 0.50 and all(v >= 0.50 for v in mc4a_gt["per_seed"])
        and mc4a_vs_sham["ci95"][0] > 0.0 and mc4a_vs_sham["n_pos"] == len(seeds)
    )
    mc4b_pass = bool(
        mc4b_flip_vs_sham["ci95"][0] > 0.0 and mc4b_flip_vs_sham["n_pos"] == len(seeds)
    )
    mc4_pass = bool(mc4a_pass and mc4b_pass)

    mc5_id_pass = all(v["pass"] for v in contrasts_id_joint.values())
    mc5_ood_pass = all(v["pass"] for v in contrasts_ood_joint.values())

    summary = {
        "meta": {
            "timestamp_eet": now_eet(),
            "run_kind": run_kind,
            "smoke": args.smoke,
            "git_head": head,
            "prereg_path": PREREG_PATH,
            "prereg_sha256": sha256_file(PREREG_PATH) if os.path.exists(PREREG_PATH) else None,
            "script_sha256": sha256_file(__file__),
            "seeds": seeds,
            "id_eval_rngs": id_rngs,
            "ood_eval_rngs": ood_rngs,
            "mc2_eval_rngs": mc2_rngs,
            "mc4_eval_rngs": mc4_rngs,
            "steps": steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "n_eval": n_eval,
            "wall_sec": round(wall_sec, 2),
        },
        "parameter_parity": {
            "counts": param_counts,
            "pct_diff_vs_W_native": param_diffs_pct,
        },
        "id_metrics": id_metrics,
        "ood_metrics": ood_metrics,
        "contrasts_id_joint": contrasts_id_joint,
        "contrasts_ood_joint": contrasts_ood_joint,
        "manipulation_checks": {
            "MC1_zero_bypass": {
                "max_logit_std": mc1_max_std,
                "act_drop": mc1_act_drop,
                "cons_drop": mc1_cons_drop,
                "pass": mc1_pass,
            },
            "MC2_recurrence": {
                "zero_post_t3_drop": mc2_z_drop,
                "shuffle_post_t3_drop": mc2_s_drop,
                "pass": mc2_pass,
            },
            "MC3_broadcast_binding": {
                "mask_s2_drop": mc3_s2_drop,
                "zero_td_drop": mc3_td_drop,
                "pass": mc3_pass,
            },
            "MC4_counterfactual": {
                "n_pairs_per_seed": [m["n_pairs"] for m in mc4_list],
                "max_x3_diff": max(m["max_x3_diff"] for m in mc4_list),
                "mc4a_memory_only_gt_cf": mc4a_gt,
                "mc4a_minus_sham_gt_cf": mc4a_vs_sham,
                "mc4a_pass": mc4a_pass,
                "mc4b_td_only_gt_cf": mc4b_gt,
                "mc4b_td_only_flip": mc4b_flip,
                "mc4b_flip_minus_sham": mc4b_flip_vs_sham,
                "mc4b_pass": mc4b_pass,
                "mc4ab_joint_gt_cf": mc4ab_gt,
                "sham_gt_cf": sham_gt,
                "sham_flip": sham_flip,
                "pass": mc4_pass,
            },
            "MC5_control_separation": {
                "id_joint_all_pass": mc5_id_pass,
                "ood_joint_all_pass": mc5_ood_pass,
                "per_contrast_id": {k: v["pass"] for k, v in contrasts_id_joint.items()},
                "per_contrast_ood": {k: v["pass"] for k, v in contrasts_ood_joint.items()},
                "pass": bool(mc5_id_pass and mc5_ood_pass),
            },
        },
    }

    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2)

    log(f"=== VERDICT SUMMARY ({run_kind}, wall={wall_sec:.1f}s) ===")
    log(f"MC1 (zero-bypass):   {'PASS' if mc1_pass else 'FAIL'} (act_drop={mc1_act_drop['mean']:.4f}, cons_drop={mc1_cons_drop['mean']:.4f}, std={mc1_max_std:.1e})")
    log(f"MC2 (recurrence):    {'PASS' if mc2_pass else 'FAIL'} (zero_drop={mc2_z_drop['mean']:.4f}, shuf_drop={mc2_s_drop['mean']:.4f})")
    log(f"MC3 (broadcast/s2):  {'PASS' if mc3_pass else 'FAIL'} (mask_s2_drop={mc3_s2_drop['mean']:.4f}, zero_td_drop={mc3_td_drop['mean']:.4f})")
    log(f"MC4a (mem-only CF):  {'PASS' if mc4a_pass else 'FAIL'} (gt_cf={mc4a_gt['mean']:.4f}, sham={sham_gt['mean']:.4f}, diff={mc4a_vs_sham['mean']:.4f})")
    log(f"MC4b (td-only pert): {'PASS' if mc4b_pass else 'FAIL'} (flip={mc4b_flip['mean']:.4f}, sham_flip={sham_flip['mean']:.4f}, diff={mc4b_flip_vs_sham['mean']:.4f}, td_gt_cf={mc4b_gt['mean']:.4f}, joint_gt_cf={mc4ab_gt['mean']:.4f})")
    log(f"MC5 (ID separation): {'PASS' if mc5_id_pass else 'FAIL'} {summary['manipulation_checks']['MC5_control_separation']['per_contrast_id']}")
    log(f"MC5 (OOD separation):{'PASS' if mc5_ood_pass else 'FAIL'} {summary['manipulation_checks']['MC5_control_separation']['per_contrast_ood']}")
    log(f"DONE -> {sum_path}")
    logf.close()


if __name__ == "__main__":
    main()
