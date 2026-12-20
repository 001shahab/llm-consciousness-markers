#!/usr/bin/env python3
"""
v3.3 Orbit-Disjoint Shared-vs-Private Feedback Study (LG-DMHCC)

Parent Lock: docs/V3_3_ORBIT_DISJOINT_PREREG_DOT.md
  SHA-256: 1f0e2b3849abcc3226f1eea0406c3968742eac1c26adedbc2756025af44a0300
Prospective Amendment 1: docs/V3_3_ORBIT_DISJOINT_PREREG_AMENDMENT_1.md
  SHA-256: 25888f9e987939d8252245faa59fa3ff24e7ecd59daee53df98dbe82b4894ee6

Strictly isolates cross-specialist recurrent feedback (W: shared feedback vs
P: private feedback) on 5 rotating trajectory-disjoint difference-orbit folds,
with matched parameters, matched executed-operation FLOPs, owner-local state
heads and readback, and centralized executive readout in both arms.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results", "v3_3_orbit_disjoint")
PARENT_LOCK_PATH = os.path.join(ROOT, "docs", "V3_3_ORBIT_DISJOINT_PREREG_DOT.md")
PARENT_LOCK_SHA256 = "1f0e2b3849abcc3226f1eea0406c3968742eac1c26adedbc2756025af44a0300"
AMENDMENT_1_PATH = os.path.join(ROOT, "docs", "V3_3_ORBIT_DISJOINT_PREREG_AMENDMENT_1.md")
AMENDMENT_1_SHA256 = "25888f9e987939d8252245faa59fa3ff24e7ecd59daee53df98dbe82b4894ee6"

# ---------------------------------------------------------------------------
# Environment & Vocabulary Constants (exact LG-DMHCC from frozen v3/v3.2)
# ---------------------------------------------------------------------------
K = 6
N_ACT = 5
N_CONS = 4
T_TRAIN = 6
EVAL_HORIZONS = [6, 10]
N_UPDATES = 1800
BATCH_SIZE = 128
LR = 0.003
GRAD_CLIP = 1.0
N_EVAL_EPISODES = 512
EVAL_BATCH_SIZE = 128
N_SEEDS = 10
N_FOLDS = 5
PRIMARY_MARGIN = 0.03

VOCAB_SIZE = 36
TOK_PAD = 0
TOK_BOS = 1
TOK_CUE = 2
TOK_OBS = 3
TOK_DEC = 4
TOK_SEP = 5
TOK_CH_BASE = 6        # 6..11  (CH0..CH5)
TOK_NOISE_CH = 12
TOK_VALID_CH = 13
TOK_S_BASE = 14        # 14..19 (S0..S5)
TOK_RULE_BASE = 20     # 20..21 (RULE_0..RULE_1)
TOK_HAZ_BASE = 22      # 22..24 (HAZ_0..HAZ_2)
TOK_V_BASE = 25        # 25..26 (V0..V1)
TOK_U_BASE = 27        # 27..28 (U0..U1)
TOK_ACT_NONE = 29
TOK_ACT_BASE = 30      # 30..34 (ACT_0..ACT_3, ACT_MIT=34)

# Frozen stream IDs: PCG64/SeedSequence([330330, stream, s, f, T])
SEED_ROOT_TAG = 330330
STREAM_INIT = 0
STREAM_TRAIN_WORLD = 1
STREAM_VAL_WORLD = 2
STREAM_TEST_WORLD = 3
STREAM_TEST_ACT = 4
STREAM_TRAIN_TF = 5
STREAM_VAL_ACT = 6
STREAM_TRAIN_ACT = 7
STREAM_SANDBOX = 99


def now_eet() -> str:
    eet = timezone(timedelta(hours=2))
    return datetime.now(eet).strftime("%Y-%m-%d %H:%M:%S EET")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info() -> dict:
    def _run(cmd):
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {
        "head": _run(["git", "rev-parse", "HEAD"]),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "status_short": _run(["git", "status", "--short"]),
    }


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device):
    if device.type == "mps":
        torch.mps.synchronize()


def device_mem_mb(device: torch.device) -> float:
    if device.type == "mps":
        return float(torch.mps.current_allocated_memory()) / (1024.0 ** 2)
    return 0.0


def check_mps_memory_guard(device: torch.device, max_gb: float = 20.0) -> float:
    if device.type == "mps":
        alloc_gb = torch.mps.current_allocated_memory() / (1024.0 ** 3)
        if alloc_gb > max_gb:
            raise RuntimeError(f"MPS memory guard tripped: {alloc_gb:.2f} GB > {max_gb:.2f} GB")
        return alloc_gb
    return 0.0


def make_rng(stream: int, s: int, f: int, T: int):
    key = [SEED_ROOT_TAG, int(stream), int(s), int(f), int(T)]
    ss = np.random.SeedSequence(key)
    rng = np.random.Generator(np.random.PCG64(ss))
    derived_u32 = int(ss.generate_state(1, dtype=np.uint32)[0])
    return rng, {"key": key, "derived_u32": derived_u32}


def set_torch_seed(seed_u32: int):
    torch.manual_seed(seed_u32)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed_u32)


# ---------------------------------------------------------------------------
# Orbit-Disjoint 5-Fold Split & Exhaustive Reachability Proof
# ---------------------------------------------------------------------------
ORBITS = {d: [(i, (i + d) % K) for i in range(K)] for d in range(1, K)}


def get_fold_split(f: int) -> dict:
    assert 1 <= f <= 5
    test_d = f
    val_d = 1 + (f % 5)
    train_ds = [d for d in range(1, 6) if d not in (test_d, val_d)]
    train_pairs = [p for d in train_ds for p in ORBITS[d]]
    val_pairs = list(ORBITS[val_d])
    test_pairs = list(ORBITS[test_d])
    return {
        "fold": f,
        "train_offsets": train_ds,
        "val_offsets": [val_d],
        "test_offsets": [test_d],
        "train_pairs": train_pairs,
        "val_pairs": val_pairs,
        "test_pairs": test_pairs,
    }


def verify_orbit_reachability_proof() -> dict:
    # 1. Verify orbit structure
    for d in range(1, K):
        pairs = ORBITS[d]
        assert len(pairs) == K
        s1_set = [p[0] for p in pairs]
        s2_set = [p[1] for p in pairs]
        assert sorted(s1_set) == list(range(K))
        assert sorted(s2_set) == list(range(K))
        for i, j in pairs:
            assert i != j and (j - i) % K == d

    # 2. Exhaustive transition enumeration on full 6x6 pair space x 5 actions
    transitions_checked = 0
    invariance_violations = 0
    adj = {}
    for i in range(K):
        for j in range(K):
            d0 = (j - i) % K
            adj[(i, j)] = set()
            for a in range(N_ACT):
                transitions_checked += 1
                if a == 4:
                    ni, nj = (i + 1) % K, (j + 1) % K
                else:
                    ni, nj = i, j
                if (nj - ni) % K != d0:
                    invariance_violations += 1
                adj[(i, j)].add((ni, nj))
    assert invariance_violations == 0

    def reachable(seed_pairs):
        vis = set(seed_pairs)
        stack = list(seed_pairs)
        while stack:
            cur = stack.pop()
            for nxt in adj[cur]:
                if nxt not in vis:
                    vis.add(nxt)
                    stack.append(nxt)
        return vis

    # 3. Verify reachability disjointness for all 5 rotating folds
    fold_proofs = {}
    for f in range(1, 6):
        sp = get_fold_split(f)
        r_tr = reachable(sp["train_pairs"])
        r_va = reachable(sp["val_pairs"])
        r_te = reachable(sp["test_pairs"])
        assert len(r_tr) == 18 and len(r_va) == 6 and len(r_te) == 6
        assert len(r_tr & r_va) == 0
        assert len(r_tr & r_te) == 0
        assert len(r_va & r_te) == 0
        assert r_tr == set(sp["train_pairs"])
        assert r_va == set(sp["val_pairs"])
        assert r_te == set(sp["test_pairs"])
        fold_proofs[f] = {
            "train_offsets": sp["train_offsets"],
            "val_offsets": sp["val_offsets"],
            "test_offsets": sp["test_offsets"],
            "reachable_sizes": {"train": len(r_tr), "val": len(r_va), "test": len(r_te)},
            "pairwise_intersections": {
                "train_val": len(r_tr & r_va),
                "train_test": len(r_tr & r_te),
                "val_test": len(r_va & r_te),
            },
        }

    return {
        "passed": True,
        "transitions_checked": transitions_checked,
        "invariance_violations": invariance_violations,
        "fold_proofs": fold_proofs,
    }


# ---------------------------------------------------------------------------
# LG-DMHCC Simulator Batch & Common Prescribed-Action History Generator
# ---------------------------------------------------------------------------
class LGDMHCCBatch:
    def __init__(self, batch_size: int, T: int, pairs: list, rng: np.random.Generator, device: torch.device):
        self.B = batch_size
        self.T = T
        self.device = device
        pair_idx = rng.integers(0, len(pairs), size=batch_size)
        pairs_arr = np.array(pairs, dtype=np.int64)
        self.s1_init = torch.from_numpy(pairs_arr[pair_idx, 0]).to(device)
        self.s2_init = torch.from_numpy(pairs_arr[pair_idx, 1]).to(device)
        self.cue_k = torch.from_numpy(rng.integers(0, K, size=batch_size, dtype=np.int64)).to(device)
        self.rule = torch.from_numpy(rng.integers(0, 2, size=batch_size, dtype=np.int64)).to(device)
        self.h0 = torch.from_numpy(
            rng.choice([0, 1, 2], size=batch_size, p=[0.4, 0.4, 0.2]).astype(np.int64)
        ).to(device)

        # Distractor cue slots remain independent random pairs (documented explicitly per lock)
        self.dist_s1 = torch.from_numpy(rng.integers(0, K, size=(batch_size, K), dtype=np.int64)).to(device)
        self.dist_s2 = torch.from_numpy(rng.integers(0, K, size=(batch_size, K), dtype=np.int64)).to(device)
        self.dist_r = torch.from_numpy(rng.integers(0, 2, size=(batch_size, K), dtype=np.int64)).to(device)
        self.dist_h0 = torch.from_numpy(rng.integers(0, 3, size=(batch_size, K), dtype=np.int64)).to(device)

        self.v = torch.from_numpy(rng.integers(0, 2, size=(batch_size, T, K), dtype=np.int64)).to(device)
        self.u = torch.from_numpy(rng.integers(0, 2, size=(batch_size, T, K), dtype=np.int64)).to(device)

    def make_cue_tokens(self):
        B = self.B
        dev = self.device
        s1_all = self.dist_s1.clone()
        s2_all = self.dist_s2.clone()
        r_all = self.dist_r.clone()
        h0_all = self.dist_h0.clone()
        valid = torch.full((B, K), TOK_NOISE_CH, dtype=torch.long, device=dev)

        b_idx = torch.arange(B, device=dev)
        valid[b_idx, self.cue_k] = TOK_VALID_CH
        s1_all[b_idx, self.cue_k] = self.s1_init
        s2_all[b_idx, self.cue_k] = self.s2_init
        r_all[b_idx, self.cue_k] = self.rule
        h0_all[b_idx, self.cue_k] = self.h0

        ch_ids = torch.arange(K, device=dev).unsqueeze(0).expand(B, K) + TOK_CH_BASE
        cue_tok = torch.full((B, K), TOK_CUE, dtype=torch.long, device=dev)

        ch_body = torch.stack([
            ch_ids,
            valid,
            s1_all + TOK_S_BASE,
            s2_all + TOK_S_BASE,
            r_all + TOK_RULE_BASE,
            h0_all + TOK_HAZ_BASE,
        ], dim=-1)  # [B, K, 6]

        ch_toks = torch.cat([cue_tok.unsqueeze(-1), ch_body], dim=-1)  # [B, K, 7]
        return ch_toks

    def make_step_tokens(self, t: int, prev_act: torch.Tensor = None):
        B = self.B
        dev = self.device
        v_t = self.v[:, t, :]
        u_t = self.u[:, t, :]
        if prev_act is None:
            pa_tok = torch.full((B,), TOK_ACT_NONE, dtype=torch.long, device=dev)
        else:
            pa_tok = prev_act + TOK_ACT_BASE

        ch_ids = torch.arange(K, device=dev).unsqueeze(0).expand(B, K) + TOK_CH_BASE
        obs_k = torch.full((B, K), TOK_OBS, dtype=torch.long, device=dev)
        pa_k = pa_tok.unsqueeze(1).expand(B, K)

        ch_body = torch.stack([
            ch_ids,
            v_t + TOK_V_BASE,
            u_t + TOK_U_BASE,
        ], dim=-1)  # [B, K, 3]

        ch_toks = torch.cat([obs_k.unsqueeze(-1), pa_k.unsqueeze(-1), ch_body], dim=-1)  # [B, K, 5]
        return ch_toks, pa_tok

    def compute_targets(self, t: int, s1: torch.Tensor, s2: torch.Tensor, h: torch.Tensor):
        b_idx = torch.arange(self.B, device=self.device)
        v_t = self.v[:, t, :]
        u_t = self.u[:, t, :]
        v1 = v_t[b_idx, s1]
        v2 = v_t[b_idx, s2]
        u1 = u_t[b_idx, s1]
        u2 = u_t[b_idx, s2]
        u_star = u1 ^ u2
        d_r0 = ((u_star == 1) & (h >= 1)).long()
        d_r1 = ((u_star == 1) | (h == 2)).long()
        d_star = torch.where(self.rule == 0, d_r0, d_r1)
        a_nom = 2 * v1 + v2
        a_star = torch.where(d_star == 1, torch.full_like(a_nom, 4), a_nom)
        c_star = 2 * d_star + u_star
        return a_star, c_star, a_nom, u_star, d_star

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


def assert_orbit_membership(s1: torch.Tensor, s2: torch.Tensor, allowed_offsets: list):
    diffs = ((s2 - s1) % K).detach().cpu().numpy()
    allowed_set = set(allowed_offsets)
    if not all(int(d) in allowed_set for d in np.unique(diffs)):
        raise AssertionError(f"Orbit membership violation! Observed offsets {np.unique(diffs)}, allowed {allowed_offsets}")


def count_active_pairs(s1: torch.Tensor, s2: torch.Tensor) -> dict:
    s1_np = s1.detach().cpu().numpy()
    s2_np = s2.detach().cpu().numpy()
    counts = {}
    for a, b in zip(s1_np, s2_np):
        key = f"({int(a)},{int(b)})"
        counts[key] = counts.get(key, 0) + 1
    return counts


def merge_pair_counts(dst: dict, src: dict):
    for t_key, pmap in src.items():
        if t_key not in dst:
            dst[t_key] = {}
        for p, cnt in pmap.items():
            dst[t_key][p] = dst[t_key].get(p, 0) + cnt


def precompute_common_history(batch: LGDMHCCBatch, act_rng: np.random.Generator,
                              allowed_offsets: list, record_visitation: bool = False) -> dict:
    """
    Generates common prescribed-action history:
      at each step t=1..T-1, independent draw per episode:
        with prob 0.75: exec_act = a_star
        else: exec_act ~ Uniform({0, 1, 2, 3, 4})
    Asserts orbit membership at EVERY step t=0..T-1.
    """
    B, T, dev = batch.B, batch.T, batch.device
    s1 = batch.s1_init.clone()
    s2 = batch.s2_init.clone()
    h = batch.h0.clone()
    rule = batch.rule

    assert_orbit_membership(s1, s2, allowed_offsets)
    visitation = {0: count_active_pairs(s1, s2)} if record_visitation else {}

    ch_cue = batch.make_cue_tokens()
    ch_steps = []
    pa_steps = []
    a_stars = []
    c_stars = []
    exec_acts = []
    state_targets = [(s1.clone(), s2.clone(), rule.clone(), h.clone())]  # t=0

    prev_act = None
    for t in range(1, T):
        ch_t, pa_tok = batch.make_step_tokens(t, prev_act)
        a_star, c_star, a_nom, u_star, _ = batch.compute_targets(t, s1, s2, h)

        # Prescribed action draw from frozen action stream
        use_opt = torch.from_numpy(act_rng.random(B) < 0.75).to(dev)
        rand_act = torch.from_numpy(act_rng.integers(0, N_ACT, size=B, dtype=np.int64)).to(dev)
        exec_act = torch.where(use_opt, a_star, rand_act)

        ch_steps.append(ch_t)
        pa_steps.append(pa_tok)
        a_stars.append(a_star)
        c_stars.append(c_star)
        exec_acts.append(exec_act)

        s1, s2, h = batch.step_state(exec_act, s1, s2, h, a_nom, u_star)
        assert_orbit_membership(s1, s2, allowed_offsets)
        if record_visitation:
            visitation[t] = count_active_pairs(s1, s2)
        if t < T - 1:
            state_targets.append((s1.clone(), s2.clone(), rule.clone(), h.clone()))
        prev_act = exec_act

    return {
        "ch_cue": ch_cue,
        "ch_steps": ch_steps,          # len T-1 (for t=1..T-1)
        "pa_steps": pa_steps,          # len T-1
        "a_stars": a_stars,            # len T-1
        "c_stars": c_stars,            # len T-1
        "exec_acts": exec_acts,        # len T-1
        "state_targets": state_targets,  # len T-1 (for t=0..T-2)
        "visitation": visitation,
    }


# ---------------------------------------------------------------------------
# Exact Observation-Only Reference Parser (Zero Hidden State Access)
# ---------------------------------------------------------------------------
def run_exact_obs_only_reference(ch_cue: torch.Tensor, ch_steps: list):
    """
    Reconstructs (s1, s2, rule, h) and predicts (a_hat, c_hat) purely from
    observed tokens (ch_cue, ch_steps). Zero access to simulator internals.
    """
    B = ch_cue.size(0)
    dev = ch_cue.device
    b_idx = torch.arange(B, device=dev)

    # Parse valid cue channel from ch_cue [B, K, 7]:
    # [TOK_CUE, CH_k, VALID/NOISE, S1, S2, R, H]
    is_valid = (ch_cue[:, :, 2] == TOK_VALID_CH)
    assert torch.all(is_valid.sum(dim=1) == 1), "Cue must have exactly 1 valid channel"
    valid_k = is_valid.long().argmax(dim=1)

    s1 = ch_cue[b_idx, valid_k, 3] - TOK_S_BASE
    s2 = ch_cue[b_idx, valid_k, 4] - TOK_S_BASE
    rule = ch_cue[b_idx, valid_k, 5] - TOK_RULE_BASE
    h = ch_cue[b_idx, valid_k, 6] - TOK_HAZ_BASE

    pred_acts = []
    pred_cons = []
    a_nom_prev = None
    u_star_prev = None

    for step_idx, ch_t in enumerate(ch_steps):
        # ch_t [B, K, 5]: [TOK_OBS, PREV_ACT, CH_k, V_k, U_k]
        if step_idx > 0:
            prev_act = ch_t[:, 0, 1] - TOK_ACT_BASE
            is_mit = (prev_act == 4)
            h_mit = torch.clamp(h - 1, min=0)
            inc_hazard = (u_star_prev == 1) | (prev_act != a_nom_prev)
            h_non = torch.where(inc_hazard, torch.clamp(h + 1, max=2), h)
            h = torch.where(is_mit, h_mit, h_non)
            s1 = torch.where(is_mit, (s1 + 1) % K, s1)
            s2 = torch.where(is_mit, (s2 + 1) % K, s2)

        v_t = ch_t[:, :, 3] - TOK_V_BASE
        u_t = ch_t[:, :, 4] - TOK_U_BASE
        v1 = v_t[b_idx, s1]
        v2 = v_t[b_idx, s2]
        u1 = u_t[b_idx, s1]
        u2 = u_t[b_idx, s2]

        u_star = u1 ^ u2
        d_r0 = ((u_star == 1) & (h >= 1)).long()
        d_r1 = ((u_star == 1) | (h == 2)).long()
        d_star = torch.where(rule == 0, d_r0, d_r1)
        a_nom = 2 * v1 + v2
        a_hat = torch.where(d_star == 1, torch.full_like(a_nom, 4), a_nom)
        c_hat = 2 * d_star + u_star

        pred_acts.append(a_hat)
        pred_cons.append(c_hat)
        a_nom_prev = a_nom
        u_star_prev = u_star

    return pred_acts, pred_cons


# ---------------------------------------------------------------------------
# Transformer & Explicit-Linear GRU Building Blocks
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


def build_rope_cache(max_len: int, head_dim: int, device: torch.device, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    L = x.size(2)
    c = cos[:L].unsqueeze(0).unsqueeze(0)
    s = sin[:L].unsqueeze(0).unsqueeze(0)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class RoPETransformerBlock(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4, d_ff: int = 157, causal: bool = True):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.causal = causal

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm2 = RMSNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), cos, sin)
        k = apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        attn = attn.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.out_proj(attn)
        x = x + self.ff2(F.gelu(self.ff1(self.norm2(x))))
        return x


class LinearGRUCell(nn.Module):
    """
    Mathematically identical to nn.GRUCell, implemented with explicit nn.Linear
    gate projections so PyTorch FlopCounterMode traces 100% of forward and
    backward matrix operations natively.
    """
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.x2h = nn.Linear(input_size, 3 * hidden_size)
        self.h2h = nn.Linear(hidden_size, 3 * hidden_size)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        gi = self.x2h(x)
        gh = self.h2h(h)
        i_r, i_z, i_n = gi.chunk(3, dim=-1)
        h_r, h_z, h_n = gh.chunk(3, dim=-1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        return (1.0 - z) * n + z * h


# ---------------------------------------------------------------------------
# Unified Shared (W) vs Private (P) Feedback Architecture (Amendment 1)
# ---------------------------------------------------------------------------
class FeedbackControlledWorkspaceTransformer(nn.Module):
    """
    Two instances of one graph differing ONLY in whether each recipient's
    top-down feedback projection receives:
      - feedback_mode == "shared" (W):  b_td_net([r_s1, r_s2, r_ctx])
      - feedback_mode == "private" (P): b_td_net([r_m,  r_m,  r_m])

    Both arms have:
      - Unconditioned 2-layer causal RoPE specialist encoder (runs once/step)
      - Per-recipient FiLM conditioning on h_spec via film_proj(b_td_m)
      - Isolated per-recipient slot attention and LinearGRUCell(2*d_reg, d_reg)
      - Strictly owner-local state heads and owner-local readback injection
      - Centralized executive decoder reading w = [r_s1, r_s2, r_ctx] (no feedback)
    """
    def __init__(self, feedback_mode: str, d_model: int = 64, n_layers: int = 2,
                 n_heads: int = 4, d_ff: int = 157, d_reg: int = 32, d_b: int = 64):
        super().__init__()
        assert feedback_mode in ("shared", "private")
        self.feedback_mode = feedback_mode
        self.d_model = d_model
        self.head_dim = d_model // n_heads
        self.d_reg = d_reg
        self.d_w = 3 * d_reg
        self.d_b = d_b

        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.enc_blocks = nn.ModuleList([
            RoPETransformerBlock(d_model, n_heads, d_ff, causal=True) for _ in range(n_layers)
        ])
        self.enc_norm = RMSNorm(d_model)

        self.w0 = nn.Parameter(torch.zeros(1, self.d_w))

        # Top-down feedback projection & FiLM (applied per recipient to h_spec)
        self.b_td_net = nn.Sequential(
            nn.Linear(self.d_w, d_b),
            nn.GELU(),
            nn.Linear(d_b, d_b),
        )
        self.film_proj = nn.Linear(d_b, 2 * d_model)

        # Per-recipient slot attention
        self.q_s1 = nn.Linear(d_reg, d_reg)
        self.k_s1 = nn.Linear(d_model, d_reg)
        self.v_s1 = nn.Linear(d_model, d_reg)

        self.q_s2 = nn.Linear(d_reg, d_reg)
        self.k_s2 = nn.Linear(d_model, d_reg)
        self.v_s2 = nn.Linear(d_model, d_reg)

        self.q_ctx = nn.Linear(d_reg, d_reg)
        self.k_ctx = nn.Linear(d_model, d_reg)
        self.v_ctx = nn.Linear(d_model, d_reg)

        self.pa_proj = nn.Linear(d_model, d_reg)

        # Isolated recurrent registers (all 2*d_reg -> d_reg, Amendment 1 §2 & §5)
        self.gru_s1 = LinearGRUCell(2 * d_reg, d_reg)
        self.gru_s2 = LinearGRUCell(2 * d_reg, d_reg)
        self.gru_ctx = LinearGRUCell(2 * d_reg, d_reg)

        # Strictly owner-local state heads (Amendment 1 §3)
        self.state_head_s1 = nn.Linear(d_reg + d_model, K)
        self.state_head_s2 = nn.Linear(d_reg + d_model, K)
        self.state_head_ctx = nn.Linear(d_reg + d_model, 2 + 3)

        # Strictly owner-local readback injectors (Amendment 1 §3)
        self.inj_s1 = nn.Linear(d_model, d_reg)
        self.inj_s2 = nn.Linear(d_model, d_reg)
        self.inj_ctx = nn.Linear(d_model, d_reg)

        # Centralized executive decoder (identical in both W and P; no feedback into registers)
        self.b_exec = nn.Sequential(
            nn.Linear(self.d_w, self.d_w),
            nn.LayerNorm(self.d_w),
            nn.GELU(),
        )
        self.cons_head = nn.Linear(self.d_w, N_CONS)
        self.cons_embed = nn.Sequential(nn.Linear(N_CONS, 16), nn.GELU())
        self.cons_gate = nn.Sequential(nn.Linear(self.d_w, 16), nn.Sigmoid())
        self.act_head = nn.Linear(self.d_w + 16, N_ACT)

        self.register_buffer("_rope_cos", torch.empty(0), persistent=False)
        self.register_buffer("_rope_sin", torch.empty(0), persistent=False)

    def _get_rope(self, L: int, device: torch.device):
        if self._rope_cos.numel() == 0 or self._rope_cos.size(0) < L or self._rope_cos.device != device:
            cos, sin = build_rope_cache(max(64, L), self.head_dim, device)
            self._rope_cos = cos
            self._rope_sin = sin
        return self._rope_cos, self._rope_sin

    def init_state(self, B: int, device: torch.device):
        w = self.w0.expand(B, self.d_w).clone()
        z = torch.zeros(B, self.d_b, dtype=w.dtype, device=device)
        return w, (z, z.clone(), z.clone())

    def compute_b_td(self, w: torch.Tensor):
        r_s1, r_s2, r_ctx = w.split(self.d_reg, dim=-1)
        if self.feedback_mode == "shared":
            b_s1 = self.b_td_net(w)
            b_s2 = self.b_td_net(w)
            b_ctx = self.b_td_net(w)
        else:
            b_s1 = self.b_td_net(torch.cat([r_s1, r_s1, r_s1], dim=-1))
            b_s2 = self.b_td_net(torch.cat([r_s2, r_s2, r_s2], dim=-1))
            b_ctx = self.b_td_net(torch.cat([r_ctx, r_ctx, r_ctx], dim=-1))
        return (b_s1, b_s2, b_ctx)

    def encode_specialists(self, ch_toks: torch.Tensor) -> torch.Tensor:
        B, K_ch, L_ch = ch_toks.shape
        x = self.tok_emb(ch_toks)  # [B, K, L_ch, D]
        x = x.reshape(B * K_ch, L_ch, self.d_model)
        cos, sin = self._get_rope(L_ch, x.device)
        for blk in self.enc_blocks:
            x = blk(x, cos, sin)
        x = self.enc_norm(x).view(B, K_ch, L_ch, self.d_model)
        return x[:, :, -1, :]  # [B, K, D]

    def _apply_film(self, h_spec: torch.Tensor, b_td_m: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film_proj(b_td_m).chunk(2, dim=-1)
        return h_spec * (1.0 + 0.5 * torch.tanh(gamma).unsqueeze(1)) + beta.unsqueeze(1)

    def _slot_attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        scores = torch.einsum("bd,bkd->bk", q, k) / math.sqrt(self.d_reg)
        attn = F.softmax(scores, dim=-1)
        return torch.einsum("bk,bkd->bd", attn, v)

    def decode_from_w(self, w: torch.Tensor):
        b_ex = self.b_exec(w)
        cons_logits = self.cons_head(b_ex)
        e_c = self.cons_gate(b_ex) * self.cons_embed(F.softmax(cons_logits, dim=-1))
        act_logits = self.act_head(torch.cat([b_ex, e_c], dim=-1))
        return act_logits, cons_logits

    def step(self, ch_toks: torch.Tensor, pa_tok: torch.Tensor, state, b_td_override=None):
        w_prev, b_td_prev = state
        if b_td_override is not None:
            b_td_prev = b_td_override
        b_s1, b_s2, b_ctx = b_td_prev

        h_spec = self.encode_specialists(ch_toks)  # [B, K, D], unconditioned
        r_s1, r_s2, r_ctx = w_prev.split(self.d_reg, dim=-1)

        h_s1 = self._apply_film(h_spec, b_s1)
        h_s2 = self._apply_film(h_spec, b_s2)
        h_ctx = self._apply_film(h_spec, b_ctx)

        att_s1 = self._slot_attend(self.q_s1(r_s1), self.k_s1(h_s1), self.v_s1(h_s1))
        att_s2 = self._slot_attend(self.q_s2(r_s2), self.k_s2(h_s2), self.v_s2(h_s2))
        att_ctx = self._slot_attend(self.q_ctx(r_ctx), self.k_ctx(h_ctx), self.v_ctx(h_ctx))

        if pa_tok is None:
            pa_emb = torch.zeros(w_prev.size(0), self.d_reg, dtype=w_prev.dtype, device=w_prev.device)
        else:
            pa_emb = self.pa_proj(self.tok_emb(pa_tok))

        r_s1_n = self.gru_s1(torch.cat([att_s1, pa_emb], dim=-1), r_s1)
        r_s2_n = self.gru_s2(torch.cat([att_s2, pa_emb], dim=-1), r_s2)
        r_ctx_n = self.gru_ctx(torch.cat([att_ctx, pa_emb], dim=-1), r_ctx)

        w_next = torch.cat([r_s1_n, r_s2_n, r_ctx_n], dim=-1)
        act_logits, cons_logits = self.decode_from_w(w_next)
        b_td_next = self.compute_b_td(w_next)
        return act_logits, cons_logits, (w_next, b_td_next)

    def predict_state_owner_local(self, w: torch.Tensor, exec_act: torch.Tensor = None) -> torch.Tensor:
        r_s1, r_s2, r_ctx = w.split(self.d_reg, dim=-1)
        if exec_act is None:
            act_emb = torch.zeros(w.size(0), self.d_model, dtype=w.dtype, device=w.device)
        else:
            act_emb = self.tok_emb(exec_act + TOK_ACT_BASE)
        log_s1 = self.state_head_s1(torch.cat([r_s1, act_emb], dim=-1))
        log_s2 = self.state_head_s2(torch.cat([r_s2, act_emb], dim=-1))
        log_ctx = self.state_head_ctx(torch.cat([r_ctx, act_emb], dim=-1))
        return torch.cat([log_s1, log_s2, log_ctx], dim=-1)  # [B, 17]

    @staticmethod
    def state_logits_to_tokens(state_logits: torch.Tensor):
        s1_hat = state_logits[:, 0:6].argmax(dim=-1)
        s2_hat = state_logits[:, 6:12].argmax(dim=-1)
        r_hat = state_logits[:, 12:14].argmax(dim=-1)
        h_hat = state_logits[:, 14:17].argmax(dim=-1)
        return (
            s1_hat + TOK_S_BASE,
            s2_hat + TOK_S_BASE,
            r_hat + TOK_RULE_BASE,
            h_hat + TOK_HAZ_BASE,
        )

    def inject_state_tokens(self, w: torch.Tensor, s1_tok: torch.Tensor, s2_tok: torch.Tensor,
                            r_tok: torch.Tensor, h_tok: torch.Tensor):
        r_s1, r_s2, r_ctx = w.split(self.d_reg, dim=-1)
        d_s1 = self.inj_s1(self.tok_emb(s1_tok))
        d_s2 = self.inj_s2(self.tok_emb(s2_tok))
        d_ctx = self.inj_ctx(0.5 * (self.tok_emb(r_tok) + self.tok_emb(h_tok)))
        w_post = torch.cat([
            torch.tanh(r_s1 + d_s1),
            torch.tanh(r_s2 + d_s2),
            torch.tanh(r_ctx + d_ctx),
        ], dim=-1)
        b_td_post = self.compute_b_td(w_post)
        return w_post, b_td_post


def state_ce_loss(state_logits_all: torch.Tensor, s1_t: torch.Tensor, s2_t: torch.Tensor,
                  r_t: torch.Tensor, h_t: torch.Tensor) -> torch.Tensor:
    return 0.25 * (
        F.cross_entropy(state_logits_all[:, :, 0:6].reshape(-1, K), s1_t.reshape(-1))
        + F.cross_entropy(state_logits_all[:, :, 6:12].reshape(-1, K), s2_t.reshape(-1))
        + F.cross_entropy(state_logits_all[:, :, 12:14].reshape(-1, 2), r_t.reshape(-1))
        + F.cross_entropy(state_logits_all[:, :, 14:17].reshape(-1, 3), h_t.reshape(-1))
    )


def run_common_history_batch(model: FeedbackControlledWorkspaceTransformer, hist: dict, *,
                             tf_masks: torch.Tensor = None,
                             eval_mode: bool = False,
                             capture_step_t: int = -1):
    """
    Runs model over a precomputed common prescribed-action history.
    - During training: tf_masks [T-1, B] bool selects ground-truth vs predicted state tokens.
    - During evaluation: tf_masks is None -> predicted-only readback, zero oracle access.
    """
    ch_cue = hist["ch_cue"]
    ch_steps = hist["ch_steps"]
    pa_steps = hist["pa_steps"]
    a_stars = hist["a_stars"]
    c_stars = hist["c_stars"]
    exec_acts = hist["exec_acts"]
    state_targets = hist["state_targets"]

    B = ch_cue.size(0)
    T = len(ch_steps) + 1
    dev = ch_cue.device

    state = model.init_state(B, dev)
    _, _, state = model.step(ch_cue, None, state)

    # t=0 owner-local state prediction & readback
    w0, _ = state
    st_log0 = model.predict_state_owner_local(w0, exec_act=None)
    state_logits_list = [st_log0]

    p_s1, p_s2, p_r, p_h = model.state_logits_to_tokens(st_log0.detach())
    if (not eval_mode) and (tf_masks is not None):
        s1_gt, s2_gt, r_gt, h_gt = state_targets[0]
        m0 = tf_masks[0]
        s1_tok = torch.where(m0, s1_gt + TOK_S_BASE, p_s1)
        s2_tok = torch.where(m0, s2_gt + TOK_S_BASE, p_s2)
        r_tok = torch.where(m0, r_gt + TOK_RULE_BASE, p_r)
        h_tok = torch.where(m0, h_gt + TOK_HAZ_BASE, p_h)
    else:
        s1_tok, s2_tok, r_tok, h_tok = p_s1, p_s2, p_r, p_h
    state = model.inject_state_tokens(w0, s1_tok, s2_tok, r_tok, h_tok)

    total_act_loss = 0.0
    total_cons_loss = 0.0
    act_ok_list, cons_ok_list, joint_ok_list = [], [], []
    act_logits_list, cons_logits_list = [], []
    captured = None

    for idx in range(T - 1):
        t = idx + 1
        ch_t = ch_steps[idx]
        pa_tok = pa_steps[idx]
        a_star = a_stars[idx]
        c_star = c_stars[idx]
        exec_act = exec_acts[idx]

        if capture_step_t == t:
            captured = {
                "w_prev": state[0].detach().clone(),
                "b_td_prev": tuple(x.detach().clone() for x in state[1]),
                "ch_t": ch_t.detach().clone(),
                "pa_tok": pa_tok.detach().clone(),
                "a_star": a_star.detach().clone(),
                "c_star": c_star.detach().clone(),
            }

        act_logits, cons_logits, state = model.step(ch_t, pa_tok, state)

        if capture_step_t == t:
            captured["pred_a"] = act_logits.argmax(dim=-1).detach().clone()
            captured["pred_c"] = cons_logits.argmax(dim=-1).detach().clone()

        if not eval_mode:
            total_act_loss = total_act_loss + F.cross_entropy(act_logits, a_star)
            total_cons_loss = total_cons_loss + F.cross_entropy(cons_logits, c_star)
        else:
            act_logits_list.append(act_logits.detach())
            cons_logits_list.append(cons_logits.detach())

        pred_a = act_logits.argmax(dim=-1)
        pred_c = cons_logits.argmax(dim=-1)
        a_ok = (pred_a == a_star).float()
        c_ok = (pred_c == c_star).float()
        act_ok_list.append(a_ok)
        cons_ok_list.append(c_ok)
        joint_ok_list.append(a_ok * c_ok)

        if t < T - 1:
            w_t, _ = state
            st_log_t = model.predict_state_owner_local(w_t, exec_act=exec_act)
            state_logits_list.append(st_log_t)
            p_s1, p_s2, p_r, p_h = model.state_logits_to_tokens(st_log_t.detach())
            if (not eval_mode) and (tf_masks is not None):
                s1_gt, s2_gt, r_gt, h_gt = state_targets[t]
                mt = tf_masks[t]
                s1_tok = torch.where(mt, s1_gt + TOK_S_BASE, p_s1)
                s2_tok = torch.where(mt, s2_gt + TOK_S_BASE, p_s2)
                r_tok = torch.where(mt, r_gt + TOK_RULE_BASE, p_r)
                h_tok = torch.where(mt, h_gt + TOK_HAZ_BASE, p_h)
            else:
                s1_tok, s2_tok, r_tok, h_tok = p_s1, p_s2, p_r, p_h
            state = model.inject_state_tokens(w_t, s1_tok, s2_tok, r_tok, h_tok)

    state_logits_all = torch.stack(state_logits_list, dim=1)  # [B, T-1, 17]
    s1_t_mat = torch.stack([x[0] for x in state_targets], dim=1)
    s2_t_mat = torch.stack([x[1] for x in state_targets], dim=1)
    r_t_mat = torch.stack([x[2] for x in state_targets], dim=1)
    h_t_mat = torch.stack([x[3] for x in state_targets], dim=1)

    if not eval_mode:
        n_steps = T - 1
        mean_act_ce = total_act_loss / n_steps
        mean_cons_ce = total_cons_loss / n_steps
        mean_st_ce = state_ce_loss(state_logits_all, s1_t_mat, s2_t_mat, r_t_mat, h_t_mat)
        # Unweighted sum of mean action CE, consequence CE, and mean of 4 auxiliary state CEs
        loss = mean_act_ce + mean_cons_ce + mean_st_ce
        return loss, {
            "act_ce": float(mean_act_ce.item()),
            "cons_ce": float(mean_cons_ce.item()),
            "state_ce": float(mean_st_ce.item()),
            "joint_acc": float(torch.stack(joint_ok_list, dim=1).mean().item()),
        }

    act_mat = torch.stack(act_ok_list, dim=1)     # [B, T-1]
    cons_mat = torch.stack(cons_ok_list, dim=1)   # [B, T-1]
    joint_mat = torch.stack(joint_ok_list, dim=1) # [B, T-1]
    state_exact = (
        (state_logits_all[:, :, 0:6].argmax(-1) == s1_t_mat)
        & (state_logits_all[:, :, 6:12].argmax(-1) == s2_t_mat)
        & (state_logits_all[:, :, 12:14].argmax(-1) == r_t_mat)
        & (state_logits_all[:, :, 14:17].argmax(-1) == h_t_mat)
    ).float()
    return {
        "act_mat": act_mat,
        "cons_mat": cons_mat,
        "joint_mat": joint_mat,
        "state_exact_mat": state_exact,
        "act_logits": torch.stack(act_logits_list, dim=1),   # [B, T-1, 5]
        "cons_logits": torch.stack(cons_logits_list, dim=1), # [B, T-1, 4]
        "captured": captured,
    }


@torch.no_grad()
def run_autonomous_rollout_batch(model: FeedbackControlledWorkspaceTransformer, batch: LGDMHCCBatch,
                                 allowed_offsets: list) -> dict:
    """
    Secondary autonomous rollout: same exogenous draws, arm's own predicted actions
    drive simulator transitions, predicted-only state readback (no oracle).
    """
    B, T, dev = batch.B, batch.T, batch.device
    s1 = batch.s1_init.clone()
    s2 = batch.s2_init.clone()
    h = batch.h0.clone()
    assert_orbit_membership(s1, s2, allowed_offsets)
    visitation = {0: count_active_pairs(s1, s2)}

    ch_cue = batch.make_cue_tokens()
    state = model.init_state(B, dev)
    _, _, state = model.step(ch_cue, None, state)
    w0, _ = state
    st_log0 = model.predict_state_owner_local(w0, exec_act=None)
    s1_tok, s2_tok, r_tok, h_tok = model.state_logits_to_tokens(st_log0)
    state = model.inject_state_tokens(w0, s1_tok, s2_tok, r_tok, h_tok)

    prev_act = None
    act_ok_list, cons_ok_list, joint_ok_list = [], [], []
    for t in range(1, T):
        ch_t, pa_tok = batch.make_step_tokens(t, prev_act)
        a_star, c_star, a_nom, u_star, _ = batch.compute_targets(t, s1, s2, h)
        act_logits, cons_logits, state = model.step(ch_t, pa_tok, state)
        pred_a = act_logits.argmax(dim=-1)
        pred_c = cons_logits.argmax(dim=-1)

        a_ok = (pred_a == a_star).float()
        c_ok = (pred_c == c_star).float()
        act_ok_list.append(a_ok)
        cons_ok_list.append(c_ok)
        joint_ok_list.append(a_ok * c_ok)

        s1, s2, h = batch.step_state(pred_a, s1, s2, h, a_nom, u_star)
        assert_orbit_membership(s1, s2, allowed_offsets)
        visitation[t] = count_active_pairs(s1, s2)
        prev_act = pred_a

        if t < T - 1:
            w_t, _ = state
            st_log_t = model.predict_state_owner_local(w_t, exec_act=pred_a)
            s1_tok, s2_tok, r_tok, h_tok = model.state_logits_to_tokens(st_log_t)
            state = model.inject_state_tokens(w_t, s1_tok, s2_tok, r_tok, h_tok)

    return {
        "act_mat": torch.stack(act_ok_list, dim=1),
        "cons_mat": torch.stack(cons_ok_list, dim=1),
        "joint_mat": torch.stack(joint_ok_list, dim=1),
        "visitation": visitation,
    }


def summarize_eval_mats(act_mat: np.ndarray, cons_mat: np.ndarray, joint_mat: np.ndarray,
                        state_exact_mat: np.ndarray = None) -> dict:
    # Shapes: [N, T-1]
    N, S = joint_mat.shape
    full_ep = np.all(joint_mat > 0.5, axis=1).astype(np.float64)
    # Conditional per-step accuracy: accuracy on step idx given all prior steps 0..idx-1 were joint-correct
    cond_step = []
    cond_counts = []
    for idx in range(S):
        if idx == 0:
            mask = np.ones(N, dtype=bool)
        else:
            mask = np.all(joint_mat[:, :idx] > 0.5, axis=1)
        cnt = int(mask.sum())
        cond_counts.append(cnt)
        cond_step.append(float(joint_mat[mask, idx].mean()) if cnt > 0 else None)

    out = {
        "n_episodes": int(N),
        "n_steps": int(S),
        "joint_acc": float(joint_mat.mean()),
        "act_acc": float(act_mat.mean()),
        "cons_acc": float(cons_mat.mean()),
        "full_ep_success": float(full_ep.mean()),
        "per_step_joint_acc": [float(x) for x in joint_mat.mean(axis=0)],
        "per_step_act_acc": [float(x) for x in act_mat.mean(axis=0)],
        "per_step_cons_acc": [float(x) for x in cons_mat.mean(axis=0)],
        "conditional_per_step_joint_acc": cond_step,
        "conditional_per_step_n": cond_counts,
        "episode_joint_scores": [float(x) for x in joint_mat.mean(axis=1)],
    }
    if state_exact_mat is not None:
        out["state_exact_acc"] = float(state_exact_mat.mean())
    return out


# ---------------------------------------------------------------------------
# Secondary Donor-Swap Mechanism Check (Amendment 1 §6)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_donor_swap_check(model: FeedbackControlledWorkspaceTransformer, cap: dict,
                         swap_rng: np.random.Generator, pool_size: int = 32) -> dict:
    """
    At fixed step t=3 on T=6 test episodes:
      - Hold recipient i's current inputs (ch_t_i, pa_tok_i) and pre-step registers w_prev_i fixed.
      - Evaluate candidate donors j != i on (ch_t_i, pa_tok_i) with donor j's own (w_prev_j, b_td_prev_j).
      - Find:
          (a) answer-changing donor j with (a_donor, c_donor) != (a_rec, c_rec) and b_td_j != b_td_i
          (b) same-location same-answer sham donor j_sham with (a_sham, c_sham) == (a_rec, c_rec) and b_td_j != b_td_i
      - Swap ONLY b_td_prev at the declared b_td boundary.
    """
    w_prev = cap["w_prev"]            # [N, 96]
    b_s1, b_s2, b_ctx = cap["b_td_prev"]  # each [N, 64]
    ch_t = cap["ch_t"]                # [N, K, 5]
    pa_tok = cap["pa_tok"]            # [N]
    pred_a = cap["pred_a"]            # [N]
    pred_c = cap["pred_c"]            # [N]
    N = w_prev.size(0)
    dev = w_prev.device

    # Sample pool_size candidate donor indices per recipient (excluding self)
    cand_idx = np.zeros((N, pool_size), dtype=np.int64)
    for i in range(N):
        draws = swap_rng.integers(0, N - 1, size=pool_size)
        draws[draws >= i] += 1
        cand_idx[i] = draws
    cand_idx_t = torch.from_numpy(cand_idx).to(dev)  # [N, P]

    # Evaluate all (N, P) candidate donors on recipient i's exact (ch_t_i, pa_tok_i)
    # Process in chunks of recipients to keep memory small
    donor_a_mat = torch.empty((N, pool_size), dtype=torch.long, device=dev)
    donor_c_mat = torch.empty((N, pool_size), dtype=torch.long, device=dev)
    b_diff_mat = torch.empty((N, pool_size), dtype=torch.bool, device=dev)

    chunk = 64
    for start in range(0, N, chunk):
        end = min(N, start + chunk)
        cN = end - start
        idx_flat = cand_idx_t[start:end].reshape(-1)  # [cN * P]
        ch_rep = ch_t[start:end].unsqueeze(1).expand(cN, pool_size, K, 5).reshape(-1, K, 5)
        pa_rep = pa_tok[start:end].unsqueeze(1).expand(cN, pool_size).reshape(-1)

        w_d = w_prev[idx_flat]
        b_d = (b_s1[idx_flat], b_s2[idx_flat], b_ctx[idx_flat])
        a_log, c_log, _ = model.step(ch_rep, pa_rep, (w_d, b_d))
        donor_a_mat[start:end] = a_log.argmax(dim=-1).view(cN, pool_size)
        donor_c_mat[start:end] = c_log.argmax(dim=-1).view(cN, pool_size)

        # Check b_td_prev differs from recipient's b_td_prev
        rec_b_s1 = b_s1[start:end].unsqueeze(1).expand(cN, pool_size, -1)
        rec_b_s2 = b_s2[start:end].unsqueeze(1).expand(cN, pool_size, -1)
        rec_b_ctx = b_ctx[start:end].unsqueeze(1).expand(cN, pool_size, -1)
        d_s1 = b_s1[idx_flat].view(cN, pool_size, -1)
        d_s2 = b_s2[idx_flat].view(cN, pool_size, -1)
        d_ctx = b_ctx[idx_flat].view(cN, pool_size, -1)
        max_diff = torch.maximum(
            torch.maximum((d_s1 - rec_b_s1).abs().max(dim=-1).values, (d_s2 - rec_b_s2).abs().max(dim=-1).values),
            (d_ctx - rec_b_ctx).abs().max(dim=-1).values,
        )
        b_diff_mat[start:end] = (max_diff > 1e-6)

    rec_a_exp = pred_a.unsqueeze(1).expand(N, pool_size)
    rec_c_exp = pred_c.unsqueeze(1).expand(N, pool_size)
    same_ans = (donor_a_mat == rec_a_exp) & (donor_c_mat == rec_c_exp) & b_diff_mat
    diff_ans = ((donor_a_mat != rec_a_exp) | (donor_c_mat != rec_c_exp)) & b_diff_mat

    has_diff = diff_ans.any(dim=1)
    has_same = same_ans.any(dim=1)
    eligible = has_diff & has_same

    elig_idx = torch.nonzero(eligible, as_tuple=False).squeeze(-1)
    n_elig = int(elig_idx.numel())
    n_unavail = int(N - n_elig)
    if n_elig == 0:
        return {
            "n_total": int(N),
            "n_eligible": 0,
            "n_unavailable": n_unavail,
            "n_has_diff_donor": int(has_diff.sum().item()),
            "n_has_same_sham": int(has_same.sum().item()),
            "swap": None,
            "sham": None,
        }

    # Pick first eligible diff donor and first eligible sham donor per eligible recipient
    diff_pos = diff_ans[elig_idx].long().argmax(dim=1)
    same_pos = same_ans[elig_idx].long().argmax(dim=1)
    donor_ids = cand_idx_t[elig_idx, diff_pos]
    sham_ids = cand_idx_t[elig_idx, same_pos]
    donor_a_tgt = donor_a_mat[elig_idx, diff_pos]
    donor_c_tgt = donor_c_mat[elig_idx, diff_pos]

    rec_a = pred_a[elig_idx]
    rec_c = pred_c[elig_idx]
    rec_w = w_prev[elig_idx]
    rec_ch = ch_t[elig_idx]
    rec_pa = pa_tok[elig_idx]

    # Swap ONLY b_td_prev (answer-changing donor)
    b_swap = (b_s1[donor_ids], b_s2[donor_ids], b_ctx[donor_ids])
    sw_a_log, sw_c_log, _ = model.step(rec_ch, rec_pa, (rec_w, b_swap))
    sw_a = sw_a_log.argmax(dim=-1)
    sw_c = sw_c_log.argmax(dim=-1)

    # Swap ONLY b_td_prev (same-answer sham donor)
    b_sham = (b_s1[sham_ids], b_s2[sham_ids], b_ctx[sham_ids])
    sh_a_log, sh_c_log, _ = model.step(rec_ch, rec_pa, (rec_w, b_sham))
    sh_a = sh_a_log.argmax(dim=-1)
    sh_c = sh_c_log.argmax(dim=-1)

    def _stats(out_a, out_c, tgt_a, tgt_c, base_a, base_c):
        dm_a = (out_a == tgt_a)
        dm_c = (out_c == tgt_c)
        dm_j = dm_a & dm_c
        rl_a = (out_a != base_a)
        rl_c = (out_c != base_c)
        rl_j = rl_a | rl_c
        return {
            "donor_target_match_joint_rate": float(dm_j.float().mean().item()),
            "donor_target_match_joint_count": int(dm_j.sum().item()),
            "donor_target_match_act_rate": float(dm_a.float().mean().item()),
            "donor_target_match_act_count": int(dm_a.sum().item()),
            "donor_target_match_cons_rate": float(dm_c.float().mean().item()),
            "donor_target_match_cons_count": int(dm_c.sum().item()),
            "recipient_target_loss_joint_rate": float(rl_j.float().mean().item()),
            "recipient_target_loss_joint_count": int(rl_j.sum().item()),
            "recipient_target_loss_act_rate": float(rl_a.float().mean().item()),
            "recipient_target_loss_act_count": int(rl_a.sum().item()),
            "recipient_target_loss_cons_rate": float(rl_c.float().mean().item()),
            "recipient_target_loss_cons_count": int(rl_c.sum().item()),
        }

    return {
        "n_total": int(N),
        "n_eligible": n_elig,
        "n_unavailable": n_unavail,
        "n_has_diff_donor": int(has_diff.sum().item()),
        "n_has_same_sham": int(has_same.sum().item()),
        "swap": _stats(sw_a, sw_c, donor_a_tgt, donor_c_tgt, rec_a, rec_c),
        "sham": _stats(sh_a, sh_c, rec_a, rec_c, rec_a, rec_c),
    }


# ---------------------------------------------------------------------------
# Preflight Audit (Sandbox Stream 99 ONLY — Never Touches Test Streams 3/4)
# ---------------------------------------------------------------------------
def verify_jacobian_and_perturbation(sandbox_rng: np.random.Generator) -> dict:
    dev = torch.device("cpu")
    seed_u32 = int(sandbox_rng.integers(0, 2**31 - 1))
    set_torch_seed(seed_u32)
    m_W = FeedbackControlledWorkspaceTransformer("shared").to(dev).eval()
    m_P = FeedbackControlledWorkspaceTransformer("private").to(dev).eval()
    m_P.load_state_dict(m_W.state_dict())

    sp = get_fold_split(1)
    batch = LGDMHCCBatch(4, 6, sp["val_pairs"], sandbox_rng, dev)
    ch_t, pa_tok = batch.make_step_tokens(1, torch.zeros(4, dtype=torch.long, device=dev))
    exec_act = torch.ones(4, dtype=torch.long, device=dev)

    w_base = torch.randn(4, 96, device=dev)
    d_reg = 32
    slots = [(0, 32), (32, 64), (64, 96)]
    slot_names = ["s1", "s2", "ctx"]

    results = {}
    for name, model in [("W", m_W), ("P", m_P)]:
        # 1. Exact autograd Jacobian of step(w_prev -> w_next) for sample 0
        w0 = w_base[0:1].clone().detach().requires_grad_(True)
        ch0 = ch_t[0:1]
        pa0 = pa_tok[0:1]

        def fn(w_in):
            b_td = model.compute_b_td(w_in)
            _, _, (w_nxt, _) = model.step(ch0, pa0, (w_in, b_td))
            return w_nxt.squeeze(0)

        jac = torch.autograd.functional.jacobian(fn, w0).squeeze(1)  # [96, 96]
        offdiag_jac = {}
        max_off_jac = 0.0
        for i, (r0, r1) in enumerate(slots):
            for j, (c0, c1) in enumerate(slots):
                if i == j:
                    continue
                val = float(jac[r0:r1, c0:c1].abs().max().item())
                offdiag_jac[f"d_{slot_names[i]}_by_{slot_names[j]}"] = val
                max_off_jac = max(max_off_jac, val)

        # 2. Finite perturbation test including owner-local state prediction + readback
        with torch.no_grad():
            b0 = model.compute_b_td(w_base)
            _, _, (wn_base, _) = model.step(ch_t, pa_tok, (w_base, b0))
            st_base = model.predict_state_owner_local(wn_base, exec_act=exec_act)
            t1, t2, tr, th = model.state_logits_to_tokens(st_base)
            wp_base, _ = model.inject_state_tokens(wn_base, t1, t2, tr, th)

            max_off_step_pert = 0.0
            max_off_post_pert = 0.0
            for j, (c0, c1) in enumerate(slots):
                w_pert = w_base.clone()
                w_pert[:, c0:c1] += 1.5 * torch.randn(4, d_reg, device=dev)
                bp = model.compute_b_td(w_pert)
                _, _, (wn_pert, _) = model.step(ch_t, pa_tok, (w_pert, bp))
                st_pert = model.predict_state_owner_local(wn_pert, exec_act=exec_act)
                pt1, pt2, ptr, pth = model.state_logits_to_tokens(st_pert)
                wp_pert, _ = model.inject_state_tokens(wn_pert, pt1, pt2, ptr, pth)

                for i, (r0, r1) in enumerate(slots):
                    if i == j:
                        continue
                    diff_step = float((wn_pert[:, r0:r1] - wn_base[:, r0:r1]).abs().max().item())
                    diff_post = float((wp_pert[:, r0:r1] - wp_base[:, r0:r1]).abs().max().item())
                    max_off_step_pert = max(max_off_step_pert, diff_step)
                    max_off_post_pert = max(max_off_post_pert, diff_post)

        results[name] = {
            "max_offdiag_jacobian": max_off_jac,
            "offdiag_jacobian_blocks": offdiag_jac,
            "max_offdiag_step_perturbation": max_off_step_pert,
            "max_offdiag_post_readback_perturbation": max_off_post_pert,
        }

    passed = (
        results["P"]["max_offdiag_jacobian"] == 0.0
        and results["P"]["max_offdiag_step_perturbation"] == 0.0
        and results["P"]["max_offdiag_post_readback_perturbation"] == 0.0
        and results["W"]["max_offdiag_jacobian"] > 0.0
        and results["W"]["max_offdiag_step_perturbation"] > 0.0
    )
    results["passed"] = passed
    return results


def verify_compute_and_timing(sandbox_rng: np.random.Generator, device: torch.device) -> dict:
    seed_u32 = int(sandbox_rng.integers(0, 2**31 - 1))
    set_torch_seed(seed_u32)
    m_W = FeedbackControlledWorkspaceTransformer("shared").to(device)
    m_P = FeedbackControlledWorkspaceTransformer("private").to(device)
    m_P.load_state_dict(m_W.state_dict())

    params_W = sum(p.numel() for p in m_W.parameters())
    params_P = sum(p.numel() for p in m_P.parameters())
    param_rel_diff = abs(params_W - params_P) / max(params_W, params_P)

    sp = get_fold_split(1)
    # Build identical sandbox batches for train (T=6) and eval (T=6, T=10)
    b_tr = LGDMHCCBatch(BATCH_SIZE, 6, sp["train_pairs"], sandbox_rng, device)
    h_tr = precompute_common_history(b_tr, sandbox_rng, sp["train_offsets"])
    tf_m = torch.from_numpy(sandbox_rng.random((5, BATCH_SIZE)) < 0.5).to(device)

    b_e6 = LGDMHCCBatch(EVAL_BATCH_SIZE, 6, sp["val_pairs"], sandbox_rng, device)
    h_e6 = precompute_common_history(b_e6, sandbox_rng, sp["val_offsets"])

    b_e10 = LGDMHCCBatch(EVAL_BATCH_SIZE, 10, sp["val_pairs"], sandbox_rng, device)
    h_e10 = precompute_common_history(b_e10, sandbox_rng, sp["val_offsets"])

    # Profile executed-operation FLOPs via FlopCounterMode on CPU
    # (On PyTorch MPS, FlopCounterMode intercepts forward ops only; CPU traces 100% of fwd+bwd ATen ops.)
    cpu_dev = torch.device("cpu")
    b_tr_c = LGDMHCCBatch(BATCH_SIZE, 6, sp["train_pairs"], sandbox_rng, cpu_dev)
    h_tr_c = precompute_common_history(b_tr_c, sandbox_rng, sp["train_offsets"])
    tf_m_c = torch.from_numpy(sandbox_rng.random((5, BATCH_SIZE)) < 0.5).to(cpu_dev)
    b_e6_c = LGDMHCCBatch(EVAL_BATCH_SIZE, 6, sp["val_pairs"], sandbox_rng, cpu_dev)
    h_e6_c = precompute_common_history(b_e6_c, sandbox_rng, sp["val_offsets"])
    b_e10_c = LGDMHCCBatch(EVAL_BATCH_SIZE, 10, sp["val_pairs"], sandbox_rng, cpu_dev)
    h_e10_c = precompute_common_history(b_e10_c, sandbox_rng, sp["val_offsets"])

    flops = {}
    for name, mode in [("W", "shared"), ("P", "private")]:
        m_cpu = FeedbackControlledWorkspaceTransformer(mode).to(cpu_dev)
        m_cpu.load_state_dict({k: v.detach().cpu() for k, v in m_W.state_dict().items()})
        m_cpu.train()
        opt = torch.optim.AdamW(m_cpu.parameters(), lr=LR)
        opt.zero_grad(set_to_none=True)
        with FlopCounterMode(display=False) as fc_tr:
            loss, _ = run_common_history_batch(m_cpu, h_tr_c, tf_masks=tf_m_c, eval_mode=False)
            loss.backward()
        tr_flops = int(fc_tr.get_total_flops())
        opt.zero_grad(set_to_none=True)

        m_cpu.eval()
        with torch.no_grad():
            with FlopCounterMode(display=False) as fc_e6:
                run_common_history_batch(m_cpu, h_e6_c, eval_mode=True)
            e6_flops = int(fc_e6.get_total_flops())
            with FlopCounterMode(display=False) as fc_e10:
                run_common_history_batch(m_cpu, h_e10_c, eval_mode=True)
            e10_flops = int(fc_e10.get_total_flops())

        assert tr_flops > 2 * e6_flops, f"Backward FLOPs not captured: tr={tr_flops}, e6={e6_flops}"
        flops[name] = {
            "train_fwd_bwd_flops_B128_T6": tr_flops,
            "eval_flops_B128_T6": e6_flops,
            "eval_flops_B128_T10": e10_flops,
        }

    tr_diff = abs(flops["W"]["train_fwd_bwd_flops_B128_T6"] - flops["P"]["train_fwd_bwd_flops_B128_T6"]) / max(1, flops["W"]["train_fwd_bwd_flops_B128_T6"])
    e6_diff = abs(flops["W"]["eval_flops_B128_T6"] - flops["P"]["eval_flops_B128_T6"]) / max(1, flops["W"]["eval_flops_B128_T6"])
    e10_diff = abs(flops["W"]["eval_flops_B128_T10"] - flops["P"]["eval_flops_B128_T10"]) / max(1, flops["W"]["eval_flops_B128_T10"])

    # Warmup & timing benchmark (30 paired updates on device)
    opt_W = torch.optim.AdamW(m_W.parameters(), lr=LR)
    opt_P = torch.optim.AdamW(m_P.parameters(), lr=LR)
    m_W.train()
    m_P.train()
    for _ in range(5):
        opt_W.zero_grad(set_to_none=True)
        lW, _ = run_common_history_batch(m_W, h_tr, tf_masks=tf_m, eval_mode=False)
        lW.backward()
        torch.nn.utils.clip_grad_norm_(m_W.parameters(), GRAD_CLIP)
        opt_W.step()
        opt_P.zero_grad(set_to_none=True)
        lP, _ = run_common_history_batch(m_P, h_tr, tf_masks=tf_m, eval_mode=False)
        lP.backward()
        torch.nn.utils.clip_grad_norm_(m_P.parameters(), GRAD_CLIP)
        opt_P.step()
    sync_device(device)

    t0 = time.perf_counter()
    n_bench = 30
    for _ in range(n_bench):
        opt_W.zero_grad(set_to_none=True)
        lW, _ = run_common_history_batch(m_W, h_tr, tf_masks=tf_m, eval_mode=False)
        lW.backward()
        torch.nn.utils.clip_grad_norm_(m_W.parameters(), GRAD_CLIP)
        opt_W.step()
        opt_P.zero_grad(set_to_none=True)
        lP, _ = run_common_history_batch(m_P, h_tr, tf_masks=tf_m, eval_mode=False)
        lP.backward()
        torch.nn.utils.clip_grad_norm_(m_P.parameters(), GRAD_CLIP)
        opt_P.step()
    sync_device(device)
    dt = time.perf_counter() - t0
    ms_per_paired_update = (dt / n_bench) * 1000.0
    est_sec_per_fold = (ms_per_paired_update / 1000.0) * N_UPDATES + 5.0
    est_total_min_50_folds = (est_sec_per_fold * N_SEEDS * N_FOLDS) / 60.0

    passed = (
        param_rel_diff <= 0.01
        and tr_diff <= 0.10
        and e6_diff <= 0.10
        and e10_diff <= 0.10
        and flops["W"]["train_fwd_bwd_flops_B128_T6"] > 0
    )
    return {
        "passed": passed,
        "device": str(device),
        "params_W": params_W,
        "params_P": params_P,
        "param_rel_diff": param_rel_diff,
        "flops": flops,
        "flops_rel_diff": {
            "train_fwd_bwd_T6": tr_diff,
            "eval_T6": e6_diff,
            "eval_T10": e10_diff,
        },
        "timing": {
            "ms_per_paired_update_W_plus_P": ms_per_paired_update,
            "est_sec_per_fold_1800_updates": est_sec_per_fold,
            "est_total_min_50_folds": est_total_min_50_folds,
        },
        "allocated_mem_mb": device_mem_mb(device),
    }


def verify_obs_only_reference_dev(sandbox_rng: np.random.Generator, device: torch.device) -> dict:
    total_steps = 0
    act_correct = 0
    cons_correct = 0
    joint_correct = 0
    for f in range(1, 6):
        sp = get_fold_split(f)
        for T in EVAL_HORIZONS:
            b = LGDMHCCBatch(128, T, sp["val_pairs"], sandbox_rng, device)
            h = precompute_common_history(b, sandbox_rng, sp["val_offsets"])
            p_acts, p_cons = run_exact_obs_only_reference(h["ch_cue"], h["ch_steps"])
            for pa, pc, a_s, c_s in zip(p_acts, p_cons, h["a_stars"], h["c_stars"]):
                ao = (pa == a_s)
                co = (pc == c_s)
                total_steps += int(ao.numel())
                act_correct += int(ao.sum().item())
                cons_correct += int(co.sum().item())
                joint_correct += int((ao & co).sum().item())
    acc_j = joint_correct / max(1, total_steps)
    return {
        "passed": (joint_correct == total_steps and total_steps > 0),
        "total_decision_steps": total_steps,
        "act_acc": act_correct / max(1, total_steps),
        "cons_acc": cons_correct / max(1, total_steps),
        "joint_acc": acc_j,
    }


def run_preflight(device: torch.device) -> dict:
    os.makedirs(OUT_DIR, exist_ok=True)
    # Verify frozen protocol hashes
    lock_sha = sha256_file(PARENT_LOCK_PATH)
    amend_sha = sha256_file(AMENDMENT_1_PATH)
    assert lock_sha == PARENT_LOCK_SHA256, f"Parent lock SHA mismatch: {lock_sha}"
    assert amend_sha == AMENDMENT_1_SHA256, f"Amendment 1 SHA mismatch: {amend_sha}"

    sandbox_rng, sandbox_seed_info = make_rng(STREAM_SANDBOX, 0, 0, 6)
    orbit_proof = verify_orbit_reachability_proof()
    jac_audit = verify_jacobian_and_perturbation(sandbox_rng)
    compute_audit = verify_compute_and_timing(sandbox_rng, device)
    obs_ref_audit = verify_obs_only_reference_dev(sandbox_rng, device)

    all_passed = bool(
        orbit_proof["passed"]
        and jac_audit["passed"]
        and compute_audit["passed"]
        and obs_ref_audit["passed"]
    )
    report = {
        "timestamp_eet": now_eet(),
        "all_passed": all_passed,
        "parent_lock": {"path": PARENT_LOCK_PATH, "sha256": lock_sha},
        "amendment_1": {"path": AMENDMENT_1_PATH, "sha256": amend_sha},
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "git": git_info(),
        "env": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "device": str(device),
        },
        "sandbox_stream": sandbox_seed_info,
        "orbit_reachability_proof": orbit_proof,
        "jacobian_and_perturbation_audit": jac_audit,
        "compute_and_timing_audit": compute_audit,
        "obs_only_reference_dev_audit": obs_ref_audit,
    }
    out_path = os.path.join(OUT_DIR, "preflight.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    return report


# ---------------------------------------------------------------------------
# Evaluation Helper for Val / Test (512 episodes, T in {6, 10})
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_split(m_W, m_P, pairs: list, allowed_offsets: list,
                   world_stream: int, act_stream: int, s: int, f: int, T: int,
                   device: torch.device, save_logits_prefix: str = None,
                   run_autonomous: bool = True, run_swap: bool = False) -> dict:
    m_W.eval()
    m_P.eval()
    w_rng, w_info = make_rng(world_stream, s, f, T)
    a_rng, a_info = make_rng(act_stream, s, f, T)

    n_batches = N_EVAL_EPISODES // EVAL_BATCH_SIZE
    assert n_batches * EVAL_BATCH_SIZE == N_EVAL_EPISODES

    W_act, W_cons, W_joint, W_st = [], [], [], []
    P_act, P_cons, P_joint, P_st = [], [], [], []
    W_alog, W_clog, P_alog, P_clog = [], [], [], []
    ref_a_ok, ref_c_ok, ref_j_ok = [], [], []
    a_star_all, c_star_all = [], []
    common_vis = {}

    auto_W_act, auto_W_cons, auto_W_joint = [], [], []
    auto_P_act, auto_P_cons, auto_P_joint = [], [], []
    auto_W_vis, auto_P_vis = {}, {}

    cap_W_list, cap_P_list = [], []

    for _ in range(n_batches):
        batch = LGDMHCCBatch(EVAL_BATCH_SIZE, T, pairs, w_rng, device)
        hist = precompute_common_history(batch, a_rng, allowed_offsets, record_visitation=True)
        merge_pair_counts(common_vis, hist["visitation"])

        # Exact observation-only reference on identical tokens
        r_acts, r_cons = run_exact_obs_only_reference(hist["ch_cue"], hist["ch_steps"])
        for ra, rc, a_s, c_s in zip(r_acts, r_cons, hist["a_stars"], hist["c_stars"]):
            ao = (ra == a_s).float().cpu().numpy()
            co = (rc == c_s).float().cpu().numpy()
            ref_a_ok.append(ao)
            ref_c_ok.append(co)
            ref_j_ok.append(ao * co)
        a_star_all.append(torch.stack(hist["a_stars"], dim=1).cpu().numpy())
        c_star_all.append(torch.stack(hist["c_stars"], dim=1).cpu().numpy())

        cap_t = 3 if (run_swap and T == 6) else -1
        res_W = run_common_history_batch(m_W, hist, eval_mode=True, capture_step_t=cap_t)
        res_P = run_common_history_batch(m_P, hist, eval_mode=True, capture_step_t=cap_t)

        W_act.append(res_W["act_mat"].cpu().numpy())
        W_cons.append(res_W["cons_mat"].cpu().numpy())
        W_joint.append(res_W["joint_mat"].cpu().numpy())
        W_st.append(res_W["state_exact_mat"].cpu().numpy())

        P_act.append(res_P["act_mat"].cpu().numpy())
        P_cons.append(res_P["cons_mat"].cpu().numpy())
        P_joint.append(res_P["joint_mat"].cpu().numpy())
        P_st.append(res_P["state_exact_mat"].cpu().numpy())

        if save_logits_prefix is not None:
            W_alog.append(res_W["act_logits"].cpu().numpy().astype(np.float16))
            W_clog.append(res_W["cons_logits"].cpu().numpy().astype(np.float16))
            P_alog.append(res_P["act_logits"].cpu().numpy().astype(np.float16))
            P_clog.append(res_P["cons_logits"].cpu().numpy().astype(np.float16))

        if cap_t > 0:
            cap_W_list.append(res_W["captured"])
            cap_P_list.append(res_P["captured"])

        if run_autonomous:
            aW = run_autonomous_rollout_batch(m_W, batch, allowed_offsets)
            aP = run_autonomous_rollout_batch(m_P, batch, allowed_offsets)
            auto_W_act.append(aW["act_mat"].cpu().numpy())
            auto_W_cons.append(aW["cons_mat"].cpu().numpy())
            auto_W_joint.append(aW["joint_mat"].cpu().numpy())
            merge_pair_counts(auto_W_vis, aW["visitation"])

            auto_P_act.append(aP["act_mat"].cpu().numpy())
            auto_P_cons.append(aP["cons_mat"].cpu().numpy())
            auto_P_joint.append(aP["joint_mat"].cpu().numpy())
            merge_pair_counts(auto_P_vis, aP["visitation"])

    W_act_np = np.concatenate(W_act, axis=0)
    W_cons_np = np.concatenate(W_cons, axis=0)
    W_joint_np = np.concatenate(W_joint, axis=0)
    W_st_np = np.concatenate(W_st, axis=0)

    P_act_np = np.concatenate(P_act, axis=0)
    P_cons_np = np.concatenate(P_cons, axis=0)
    P_joint_np = np.concatenate(P_joint, axis=0)
    P_st_np = np.concatenate(P_st, axis=0)

    a_star_np = np.concatenate(a_star_all, axis=0)
    c_star_np = np.concatenate(c_star_all, axis=0)
    act_maj = float(np.bincount(a_star_np.reshape(-1), minlength=N_ACT).max() / a_star_np.size)
    cons_maj = float(np.bincount(c_star_np.reshape(-1), minlength=N_CONS).max() / c_star_np.size)

    if save_logits_prefix is not None:
        os.makedirs(os.path.dirname(save_logits_prefix), exist_ok=True)
        np.savez_compressed(
            save_logits_prefix + ".npz",
            W_act_logits=np.concatenate(W_alog, axis=0),
            W_cons_logits=np.concatenate(W_clog, axis=0),
            P_act_logits=np.concatenate(P_alog, axis=0),
            P_cons_logits=np.concatenate(P_clog, axis=0),
            a_stars=a_star_np.astype(np.int8),
            c_stars=c_star_np.astype(np.int8),
            W_joint=W_joint_np.astype(np.int8),
            P_joint=P_joint_np.astype(np.int8),
        )

    out = {
        "T": T,
        "seeds": {"world": w_info, "act": a_info},
        "majority_baseline": {"act_maj": act_maj, "cons_maj": cons_maj},
        "obs_only_reference": {
            "act_acc": float(np.mean(ref_a_ok)),
            "cons_acc": float(np.mean(ref_c_ok)),
            "joint_acc": float(np.mean(ref_j_ok)),
        },
        "common_history": {
            "W": summarize_eval_mats(W_act_np, W_cons_np, W_joint_np, W_st_np),
            "P": summarize_eval_mats(P_act_np, P_cons_np, P_joint_np, P_st_np),
            "diff_W_minus_P_joint_acc": float(W_joint_np.mean() - P_joint_np.mean()),
            "active_pair_visitation": {str(k): v for k, v in common_vis.items()},
        },
    }

    if run_autonomous:
        out["autonomous_rollout"] = {
            "W": summarize_eval_mats(
                np.concatenate(auto_W_act, axis=0),
                np.concatenate(auto_W_cons, axis=0),
                np.concatenate(auto_W_joint, axis=0),
            ),
            "P": summarize_eval_mats(
                np.concatenate(auto_P_act, axis=0),
                np.concatenate(auto_P_cons, axis=0),
                np.concatenate(auto_P_joint, axis=0),
            ),
            "active_pair_visitation_W": {str(k): v for k, v in auto_W_vis.items()},
            "active_pair_visitation_P": {str(k): v for k, v in auto_P_vis.items()},
        }

    if run_swap and T == 6:
        def _cat_caps(cap_list):
            return {
                "w_prev": torch.cat([c["w_prev"] for c in cap_list], dim=0),
                "b_td_prev": tuple(
                    torch.cat([c["b_td_prev"][i] for c in cap_list], dim=0) for i in range(3)
                ),
                "ch_t": torch.cat([c["ch_t"] for c in cap_list], dim=0),
                "pa_tok": torch.cat([c["pa_tok"] for c in cap_list], dim=0),
                "pred_a": torch.cat([c["pred_a"] for c in cap_list], dim=0),
                "pred_c": torch.cat([c["pred_c"] for c in cap_list], dim=0),
            }
        swap_rng_W, _ = make_rng(STREAM_TEST_ACT, s, f, 6001)
        swap_rng_P, _ = make_rng(STREAM_TEST_ACT, s, f, 6002)
        out["donor_swap_t3"] = {
            "W": run_donor_swap_check(m_W, _cat_caps(cap_W_list), swap_rng_W),
            "P": run_donor_swap_check(m_P, _cat_caps(cap_P_list), swap_rng_P),
        }

    return out


# ---------------------------------------------------------------------------
# Train & Evaluate Single (s, f) Cell
# ---------------------------------------------------------------------------
def run_single_cell(s: int, f: int, device: torch.device) -> dict:
    run_path = os.path.join(OUT_DIR, "runs", f"s{s}_f{f}.json")
    if os.path.exists(run_path):
        with open(run_path, "r") as fp:
            return json.load(fp)

    t0 = time.perf_counter()
    sp = get_fold_split(f)

    # Frozen streams for this (s, f)
    _, init_info = make_rng(STREAM_INIT, s, f, T_TRAIN)
    tr_world_rng, tr_world_info = make_rng(STREAM_TRAIN_WORLD, s, f, T_TRAIN)
    tr_act_rng, tr_act_info = make_rng(STREAM_TRAIN_ACT, s, f, T_TRAIN)
    tr_tf_rng, tr_tf_info = make_rng(STREAM_TRAIN_TF, s, f, T_TRAIN)

    # Paired initialization
    set_torch_seed(init_info["derived_u32"])
    m_W = FeedbackControlledWorkspaceTransformer("shared").to(device)
    m_P = FeedbackControlledWorkspaceTransformer("private").to(device)
    m_P.load_state_dict(m_W.state_dict())

    opt_W = torch.optim.AdamW(m_W.parameters(), lr=LR)
    opt_P = torch.optim.AdamW(m_P.parameters(), lr=LR)

    m_W.train()
    m_P.train()
    train_log = []

    for u in range(N_UPDATES):
        p_tf = 1.0 - (u / float(N_UPDATES - 1))
        batch = LGDMHCCBatch(BATCH_SIZE, T_TRAIN, sp["train_pairs"], tr_world_rng, device)
        hist = precompute_common_history(batch, tr_act_rng, sp["train_offsets"], record_visitation=False)
        tf_masks = torch.from_numpy(tr_tf_rng.random((T_TRAIN - 1, BATCH_SIZE)) < p_tf).to(device)

        opt_W.zero_grad(set_to_none=True)
        loss_W, stats_W = run_common_history_batch(m_W, hist, tf_masks=tf_masks, eval_mode=False)
        loss_W.backward()
        torch.nn.utils.clip_grad_norm_(m_W.parameters(), GRAD_CLIP)
        opt_W.step()

        opt_P.zero_grad(set_to_none=True)
        loss_P, stats_P = run_common_history_batch(m_P, hist, tf_masks=tf_masks, eval_mode=False)
        loss_P.backward()
        torch.nn.utils.clip_grad_norm_(m_P.parameters(), GRAD_CLIP)
        opt_P.step()

        if u in (0, 599, 1199, N_UPDATES - 1):
            train_log.append({
                "update": u,
                "p_tf": p_tf,
                "W_loss": float(loss_W.item()),
                "W_joint_acc": stats_W["joint_acc"],
                "P_loss": float(loss_P.item()),
                "P_joint_acc": stats_P["joint_acc"],
            })

    check_mps_memory_guard(device)

    # Save last-update checkpoints (no early stopping, no test selection)
    ckpt_dir = os.path.join(OUT_DIR, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(m_W.state_dict(), os.path.join(ckpt_dir, f"s{s}_f{f}_W.pt"))
    torch.save(m_P.state_dict(), os.path.join(ckpt_dir, f"s{s}_f{f}_P.pt"))

    # Evaluate on validation orbit (logged, never used for selection)
    val_eval = {}
    for T in EVAL_HORIZONS:
        val_eval[f"T{T}"] = evaluate_split(
            m_W, m_P, sp["val_pairs"], sp["val_offsets"],
            STREAM_VAL_WORLD, STREAM_VAL_ACT, s, f, T, device,
            save_logits_prefix=None, run_autonomous=False, run_swap=False,
        )

    # Evaluate on held-out confirmatory test orbit
    test_eval = {}
    for T in EVAL_HORIZONS:
        logits_prefix = os.path.join(OUT_DIR, "logits", f"s{s}_f{f}_T{T}")
        test_eval[f"T{T}"] = evaluate_split(
            m_W, m_P, sp["test_pairs"], sp["test_offsets"],
            STREAM_TEST_WORLD, STREAM_TEST_ACT, s, f, T, device,
            save_logits_prefix=logits_prefix, run_autonomous=True, run_swap=(T == 6),
        )

    elapsed_sec = time.perf_counter() - t0
    cell_result = {
        "seed_bundle": s,
        "fold": f,
        "test_offset": sp["test_offsets"][0],
        "val_offset": sp["val_offsets"][0],
        "train_offsets": sp["train_offsets"],
        "completed_eet": now_eet(),
        "elapsed_sec": elapsed_sec,
        "train_seeds": {
            "init": init_info,
            "train_world": tr_world_info,
            "train_act": tr_act_info,
            "train_tf": tr_tf_info,
        },
        "train_log": train_log,
        "val": val_eval,
        "test": test_eval,
    }

    os.makedirs(os.path.dirname(run_path), exist_ok=True)
    tmp_path = run_path + ".tmp"
    with open(tmp_path, "w") as fp:
        json.dump(cell_result, fp, indent=2)
    os.replace(tmp_path, run_path)
    return cell_result


# ---------------------------------------------------------------------------
# Aggregate Confirmatory Results & Exact Sign Test
# ---------------------------------------------------------------------------
def aggregate_confirmatory(preflight: dict, cells: list) -> dict:
    assert len(cells) == N_SEEDS * N_FOLDS

    by_sf = {(c["seed_bundle"], c["fold"]): c for c in cells}
    bundles = []
    for s in range(N_SEEDS):
        w_vals, p_vals, d_vals = [], [], []
        w_act_vals, p_act_vals = [], []
        w_cons_vals, p_cons_vals = [], []
        w_ep_vals, p_ep_vals = [], []
        auto_w_vals, auto_p_vals = [], []
        for f in range(1, N_FOLDS + 1):
            c = by_sf[(s, f)]
            for T_key in ("T6", "T10"):
                ch = c["test"][T_key]["common_history"]
                w_vals.append(ch["W"]["joint_acc"])
                p_vals.append(ch["P"]["joint_acc"])
                d_vals.append(ch["diff_W_minus_P_joint_acc"])
                w_act_vals.append(ch["W"]["act_acc"])
                p_act_vals.append(ch["P"]["act_acc"])
                w_cons_vals.append(ch["W"]["cons_acc"])
                p_cons_vals.append(ch["P"]["cons_acc"])
                w_ep_vals.append(ch["W"]["full_ep_success"])
                p_ep_vals.append(ch["P"]["full_ep_success"])
                au = c["test"][T_key]["autonomous_rollout"]
                auto_w_vals.append(au["W"]["joint_acc"])
                auto_p_vals.append(au["P"]["joint_acc"])
        mean_w = float(np.mean(w_vals))
        mean_p = float(np.mean(p_vals))
        diff_wp = mean_w - mean_p
        bundles.append({
            "seed_bundle": s,
            "W_joint_acc": mean_w,
            "P_joint_acc": mean_p,
            "diff_W_minus_P": diff_wp,
            "exceeds_0_03": bool(diff_wp > PRIMARY_MARGIN),
            "W_act_acc": float(np.mean(w_act_vals)),
            "P_act_acc": float(np.mean(p_act_vals)),
            "W_cons_acc": float(np.mean(w_cons_vals)),
            "P_cons_acc": float(np.mean(p_cons_vals)),
            "W_full_ep": float(np.mean(w_ep_vals)),
            "P_full_ep": float(np.mean(p_ep_vals)),
            "auto_W_joint_acc": float(np.mean(auto_w_vals)),
            "auto_P_joint_acc": float(np.mean(auto_p_vals)),
        })

    diffs = [b["diff_W_minus_P"] for b in bundles]
    n_wins = sum(1 for d in diffs if d > PRIMARY_MARGIN)
    # Exact one-sided sign test P(Bin(10, 0.5) >= n_wins)
    p_val = sum(math.comb(N_SEEDS, k) for k in range(n_wins, N_SEEDS + 1)) / float(2 ** N_SEEDS)
    gate_passed = bool(n_wins >= 9)

    # Per-offset (d=1..5) and per-horizon diagnostics
    per_offset = {}
    for f in range(1, N_FOLDS + 1):
        per_offset[str(f)] = {}
        for T_key in ("T6", "T10"):
            ws = [by_sf[(s, f)]["test"][T_key]["common_history"]["W"]["joint_acc"] for s in range(N_SEEDS)]
            ps = [by_sf[(s, f)]["test"][T_key]["common_history"]["P"]["joint_acc"] for s in range(N_SEEDS)]
            ds = [w - p for w, p in zip(ws, ps)]
            per_offset[str(f)][T_key] = {
                "W_mean": float(np.mean(ws)),
                "P_mean": float(np.mean(ps)),
                "diff_mean": float(np.mean(ds)),
                "diff_median": float(np.median(ds)),
                "n_gt_0_03": int(sum(1 for x in ds if x > PRIMARY_MARGIN)),
            }

    # All 50 fold/seed compact table
    all_50 = []
    for s in range(N_SEEDS):
        for f in range(1, N_FOLDS + 1):
            c = by_sf[(s, f)]
            all_50.append({
                "s": s,
                "f": f,
                "T6_W": c["test"]["T6"]["common_history"]["W"]["joint_acc"],
                "T6_P": c["test"]["T6"]["common_history"]["P"]["joint_acc"],
                "T6_diff": c["test"]["T6"]["common_history"]["diff_W_minus_P_joint_acc"],
                "T10_W": c["test"]["T10"]["common_history"]["W"]["joint_acc"],
                "T10_P": c["test"]["T10"]["common_history"]["P"]["joint_acc"],
                "T10_diff": c["test"]["T10"]["common_history"]["diff_W_minus_P_joint_acc"],
                "T6_auto_W": c["test"]["T6"]["autonomous_rollout"]["W"]["joint_acc"],
                "T6_auto_P": c["test"]["T6"]["autonomous_rollout"]["P"]["joint_acc"],
                "T10_auto_W": c["test"]["T10"]["autonomous_rollout"]["W"]["joint_acc"],
                "T10_auto_P": c["test"]["T10"]["autonomous_rollout"]["P"]["joint_acc"],
                "T6_ref_acc": c["test"]["T6"]["obs_only_reference"]["joint_acc"],
                "T10_ref_acc": c["test"]["T10"]["obs_only_reference"]["joint_acc"],
            })

    # Donor-swap aggregate across all 50 (s, f) cells on T=6
    def _agg_swap(arm_key):
        tot = sum(c["test"]["T6"]["donor_swap_t3"][arm_key]["n_total"] for c in cells)
        elig = sum(c["test"]["T6"]["donor_swap_t3"][arm_key]["n_eligible"] for c in cells)
        unavail = sum(c["test"]["T6"]["donor_swap_t3"][arm_key]["n_unavailable"] for c in cells)
        if elig == 0:
            return {"n_total": tot, "n_eligible": 0, "n_unavailable": unavail}
        def _sum_field(kind, field):
            return sum(
                c["test"]["T6"]["donor_swap_t3"][arm_key][kind][field]
                for c in cells
                if c["test"]["T6"]["donor_swap_t3"][arm_key]["n_eligible"] > 0
            )
        return {
            "n_total": tot,
            "n_eligible": elig,
            "n_unavailable": unavail,
            "swap_donor_match_joint": _sum_field("swap", "donor_target_match_joint_count") / elig,
            "swap_donor_match_act": _sum_field("swap", "donor_target_match_act_count") / elig,
            "swap_donor_match_cons": _sum_field("swap", "donor_target_match_cons_count") / elig,
            "swap_recip_loss_joint": _sum_field("swap", "recipient_target_loss_joint_count") / elig,
            "swap_recip_loss_act": _sum_field("swap", "recipient_target_loss_act_count") / elig,
            "swap_recip_loss_cons": _sum_field("swap", "recipient_target_loss_cons_count") / elig,
            "sham_recip_loss_joint": _sum_field("sham", "recipient_target_loss_joint_count") / elig,
            "sham_recip_loss_act": _sum_field("sham", "recipient_target_loss_act_count") / elig,
            "sham_recip_loss_cons": _sum_field("sham", "recipient_target_loss_cons_count") / elig,
        }

    # Verify obs-only reference was 100.0% across all 100 test cells
    min_ref_acc = min(
        min(c["test"]["T6"]["obs_only_reference"]["joint_acc"], c["test"]["T10"]["obs_only_reference"]["joint_acc"])
        for c in cells
    )

    summary = {
        "completed_eet": now_eet(),
        "parent_lock": preflight["parent_lock"],
        "amendment_1": preflight["amendment_1"],
        "script_sha256": preflight["script_sha256"],
        "preflight_all_passed": preflight["all_passed"],
        "obs_only_reference_min_test_acc": min_ref_acc,
        "primary_inference": {
            "n_bundles": N_SEEDS,
            "margin": PRIMARY_MARGIN,
            "n_bundles_strictly_gt_0_03": n_wins,
            "exact_one_sided_sign_test_p": p_val,
            "gate_rule": ">= 9 of 10 bundles strictly > 0.03 (p <= 11/1024 = 0.010742)",
            "gate_passed": gate_passed,
            "W_mean_across_bundles": float(np.mean([b["W_joint_acc"] for b in bundles])),
            "P_mean_across_bundles": float(np.mean([b["P_joint_acc"] for b in bundles])),
            "diff_median": float(np.median(diffs)),
            "diff_mean": float(np.mean(diffs)),
            "diff_min": float(np.min(diffs)),
            "diff_max": float(np.max(diffs)),
        },
        "bundle_results": bundles,
        "per_offset_diagnostics": per_offset,
        "donor_swap_t3_summary": {
            "W": _agg_swap("W"),
            "P": _agg_swap("P"),
        },
        "all_50_fold_seed_cells": all_50,
    }

    summary_path = os.path.join(OUT_DIR, "summary.json")
    with open(summary_path, "w") as fp:
        json.dump(summary, fp, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser(description="v3.3 Orbit-Disjoint Shared vs Private Feedback Study")
    parser.add_argument("--preflight-only", action="store_true", help="Run preflight audit on sandbox stream 99 only")
    parser.add_argument("--run-confirmatory", action="store_true", help="Run preflight then 10x5 confirmatory study")
    args = parser.parse_args()

    if not args.preflight_only and not args.run_confirmatory:
        parser.error("Specify --preflight-only or --run-confirmatory")

    device = get_device()
    print(f"[{now_eet()}] Starting v3.3 on device={device}", flush=True)
    preflight = run_preflight(device)
    print(f"[{now_eet()}] Preflight all_passed={preflight['all_passed']}", flush=True)
    print(json.dumps({
        "orbit_passed": preflight["orbit_reachability_proof"]["passed"],
        "jac_passed": preflight["jacobian_and_perturbation_audit"]["passed"],
        "P_max_offdiag_jac": preflight["jacobian_and_perturbation_audit"]["P"]["max_offdiag_jacobian"],
        "W_max_offdiag_jac": preflight["jacobian_and_perturbation_audit"]["W"]["max_offdiag_jacobian"],
        "params_W": preflight["compute_and_timing_audit"]["params_W"],
        "params_P": preflight["compute_and_timing_audit"]["params_P"],
        "flops_W": preflight["compute_and_timing_audit"]["flops"]["W"],
        "flops_P": preflight["compute_and_timing_audit"]["flops"]["P"],
        "flops_rel_diff": preflight["compute_and_timing_audit"]["flops_rel_diff"],
        "timing": preflight["compute_and_timing_audit"]["timing"],
        "obs_ref_dev": preflight["obs_only_reference_dev_audit"],
    }, indent=2), flush=True)

    if not preflight["all_passed"]:
        print(f"[{now_eet()}] PREFLIGHT FAILED — aborting before any test stream access.", flush=True)
        sys.exit(1)

    if args.preflight_only:
        print(f"[{now_eet()}] Preflight-only complete. Saved {os.path.join(OUT_DIR, 'preflight.json')}", flush=True)
        return

    print(f"[{now_eet()}] Launching 10 seed bundles x 5 folds = 50 confirmatory cells...", flush=True)
    cells = []
    done = 0
    for s in range(N_SEEDS):
        for f in range(1, N_FOLDS + 1):
            c = run_single_cell(s, f, device)
            cells.append(c)
            done += 1
            t6_d = c["test"]["T6"]["common_history"]["diff_W_minus_P_joint_acc"]
            t10_d = c["test"]["T10"]["common_history"]["diff_W_minus_P_joint_acc"]
            print(
                f"[{now_eet()}] [{done:02d}/50] s={s} f={f} (offset={c['test_offset']}) "
                f"T6: W={c['test']['T6']['common_history']['W']['joint_acc']:.4f} "
                f"P={c['test']['T6']['common_history']['P']['joint_acc']:.4f} (diff={t6_d:+.4f}) | "
                f"T10: W={c['test']['T10']['common_history']['W']['joint_acc']:.4f} "
                f"P={c['test']['T10']['common_history']['P']['joint_acc']:.4f} (diff={t10_d:+.4f}) "
                f"[{c['elapsed_sec']:.1f}s]",
                flush=True,
            )

    summary = aggregate_confirmatory(preflight, cells)
    print(f"[{now_eet()}] CONFIRMATORY COMPLETE!", flush=True)
    print(json.dumps(summary["primary_inference"], indent=2), flush=True)


if __name__ == "__main__":
    main()
