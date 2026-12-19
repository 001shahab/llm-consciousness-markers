#!/usr/bin/env python3
"""
Pillar 3: Transformer Bridge (v3_transformer_bridge)
Head-to-head comparison of Standard Causal Feedforward Transformers (step-local
and full-context KV-history with RoPE) vs. Workspace-Native Recurrent Transformer,
Local-Routing Recurrent Transformer, and Detached-Coupling Workspace Transformer
on Language-Grounded DMHCC (LG-DMHCC).

Pre-registration: docs/V3_TRANSFORMER_BRIDGE_PREREG.md
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results", "v3_transformer_bridge")
PREREG_PATH = os.path.join(ROOT, "docs", "V3_TRANSFORMER_BRIDGE_PREREG.md")
EXPECTED_HEAD = "55294906fdfdc372cfb4ba8ebe41f986a7345ba8"

# ---------------------------------------------------------------------------
# Environment & Token Vocabulary Constants (LG-DMHCC)
# ---------------------------------------------------------------------------
K = 6
N_ACT = 5
N_CONS = 4
T_ID = 6     # t=0 cue + 5 active steps (t=1..5)
T_OOD = 10   # t=0 cue + 9 active steps (t=1..9)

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

ARMS = [
    "T_ws_native",
    "T_causal_step",
    "T_causal_fullctx",
    "T_local_perm",
    "T_detached_cons",
]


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
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def check_mps_memory_guard(device: torch.device, max_gb: float = 20.0) -> float:
    if device.type == "mps":
        alloc_gb = torch.mps.current_allocated_memory() / (1024.0 ** 3)
        if alloc_gb > max_gb:
            raise RuntimeError(f"MPS memory guard tripped: {alloc_gb:.2f} GB > {max_gb:.2f} GB")
        return alloc_gb
    return 0.0


# ---------------------------------------------------------------------------
# Language-Grounded Closed-Loop Environment: LG-DMHCC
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
        self.h0 = torch.from_numpy(rng.choice([0, 1, 2], size=batch_size, p=[0.4, 0.4, 0.2]).astype(np.int64)).to(device)

        self.dist_s1 = torch.from_numpy(rng.integers(0, K, size=(batch_size, K), dtype=np.int64)).to(device)
        self.dist_s2 = torch.from_numpy(rng.integers(0, K, size=(batch_size, K), dtype=np.int64)).to(device)
        self.dist_r = torch.from_numpy(rng.integers(0, 2, size=(batch_size, K), dtype=np.int64)).to(device)
        self.dist_h0 = torch.from_numpy(rng.integers(0, 3, size=(batch_size, K), dtype=np.int64)).to(device)

        self.v = torch.from_numpy(rng.integers(0, 2, size=(batch_size, T, K), dtype=np.int64)).to(device)
        self.u = torch.from_numpy(rng.integers(0, 2, size=(batch_size, T, K), dtype=np.int64)).to(device)

    def make_cue_tokens(self):
        """Returns:
          - flat_toks: [B, 37]  ([<CUE>] + 6 * [CH_k, VALID/NOISE, S1, S2, R, H])
          - ch_toks:   [B, K, 7] ([<CUE>, CH_k, VALID/NOISE, S1, S2, R, H])
        """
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
        flat_prefix = torch.full((B, 1), TOK_CUE, dtype=torch.long, device=dev)
        flat_toks = torch.cat([flat_prefix, ch_body.reshape(B, K * 6)], dim=-1)  # [B, 37]
        return flat_toks, ch_toks

    def make_step_tokens(self, t: int, prev_act: torch.Tensor = None,
                         v_override: torch.Tensor = None, u_override: torch.Tensor = None):
        """Returns:
          - flat_toks: [B, 21] ([<OBS>, PREV_ACT] + 6*[CH_k, V_k, U_k] + [<DEC>])
          - ch_toks:   [B, K, 5] ([<OBS>, PREV_ACT, CH_k, V_k, U_k])
          - pa_tok:    [B]
        """
        B = self.B
        dev = self.device
        v_t = self.v[:, t, :] if v_override is None else v_override
        u_t = self.u[:, t, :] if u_override is None else u_override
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
        obs_1 = torch.full((B, 1), TOK_OBS, dtype=torch.long, device=dev)
        dec_1 = torch.full((B, 1), TOK_DEC, dtype=torch.long, device=dev)
        flat_toks = torch.cat([obs_1, pa_tok.unsqueeze(-1), ch_body.reshape(B, K * 3), dec_1], dim=-1)  # [B, 21]
        return flat_toks, ch_toks, pa_tok

    def compute_targets(self, t: int, s1: torch.Tensor, s2: torch.Tensor, h: torch.Tensor,
                        v_override: torch.Tensor = None, u_override: torch.Tensor = None):
        b_idx = torch.arange(self.B, device=self.device)
        v_t = self.v[:, t, :] if v_override is None else v_override
        u_t = self.u[:, t, :] if u_override is None else u_override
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


# ---------------------------------------------------------------------------
# Transformer Building Blocks (RMSNorm + RoPE)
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
    freqs = torch.outer(t, inv_freq)  # [max_len, head_dim/2]
    cos = torch.cos(freqs)
    sin = torch.sin(freqs)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, D]
    L = x.size(2)
    c = cos[:L].unsqueeze(0).unsqueeze(0)
    s = sin[:L].unsqueeze(0).unsqueeze(0)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack([out1, out2], dim=-1).flatten(-2)


class RoPETransformerBlock(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4, d_ff: int = 192, causal: bool = True):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.causal = causal

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, L, Dh]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.o_proj(attn_out)
        x = x + self.ff2(F.gelu(self.ff1(self.norm2(x))))
        return x


# ---------------------------------------------------------------------------
# Five Parameter-Matched Transformer Architectures
# ---------------------------------------------------------------------------
class WorkspaceNativeTransformer(nn.Module):
    """
    Arms: T_ws_native (zero_cons_coupling=False) and T_detached_cons (zero_cons_coupling=True).
    - Channel-local 2-layer RoPE Transformer specialist encoder conditioned by top-down b_td (FiLM).
    - Slot-asymmetric competitive cross-attention queried by 3 factorized registers (r_s1, r_s2, r_ctx).
    - Factorized recurrent GRUs (independent slot shift dynamics for s1, s2; context GRU for XOR/hazard/rule).
    - Strict zero-bypass executive decoder decode_from_w(w) with annealed gated consequence-to-action coupling.
    """
    def __init__(self, d_model: int = 64, n_layers: int = 2, n_heads: int = 4, d_ff: int = 192,
                 d_reg: int = 32, d_b: int = 64, zero_cons_coupling: bool = False):
        super().__init__()
        self.d_model = d_model
        self.d_reg = d_reg
        self.d_w = 3 * d_reg
        self.d_b = d_b
        self.zero_cons_coupling = zero_cons_coupling
        self.head_dim = d_model // n_heads

        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.film_proj = nn.Linear(d_b, 2 * d_model, bias=False)
        self.enc_blocks = nn.ModuleList([
            RoPETransformerBlock(d_model, n_heads, d_ff, causal=True) for _ in range(n_layers)
        ])
        self.enc_norm = RMSNorm(d_model)

        # Learned initial factorized workspace registers
        self.w0 = nn.Parameter(torch.randn(1, self.d_w) * 0.05)

        # Slot-asymmetric queries, keys, values over K specialist channel summaries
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

        # Factorized recurrent registers
        self.gru_s1 = nn.GRUCell(2 * d_reg, d_reg)
        self.gru_s2 = nn.GRUCell(2 * d_reg, d_reg)
        self.gru_ctx = nn.GRUCell(4 * d_reg, d_reg)

        # Top-down broadcast generator
        self.b_td_net = nn.Sequential(
            nn.Linear(self.d_w, d_b),
            nn.GELU(),
            nn.Linear(d_b, d_b),
        )

        # Strict zero-bypass executive decoder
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
        b_td = torch.zeros(B, self.d_b, dtype=w.dtype, device=device)
        return w, b_td

    def encode_specialists(self, ch_toks: torch.Tensor, b_td: torch.Tensor, zero_td: bool = False) -> torch.Tensor:
        # ch_toks: [B, K, L_ch]
        B, K_ch, L_ch = ch_toks.shape
        x = self.tok_emb(ch_toks)  # [B, K, L_ch, D]
        if not zero_td:
            gamma, beta = self.film_proj(b_td).chunk(2, dim=-1)  # [B, D]
            x = x * (1.0 + 0.5 * torch.tanh(gamma).view(B, 1, 1, -1)) + beta.view(B, 1, 1, -1)
        x = x.reshape(B * K_ch, L_ch, self.d_model)
        cos, sin = self._get_rope(L_ch, x.device)
        for blk in self.enc_blocks:
            x = blk(x, cos, sin)
        x = self.enc_norm(x).view(B, K_ch, L_ch, self.d_model)
        return x[:, :, -1, :]  # [B, K, D] causal last-token readout

    def decode_from_w(self, w: torch.Tensor, couple_alpha: float = 1.0):
        """STRICT ZERO-BYPASS DECODER: depends ONLY on w."""
        b_ex = self.b_exec(w)
        cons_logits = self.cons_head(b_ex)
        if self.zero_cons_coupling or couple_alpha == 0.0:
            e_c = torch.zeros(w.size(0), 16, dtype=w.dtype, device=w.device)
        else:
            e_c = couple_alpha * self.cons_gate(b_ex) * self.cons_embed(F.softmax(cons_logits, dim=-1))
        act_logits = self.act_head(torch.cat([b_ex, e_c], dim=-1))
        return act_logits, cons_logits

    def _slot_attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                     mask_specialist: torch.Tensor = None):
        # q: [B, d_reg], k, v: [B, K, d_reg]
        scores = torch.einsum("bd,bkd->bk", q, k) / math.sqrt(self.d_reg)
        if mask_specialist is not None:
            b_idx = torch.arange(q.size(0), device=q.device)
            scores = scores.clone()
            scores[b_idx, mask_specialist] = -1e9
        attn = F.softmax(scores, dim=-1)
        return torch.einsum("bk,bkd->bd", attn, v)

    def step(self, ch_toks: torch.Tensor, pa_tok: torch.Tensor, state, *,
             couple_alpha: float = 1.0,
             zero_w_out: bool = False,
             zero_td: bool = False,
             mask_specialist: torch.Tensor = None,
             replace_spec_state: tuple = None):
        w_prev, b_td_prev = state
        h_spec = self.encode_specialists(ch_toks, b_td_prev, zero_td=zero_td)  # [B, K, D]

        if replace_spec_state is not None:
            # replace_spec_state = (k_idx [B], donor_h_spec [B, K, D])
            k_idx, donor_h = replace_spec_state
            b_idx = torch.arange(h_spec.size(0), device=h_spec.device)
            h_spec = h_spec.clone()
            h_spec[b_idx, k_idx] = donor_h[b_idx, k_idx]

        r_s1, r_s2, r_ctx = w_prev.split(self.d_reg, dim=-1)

        att_s1 = self._slot_attend(self.q_s1(r_s1), self.k_s1(h_spec), self.v_s1(h_spec), mask_specialist)
        att_s2 = self._slot_attend(self.q_s2(r_s2), self.k_s2(h_spec), self.v_s2(h_spec), mask_specialist)
        att_ctx = self._slot_attend(self.q_ctx(r_ctx), self.k_ctx(h_spec), self.v_ctx(h_spec), mask_specialist)

        if pa_tok is None:
            pa_emb = torch.zeros(w_prev.size(0), self.d_reg, dtype=w_prev.dtype, device=w_prev.device)
        else:
            pa_emb = self.pa_proj(self.tok_emb(pa_tok))

        r_s1_n = self.gru_s1(torch.cat([att_s1, pa_emb], dim=-1), r_s1)
        r_s2_n = self.gru_s2(torch.cat([att_s2, pa_emb], dim=-1), r_s2)
        r_ctx_n = self.gru_ctx(torch.cat([att_s1, att_s2, att_ctx, pa_emb], dim=-1), r_ctx)

        w_next = torch.cat([r_s1_n, r_s2_n, r_ctx_n], dim=-1)
        w_out = torch.zeros_like(w_next) if zero_w_out else w_next
        act_logits, cons_logits = self.decode_from_w(w_out, couple_alpha=couple_alpha)
        b_td_next = self.b_td_net(w_out)
        return act_logits, cons_logits, (w_next, b_td_next), h_spec


class StandardCausalTransformer(nn.Module):
    """
    Arms: T_causal_step (step-local, zero recurrence) and T_causal_fullctx (full episode KV context).
    Standard 3-layer causal Transformer with RoPE and RMSNorm, parameter-matched to T_ws_native.
    """
    def __init__(self, d_model: int = 64, n_layers: int = 3, n_heads: int = 4, d_ff: int = 264):
        super().__init__()
        self.d_model = d_model
        self.head_dim = d_model // n_heads
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.blocks = nn.ModuleList([
            RoPETransformerBlock(d_model, n_heads, d_ff, causal=True) for _ in range(n_layers)
        ])
        self.final_norm = RMSNorm(d_model)
        self.exec_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.cons_head = nn.Linear(d_model, N_CONS)
        self.cons_embed = nn.Sequential(nn.Linear(N_CONS, 16), nn.GELU())
        self.cons_gate = nn.Sequential(nn.Linear(d_model, 16), nn.Sigmoid())
        self.act_head = nn.Linear(d_model + 16, N_ACT)

        self.register_buffer("_rope_cos", torch.empty(0), persistent=False)
        self.register_buffer("_rope_sin", torch.empty(0), persistent=False)

    def _get_rope(self, L: int, device: torch.device):
        if self._rope_cos.numel() == 0 or self._rope_cos.size(0) < L or self._rope_cos.device != device:
            cos, sin = build_rope_cache(max(256, L), self.head_dim, device)
            self._rope_cos = cos
            self._rope_sin = sin
        return self._rope_cos, self._rope_sin

    def decode_hidden(self, h: torch.Tensor, couple_alpha: float = 1.0):
        # h: [..., D]
        b_ex = self.exec_head(h)
        cons_logits = self.cons_head(b_ex)
        if couple_alpha == 0.0:
            e_c = torch.zeros(*h.shape[:-1], 16, dtype=h.dtype, device=h.device)
        else:
            e_c = couple_alpha * self.cons_gate(b_ex) * self.cons_embed(F.softmax(cons_logits, dim=-1))
        act_logits = self.act_head(torch.cat([b_ex, e_c], dim=-1))
        return act_logits, cons_logits

    def forward_seq(self, tokens: torch.Tensor, dec_positions=None, couple_alpha: float = 1.0,
                    swap_layer1_pos: tuple = None):
        """
        tokens: [B, L]
        dec_positions: list[int] or None (if None, read from last token -1)
        swap_layer1_pos: optional (pos_idx: int, donor_h_at_pos: [B, D]) injected after block 0
        """
        B, L = tokens.shape
        x = self.tok_emb(tokens)
        cos, sin = self._get_rope(L, x.device)
        h_after_b0 = None
        for idx, blk in enumerate(self.blocks):
            x = blk(x, cos, sin)
            if idx == 0:
                h_after_b0 = x
                if swap_layer1_pos is not None:
                    pos_idx, donor_vec = swap_layer1_pos
                    x = x.clone()
                    x[:, pos_idx, :] = donor_vec
        x = self.final_norm(x)
        if dec_positions is None:
            h_dec = x[:, -1, :]
        else:
            h_dec = x[:, dec_positions, :]
        act_logits, cons_logits = self.decode_hidden(h_dec, couple_alpha=couple_alpha)
        return act_logits, cons_logits, h_after_b0


class LocalPermRecurrentTransformer(nn.Module):
    """
    Arm: T_local_perm.
    Channel-local 2-layer RoPE Transformer specialist encoder + per-channel local recurrent GRUs
    (K * 40 = 240 aggregate local recurrent dims, 2.5x larger than T_ws_native's 96 dims) with
    fixed ring-neighbor permutation (k -> (k+1) % 6) and additive local readout. No global hub.
    """
    def __init__(self, d_model: int = 64, n_layers: int = 2, n_heads: int = 4, d_ff: int = 232, d_loc: int = 40):
        super().__init__()
        self.d_model = d_model
        self.d_loc = d_loc
        self.head_dim = d_model // n_heads

        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.enc_blocks = nn.ModuleList([
            RoPETransformerBlock(d_model, n_heads, d_ff, causal=True) for _ in range(n_layers)
        ])
        self.enc_norm = RMSNorm(d_model)

        self.h0 = nn.Parameter(torch.randn(1, K, d_loc) * 0.05)
        self.enc_to_loc = nn.Linear(d_model, d_loc)
        self.ring_proj = nn.Linear(d_loc, d_loc)
        self.loc_gru = nn.GRUCell(2 * d_loc, d_loc)

        self.exec_loc = nn.Sequential(
            nn.Linear(d_loc, d_loc),
            nn.LayerNorm(d_loc),
            nn.GELU(),
        )
        self.cons_head = nn.Linear(d_loc, N_CONS)
        self.cons_embed = nn.Sequential(nn.Linear(N_CONS, 16), nn.GELU())
        self.act_head = nn.Linear(d_loc + 16, N_ACT)

        self.register_buffer("_rope_cos", torch.empty(0), persistent=False)
        self.register_buffer("_rope_sin", torch.empty(0), persistent=False)

    def _get_rope(self, L: int, device: torch.device):
        if self._rope_cos.numel() == 0 or self._rope_cos.size(0) < L or self._rope_cos.device != device:
            cos, sin = build_rope_cache(max(64, L), self.head_dim, device)
            self._rope_cos = cos
            self._rope_sin = sin
        return self._rope_cos, self._rope_sin

    def init_state(self, B: int, device: torch.device):
        return self.h0.expand(B, K, self.d_loc).clone()

    def step(self, ch_toks: torch.Tensor, state: torch.Tensor, couple_alpha: float = 1.0):
        B, K_ch, L_ch = ch_toks.shape
        x = self.tok_emb(ch_toks).reshape(B * K_ch, L_ch, self.d_model)
        cos, sin = self._get_rope(L_ch, x.device)
        for blk in self.enc_blocks:
            x = blk(x, cos, sin)
        h_enc = self.enc_norm(x).view(B, K_ch, L_ch, self.d_model)[:, :, -1, :]  # [B, K, D]

        loc_in = self.enc_to_loc(h_enc)  # [B, K, d_loc]
        ring_msg = self.ring_proj(torch.roll(state, shifts=1, dims=1))  # fixed k-1 -> k ring
        gru_in = torch.cat([loc_in, ring_msg], dim=-1).reshape(B * K_ch, 2 * self.d_loc)
        h_next = self.loc_gru(gru_in, state.reshape(B * K_ch, self.d_loc)).view(B, K_ch, self.d_loc)

        b_ex = self.exec_loc(h_next)  # [B, K, d_loc]
        cons_logits_k = self.cons_head(b_ex)  # [B, K, 4]
        cons_logits = cons_logits_k.mean(dim=1)
        if couple_alpha == 0.0:
            e_c = torch.zeros(B, K_ch, 16, dtype=h_next.dtype, device=h_next.device)
        else:
            e_c = couple_alpha * self.cons_embed(F.softmax(cons_logits_k, dim=-1))
        act_logits = self.act_head(torch.cat([b_ex, e_c], dim=-1)).mean(dim=1)
        return act_logits, cons_logits, h_next


def build_model(arm: str, device: torch.device) -> nn.Module:
    if arm == "T_ws_native":
        m = WorkspaceNativeTransformer(zero_cons_coupling=False)
    elif arm == "T_detached_cons":
        m = WorkspaceNativeTransformer(zero_cons_coupling=True)
    elif arm in ("T_causal_step", "T_causal_fullctx"):
        m = StandardCausalTransformer(d_model=64, n_layers=3, n_heads=4, d_ff=284)
    elif arm == "T_local_perm":
        m = LocalPermRecurrentTransformer(d_model=64, n_layers=2, n_heads=4, d_ff=316, d_loc=64)
    else:
        raise ValueError(f"Unknown arm: {arm}")
    return m.to(device)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Episode Execution (Unified Closed-Loop Rollout across All 5 Arms)
# ---------------------------------------------------------------------------
def run_episode_batch(arm: str, model: nn.Module, batch: LGDMHCCBatch, *,
                      teacher_force_prob: float = 0.0,
                      couple_alpha: float = 1.0,
                      eval_mode: bool = False,
                      zero_w_out: bool = False,
                      zero_td: bool = False,
                      lesion_recurrence_t: int = -1,
                      shuffle_recurrence_t: int = -1,
                      mask_s2_from_t: int = -1,
                      rng: np.random.Generator = None):
    B, T, dev = batch.B, batch.T, batch.device
    s1 = batch.s1_init.clone()
    s2 = batch.s2_init.clone()
    h = batch.h0.clone()

    flat_cue, ch_cue = batch.make_cue_tokens()

    # Special fast-exact autoregressive path for T_causal_fullctx
    if arm == "T_causal_fullctx":
        seq_parts = [flat_cue]
        dec_positions = []
        a_stars, c_stars = [], []
        prev_act = None
        cur_len = flat_cue.size(1)

        # Rollout actions step-by-step (no_grad if building full sequence for 1-pass training backprop)
        with torch.no_grad():
            for t in range(1, T):
                flat_t, _, _ = batch.make_step_tokens(t, prev_act)
                a_star, c_star, a_nom, u_star, _ = batch.compute_targets(t, s1, s2, h)
                seq_parts.append(flat_t)
                cur_len += flat_t.size(1)
                dec_positions.append(cur_len - 1)
                a_stars.append(a_star)
                c_stars.append(c_star)

                use_tf = (not eval_mode) and (teacher_force_prob > 0.0) and (rng.random() < teacher_force_prob)
                if use_tf:
                    exec_act = a_star
                else:
                    full_so_far = torch.cat(seq_parts, dim=1)
                    a_log_t, _, _ = model.forward_seq(full_so_far, dec_positions=None, couple_alpha=couple_alpha)
                    exec_act = a_log_t.argmax(dim=-1)

                s1, s2, h = batch.step_state(exec_act, s1, s2, h, a_nom, u_star)
                prev_act = exec_act

        full_seq = torch.cat(seq_parts, dim=1)
        act_logits_all, cons_logits_all, _ = model.forward_seq(
            full_seq, dec_positions=dec_positions, couple_alpha=couple_alpha
        )  # [B, T-1, N_ACT], [B, T-1, N_CONS]
        a_star_mat = torch.stack(a_stars, dim=1)  # [B, T-1]
        c_star_mat = torch.stack(c_stars, dim=1)

        pred_a = act_logits_all.argmax(dim=-1)
        pred_c = cons_logits_all.argmax(dim=-1)
        act_mat = (pred_a == a_star_mat).float()
        cons_mat = (pred_c == c_star_mat).float()
        joint_mat = act_mat * cons_mat

        if not eval_mode:
            act_loss = F.cross_entropy(act_logits_all.reshape(-1, N_ACT), a_star_mat.reshape(-1))
            cons_loss = F.cross_entropy(cons_logits_all.reshape(-1, N_CONS), c_star_mat.reshape(-1))
            return act_loss, cons_loss, act_mat, cons_mat, joint_mat
        extra = {
            "act_logit_max_std": float(act_logits_all.std(dim=0).max().item()),
            "cons_logit_max_std": float(cons_logits_all.std(dim=0).max().item()),
            "act_maj_freq": float(torch.bincount(a_star_mat.reshape(-1), minlength=N_ACT).float().max().item() / (B * (T - 1))),
            "cons_maj_freq": float(torch.bincount(c_star_mat.reshape(-1), minlength=N_CONS).float().max().item() / (B * (T - 1))),
        }
        return act_mat, cons_mat, joint_mat, extra

    # Step-by-step path for T_ws_native, T_detached_cons, T_local_perm, T_causal_step
    if arm in ("T_ws_native", "T_detached_cons"):
        state = model.init_state(B, dev)
        _, _, state, _ = model.step(ch_cue, None, state, couple_alpha=couple_alpha, zero_w_out=zero_w_out, zero_td=zero_td)
    elif arm == "T_local_perm":
        state = model.init_state(B, dev)
        _, _, state = model.step(ch_cue, state, couple_alpha=couple_alpha)
    else:
        state = None

    prev_act = None
    total_act_loss = 0.0
    total_cons_loss = 0.0
    act_correct_steps, cons_correct_steps, joint_correct_steps = [], [], []
    act_logits_list, cons_logits_list, a_star_list, c_star_list = [], [], [], []

    for t in range(1, T):
        if arm in ("T_ws_native", "T_detached_cons"):
            if lesion_recurrence_t == t:
                w_p, b_p = state
                state = (torch.zeros_like(w_p), torch.zeros_like(b_p))
            elif shuffle_recurrence_t == t:
                w_p, b_p = state
                perm = torch.from_numpy(rng.permutation(B)).to(dev)
                state = (w_p[perm], b_p[perm])

        flat_t, ch_t, pa_tok = batch.make_step_tokens(t, prev_act)
        a_star, c_star, a_nom, u_star, _ = batch.compute_targets(t, s1, s2, h)

        if arm in ("T_ws_native", "T_detached_cons"):
            mask_sp = s2 if (mask_s2_from_t > 0 and t >= mask_s2_from_t) else None
            act_logits, cons_logits, state, _ = model.step(
                ch_t, pa_tok, state,
                couple_alpha=couple_alpha,
                zero_w_out=zero_w_out,
                zero_td=zero_td,
                mask_specialist=mask_sp,
            )
        elif arm == "T_local_perm":
            act_logits, cons_logits, state = model.step(ch_t, state, couple_alpha=couple_alpha)
        elif arm == "T_causal_step":
            act_logits, cons_logits, _ = model.forward_seq(flat_t, dec_positions=None, couple_alpha=couple_alpha)

        if not eval_mode:
            total_act_loss = total_act_loss + F.cross_entropy(act_logits, a_star)
            total_cons_loss = total_cons_loss + F.cross_entropy(cons_logits, c_star)
        else:
            act_logits_list.append(act_logits)
            cons_logits_list.append(cons_logits)
            a_star_list.append(a_star)
            c_star_list.append(c_star)

        pred_a = act_logits.argmax(dim=-1)
        pred_c = cons_logits.argmax(dim=-1)
        a_ok = (pred_a == a_star).float()
        c_ok = (pred_c == c_star).float()
        j_ok = a_ok * c_ok
        act_correct_steps.append(a_ok)
        cons_correct_steps.append(c_ok)
        joint_correct_steps.append(j_ok)

        if (not eval_mode) and (teacher_force_prob > 0.0) and (rng.random() < teacher_force_prob):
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
        "act_logit_max_std": float(torch.stack(act_logits_list, dim=1).std(dim=0).max().item()),
        "cons_logit_max_std": float(torch.stack(cons_logits_list, dim=1).std(dim=0).max().item()),
        "act_maj_freq": float(torch.bincount(torch.cat(a_star_list), minlength=N_ACT).float().max().item() / (B * (T - 1))),
        "cons_maj_freq": float(torch.bincount(torch.cat(c_star_list), minlength=N_CONS).float().max().item() / (B * (T - 1))),
    }
    return act_mat, cons_mat, joint_mat, extra


# ---------------------------------------------------------------------------
# Training & Evaluation Helpers
# ---------------------------------------------------------------------------
def train_model(arm: str, seed: int, steps: int, batch_size: int, lr: float, device: torch.device):
    set_seed(seed * 100 + 7)
    rng = np.random.default_rng(seed * 1000 + 13)
    model = build_model(arm, device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    t0 = time.time()
    model.train()
    tf_end1 = int(0.45 * steps)
    tf_span = max(1, int(0.25 * steps))
    couple_ramp = max(1, int(0.25 * steps))
    warmup = min(100, max(1, steps // 15))

    for step in range(1, steps + 1):
        if step <= warmup:
            cur_lr = lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        tf_prob = 1.0 if step <= tf_end1 else max(0.0, 1.0 - (step - tf_end1) / tf_span)
        couple_alpha = min(1.0, step / couple_ramp)
        batch = LGDMHCCBatch(batch_size, T_ID, ID_PAIRS, rng, device)
        opt.zero_grad()
        act_loss, cons_loss, _, _, _ = run_episode_batch(
            arm, model, batch, teacher_force_prob=tf_prob, couple_alpha=couple_alpha, eval_mode=False, rng=rng
        )
        loss = act_loss + 1.0 * cons_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    elapsed = time.time() - t0
    check_mps_memory_guard(device)
    model.eval()
    return model, elapsed


@torch.no_grad()
def evaluate_model(arm: str, model: nn.Module, T: int, pairs: list, n_episodes: int,
                   eval_seed: int, device: torch.device, **kwargs):
    rng = np.random.default_rng(eval_seed)
    batch = LGDMHCCBatch(n_episodes, T, pairs, rng, device)
    act_mat, cons_mat, joint_mat, extra = run_episode_batch(
        arm, model, batch, teacher_force_prob=0.0, couple_alpha=1.0, eval_mode=True, rng=rng, **kwargs
    )
    act_ep = act_mat.mean(dim=1).cpu().numpy()
    cons_ep = cons_mat.mean(dim=1).cpu().numpy()
    joint_ep = joint_mat.mean(dim=1).cpu().numpy()
    ep_succ = (joint_mat.min(dim=1).values > 0.5).float().cpu().numpy()
    post_t3_joint = joint_mat[:, 2:].mean(dim=1).cpu().numpy() if T >= 4 else joint_ep
    return {
        "act_acc": float(act_ep.mean()),
        "cons_acc": float(cons_ep.mean()),
        "joint_acc": float(joint_ep.mean()),
        "ep_success": float(ep_succ.mean()),
        "post_t3_joint": float(post_t3_joint.mean()),
        "act_ep": act_ep,
        "cons_ep": cons_ep,
        "joint_ep": joint_ep,
        "ep_succ_ep": ep_succ,
        "post_t3_ep": post_t3_joint,
        **extra,
    }


# ---------------------------------------------------------------------------
# MC4: Tightened Fixed-Input, Answer-Changing Ground-Truth Counterfactuals
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_mc4_counterfactuals(ws_model: WorkspaceNativeTransformer,
                            fullctx_model: StandardCausalTransformer,
                            eval_seed: int, device: torch.device, pool_size: int = 1024):
    """
    Constructs paired episodes (A, B) with IDENTICAL t=3 token observations and
    STRICTLY DIFFERENT ground-truth targets ((a*_A, c*_A) != (a*_B, c*_B)).
    Evaluates at t=3:
      - MC4a (T_ws_native): swap ONLY w_2 (memory), holding t=3 tokens & b_td_2 fixed -> match target_B
      - MC4b (T_ws_native): swap ONLY b_td_2 (top-down broadcast), holding w_2 & t=3 tokens fixed -> match target_B & shift from A
      - Sham (T_ws_native): swap ONLY 1 non-active distractor specialist's encoder state -> match target_B & shift from A
      - Descriptive (T_causal_fullctx):
          (i) single boundary-token swap (layer 1 residual stream at end of t=2 <DEC>) -> match target_B
          (ii) full KV prefix swap (entire t=0..2 token history) -> match target_B
    """
    rng = np.random.default_rng(eval_seed)
    batch_A = LGDMHCCBatch(pool_size, T_ID, ID_PAIRS, rng, device)
    batch_B = LGDMHCCBatch(pool_size, T_ID, ID_PAIRS, rng, device)

    def rollout_to_t2_ws(batch: LGDMHCCBatch):
        B = batch.B
        s1, s2, h = batch.s1_init.clone(), batch.s2_init.clone(), batch.h0.clone()
        state = ws_model.init_state(B, device)
        _, ch_cue = batch.make_cue_tokens()
        _, _, state, _ = ws_model.step(ch_cue, None, state, couple_alpha=1.0)
        prev_act = None
        for t in (1, 2):
            _, ch_t, pa_tok = batch.make_step_tokens(t, prev_act)
            a_star, c_star, a_nom, u_star, _ = batch.compute_targets(t, s1, s2, h)
            act_log, _, state, _ = ws_model.step(ch_t, pa_tok, state, couple_alpha=1.0)
            exec_act = act_log.argmax(dim=-1)
            s1, s2, h = batch.step_state(exec_act, s1, s2, h, a_nom, u_star)
            prev_act = exec_act
        return state, s1, s2, h, prev_act

    (w2_A, btd2_A), s1_A, s2_A, h_A, pa3_A = rollout_to_t2_ws(batch_A)
    (w2_B, btd2_B), s1_B, s2_B, h_B, _ = rollout_to_t2_ws(batch_B)

    # Shared fixed t=3 input: episode A's v_3, u_3, and prev_act_3
    v3_shared = batch_A.v[:, 3, :]
    u3_shared = batch_A.u[:, 3, :]
    flat3_shared, ch3_shared, pa3_tok = batch_A.make_step_tokens(3, pa3_A, v_override=v3_shared, u_override=u3_shared)

    # Ground-truth targets on the IDENTICAL t=3 input for A's latent state vs B's latent state
    aA_gt, cA_gt, _, _, _ = batch_A.compute_targets(3, s1_A, s2_A, h_A, v_override=v3_shared, u_override=u3_shared)
    aB_gt, cB_gt, _, _, _ = batch_B.compute_targets(3, s1_B, s2_B, h_B, v_override=v3_shared, u_override=u3_shared)

    # Strictly answer-changing pairs
    diff_mask = (aA_gt != aB_gt) | (cA_gt != cB_gt)
    idx = torch.nonzero(diff_mask, as_tuple=False).squeeze(-1)
    n_pairs = int(idx.numel())

    # Slice to valid answer-changing pairs
    w2_A, btd2_A = w2_A[idx], btd2_A[idx]
    w2_B, btd2_B = w2_B[idx], btd2_B[idx]
    ch3_s, pa3_s = ch3_shared[idx], pa3_tok[idx]
    aA_gt, cA_gt = aA_gt[idx], cA_gt[idx]
    aB_gt, cB_gt = aB_gt[idx], cB_gt[idx]
    s1_A_v, s2_A_v = s1_A[idx], s2_A[idx]
    s1_B_v, s2_B_v = s1_B[idx], s2_B[idx]

    # Pick a non-active distractor specialist k_dist not in {s1_A, s2_A, s1_B, s2_B} for each pair
    k_dist = torch.zeros(n_pairs, dtype=torch.long, device=device)
    s1a_c, s2a_c = s1_A_v.cpu().numpy(), s2_A_v.cpu().numpy()
    s1b_c, s2b_c = s1_B_v.cpu().numpy(), s2_B_v.cpu().numpy()
    k_list = []
    for i in range(n_pairs):
        forbidden = {int(s1a_c[i]), int(s2a_c[i]), int(s1b_c[i]), int(s2b_c[i])}
        avail = [k for k in range(K) if k not in forbidden]
        k_list.append(avail[0])
    k_dist = torch.tensor(k_list, dtype=torch.long, device=device)

    # 1) Baseline A
    a_base, c_base, _, h_spec_A = ws_model.step(ch3_s, pa3_s, (w2_A, btd2_A), couple_alpha=1.0)
    pred_a_base, pred_c_base = a_base.argmax(-1), c_base.argmax(-1)
    base_match_A = ((pred_a_base == aA_gt) & (pred_c_base == cA_gt)).float().cpu().numpy()
    base_match_B = ((pred_a_base == aB_gt) & (pred_c_base == cB_gt)).float().cpu().numpy()

    # Donor B specialist states on shared input (for matched sham)
    _, _, _, h_spec_B = ws_model.step(ch3_s, pa3_s, (w2_B, btd2_B), couple_alpha=1.0)

    # 2) MC4a: Memory-only swap (w2_B, btd2_A)
    a_mem, c_mem, _, _ = ws_model.step(ch3_s, pa3_s, (w2_B, btd2_A), couple_alpha=1.0)
    pred_a_mem, pred_c_mem = a_mem.argmax(-1), c_mem.argmax(-1)
    mem_match_B = ((pred_a_mem == aB_gt) & (pred_c_mem == cB_gt)).float().cpu().numpy()
    mem_act_B = (pred_a_mem == aB_gt).float().cpu().numpy()
    mem_cons_B = (pred_c_mem == cB_gt).float().cpu().numpy()

    # 3) MC4b: Independent top-down broadcast-only swap (w2_A, btd2_B)
    a_td, c_td, _, _ = ws_model.step(ch3_s, pa3_s, (w2_A, btd2_B), couple_alpha=1.0)
    pred_a_td, pred_c_td = a_td.argmax(-1), c_td.argmax(-1)
    td_match_B = ((pred_a_td == aB_gt) & (pred_c_td == cB_gt)).float().cpu().numpy()
    td_shift_from_A = ((pred_a_td != pred_a_base) | (pred_c_td != pred_c_base)).float().cpu().numpy()

    # 4) Matched sham swap: replace 1 distractor specialist encoder hidden state from B into A
    a_sham, c_sham, _, _ = ws_model.step(
        ch3_s, pa3_s, (w2_A, btd2_A), couple_alpha=1.0,
        replace_spec_state=(k_dist, h_spec_B),
    )
    pred_a_sham, pred_c_sham = a_sham.argmax(-1), c_sham.argmax(-1)
    sham_match_B = ((pred_a_sham == aB_gt) & (pred_c_sham == cB_gt)).float().cpu().numpy()
    sham_shift_from_A = ((pred_a_sham != pred_a_base) | (pred_c_sham != pred_c_base)).float().cpu().numpy()

    # 5) Descriptive Localization Comparison on T_causal_fullctx (same batch_A, batch_B)
    def rollout_to_t2_fullctx(batch: LGDMHCCBatch):
        B = batch.B
        s1, s2, h = batch.s1_init.clone(), batch.s2_init.clone(), batch.h0.clone()
        flat_cue, _ = batch.make_cue_tokens()
        parts = [flat_cue]
        prev_act = None
        for t in (1, 2):
            flat_t, _, _ = batch.make_step_tokens(t, prev_act)
            _, _, a_nom, u_star, _ = batch.compute_targets(t, s1, s2, h)
            parts.append(flat_t)
            seq_so_far = torch.cat(parts, dim=1)
            a_log, _, _ = fullctx_model.forward_seq(seq_so_far, dec_positions=None, couple_alpha=1.0)
            exec_act = a_log.argmax(dim=-1)
            s1, s2, h = batch.step_state(exec_act, s1, s2, h, a_nom, u_star)
            prev_act = exec_act
        prefix = torch.cat(parts, dim=1)  # length 37 + 21 + 21 = 79
        return prefix, s1, s2, h, prev_act

    pref_A, fc_s1A, fc_s2A, fc_hA, fc_pa3A = rollout_to_t2_fullctx(batch_A)
    pref_B, fc_s1B, fc_s2B, fc_hB, _ = rollout_to_t2_fullctx(batch_B)

    fc_flat3, _, _ = batch_A.make_step_tokens(3, fc_pa3A, v_override=v3_shared, u_override=u3_shared)
    fc_aA, fc_cA, _, _, _ = batch_A.compute_targets(3, fc_s1A, fc_s2A, fc_hA, v_override=v3_shared, u_override=u3_shared)
    fc_aB, fc_cB, _, _, _ = batch_B.compute_targets(3, fc_s1B, fc_s2B, fc_hB, v_override=v3_shared, u_override=u3_shared)
    fc_idx = torch.nonzero((fc_aA != fc_aB) | (fc_cA != fc_cB), as_tuple=False).squeeze(-1)

    seq_A = torch.cat([pref_A[fc_idx], fc_flat3[fc_idx]], dim=1)
    seq_B = torch.cat([pref_B[fc_idx], fc_flat3[fc_idx]], dim=1)
    fc_aB_v, fc_cB_v = fc_aB[fc_idx], fc_cB[fc_idx]
    boundary_pos = pref_A.size(1) - 1  # last token (<DEC>) of step t=2

    a_fc_B, c_fc_B, h_b0_B = fullctx_model.forward_seq(seq_B, dec_positions=None, couple_alpha=1.0)
    fullctx_prefix_match_B = ((a_fc_B.argmax(-1) == fc_aB_v) & (c_fc_B.argmax(-1) == fc_cB_v)).float().cpu().numpy()

    donor_boundary_vec = h_b0_B[:, boundary_pos, :]
    a_fc_single, c_fc_single, _ = fullctx_model.forward_seq(
        seq_A, dec_positions=None, couple_alpha=1.0,
        swap_layer1_pos=(boundary_pos, donor_boundary_vec),
    )
    fullctx_single_pos_match_B = ((a_fc_single.argmax(-1) == fc_aB_v) & (c_fc_single.argmax(-1) == fc_cB_v)).float().cpu().numpy()

    return {
        "n_pairs": n_pairs,
        "base_match_A": base_match_A,
        "base_match_B": base_match_B,
        "mem_match_B": mem_match_B,
        "mem_act_B": mem_act_B,
        "mem_cons_B": mem_cons_B,
        "td_match_B": td_match_B,
        "td_shift_from_A": td_shift_from_A,
        "sham_match_B": sham_match_B,
        "sham_shift_from_A": sham_shift_from_A,
        "fullctx_n_pairs": int(fc_idx.numel()),
        "fullctx_single_pos_match_B": fullctx_single_pos_match_B,
        "fullctx_prefix_match_B": fullctx_prefix_match_B,
    }


# ---------------------------------------------------------------------------
# Paired Episode Bootstrap & Holm-Bonferroni
# ---------------------------------------------------------------------------
def paired_bootstrap_ci(diffs_per_seed: list, B: int = 2000, boot_seed: int = 20261219):
    rng = np.random.default_rng(boot_seed)
    n_seeds = len(diffs_per_seed)
    seed_means = np.array([float(np.mean(d)) for d in diffs_per_seed])
    obs_mean = float(seed_means.mean())

    boot_means = np.empty(B, dtype=np.float64)
    for b in range(B):
        s_vals = 0.0
        for d in diffs_per_seed:
            n = len(d)
            idx = rng.integers(0, n, size=n)
            s_vals += float(d[idx].mean())
        boot_means[b] = s_vals / n_seeds

    ci_lo = float(np.percentile(boot_means, 2.5))
    ci_hi = float(np.percentile(boot_means, 97.5))
    # One-sided p-value for H0: mean <= 0
    p_one = float((np.sum(boot_means <= 0.0) + 1) / (B + 1))
    n_pos = int(np.sum(seed_means > 0.0))
    return {
        "mean": obs_mean,
        "ci95": [ci_lo, ci_hi],
        "p_one_sided": p_one,
        "per_seed": [float(x) for x in seed_means],
        "seeds_positive": f"{n_pos}/{n_seeds}",
    }


def holm_adjust(contrasts: dict, alpha: float = 0.05):
    keys = list(contrasts.keys())
    m = len(keys)
    order = sorted(keys, key=lambda k: contrasts[k]["p_one_sided"])
    running_max = 0.0
    for rank, k in enumerate(order):
        adj = min(1.0, contrasts[k]["p_one_sided"] * (m - rank))
        running_max = max(running_max, adj)
        contrasts[k]["p_holm"] = float(running_max)
        n_pos, n_tot = map(int, contrasts[k]["seeds_positive"].split("/"))
        contrasts[k]["pass"] = bool(
            (contrasts[k]["p_holm"] < alpha)
            and (contrasts[k]["ci95"][0] > 0.0)
            and (n_pos == n_tot)
        )
    return contrasts


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="1-seed development smoke run (seed=2)")
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--eval-episodes", type=int, default=512)
    args = parser.parse_args()

    torch.set_num_threads(2)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    os.makedirs(OUT_DIR, exist_ok=True)

    if args.smoke:
        run_kind = "smoke_development_only"
        seeds = [2]
        steps = args.steps
        eval_eps = 256
        id_rng_base, ood_rng_base, mc2_rng_base, mc4_rng_base = 12000, 22000, 32000, 42000
        log_path = os.path.join(OUT_DIR, "smoke_run.log")
        sum_path = os.path.join(OUT_DIR, "smoke_summary.json")
    else:
        run_kind = "confirmatory"
        seeds = [300, 301, 302, 303, 304]
        steps = args.steps
        eval_eps = args.eval_episodes
        id_rng_base, ood_rng_base, mc2_rng_base, mc4_rng_base = 53000, 63000, 73000, 83000
        log_path = os.path.join(OUT_DIR, "run.log")
        sum_path = os.path.join(OUT_DIR, "summary.json")

    logf = open(log_path, "w")

    def log(msg: str):
        line = f"[{now_eet()}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    head = git_head()
    assert head == EXPECTED_HEAD, f"HEAD mismatch: {head} != {EXPECTED_HEAD}"
    prereg_sha = sha256_file(PREREG_PATH)
    script_sha = sha256_file(os.path.abspath(__file__))

    log(f"=== Pillar 3: v3_transformer_bridge ({run_kind}) ===")
    log(f"device={device} | torch={torch.__version__} | threads={torch.get_num_threads()}")
    log(f"HEAD={head} | prereg_sha={prereg_sha[:16]}... | script_sha={script_sha[:16]}...")
    log(f"seeds={seeds} | steps={steps} | batch_size={args.batch_size} | lr={args.lr} | eval_eps={eval_eps}")

    # Verify parameter parity across all 5 arms
    param_counts = {}
    for arm in ARMS:
        m = build_model(arm, torch.device("cpu"))
        param_counts[arm] = count_params(m)
        del m
    ws_p = param_counts["T_ws_native"]
    for arm, p in param_counts.items():
        pct = 100.0 * (p - ws_p) / ws_p
        log(f"  param_count[{arm:18s}] = {p:,d} ({pct:+.2f}% vs T_ws_native)")
    assert param_counts["T_ws_native"] == param_counts["T_detached_cons"]
    assert param_counts["T_causal_step"] == param_counts["T_causal_fullctx"]
    assert max(abs(p - ws_p) / ws_p for p in param_counts.values()) <= 0.02, f"Param parity > 2%: {param_counts}"

    t_start = time.time()
    id_results = {arm: [] for arm in ARMS}
    ood_results = {arm: [] for arm in ARMS}
    train_times = {arm: [] for arm in ARMS}

    mc1_res, mc2_zero_res, mc2_shuf_res, mc3a_res, mc3b_res, mc4_res = [], [], [], [], [], []

    for seed in seeds:
        log(f"--- Seed {seed} ---")
        trained = {}
        for arm in ARMS:
            model, elapsed = train_model(arm, seed, steps, args.batch_size, args.lr, device)
            train_times[arm].append(elapsed)
            id_r = evaluate_model(arm, model, T_ID, ID_PAIRS, eval_eps, id_rng_base + seed, device)
            ood_r = evaluate_model(arm, model, T_OOD, OOD_PAIRS, eval_eps, ood_rng_base + seed, device)
            id_results[arm].append(id_r)
            ood_results[arm].append(ood_r)
            log(f"  [{arm:16s}] train={elapsed:5.1f}s | ID joint={id_r['joint_acc']:.4f} (ep={id_r['ep_success']:.4f}) | OOD(T=10) joint={ood_r['joint_acc']:.4f} (ep={ood_r['ep_success']:.4f})")
            if arm in ("T_ws_native", "T_causal_fullctx"):
                trained[arm] = model
            else:
                del model
            if device.type == "mps":
                torch.mps.empty_cache()

        ws_m = trained["T_ws_native"]
        fc_m = trained["T_causal_fullctx"]

        # Manipulation checks on T_ws_native (same ID eval RNG for paired diffs)
        mc1_r = evaluate_model("T_ws_native", ws_m, T_ID, ID_PAIRS, eval_eps, id_rng_base + seed, device, zero_w_out=True)
        mc2_z = evaluate_model("T_ws_native", ws_m, T_ID, ID_PAIRS, eval_eps, id_rng_base + seed, device, lesion_recurrence_t=3)
        mc2_s = evaluate_model("T_ws_native", ws_m, T_ID, ID_PAIRS, eval_eps, mc2_rng_base + seed, device, shuffle_recurrence_t=3)
        mc2_s_base = evaluate_model("T_ws_native", ws_m, T_ID, ID_PAIRS, eval_eps, mc2_rng_base + seed, device)
        mc3a = evaluate_model("T_ws_native", ws_m, T_ID, ID_PAIRS, eval_eps, id_rng_base + seed, device, zero_td=True)
        mc3b = evaluate_model("T_ws_native", ws_m, T_ID, ID_PAIRS, eval_eps, id_rng_base + seed, device, mask_s2_from_t=1)
        mc4 = run_mc4_counterfactuals(ws_m, fc_m, mc4_rng_base + seed, device, pool_size=1024)

        mc1_res.append(mc1_r)
        mc2_zero_res.append(mc2_z)
        mc2_shuf_res.append((mc2_s_base, mc2_s))
        mc3a_res.append(mc3a)
        mc3b_res.append(mc3b)
        mc4_res.append(mc4)

        log(f"  [MC1 zero-bypass]  act={mc1_r['act_acc']:.4f} (maj={mc1_r['act_maj_freq']:.4f}) cons={mc1_r['cons_acc']:.4f} (maj={mc1_r['cons_maj_freq']:.4f}) max_std={max(mc1_r['act_logit_max_std'], mc1_r['cons_logit_max_std']):.1e}")
        log(f"  [MC2 recurrence]   zero_post_t3={mc2_z['post_t3_joint']:.4f} (base={id_results['T_ws_native'][-1]['post_t3_joint']:.4f}) | shuf_post_t3={mc2_s['post_t3_joint']:.4f} (base={mc2_s_base['post_t3_joint']:.4f})")
        log(f"  [MC3 td & s2]      no_td={mc3a['joint_acc']:.4f} | mask_s2={mc3b['joint_acc']:.4f} (base={id_results['T_ws_native'][-1]['joint_acc']:.4f})")
        log(f"  [MC4 counterfact]  n={mc4['n_pairs']} | mem_B={mc4['mem_match_B'].mean():.4f} | td_B={mc4['td_match_B'].mean():.4f} (shift={mc4['td_shift_from_A'].mean():.4f}) | sham_B={mc4['sham_match_B'].mean():.4f} | fullctx_1pos={mc4['fullctx_single_pos_match_B'].mean():.4f} vs pref={mc4['fullctx_prefix_match_B'].mean():.4f}")

        del trained, ws_m, fc_m
        if device.type == "mps":
            torch.mps.empty_cache()

    wall_sec = time.time() - t_start

    # Aggregate arm summaries
    def agg_arm(res_list):
        keys = ["act_acc", "cons_acc", "joint_acc", "ep_success", "post_t3_joint"]
        out = {}
        for k in keys:
            vals = [r[k] for r in res_list]
            out[k] = {
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "per_seed": [float(v) for v in vals],
            }
        return out

    # Primary contrasts (MC5)
    ctrl_arms = ["T_causal_step", "T_causal_fullctx", "T_local_perm", "T_detached_cons"]
    contrasts_id = {}
    contrasts_ood = {}
    for c_arm in ctrl_arms:
        diffs_id = [id_results["T_ws_native"][i]["joint_ep"] - id_results[c_arm][i]["joint_ep"] for i in range(len(seeds))]
        diffs_ood = [ood_results["T_ws_native"][i]["joint_ep"] - ood_results[c_arm][i]["joint_ep"] for i in range(len(seeds))]
        contrasts_id[f"T_ws_native_vs_{c_arm}"] = paired_bootstrap_ci(diffs_id)
        contrasts_ood[f"T_ws_native_vs_{c_arm}"] = paired_bootstrap_ci(diffs_ood)
    holm_adjust(contrasts_id)
    holm_adjust(contrasts_ood)

    # MC1 verdict
    mc1_max_std = max(max(r["act_logit_max_std"], r["cons_logit_max_std"]) for r in mc1_res)
    mc1_act_drops = [id_results["T_ws_native"][i]["act_acc"] - mc1_res[i]["act_acc"] for i in range(len(seeds))]
    mc1_cons_drops = [id_results["T_ws_native"][i]["cons_acc"] - mc1_res[i]["cons_acc"] for i in range(len(seeds))]
    mc1_pass = bool(
        (mc1_max_std == 0.0)
        and all(mc1_res[i]["act_acc"] <= mc1_res[i]["act_maj_freq"] + 1e-6 for i in range(len(seeds)))
        and all(mc1_res[i]["cons_acc"] <= mc1_res[i]["cons_maj_freq"] + 1e-6 for i in range(len(seeds)))
        and all(d >= 0.40 for d in mc1_act_drops)
        and all(d >= 0.40 for d in mc1_cons_drops)
    )

    # MC2 verdict
    mc2_z_drop = paired_bootstrap_ci([id_results["T_ws_native"][i]["post_t3_ep"] - mc2_zero_res[i]["post_t3_ep"] for i in range(len(seeds))])
    mc2_s_drop = paired_bootstrap_ci([mc2_shuf_res[i][0]["post_t3_ep"] - mc2_shuf_res[i][1]["post_t3_ep"] for i in range(len(seeds))])
    mc2_pass = bool(
        (mc2_z_drop["mean"] > 0.15) and (mc2_z_drop["ci95"][0] > 0.0) and (mc2_z_drop["seeds_positive"] == f"{len(seeds)}/{len(seeds)}")
        and (mc2_s_drop["mean"] > 0.15) and (mc2_s_drop["ci95"][0] > 0.0) and (mc2_s_drop["seeds_positive"] == f"{len(seeds)}/{len(seeds)}")
    )

    # MC3 verdict
    mc3a_drop = paired_bootstrap_ci([id_results["T_ws_native"][i]["joint_ep"] - mc3a_res[i]["joint_ep"] for i in range(len(seeds))])
    mc3b_drop = paired_bootstrap_ci([id_results["T_ws_native"][i]["joint_ep"] - mc3b_res[i]["joint_ep"] for i in range(len(seeds))])
    mc3a_pass = bool((mc3a_drop["ci95"][0] > 0.0) and (mc3a_drop["seeds_positive"] == f"{len(seeds)}/{len(seeds)}"))
    mc3b_pass = bool((mc3b_drop["mean"] >= 0.20) and (mc3b_drop["ci95"][0] > 0.0) and (mc3b_drop["seeds_positive"] == f"{len(seeds)}/{len(seeds)}"))
    mc3_pass = bool(mc3a_pass and mc3b_pass)

    # MC4 verdict
    mc4_mem = paired_bootstrap_ci([r["mem_match_B"] for r in mc4_res])
    mc4_sham = paired_bootstrap_ci([r["sham_match_B"] for r in mc4_res])
    mc4_mem_vs_sham = paired_bootstrap_ci([r["mem_match_B"] - r["sham_match_B"] for r in mc4_res])
    mc4_td_B = paired_bootstrap_ci([r["td_match_B"] for r in mc4_res])
    mc4_td_shift = paired_bootstrap_ci([r["td_shift_from_A"] for r in mc4_res])
    mc4_sham_shift = paired_bootstrap_ci([r["sham_shift_from_A"] for r in mc4_res])
    mc4_td_shift_vs_sham = paired_bootstrap_ci([r["td_shift_from_A"] - r["sham_shift_from_A"] for r in mc4_res])
    mc4_fc_1pos = paired_bootstrap_ci([r["fullctx_single_pos_match_B"] for r in mc4_res])
    mc4_fc_pref = paired_bootstrap_ci([r["fullctx_prefix_match_B"] for r in mc4_res])
    mc4_pass = bool(
        (mc4_mem_vs_sham["mean"] >= 0.30)
        and (mc4_mem_vs_sham["ci95"][0] > 0.0)
        and (mc4_mem_vs_sham["seeds_positive"] == f"{len(seeds)}/{len(seeds)}")
    )

    # MC5 verdict
    mc5_id_pass = all(v["pass"] for v in contrasts_id.values())
    mc5_ood_pass = all(v["pass"] for v in contrasts_ood.values())
    mc5_pass = bool(mc5_id_pass and mc5_ood_pass)

    summary = {
        "meta": {
            "run_kind": run_kind,
            "finished_eet": now_eet(),
            "wall_clock_sec": round(wall_sec, 2),
            "device": str(device),
            "torch_version": torch.__version__,
            "git_head": head,
            "prereg_path": PREREG_PATH,
            "prereg_sha256": prereg_sha,
            "script_path": os.path.abspath(__file__),
            "script_sha256": script_sha,
            "seeds": seeds,
            "eval_rng_bases": {"id": id_rng_base, "ood": ood_rng_base, "mc2": mc2_rng_base, "mc4": mc4_rng_base},
            "steps": steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "eval_episodes": eval_eps,
            "T_ID": T_ID,
            "T_OOD": T_OOD,
            "param_counts": param_counts,
            "train_time_sec_per_arm": {arm: [round(x, 2) for x in train_times[arm]] for arm in ARMS},
        },
        "arms_id": {arm: agg_arm(id_results[arm]) for arm in ARMS},
        "arms_ood": {arm: agg_arm(ood_results[arm]) for arm in ARMS},
        "contrasts_id_joint": contrasts_id,
        "contrasts_ood_joint": contrasts_ood,
        "manipulation_checks": {
            "MC1_zero_bypass": {
                "max_logit_std": mc1_max_std,
                "act_acc_per_seed": [r["act_acc"] for r in mc1_res],
                "act_maj_per_seed": [r["act_maj_freq"] for r in mc1_res],
                "cons_acc_per_seed": [r["cons_acc"] for r in mc1_res],
                "cons_maj_per_seed": [r["cons_maj_freq"] for r in mc1_res],
                "act_drop_per_seed": [float(x) for x in mc1_act_drops],
                "cons_drop_per_seed": [float(x) for x in mc1_cons_drops],
                "pass": mc1_pass,
            },
            "MC2_recurrence_t3": {
                "zero_post_t3_drop": mc2_z_drop,
                "shuffle_post_t3_drop": mc2_s_drop,
                "pass": mc2_pass,
            },
            "MC3_broadcast_and_binding": {
                "MC3a_zero_td_joint_drop": mc3a_drop,
                "MC3a_pass": mc3a_pass,
                "MC3b_mask_s2_joint_drop": mc3b_drop,
                "MC3b_pass": mc3b_pass,
                "pass": mc3_pass,
            },
            "MC4_counterfactual_swaps": {
                "n_pairs_per_seed": [r["n_pairs"] for r in mc4_res],
                "MC4a_mem_swap_match_B": mc4_mem,
                "MC4a_sham_swap_match_B": mc4_sham,
                "MC4a_mem_minus_sham": mc4_mem_vs_sham,
                "MC4b_td_swap_match_B": mc4_td_B,
                "MC4b_td_swap_shift_from_A": mc4_td_shift,
                "MC4b_sham_shift_from_A": mc4_sham_shift,
                "MC4b_td_shift_minus_sham": mc4_td_shift_vs_sham,
                "descriptive_fullctx_n_pairs": [r["fullctx_n_pairs"] for r in mc4_res],
                "descriptive_fullctx_single_pos_match_B": mc4_fc_1pos,
                "descriptive_fullctx_prefix_match_B": mc4_fc_pref,
                "pass": mc4_pass,
            },
            "MC5_control_separation": {
                "id_all_pass": mc5_id_pass,
                "ood_all_pass": mc5_ood_pass,
                "per_contrast_id": {k: v["pass"] for k, v in contrasts_id.items()},
                "per_contrast_ood": {k: v["pass"] for k, v in contrasts_ood.items()},
                "pass": mc5_pass,
            },
        },
    }

    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2)

    log(f"=== VERDICT SUMMARY ({run_kind}, wall={wall_sec:.1f}s) ===")
    log(f"MC1 (zero-bypass):   {'PASS' if mc1_pass else 'FAIL'} (max_std={mc1_max_std:.1e})")
    log(f"MC2 (recurrence):    {'PASS' if mc2_pass else 'FAIL'} (zero_drop={mc2_z_drop['mean']:.4f}, shuf_drop={mc2_s_drop['mean']:.4f})")
    log(f"MC3 (td & binding):  {'PASS' if mc3_pass else 'FAIL'} (MC3a_td={mc3a_drop['mean']:.4f}[{mc3a_pass}], MC3b_s2={mc3b_drop['mean']:.4f}[{mc3b_pass}])")
    log(f"MC4 (counterfact):   {'PASS' if mc4_pass else 'FAIL'} (mem={mc4_mem['mean']:.4f} vs sham={mc4_sham['mean']:.4f}, diff={mc4_mem_vs_sham['mean']:.4f}; td_shift={mc4_td_shift['mean']:.4f}; fullctx_1pos={mc4_fc_1pos['mean']:.4f} vs pref={mc4_fc_pref['mean']:.4f})")
    log(f"MC5 (ID separation): {'PASS' if mc5_id_pass else 'FAIL'} {summary['manipulation_checks']['MC5_control_separation']['per_contrast_id']}")
    log(f"MC5 (OOD separation):{'PASS' if mc5_ood_pass else 'FAIL'} {summary['manipulation_checks']['MC5_control_separation']['per_contrast_ood']}")
    log(f"DONE -> {sum_path}")
    logf.close()


if __name__ == "__main__":
    main()

