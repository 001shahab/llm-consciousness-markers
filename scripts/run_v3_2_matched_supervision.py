#!/usr/bin/env python3
"""
Pillar 3 Matched State-Supervision & Compute-Budget Study (v3.2_matched_supervision)
Target Venue: IEEE Transactions on Artificial Intelligence (IEEE TAI)

Isolates whether the externalized discrete scratchpad itself explains the unseen-pair
compositional gain once state targets, auxiliary state-supervision loss, teacher-forced
exposure, parameter budget, and training budget are matched across architectures, while
explicitly separating predicted-state evaluation (primary) from oracle state replay (diagnostic).

4 Parameter-Matched & Compute-Instrumented Arms (~168k params each, within +/-0.15%):
  1. T_ws_sup_tf           (167,844 params) - Workspace + 4-field state sup + TF state-token injection
  2. T_ws_sup_notf         (167,796 params) - Workspace + 4-field state sup (NO TF state-token injection)
  3. T_causal_cot_matched  (168,021 params) - 3-layer Causal + 4-tok discrete CoT + 4-field state sup + TF
  4. T_causal_sup_noscrat  (167,948 params) - 3-layer Causal + 4-field state sup (NO scratchpad tokens)

Pre-registration: docs/V3_2_MATCHED_SUPERVISION_PREREG.md
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import run_v3_transformer_bridge as v3
import run_v3_1_followup as v31

OUT_DIR = os.path.join(ROOT, "results", "v3_2_matched_supervision")
PREREG_PATH = os.path.join(ROOT, "docs", "V3_2_MATCHED_SUPERVISION_PREREG.md")

K = v3.K
N_ACT = v3.N_ACT
N_CONS = v3.N_CONS
T_ID = v3.T_ID
T_OOD = v3.T_OOD
VOCAB_SIZE = v3.VOCAB_SIZE
TOK_S_BASE = v3.TOK_S_BASE
TOK_RULE_BASE = v3.TOK_RULE_BASE
TOK_HAZ_BASE = v3.TOK_HAZ_BASE
TOK_ACT_BASE = v3.TOK_ACT_BASE
TOK_COT = 35

ID_PAIRS = v3.ID_PAIRS
OOD_PAIRS = v3.OOD_PAIRS

ARMS = [
    "T_ws_sup_tf",
    "T_ws_sup_notf",
    "T_causal_cot_matched",
    "T_causal_sup_noscrat",
]

CELLS = [
    ("T6_fam", T_ID, ID_PAIRS),
    ("T6_unseen", T_ID, OOD_PAIRS),
    ("T10_fam", T_OOD, ID_PAIRS),
    ("T10_unseen", T_OOD, OOD_PAIRS),
]

PRIMARY_CONTRASTS = [
    ("cot_minus_noscrat", "T_causal_cot_matched", "T_causal_sup_noscrat"),
    ("ws_tf_minus_cot", "T_ws_sup_tf", "T_causal_cot_matched"),
    ("ws_notf_minus_cot", "T_ws_sup_notf", "T_causal_cot_matched"),
    ("ws_tf_minus_ws_notf", "T_ws_sup_tf", "T_ws_sup_notf"),
]

SECONDARY_CONTRASTS = [
    ("ws_tf_minus_noscrat", "T_ws_sup_tf", "T_causal_sup_noscrat"),
    ("ws_notf_minus_noscrat", "T_ws_sup_notf", "T_causal_sup_noscrat"),
]


# ---------------------------------------------------------------------------
# Architectures for v3.2 (Exact Parameter Parity within +/-0.15%)
# ---------------------------------------------------------------------------
class WorkspaceSupervisedTransformer(v3.WorkspaceNativeTransformer):
    """
    Arms:
      - T_ws_sup_tf   (d_ff=157, use_state_inject=True)  -> 167,844 params
      - T_ws_sup_notf (d_ff=181, use_state_inject=False) -> 167,796 params
    Adds matched 4-field state-supervision head (s1(6), s2(6), rule(2), hazard(3) -> 17 logits)
    applied to [w, act_emb]. When use_state_inject=True, injects the 4 discrete state tokens
    (teacher-forced during training, predicted at primary eval, ground-truth at oracle_replay)
    into the 3 factorized workspace registers (r_s1, r_s2, r_ctx) and recomputes b_td.
    """
    def __init__(self, d_model: int = 64, n_layers: int = 2, n_heads: int = 4, d_ff: int = 157,
                 d_reg: int = 32, d_b: int = 64, use_state_inject: bool = True):
        super().__init__(
            d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff,
            d_reg=d_reg, d_b=d_b, zero_cons_coupling=False,
        )
        self.use_state_inject = use_state_inject
        self.state_head = nn.Linear(self.d_w + d_model, K + K + 2 + 3)
        if use_state_inject:
            self.inj_s1 = nn.Linear(d_model, d_reg)
            self.inj_s2 = nn.Linear(d_model, d_reg)
            self.inj_ctx = nn.Linear(d_model, d_reg)

    def predict_state(self, w: torch.Tensor, exec_act: torch.Tensor = None) -> torch.Tensor:
        if exec_act is None:
            act_emb = torch.zeros(w.size(0), self.d_model, dtype=w.dtype, device=w.device)
        else:
            act_emb = self.tok_emb(exec_act + TOK_ACT_BASE)
        return self.state_head(torch.cat([w, act_emb], dim=-1))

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
            s1_hat, s2_hat, r_hat, h_hat,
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
        b_td_post = self.b_td_net(w_post)
        return w_post, b_td_post


class StandardCausalSupervisedNoScratchTransformer(v3.StandardCausalTransformer):
    """
    Arm: T_causal_sup_noscrat (d_ff=278 -> 167,948 params, -0.043% vs CoT).
    Standard 3-layer causal full-context RoPE Transformer over flat_cue + flat_1..T-1
    with ZERO scratchpad tokens in context, augmented with the exact same 4-field
    auxiliary state-supervision head (s1, s2, rule, h) at t=0 and t=1..T-2.
    """
    def __init__(self, d_model: int = 64, n_layers: int = 3, n_heads: int = 4, d_ff: int = 278):
        super().__init__(d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff)
        self.state_head = nn.Linear(2 * d_model, K + K + 2 + 3)

    def forward_seq_sup(self, tokens: torch.Tensor, dec_positions, state_positions,
                        exec_act_mat: torch.Tensor, couple_alpha: float = 1.0):
        B, L = tokens.shape
        x = self.tok_emb(tokens)
        cos, sin = self._get_rope(L, x.device)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        x = self.final_norm(x)

        h_dec = x[:, dec_positions, :]
        act_logits, cons_logits = self.decode_hidden(h_dec, couple_alpha=couple_alpha)

        h_st = x[:, state_positions, :]  # [B, T-1, d_model]
        # t=0 uses zero act_emb; t=1..T-2 use tok_emb(exec_act + TOK_ACT_BASE)
        zero_emb = torch.zeros(B, 1, self.d_model, dtype=x.dtype, device=x.device)
        if exec_act_mat.size(1) > 0:
            act_embs = self.tok_emb(exec_act_mat + TOK_ACT_BASE)  # [B, T-2, d_model]
            st_act_emb = torch.cat([zero_emb, act_embs], dim=1)
        else:
            st_act_emb = zero_emb
        state_logits = self.state_head(torch.cat([h_st, st_act_emb], dim=-1))
        return act_logits, cons_logits, state_logits


def build_model(arm: str, device: torch.device) -> nn.Module:
    if arm == "T_ws_sup_tf":
        m = WorkspaceSupervisedTransformer(d_model=64, n_layers=2, n_heads=4, d_ff=157, d_reg=32, d_b=64, use_state_inject=True)
    elif arm == "T_ws_sup_notf":
        m = WorkspaceSupervisedTransformer(d_model=64, n_layers=2, n_heads=4, d_ff=181, d_reg=32, d_b=64, use_state_inject=False)
    elif arm == "T_causal_cot_matched":
        m = v31.StandardCausalCoTTransformer(d_model=64, n_layers=3, n_heads=4, d_ff=281)
    elif arm == "T_causal_sup_noscrat":
        m = StandardCausalSupervisedNoScratchTransformer(d_model=64, n_layers=3, n_heads=4, d_ff=278)
    else:
        raise ValueError(f"Unknown arm: {arm}")
    return m.to(device)


def compute_theoretical_macs_T6():
    def causal_macs(n_layers, d_model, d_ff, L):
        per_layer = L * (4 * d_model * d_model + 2 * d_model * d_ff) + 2 * L * L * d_model
        return n_layers * per_layer

    def ws_macs(n_layers, d_model, d_ff, has_inj=False):
        d_reg, d_b, d_w = 32, 64, 96
        enc_cue = K * causal_macs(n_layers, d_model, d_ff, 7)
        enc_step = K * causal_macs(n_layers, d_model, d_ff, 5)
        slot_attn = 3 * (d_reg * d_reg + 2 * K * d_model * d_reg + 2 * K * d_reg)
        grus = 3 * (2 * d_reg + d_reg) * d_reg + 3 * (2 * d_reg + d_reg) * d_reg + 3 * (4 * d_reg + d_reg) * d_reg
        rest = d_w * d_b + d_b * d_b + d_w * d_w + d_w * 10 + d_w * 16 + (d_w + 16) * 4
        state_head = (d_w + d_model) * 17
        inj = (3 * d_model * d_reg) if has_inj else 0
        return enc_cue + 5 * enc_step + 6 * (slot_attn + grus + rest) + 5 * (state_head + inj)

    return {
        "T_ws_sup_tf": ws_macs(2, 64, 157, has_inj=True),
        "T_ws_sup_notf": ws_macs(2, 64, 181, has_inj=False),
        "T_causal_cot_matched": causal_macs(3, 64, 281, 171) + 5 * (64 * 17),
        "T_causal_sup_noscrat": causal_macs(3, 64, 278, 142) + 5 * (128 * 17),
    }


def state_ce_loss(state_logits_all: torch.Tensor, s1_t: torch.Tensor, s2_t: torch.Tensor,
                  r_t: torch.Tensor, h_t: torch.Tensor):
    return 0.25 * (
        F.cross_entropy(state_logits_all[:, :, 0:6].reshape(-1, K), s1_t.reshape(-1))
        + F.cross_entropy(state_logits_all[:, :, 6:12].reshape(-1, K), s2_t.reshape(-1))
        + F.cross_entropy(state_logits_all[:, :, 12:14].reshape(-1, 2), r_t.reshape(-1))
        + F.cross_entropy(state_logits_all[:, :, 14:17].reshape(-1, 3), h_t.reshape(-1))
    )


def state_exact_acc(state_logits_all: torch.Tensor, s1_t: torch.Tensor, s2_t: torch.Tensor,
                    r_t: torch.Tensor, h_t: torch.Tensor) -> float:
    exact = (
        (state_logits_all[:, :, 0:6].argmax(-1) == s1_t)
        & (state_logits_all[:, :, 6:12].argmax(-1) == s2_t)
        & (state_logits_all[:, :, 12:14].argmax(-1) == r_t)
        & (state_logits_all[:, :, 14:17].argmax(-1) == h_t)
    ).float()
    return float(exact.mean().item())


# ---------------------------------------------------------------------------
# Episode Execution for All 4 Arms (Supports Predicted-State & Oracle Replay)
# ---------------------------------------------------------------------------
def run_episode_batch_ws_sup(model: WorkspaceSupervisedTransformer, batch: v3.LGDMHCCBatch, *,
                             teacher_force_prob: float = 0.0,
                             couple_alpha: float = 1.0,
                             eval_mode: bool = False,
                             oracle_replay: bool = False,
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
    rule = batch.rule

    _, ch_cue = batch.make_cue_tokens()
    state = model.init_state(B, dev)
    _, _, state, _ = model.step(ch_cue, None, state, couple_alpha=couple_alpha, zero_w_out=zero_w_out, zero_td=zero_td)

    # t=0 state prediction (and optional state-token injection for T_ws_sup_tf)
    w0, _ = state
    st_log0 = model.predict_state(w0, exec_act=None)
    state_logits_list = [st_log0]
    state_targets = [(s1.clone(), s2.clone(), rule.clone(), h.clone())]

    if model.use_state_inject:
        use_tf0 = (not eval_mode) and (teacher_force_prob > 0.0) and (rng.random() < teacher_force_prob)
        if use_tf0 or (eval_mode and oracle_replay):
            s1_tok, s2_tok, r_tok, h_tok = s1 + TOK_S_BASE, s2 + TOK_S_BASE, rule + TOK_RULE_BASE, h + TOK_HAZ_BASE
        else:
            s1_tok, s2_tok, r_tok, h_tok, _, _, _, _ = model.state_logits_to_tokens(st_log0.detach())
        state = model.inject_state_tokens(w0, s1_tok, s2_tok, r_tok, h_tok)

    prev_act = None
    total_act_loss = 0.0
    total_cons_loss = 0.0
    act_correct_steps, cons_correct_steps, joint_correct_steps = [], [], []
    act_logits_list, cons_logits_list, a_star_list, c_star_list = [], [], [], []

    for t in range(1, T):
        if lesion_recurrence_t == t:
            w_p, b_p = state
            state = (torch.zeros_like(w_p), torch.zeros_like(b_p))
        elif shuffle_recurrence_t == t:
            w_p, b_p = state
            perm = torch.from_numpy(rng.permutation(B)).to(dev)
            state = (w_p[perm], b_p[perm])

        _, ch_t, pa_tok = batch.make_step_tokens(t, prev_act)
        a_star, c_star, a_nom, u_star, _ = batch.compute_targets(t, s1, s2, h)
        mask_sp = s2 if (mask_s2_from_t > 0 and t >= mask_s2_from_t) else None

        act_logits, cons_logits, state, _ = model.step(
            ch_t, pa_tok, state,
            couple_alpha=couple_alpha,
            zero_w_out=zero_w_out,
            zero_td=zero_td,
            mask_specialist=mask_sp,
        )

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
        act_correct_steps.append(a_ok)
        cons_correct_steps.append(c_ok)
        joint_correct_steps.append(a_ok * c_ok)

        use_tf = (not eval_mode) and (teacher_force_prob > 0.0) and (rng.random() < teacher_force_prob)
        exec_act = a_star if use_tf else pred_a.detach()

        s1, s2, h = batch.step_state(exec_act, s1, s2, h, a_nom, u_star)
        prev_act = exec_act

        if t < T - 1:
            w_t, _ = state
            st_log_t = model.predict_state(w_t, exec_act=exec_act)
            state_logits_list.append(st_log_t)
            state_targets.append((s1.clone(), s2.clone(), rule.clone(), h.clone()))
            if model.use_state_inject:
                if use_tf or (eval_mode and oracle_replay):
                    s1_tok, s2_tok, r_tok, h_tok = s1 + TOK_S_BASE, s2 + TOK_S_BASE, rule + TOK_RULE_BASE, h + TOK_HAZ_BASE
                else:
                    s1_tok, s2_tok, r_tok, h_tok, _, _, _, _ = model.state_logits_to_tokens(st_log_t.detach())
                state = model.inject_state_tokens(w_t, s1_tok, s2_tok, r_tok, h_tok)

    act_mat = torch.stack(act_correct_steps, dim=1)
    cons_mat = torch.stack(cons_correct_steps, dim=1)
    joint_mat = torch.stack(joint_correct_steps, dim=1)

    state_logits_all = torch.stack(state_logits_list, dim=1)
    s1_t_mat = torch.stack([x[0] for x in state_targets], dim=1)
    s2_t_mat = torch.stack([x[1] for x in state_targets], dim=1)
    r_t_mat = torch.stack([x[2] for x in state_targets], dim=1)
    h_t_mat = torch.stack([x[3] for x in state_targets], dim=1)

    if not eval_mode:
        n_steps = T - 1
        st_loss = state_ce_loss(state_logits_all, s1_t_mat, s2_t_mat, r_t_mat, h_t_mat)
        return total_act_loss / n_steps, (total_cons_loss / n_steps) + st_loss, act_mat, cons_mat, joint_mat

    extra = {
        "act_logit_max_std": float(torch.stack(act_logits_list, dim=1).std(dim=0).max().item()),
        "cons_logit_max_std": float(torch.stack(cons_logits_list, dim=1).std(dim=0).max().item()),
        "act_maj_freq": float(torch.bincount(torch.cat(a_star_list), minlength=N_ACT).float().max().item() / (B * (T - 1))),
        "cons_maj_freq": float(torch.bincount(torch.cat(c_star_list), minlength=N_CONS).float().max().item() / (B * (T - 1))),
        "state_exact_acc": state_exact_acc(state_logits_all, s1_t_mat, s2_t_mat, r_t_mat, h_t_mat),
    }
    return act_mat, cons_mat, joint_mat, extra


def run_episode_batch_cot_v32(model: v31.StandardCausalCoTTransformer, batch: v3.LGDMHCCBatch, *,
                              teacher_force_prob: float = 0.0,
                              couple_alpha: float = 1.0,
                              eval_mode: bool = False,
                              oracle_replay: bool = False,
                              rng: np.random.Generator = None):
    B, T, dev = batch.B, batch.T, batch.device
    s1 = batch.s1_init.clone()
    s2 = batch.s2_init.clone()
    h = batch.h0.clone()
    rule = batch.rule

    flat_cue, _ = batch.make_cue_tokens()
    cot_trig = torch.full((B, 1), TOK_COT, dtype=torch.long, device=dev)

    seq_parts = [flat_cue, cot_trig]
    cur_len = flat_cue.size(1) + 1
    dec_positions = []
    cot_positions = [cur_len - 1]
    a_stars, c_stars = [], []
    cot_targets = [(s1.clone(), s2.clone(), rule.clone(), h.clone())]
    prev_act = None

    with torch.no_grad():
        use_tf0 = (not eval_mode) and (teacher_force_prob > 0.0) and (rng.random() < teacher_force_prob)
        if use_tf0 or (eval_mode and oracle_replay):
            cot0_toks = torch.stack([
                s1 + TOK_S_BASE, s2 + TOK_S_BASE, rule + TOK_RULE_BASE, h + TOK_HAZ_BASE
            ], dim=-1)
        else:
            full_so_far = torch.cat(seq_parts, dim=1)
            _, _, cot_log0, _ = model.forward_seq_cot(full_so_far, cot_positions=-1, couple_alpha=couple_alpha)
            cot0_toks, _, _, _, _ = model.cot_logits_to_tokens(cot_log0)
        seq_parts.append(cot0_toks)
        cur_len += 4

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
                a_log_t, _, _, _ = model.forward_seq_cot(full_so_far, dec_positions=-1, couple_alpha=couple_alpha)
                exec_act = a_log_t.argmax(dim=-1)

            s1, s2, h = batch.step_state(exec_act, s1, s2, h, a_nom, u_star)
            prev_act = exec_act

            if t < T - 1:
                act_tok = (exec_act + TOK_ACT_BASE).unsqueeze(-1)
                seq_parts.append(cot_trig)
                seq_parts.append(act_tok)
                cur_len += 2
                cot_positions.append(cur_len - 1)
                cot_targets.append((s1.clone(), s2.clone(), rule.clone(), h.clone()))

                if use_tf or (eval_mode and oracle_replay):
                    cot_t_toks = torch.stack([
                        s1 + TOK_S_BASE, s2 + TOK_S_BASE, rule + TOK_RULE_BASE, h + TOK_HAZ_BASE
                    ], dim=-1)
                else:
                    full_so_far = torch.cat(seq_parts, dim=1)
                    _, _, cot_log_t, _ = model.forward_seq_cot(full_so_far, cot_positions=-1, couple_alpha=couple_alpha)
                    cot_t_toks, _, _, _, _ = model.cot_logits_to_tokens(cot_log_t)
                seq_parts.append(cot_t_toks)
                cur_len += 4

    full_seq = torch.cat(seq_parts, dim=1)
    act_logits_all, cons_logits_all, cot_logits_all, _ = model.forward_seq_cot(
        full_seq, dec_positions=dec_positions, cot_positions=cot_positions, couple_alpha=couple_alpha
    )
    a_star_mat = torch.stack(a_stars, dim=1)
    c_star_mat = torch.stack(c_stars, dim=1)

    pred_a = act_logits_all.argmax(dim=-1)
    pred_c = cons_logits_all.argmax(dim=-1)
    act_mat = (pred_a == a_star_mat).float()
    cons_mat = (pred_c == c_star_mat).float()
    joint_mat = act_mat * cons_mat

    s1_t_mat = torch.stack([x[0] for x in cot_targets], dim=1)
    s2_t_mat = torch.stack([x[1] for x in cot_targets], dim=1)
    r_t_mat = torch.stack([x[2] for x in cot_targets], dim=1)
    h_t_mat = torch.stack([x[3] for x in cot_targets], dim=1)

    if not eval_mode:
        act_loss = F.cross_entropy(act_logits_all.reshape(-1, N_ACT), a_star_mat.reshape(-1))
        cons_loss = F.cross_entropy(cons_logits_all.reshape(-1, N_CONS), c_star_mat.reshape(-1))
        st_loss = state_ce_loss(cot_logits_all, s1_t_mat, s2_t_mat, r_t_mat, h_t_mat)
        return act_loss, cons_loss + st_loss, act_mat, cons_mat, joint_mat

    extra = {
        "act_logit_max_std": float(act_logits_all.std(dim=0).max().item()),
        "cons_logit_max_std": float(cons_logits_all.std(dim=0).max().item()),
        "act_maj_freq": float(torch.bincount(a_star_mat.reshape(-1), minlength=N_ACT).float().max().item() / (B * (T - 1))),
        "cons_maj_freq": float(torch.bincount(c_star_mat.reshape(-1), minlength=N_CONS).float().max().item() / (B * (T - 1))),
        "state_exact_acc": state_exact_acc(cot_logits_all, s1_t_mat, s2_t_mat, r_t_mat, h_t_mat),
    }
    return act_mat, cons_mat, joint_mat, extra


def run_episode_batch_causal_sup_noscrat(model: StandardCausalSupervisedNoScratchTransformer, batch: v3.LGDMHCCBatch, *,
                                         teacher_force_prob: float = 0.0,
                                         couple_alpha: float = 1.0,
                                         eval_mode: bool = False,
                                         rng: np.random.Generator = None):
    B, T, dev = batch.B, batch.T, batch.device
    s1 = batch.s1_init.clone()
    s2 = batch.s2_init.clone()
    h = batch.h0.clone()
    rule = batch.rule

    flat_cue, _ = batch.make_cue_tokens()
    seq_parts = [flat_cue]
    cur_len = flat_cue.size(1)
    dec_positions = []
    state_positions = [cur_len - 1]
    a_stars, c_stars = [], []
    exec_acts_for_state = []
    state_targets = [(s1.clone(), s2.clone(), rule.clone(), h.clone())]
    prev_act = None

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
            if t < T - 1:
                state_positions.append(cur_len - 1)
                exec_acts_for_state.append(exec_act)
                state_targets.append((s1.clone(), s2.clone(), rule.clone(), h.clone()))

    full_seq = torch.cat(seq_parts, dim=1)
    exec_act_mat = torch.stack(exec_acts_for_state, dim=1) if exec_acts_for_state else torch.empty(B, 0, dtype=torch.long, device=dev)
    act_logits_all, cons_logits_all, state_logits_all = model.forward_seq_sup(
        full_seq, dec_positions=dec_positions, state_positions=state_positions,
        exec_act_mat=exec_act_mat, couple_alpha=couple_alpha
    )
    a_star_mat = torch.stack(a_stars, dim=1)
    c_star_mat = torch.stack(c_stars, dim=1)

    pred_a = act_logits_all.argmax(dim=-1)
    pred_c = cons_logits_all.argmax(dim=-1)
    act_mat = (pred_a == a_star_mat).float()
    cons_mat = (pred_c == c_star_mat).float()
    joint_mat = act_mat * cons_mat

    s1_t_mat = torch.stack([x[0] for x in state_targets], dim=1)
    s2_t_mat = torch.stack([x[1] for x in state_targets], dim=1)
    r_t_mat = torch.stack([x[2] for x in state_targets], dim=1)
    h_t_mat = torch.stack([x[3] for x in state_targets], dim=1)

    if not eval_mode:
        act_loss = F.cross_entropy(act_logits_all.reshape(-1, N_ACT), a_star_mat.reshape(-1))
        cons_loss = F.cross_entropy(cons_logits_all.reshape(-1, N_CONS), c_star_mat.reshape(-1))
        st_loss = state_ce_loss(state_logits_all, s1_t_mat, s2_t_mat, r_t_mat, h_t_mat)
        return act_loss, cons_loss + st_loss, act_mat, cons_mat, joint_mat

    extra = {
        "act_logit_max_std": float(act_logits_all.std(dim=0).max().item()),
        "cons_logit_max_std": float(cons_logits_all.std(dim=0).max().item()),
        "act_maj_freq": float(torch.bincount(a_star_mat.reshape(-1), minlength=N_ACT).float().max().item() / (B * (T - 1))),
        "cons_maj_freq": float(torch.bincount(c_star_mat.reshape(-1), minlength=N_CONS).float().max().item() / (B * (T - 1))),
        "state_exact_acc": state_exact_acc(state_logits_all, s1_t_mat, s2_t_mat, r_t_mat, h_t_mat),
    }
    return act_mat, cons_mat, joint_mat, extra


def run_episode_batch(arm: str, model: nn.Module, batch: v3.LGDMHCCBatch, **kwargs):
    if arm in ("T_ws_sup_tf", "T_ws_sup_notf"):
        return run_episode_batch_ws_sup(model, batch, **kwargs)
    elif arm == "T_causal_cot_matched":
        return run_episode_batch_cot_v32(model, batch, **kwargs)
    elif arm == "T_causal_sup_noscrat":
        kwargs.pop("oracle_replay", None)
        return run_episode_batch_causal_sup_noscrat(model, batch, **kwargs)
    raise ValueError(f"Unknown arm: {arm}")


def train_model(arm: str, seed: int, steps: int, batch_size: int, lr: float, device: torch.device):
    v3.set_seed(seed * 100 + 7)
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
        batch = v3.LGDMHCCBatch(batch_size, T_ID, ID_PAIRS, rng, device)
        opt.zero_grad()
        act_loss, aux_loss, _, _, _ = run_episode_batch(
            arm, model, batch, teacher_force_prob=tf_prob, couple_alpha=couple_alpha, eval_mode=False, rng=rng
        )
        loss = act_loss + 1.0 * aux_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    elapsed = time.time() - t0
    v3.check_mps_memory_guard(device)
    model.eval()
    return model, elapsed


@torch.no_grad()
def evaluate_model(arm: str, model: nn.Module, T: int, pairs: list, n_episodes: int,
                   eval_seed: int, device: torch.device, **kwargs):
    rng = np.random.default_rng(eval_seed)
    batch = v3.LGDMHCCBatch(n_episodes, T, pairs, rng, device)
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
# MC4 Counterfactuals for WorkspaceSupervisedTransformer (Predicted-State Rollout)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_mc4_ws_sup(ws_model: WorkspaceSupervisedTransformer, eval_seed: int, device: torch.device, pool_size: int = 1024):
    rng = np.random.default_rng(eval_seed)
    batch_A = v3.LGDMHCCBatch(pool_size, T_ID, ID_PAIRS, rng, device)
    batch_B = v3.LGDMHCCBatch(pool_size, T_ID, ID_PAIRS, rng, device)

    def rollout_to_t2(batch: v3.LGDMHCCBatch):
        B = batch.B
        s1, s2, h = batch.s1_init.clone(), batch.s2_init.clone(), batch.h0.clone()
        state = ws_model.init_state(B, device)
        _, ch_cue = batch.make_cue_tokens()
        _, _, state, _ = ws_model.step(ch_cue, None, state, couple_alpha=1.0)
        if ws_model.use_state_inject:
            w0, _ = state
            st0 = ws_model.predict_state(w0, exec_act=None)
            s1_t, s2_t, r_t, h_t, _, _, _, _ = ws_model.state_logits_to_tokens(st0)
            state = ws_model.inject_state_tokens(w0, s1_t, s2_t, r_t, h_t)
        prev_act = None
        for t in (1, 2):
            _, ch_t, pa_tok = batch.make_step_tokens(t, prev_act)
            _, _, a_nom, u_star, _ = batch.compute_targets(t, s1, s2, h)
            act_log, _, state, _ = ws_model.step(ch_t, pa_tok, state, couple_alpha=1.0)
            exec_act = act_log.argmax(dim=-1)
            s1, s2, h = batch.step_state(exec_act, s1, s2, h, a_nom, u_star)
            prev_act = exec_act
            if ws_model.use_state_inject:
                wt, _ = state
                stt = ws_model.predict_state(wt, exec_act=exec_act)
                s1_t, s2_t, r_t, h_t, _, _, _, _ = ws_model.state_logits_to_tokens(stt)
                state = ws_model.inject_state_tokens(wt, s1_t, s2_t, r_t, h_t)
        return state, s1, s2, h, prev_act

    (w2_A, btd2_A), s1_A, s2_A, h_A, pa3_A = rollout_to_t2(batch_A)
    (w2_B, btd2_B), s1_B, s2_B, h_B, _ = rollout_to_t2(batch_B)

    v3_shared = batch_A.v[:, 3, :]
    u3_shared = batch_A.u[:, 3, :]
    _, ch3_shared, pa3_tok = batch_A.make_step_tokens(3, pa3_A, v_override=v3_shared, u_override=u3_shared)

    aA_gt, cA_gt, _, _, _ = batch_A.compute_targets(3, s1_A, s2_A, h_A, v_override=v3_shared, u_override=u3_shared)
    aB_gt, cB_gt, _, _, _ = batch_B.compute_targets(3, s1_B, s2_B, h_B, v_override=v3_shared, u_override=u3_shared)

    idx = torch.nonzero((aA_gt != aB_gt) | (cA_gt != cB_gt), as_tuple=False).squeeze(-1)
    n_pairs = int(idx.numel())

    w2_A, btd2_A = w2_A[idx], btd2_A[idx]
    w2_B, btd2_B = w2_B[idx], btd2_B[idx]
    ch3_s, pa3_s = ch3_shared[idx], pa3_tok[idx]
    aA_gt, cA_gt = aA_gt[idx], cA_gt[idx]
    aB_gt, cB_gt = aB_gt[idx], cB_gt[idx]
    s1a_c, s2a_c = s1_A[idx].cpu().numpy(), s2_A[idx].cpu().numpy()
    s1b_c, s2b_c = s1_B[idx].cpu().numpy(), s2_B[idx].cpu().numpy()

    k_list = []
    for i in range(n_pairs):
        forbidden = {int(s1a_c[i]), int(s2a_c[i]), int(s1b_c[i]), int(s2b_c[i])}
        avail = [k for k in range(K) if k not in forbidden]
        k_list.append(avail[0])
    k_dist = torch.tensor(k_list, dtype=torch.long, device=device)

    a_base, c_base, _, _ = ws_model.step(ch3_s, pa3_s, (w2_A, btd2_A), couple_alpha=1.0)
    pred_a_base, pred_c_base = a_base.argmax(-1), c_base.argmax(-1)
    base_match_A = ((pred_a_base == aA_gt) & (pred_c_base == cA_gt)).float().cpu().numpy()

    _, _, _, h_spec_B = ws_model.step(ch3_s, pa3_s, (w2_B, btd2_B), couple_alpha=1.0)

    a_mem, c_mem, _, _ = ws_model.step(ch3_s, pa3_s, (w2_B, btd2_A), couple_alpha=1.0)
    pred_a_mem, pred_c_mem = a_mem.argmax(-1), c_mem.argmax(-1)
    mem_match_B = ((pred_a_mem == aB_gt) & (pred_c_mem == cB_gt)).float().cpu().numpy()

    a_td, c_td, _, _ = ws_model.step(ch3_s, pa3_s, (w2_A, btd2_B), couple_alpha=1.0)
    pred_a_td, pred_c_td = a_td.argmax(-1), c_td.argmax(-1)
    td_match_B = ((pred_a_td == aB_gt) & (pred_c_td == cB_gt)).float().cpu().numpy()
    td_shift_from_A = ((pred_a_td != pred_a_base) | (pred_c_td != pred_c_base)).float().cpu().numpy()

    a_joint, c_joint, _, _ = ws_model.step(ch3_s, pa3_s, (w2_B, btd2_B), couple_alpha=1.0)
    joint_match_B = ((a_joint.argmax(-1) == aB_gt) & (c_joint.argmax(-1) == cB_gt)).float().cpu().numpy()

    a_sham, c_sham, _, _ = ws_model.step(
        ch3_s, pa3_s, (w2_A, btd2_A), couple_alpha=1.0,
        replace_spec_state=(k_dist, h_spec_B),
    )
    pred_a_sham, pred_c_sham = a_sham.argmax(-1), c_sham.argmax(-1)
    sham_match_B = ((pred_a_sham == aB_gt) & (pred_c_sham == cB_gt)).float().cpu().numpy()
    sham_shift_from_A = ((pred_a_sham != pred_a_base) | (pred_c_sham != pred_c_base)).float().cpu().numpy()

    return {
        "n_pairs": n_pairs,
        "base_match_A": base_match_A,
        "mem_match_B": mem_match_B,
        "td_match_B": td_match_B,
        "td_shift_from_A": td_shift_from_A,
        "joint_match_B": joint_match_B,
        "sham_match_B": sham_match_B,
        "sham_shift_from_A": sham_shift_from_A,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Non-confirmatory dev smoke run (seed 5, 200 steps, 128 eval eps)")
    ap.add_argument("--seeds", type=str, default="500,501,502,503,504")
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-eps", type=int, default=512)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    if args.smoke:
        seeds = [5]
        steps = 200
        eval_eps = 128
        mc4_pool = 256
        run_kind = "smoke"
        log_path = os.path.join(OUT_DIR, "smoke.log")
        sum_path = os.path.join(OUT_DIR, "smoke_summary.json")
    else:
        seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
        steps = args.steps
        eval_eps = args.eval_eps
        mc4_pool = 1024
        run_kind = "confirmatory"
        log_path = os.path.join(OUT_DIR, "run.log")
        sum_path = os.path.join(OUT_DIR, "summary.json")

    logf = open(log_path, "w")

    def log(msg: str):
        line = f"[{v3.now_eet()}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    head = v3.git_head()
    log(f"=== v3.2_matched_supervision ({run_kind}) ===")
    log(f"Device: {device} | PyTorch: {torch.__version__} | HEAD: {head}")
    log(f"Seeds: {seeds} | Steps: {steps} | Batch: {args.batch_size} | LR: {args.lr} | Eval eps/cell: {eval_eps}")

    param_counts = {}
    for a in ARMS:
        m_tmp = build_model(a, torch.device("cpu"))
        param_counts[a] = int(sum(p.numel() for p in m_tmp.parameters()))
        del m_tmp
    ref_p = param_counts["T_causal_cot_matched"]
    param_deltas = {a: round((param_counts[a] - ref_p) / ref_p * 100.0, 4) for a in ARMS}
    macs_T6 = compute_theoretical_macs_T6()
    flops_T6 = {a: 2 * macs_T6[a] for a in ARMS}
    flops_ratio_vs_cot = {a: round(flops_T6[a] / flops_T6["T_causal_cot_matched"], 4) for a in ARMS}

    log(f"Param counts: {param_counts}")
    log(f"Param deltas vs T_causal_cot_matched (%): {param_deltas}")
    log(f"Single-pass MACs (T=6): {macs_T6} | FLOPs ratio vs CoT: {flops_ratio_vs_cot}")

    rng_bases = {
        "T6_fam": 154000,
        "T6_unseen": 164000,
        "T10_fam": 174000,
        "T10_unseen": 184000,
        "mc2": 194000,
        "mc4": 204000,
    }

    cell_results = {cname: {a: [] for a in ARMS} for cname, _, _ in CELLS}
    oracle_arms = ["T_ws_sup_tf", "T_causal_cot_matched"]
    oracle_results = {cname: {a: [] for a in oracle_arms} for cname, _, _ in CELLS}
    train_times = {a: [] for a in ARMS}

    ws_arms = ["T_ws_sup_tf", "T_ws_sup_notf"]
    ws_mc = {wa: {"mc1": [], "mc2_z": [], "mc2_s": [], "mc3a": [], "mc3b": [], "mc4": []} for wa in ws_arms}
    mc4_cot_list = []
    mc4_noscrat_list = []

    t_start = time.time()
    for s in seeds:
        log(f"--- Seed {s} ---")
        trained = {}
        for a in ARMS:
            model, elapsed = train_model(a, s, steps, args.batch_size, args.lr, device)
            trained[a] = model
            train_times[a].append(elapsed)

            # Primary predicted-state evaluation on 2x2 matrix
            cell_str = []
            for cname, T_c, pairs_c in CELLS:
                r = evaluate_model(a, model, T_c, pairs_c, eval_eps, rng_bases[cname] + s, device, oracle_replay=False)
                cell_results[cname][a].append(r)
                cell_str.append(f"{cname}={r['joint_acc']:.4f}(st={r['state_exact_acc']:.3f})")
            log(f"  {a:22s} ({elapsed:5.1f}s) | " + " ".join(cell_str))

            # Diagnostic oracle-replay evaluation (paired on exact same episodes!)
            if a in oracle_arms:
                o_str = []
                for cname, T_c, pairs_c in CELLS:
                    ro = evaluate_model(a, model, T_c, pairs_c, eval_eps, rng_bases[cname] + s, device, oracle_replay=True)
                    oracle_results[cname][a].append(ro)
                    gap = ro["joint_acc"] - cell_results[cname][a][-1]["joint_acc"]
                    o_str.append(f"{cname}={ro['joint_acc']:.4f}(gap={gap:+.4f})")
                log(f"    [oracle_replay]      | " + " ".join(o_str))

        # Manipulation checks on BOTH workspace arms
        for wa in ws_arms:
            wm = trained[wa]
            r_mc1 = evaluate_model(wa, wm, T_ID, ID_PAIRS, eval_eps, rng_bases["T6_fam"] + s, device, zero_w_out=True)
            r_mc2z = evaluate_model(wa, wm, T_ID, ID_PAIRS, eval_eps, rng_bases["T6_fam"] + s, device, lesion_recurrence_t=3)
            r_mc2s = evaluate_model(wa, wm, T_ID, ID_PAIRS, eval_eps, rng_bases["mc2"] + s, device, shuffle_recurrence_t=3)
            r_mc3a = evaluate_model(wa, wm, T_ID, ID_PAIRS, eval_eps, rng_bases["T6_fam"] + s, device, zero_td=True)
            r_mc3b = evaluate_model(wa, wm, T_ID, ID_PAIRS, eval_eps, rng_bases["T6_fam"] + s, device, mask_s2_from_t=1)
            r_mc4 = run_mc4_ws_sup(wm, rng_bases["mc4"] + s, device, pool_size=mc4_pool)
            ws_mc[wa]["mc1"].append(r_mc1)
            ws_mc[wa]["mc2_z"].append(r_mc2z)
            ws_mc[wa]["mc2_s"].append(r_mc2s)
            ws_mc[wa]["mc3a"].append(r_mc3a)
            ws_mc[wa]["mc3b"].append(r_mc3b)
            ws_mc[wa]["mc4"].append(r_mc4)
            log(
                f"  [MCs:{wa}] MC1_std={max(r_mc1['act_logit_max_std'], r_mc1['cons_logit_max_std']):.1e} "
                f"MC2z={r_mc2z['post_t3_joint']:.4f} MC2s={r_mc2s['post_t3_joint']:.4f} "
                f"MC3a={r_mc3a['joint_acc']:.4f} MC3b={r_mc3b['joint_acc']:.4f} | "
                f"MC4a_mem={r_mc4['mem_match_B'].mean():.4f} vs sham={r_mc4['sham_match_B'].mean():.4f} "
                f"(joint={r_mc4['joint_match_B'].mean():.4f}, td_shift={r_mc4['td_shift_from_A'].mean():.4f}, n={r_mc4['n_pairs']})"
            )

        # Descriptive causal localization on BOTH causal arms
        r_cot = v31.run_mc4_cot(trained["T_causal_cot_matched"], rng_bases["mc4"] + s, device, pool_size=mc4_pool)
        r_nos = v31.run_mc4_fullctx(trained["T_causal_sup_noscrat"], rng_bases["mc4"] + s, device, pool_size=mc4_pool)
        mc4_cot_list.append(r_cot)
        mc4_noscrat_list.append(r_nos)
        log(
            f"  [MC4:causal] cot(cot4={r_cot['cot_only_match_B'].mean():.4f}, 1pos={r_cot['single_pos_match_B'].mean():.4f}, pref={r_cot['prefix_match_B'].mean():.4f}) | "
            f"noscrat(1pos={r_nos['single_pos_match_B'].mean():.4f}, pref={r_nos['prefix_match_B'].mean():.4f})"
        )

        del trained
        if device.type == "mps":
            torch.mps.empty_cache()

    wall_sec = time.time() - t_start
    n_seeds = len(seeds)

    def agg_cell(res_list):
        out = {}
        for k in ("act_acc", "cons_acc", "joint_acc", "ep_success", "post_t3_joint", "state_exact_acc"):
            vals = [r[k] for r in res_list]
            out[k] = {
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "per_seed": [float(v) for v in vals],
            }
        return out

    matrix_summary = {}
    oracle_summary = {}
    exposure_bias_summary = {}
    primary_contrasts_by_cell = {}
    secondary_contrasts_by_cell = {}

    for cname, _, _ in CELLS:
        matrix_summary[cname] = {a: agg_cell(cell_results[cname][a]) for a in ARMS}
        oracle_summary[cname] = {a: agg_cell(oracle_results[cname][a]) for a in oracle_arms}
        exposure_bias_summary[cname] = {}
        for oa in oracle_arms:
            diffs = [oracle_results[cname][oa][i]["joint_ep"] - cell_results[cname][oa][i]["joint_ep"] for i in range(n_seeds)]
            exposure_bias_summary[cname][oa] = v3.paired_bootstrap_ci(diffs)

        raw_p = {}
        for label, a1, a2 in PRIMARY_CONTRASTS:
            diffs = [cell_results[cname][a1][i]["joint_ep"] - cell_results[cname][a2][i]["joint_ep"] for i in range(n_seeds)]
            raw_p[label] = v3.paired_bootstrap_ci(diffs)
        primary_contrasts_by_cell[cname] = v3.holm_adjust(raw_p)

        raw_s = {}
        for label, a1, a2 in SECONDARY_CONTRASTS:
            diffs = [cell_results[cname][a1][i]["joint_ep"] - cell_results[cname][a2][i]["joint_ep"] for i in range(n_seeds)]
            raw_s[label] = v3.paired_bootstrap_ci(diffs)
        secondary_contrasts_by_cell[cname] = raw_s

    ws_mc_summaries = {}
    for wa in ws_arms:
        ws_mc_summaries[wa] = v31.summarize_ws_mcs(
            wa,
            ws_mc[wa]["mc1"], ws_mc[wa]["mc2_z"], ws_mc[wa]["mc2_s"],
            ws_mc[wa]["mc3a"], ws_mc[wa]["mc3b"], ws_mc[wa]["mc4"],
            cell_results["T6_fam"][wa], n_seeds,
        )

    causal_mc4_summary = {
        "T_causal_cot_matched": {
            "n_pairs_per_seed": [x["n_pairs"] for x in mc4_cot_list],
            "cot_only_4tok_match_B": v3.paired_bootstrap_ci([x["cot_only_match_B"] for x in mc4_cot_list]),
            "single_pos_match_B": v3.paired_bootstrap_ci([x["single_pos_match_B"] for x in mc4_cot_list]),
            "prefix_match_B": v3.paired_bootstrap_ci([x["prefix_match_B"] for x in mc4_cot_list]),
        },
        "T_causal_sup_noscrat": {
            "n_pairs_per_seed": [x["n_pairs"] for x in mc4_noscrat_list],
            "single_pos_match_B": v3.paired_bootstrap_ci([x["single_pos_match_B"] for x in mc4_noscrat_list]),
            "prefix_match_B": v3.paired_bootstrap_ci([x["prefix_match_B"] for x in mc4_noscrat_list]),
        },
    }

    summary = {
        "study": "v3_2_matched_supervision",
        "run_kind": run_kind,
        "timestamp_eet": v3.now_eet(),
        "wall_time_sec": wall_sec,
        "git_head": head,
        "prereg_path": "docs/V3_2_MATCHED_SUPERVISION_PREREG.md",
        "prereg_sha256": v3.sha256_file(PREREG_PATH) if os.path.exists(PREREG_PATH) else None,
        "script_sha256": v3.sha256_file(os.path.abspath(__file__)),
        "config": {
            "device": str(device),
            "torch_version": torch.__version__,
            "seeds": seeds,
            "steps": steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "eval_eps": eval_eps,
            "rng_bases": rng_bases,
        },
        "compute_and_params": {
            "param_counts": param_counts,
            "param_deltas_pct_vs_T_causal_cot_matched": param_deltas,
            "forward_macs_T6": macs_T6,
            "forward_flops_T6": flops_T6,
            "flops_ratio_vs_T_causal_cot_matched": flops_ratio_vs_cot,
            "train_time_sec_mean": {a: float(np.mean(train_times[a])) for a in ARMS},
            "train_time_sec_per_seed": {a: [round(x, 2) for x in train_times[a]] for a in ARMS},
        },
        "matrix_2x2_predicted_state": matrix_summary,
        "matrix_2x2_oracle_replay": oracle_summary,
        "exposure_bias_oracle_minus_predicted": exposure_bias_summary,
        "primary_contrasts_holm": primary_contrasts_by_cell,
        "secondary_contrasts": secondary_contrasts_by_cell,
        "workspace_manipulation_checks": ws_mc_summaries,
        "causal_mc4_localization": causal_mc4_summary,
    }

    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2)

    log(f"=== SUMMARY ({run_kind}, wall={wall_sec:.1f}s) ===")
    for cname, _, _ in CELLS:
        row = " | ".join(f"{a}={matrix_summary[cname][a]['joint_acc']['mean']:.4f}" for a in ARMS)
        log(f"  2x2 [{cname:10s}]: {row}")
    for wa in ws_arms:
        w = ws_mc_summaries[wa]
        log(
            f"  MCs [{wa}]: MC1={'PASS' if w['MC1_zero_bypass']['pass'] else 'FAIL'} "
            f"MC2={'PASS' if w['MC2_recurrence_t3']['pass'] else 'FAIL'} "
            f"MC3={'PASS' if w['MC3_topdown_and_binding']['pass'] else 'FAIL'} "
            f"MC4={'PASS' if w['MC4_counterfactuals']['pass'] else 'FAIL'} "
            f"(MC4a_diff={w['MC4_counterfactuals']['MC4a_mem_minus_sham']['mean']:+.4f}, "
            f"MC3a={w['MC3_topdown_and_binding']['MC3a_no_td_drop']['mean']:+.4f})"
        )
    log(f"DONE -> {sum_path}")
    logf.close()


if __name__ == "__main__":
    main()
