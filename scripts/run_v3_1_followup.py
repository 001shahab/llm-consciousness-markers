#!/usr/bin/env python3
"""
Pillar 3 Follow-Up Suite (v3.1_followup)
Target: IEEE Transactions on Artificial Intelligence

Evaluates 4 parameter-matched Transformer arms (~168k params each, within +0.25%):
  1. T_ws_native             (167,897 params) - Reference Workspace-Native Recurrent Transformer
  2. T_causal_fullctx_deep   (168,269 params) - Exp A1: 6-layer Standard Causal Full-Context Transformer
  3. T_causal_fullctx_cot    (168,021 params) - Exp A2: 3-layer Standard Causal Full-Context + Autoregressive CoT Scratchpad
  4. T_ws_strict_bottleneck  (167,933 params) - Exp C: Strict Low-Rank/Bounded Top-Down Bottleneck Workspace

Evaluations on ALL 4 arms across 5 confirmatory seeds (400..404):
  - Exp B: 2x2 Generalization Matrix (T=6 vs T=10) x (familiar ID_PAIRS vs unseen OOD_PAIRS), 512 eps/cell
  - MC1, MC2, MC3, MC4 on BOTH T_ws_native and T_ws_strict_bottleneck
  - Descriptive MC4 localization on T_causal_fullctx_deep (1-pos vs prefix) and T_causal_fullctx_cot (4-tok CoT-only vs 1-pos vs prefix)

Pre-registration: docs/V3_1_FOLLOWUP_PREREG.md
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

OUT_DIR = os.path.join(ROOT, "results", "v3_1_followup")
PREREG_PATH = os.path.join(ROOT, "docs", "V3_1_FOLLOWUP_PREREG.md")
EXPECTED_HEAD = "55294906fdfdc372cfb4ba8ebe41f986a7345ba8"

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
TOK_COT = 35  # unused token slot within VOCAB_SIZE=36

ID_PAIRS = v3.ID_PAIRS
OOD_PAIRS = v3.OOD_PAIRS

ARMS = [
    "T_ws_native",
    "T_causal_fullctx_deep",
    "T_causal_fullctx_cot",
    "T_ws_strict_bottleneck",
]

CELLS = [
    ("T6_fam", T_ID, ID_PAIRS),
    ("T6_unseen", T_ID, OOD_PAIRS),
    ("T10_fam", T_OOD, ID_PAIRS),
    ("T10_unseen", T_OOD, OOD_PAIRS),
]


# ---------------------------------------------------------------------------
# New Architectures for v3.1 (Exact Parameter Parity with T_ws_native)
# ---------------------------------------------------------------------------
class WorkspaceStrictBottleneckTransformer(v3.WorkspaceNativeTransformer):
    """
    Exp C: Strict-Bottleneck Workspace-Native Recurrent Transformer (167,933 params, +0.021%).
    - Low-rank normalized top-down broadcast: d_b=16, b_td = tanh(LayerNorm(Linear(d_w, 16)(w))).
    - Bounded FiLM bias: beta = 0.25 * tanh(beta_raw) (preventing unbounded state leakage via beta).
    - Top-down dropout p_td_drop=0.25 during training (0.0 at evaluation) so persistent state must live in w.
    - d_ff=250 in 2-layer specialist encoder to match T_ws_native parameter count.
    """
    def __init__(self, d_model: int = 64, n_layers: int = 2, n_heads: int = 4, d_ff: int = 250,
                 d_reg: int = 32, d_b: int = 16, p_td_drop: float = 0.25):
        super().__init__(
            d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff,
            d_reg=d_reg, d_b=d_b, zero_cons_coupling=False,
        )
        self.p_td_drop = p_td_drop
        self.b_td_net = nn.Sequential(
            nn.Linear(self.d_w, d_b),
            nn.LayerNorm(d_b),
            nn.Tanh(),
        )

    def encode_specialists(self, ch_toks: torch.Tensor, b_td: torch.Tensor, zero_td: bool = False) -> torch.Tensor:
        B, K_ch, L_ch = ch_toks.shape
        x = self.tok_emb(ch_toks)
        if not zero_td:
            b_eff = b_td
            if self.training and self.p_td_drop > 0.0:
                keep = (torch.rand(B, 1, device=b_td.device) >= self.p_td_drop).to(b_td.dtype)
                b_eff = b_eff * keep
            gamma, beta = self.film_proj(b_eff).chunk(2, dim=-1)
            x = x * (1.0 + 0.5 * torch.tanh(gamma).view(B, 1, 1, -1)) + (0.25 * torch.tanh(beta)).view(B, 1, 1, -1)
        x = x.reshape(B * K_ch, L_ch, self.d_model)
        cos, sin = self._get_rope(L_ch, x.device)
        for blk in self.enc_blocks:
            x = blk(x, cos, sin)
        x = self.enc_norm(x).view(B, K_ch, L_ch, self.d_model)
        return x[:, :, -1, :]


class StandardCausalCoTTransformer(v3.StandardCausalTransformer):
    """
    Exp A2: 3-layer Standard Causal Full-Context Transformer with Explicit Step-by-Step
    Discrete State-Summary Scratchpad / CoT Tokens (168,021 params, +0.074%).
    Zero hidden-state recurrence across steps; pure token-level externalized recurrence.
    """
    def __init__(self, d_model: int = 64, n_layers: int = 3, n_heads: int = 4, d_ff: int = 281):
        super().__init__(d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff)
        # 4 discrete state fields: s1 (6), s2 (6), rule (2), hazard (3) -> 17 logits
        self.cot_head = nn.Linear(d_model, K + K + 2 + 3)

    def forward_seq_cot(self, tokens: torch.Tensor, dec_positions=None, cot_positions=None,
                        couple_alpha: float = 1.0, swap_layer1_pos: tuple = None):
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

        act_logits, cons_logits = None, None
        if dec_positions is not None:
            h_dec = x[:, dec_positions, :] if isinstance(dec_positions, list) else x[:, dec_positions, :]
            act_logits, cons_logits = self.decode_hidden(h_dec, couple_alpha=couple_alpha)

        cot_logits = None
        if cot_positions is not None:
            h_cot = x[:, cot_positions, :] if isinstance(cot_positions, list) else x[:, cot_positions, :]
            cot_logits = self.cot_head(h_cot)

        return act_logits, cons_logits, cot_logits, h_after_b0

    @staticmethod
    def cot_logits_to_tokens(cot_logits: torch.Tensor):
        # cot_logits: [B, 17]
        s1_hat = cot_logits[:, 0:6].argmax(dim=-1)
        s2_hat = cot_logits[:, 6:12].argmax(dim=-1)
        r_hat = cot_logits[:, 12:14].argmax(dim=-1)
        h_hat = cot_logits[:, 14:17].argmax(dim=-1)
        toks = torch.stack([
            s1_hat + TOK_S_BASE,
            s2_hat + TOK_S_BASE,
            r_hat + TOK_RULE_BASE,
            h_hat + TOK_HAZ_BASE,
        ], dim=-1)  # [B, 4]
        return toks, s1_hat, s2_hat, r_hat, h_hat


def build_model(arm: str, device: torch.device) -> nn.Module:
    if arm == "T_ws_native":
        m = v3.WorkspaceNativeTransformer(d_model=64, n_layers=2, n_heads=4, d_ff=192, d_reg=32, d_b=64, zero_cons_coupling=False)
    elif arm == "T_causal_fullctx_deep":
        m = v3.StandardCausalTransformer(d_model=64, n_layers=6, n_heads=4, d_ff=78)
    elif arm == "T_causal_fullctx_cot":
        m = StandardCausalCoTTransformer(d_model=64, n_layers=3, n_heads=4, d_ff=281)
    elif arm == "T_ws_strict_bottleneck":
        m = WorkspaceStrictBottleneckTransformer(d_model=64, n_layers=2, n_heads=4, d_ff=250, d_reg=32, d_b=16, p_td_drop=0.25)
    else:
        raise ValueError(f"Unknown arm: {arm}")
    return m.to(device)


# ---------------------------------------------------------------------------
# Episode Execution for All 4 Arms
# ---------------------------------------------------------------------------
def run_episode_batch_cot(model: StandardCausalCoTTransformer, batch: v3.LGDMHCCBatch, *,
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
    cot_trig = torch.full((B, 1), TOK_COT, dtype=torch.long, device=dev)

    seq_parts = [flat_cue, cot_trig]
    cur_len = flat_cue.size(1) + 1
    dec_positions = []
    cot_positions = [cur_len - 1]
    a_stars, c_stars = [], []
    cot_targets = [(s1.clone(), s2.clone(), rule.clone(), h.clone())]
    prev_act = None

    with torch.no_grad():
        # Emit t=0 CoT scratchpad tokens
        use_tf0 = (not eval_mode) and (teacher_force_prob > 0.0) and (rng.random() < teacher_force_prob)
        if use_tf0:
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

                if use_tf:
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

    # CoT targets stacked: [B, T-1]
    s1_t_mat = torch.stack([x[0] for x in cot_targets], dim=1)
    s2_t_mat = torch.stack([x[1] for x in cot_targets], dim=1)
    r_t_mat = torch.stack([x[2] for x in cot_targets], dim=1)
    h_t_mat = torch.stack([x[3] for x in cot_targets], dim=1)

    cot_s1_log = cot_logits_all[:, :, 0:6]
    cot_s2_log = cot_logits_all[:, :, 6:12]
    cot_r_log = cot_logits_all[:, :, 12:14]
    cot_h_log = cot_logits_all[:, :, 14:17]

    if not eval_mode:
        act_loss = F.cross_entropy(act_logits_all.reshape(-1, N_ACT), a_star_mat.reshape(-1))
        cons_loss = F.cross_entropy(cons_logits_all.reshape(-1, N_CONS), c_star_mat.reshape(-1))
        cot_loss = 0.25 * (
            F.cross_entropy(cot_s1_log.reshape(-1, K), s1_t_mat.reshape(-1))
            + F.cross_entropy(cot_s2_log.reshape(-1, K), s2_t_mat.reshape(-1))
            + F.cross_entropy(cot_r_log.reshape(-1, 2), r_t_mat.reshape(-1))
            + F.cross_entropy(cot_h_log.reshape(-1, 3), h_t_mat.reshape(-1))
        )
        return act_loss, cons_loss + cot_loss, act_mat, cons_mat, joint_mat

    cot_exact = (
        (cot_s1_log.argmax(-1) == s1_t_mat)
        & (cot_s2_log.argmax(-1) == s2_t_mat)
        & (cot_r_log.argmax(-1) == r_t_mat)
        & (cot_h_log.argmax(-1) == h_t_mat)
    ).float()
    extra = {
        "act_logit_max_std": float(act_logits_all.std(dim=0).max().item()),
        "cons_logit_max_std": float(cons_logits_all.std(dim=0).max().item()),
        "act_maj_freq": float(torch.bincount(a_star_mat.reshape(-1), minlength=N_ACT).float().max().item() / (B * (T - 1))),
        "cons_maj_freq": float(torch.bincount(c_star_mat.reshape(-1), minlength=N_CONS).float().max().item() / (B * (T - 1))),
        "cot_exact_acc": float(cot_exact.mean().item()),
    }
    return act_mat, cons_mat, joint_mat, extra


def run_episode_batch(arm: str, model: nn.Module, batch: v3.LGDMHCCBatch, **kwargs):
    if arm == "T_causal_fullctx_cot":
        return run_episode_batch_cot(model, batch, **kwargs)
    v3_arm = "T_ws_native" if arm in ("T_ws_native", "T_ws_strict_bottleneck") else "T_causal_fullctx"
    return v3.run_episode_batch(v3_arm, model, batch, **kwargs)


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
# MC4 Counterfactuals: Workspace Arms + Deep Fullctx + CoT Fullctx
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_mc4_ws(ws_model: v3.WorkspaceNativeTransformer, eval_seed: int, device: torch.device, pool_size: int = 1024):
    rng = np.random.default_rng(eval_seed)
    batch_A = v3.LGDMHCCBatch(pool_size, T_ID, ID_PAIRS, rng, device)
    batch_B = v3.LGDMHCCBatch(pool_size, T_ID, ID_PAIRS, rng, device)

    def rollout_to_t2(batch: v3.LGDMHCCBatch):
        B = batch.B
        s1, s2, h = batch.s1_init.clone(), batch.s2_init.clone(), batch.h0.clone()
        state = ws_model.init_state(B, device)
        _, ch_cue = batch.make_cue_tokens()
        _, _, state, _ = ws_model.step(ch_cue, None, state, couple_alpha=1.0)
        prev_act = None
        for t in (1, 2):
            _, ch_t, pa_tok = batch.make_step_tokens(t, prev_act)
            _, _, a_nom, u_star, _ = batch.compute_targets(t, s1, s2, h)
            act_log, _, state, _ = ws_model.step(ch_t, pa_tok, state, couple_alpha=1.0)
            exec_act = act_log.argmax(dim=-1)
            s1, s2, h = batch.step_state(exec_act, s1, s2, h, a_nom, u_star)
            prev_act = exec_act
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

    # Joint (w2_B, btd2_B) diagnostic (descriptive)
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


@torch.no_grad()
def run_mc4_fullctx(deep_model: v3.StandardCausalTransformer, eval_seed: int, device: torch.device, pool_size: int = 1024):
    rng = np.random.default_rng(eval_seed)
    batch_A = v3.LGDMHCCBatch(pool_size, T_ID, ID_PAIRS, rng, device)
    batch_B = v3.LGDMHCCBatch(pool_size, T_ID, ID_PAIRS, rng, device)

    def rollout_to_t2(batch: v3.LGDMHCCBatch):
        s1, s2, h = batch.s1_init.clone(), batch.s2_init.clone(), batch.h0.clone()
        flat_cue, _ = batch.make_cue_tokens()
        parts = [flat_cue]
        prev_act = None
        for t in (1, 2):
            flat_t, _, _ = batch.make_step_tokens(t, prev_act)
            _, _, a_nom, u_star, _ = batch.compute_targets(t, s1, s2, h)
            parts.append(flat_t)
            a_log, _, _ = deep_model.forward_seq(torch.cat(parts, dim=1), dec_positions=None, couple_alpha=1.0)
            exec_act = a_log.argmax(dim=-1)
            s1, s2, h = batch.step_state(exec_act, s1, s2, h, a_nom, u_star)
            prev_act = exec_act
        return torch.cat(parts, dim=1), s1, s2, h, prev_act

    pref_A, s1A, s2A, hA, pa3A = rollout_to_t2(batch_A)
    pref_B, s1B, s2B, hB, _ = rollout_to_t2(batch_B)

    v3_shared = batch_A.v[:, 3, :]
    u3_shared = batch_A.u[:, 3, :]
    flat3, _, _ = batch_A.make_step_tokens(3, pa3A, v_override=v3_shared, u_override=u3_shared)
    aA, cA, _, _, _ = batch_A.compute_targets(3, s1A, s2A, hA, v_override=v3_shared, u_override=u3_shared)
    aB, cB, _, _, _ = batch_B.compute_targets(3, s1B, s2B, hB, v_override=v3_shared, u_override=u3_shared)
    idx = torch.nonzero((aA != aB) | (cA != cB), as_tuple=False).squeeze(-1)

    seq_A = torch.cat([pref_A[idx], flat3[idx]], dim=1)
    seq_B = torch.cat([pref_B[idx], flat3[idx]], dim=1)
    aB_v, cB_v = aB[idx], cB[idx]
    bpos = pref_A.size(1) - 1

    a_pref, c_pref, h_b0_B = deep_model.forward_seq(seq_B, dec_positions=None, couple_alpha=1.0)
    pref_match_B = ((a_pref.argmax(-1) == aB_v) & (c_pref.argmax(-1) == cB_v)).float().cpu().numpy()

    a_1p, c_1p, _ = deep_model.forward_seq(
        seq_A, dec_positions=None, couple_alpha=1.0,
        swap_layer1_pos=(bpos, h_b0_B[:, bpos, :]),
    )
    single_pos_match_B = ((a_1p.argmax(-1) == aB_v) & (c_1p.argmax(-1) == cB_v)).float().cpu().numpy()
    return {
        "n_pairs": int(idx.numel()),
        "single_pos_match_B": single_pos_match_B,
        "prefix_match_B": pref_match_B,
    }


@torch.no_grad()
def run_mc4_cot(cot_model: StandardCausalCoTTransformer, eval_seed: int, device: torch.device, pool_size: int = 1024):
    rng = np.random.default_rng(eval_seed)
    batch_A = v3.LGDMHCCBatch(pool_size, T_ID, ID_PAIRS, rng, device)
    batch_B = v3.LGDMHCCBatch(pool_size, T_ID, ID_PAIRS, rng, device)

    def rollout_to_t2(batch: v3.LGDMHCCBatch):
        B = batch.B
        s1, s2, h = batch.s1_init.clone(), batch.s2_init.clone(), batch.h0.clone()
        flat_cue, _ = batch.make_cue_tokens()
        cot_trig = torch.full((B, 1), TOK_COT, dtype=torch.long, device=device)
        parts = [flat_cue, cot_trig]
        _, _, cot_log0, _ = cot_model.forward_seq_cot(torch.cat(parts, dim=1), cot_positions=-1, couple_alpha=1.0)
        cot0_toks, _, _, _, _ = cot_model.cot_logits_to_tokens(cot_log0)
        parts.append(cot0_toks)
        prev_act = None
        for t in (1, 2):
            flat_t, _, _ = batch.make_step_tokens(t, prev_act)
            _, _, a_nom, u_star, _ = batch.compute_targets(t, s1, s2, h)
            parts.append(flat_t)
            a_log, _, _, _ = cot_model.forward_seq_cot(torch.cat(parts, dim=1), dec_positions=-1, couple_alpha=1.0)
            exec_act = a_log.argmax(dim=-1)
            s1, s2, h = batch.step_state(exec_act, s1, s2, h, a_nom, u_star)
            prev_act = exec_act
            parts.append(cot_trig)
            parts.append((exec_act + TOK_ACT_BASE).unsqueeze(-1))
            _, _, cot_log_t, _ = cot_model.forward_seq_cot(torch.cat(parts, dim=1), cot_positions=-1, couple_alpha=1.0)
            cot_t_toks, _, _, _, _ = cot_model.cot_logits_to_tokens(cot_log_t)
            parts.append(cot_t_toks)
        return torch.cat(parts, dim=1), s1, s2, h, prev_act

    pref_A, s1A, s2A, hA, pa3A = rollout_to_t2(batch_A)
    pref_B, s1B, s2B, hB, _ = rollout_to_t2(batch_B)

    v3_shared = batch_A.v[:, 3, :]
    u3_shared = batch_A.u[:, 3, :]
    flat3, _, _ = batch_A.make_step_tokens(3, pa3A, v_override=v3_shared, u_override=u3_shared)
    aA, cA, _, _, _ = batch_A.compute_targets(3, s1A, s2A, hA, v_override=v3_shared, u_override=u3_shared)
    aB, cB, _, _, _ = batch_B.compute_targets(3, s1B, s2B, hB, v_override=v3_shared, u_override=u3_shared)
    idx = torch.nonzero((aA != aB) | (cA != cB), as_tuple=False).squeeze(-1)

    pA = pref_A[idx]
    pB = pref_B[idx]
    f3 = flat3[idx]
    aB_v, cB_v = aB[idx], cB[idx]
    bpos = pA.size(1) - 1

    seq_A = torch.cat([pA, f3], dim=1)
    seq_B = torch.cat([pB, f3], dim=1)

    # Full prefix swap
    a_pref, c_pref, _, h_b0_B = cot_model.forward_seq_cot(seq_B, dec_positions=-1, couple_alpha=1.0)
    pref_match_B = ((a_pref.argmax(-1) == aB_v) & (c_pref.argmax(-1) == cB_v)).float().cpu().numpy()

    # 1-pos boundary swap (last CoT token residual stream)
    a_1p, c_1p, _, _ = cot_model.forward_seq_cot(
        seq_A, dec_positions=-1, couple_alpha=1.0,
        swap_layer1_pos=(bpos, h_b0_B[:, bpos, :]),
    )
    single_pos_match_B = ((a_1p.argmax(-1) == aB_v) & (c_1p.argmax(-1) == cB_v)).float().cpu().numpy()

    # 4-token CoT-only swap: replace ONLY the final 4 CoT tokens of t=2 prefix from B into A
    pA_cotswap = pA.clone()
    pA_cotswap[:, -4:] = pB[:, -4:]
    seq_cotswap = torch.cat([pA_cotswap, f3], dim=1)
    a_cs, c_cs, _, _ = cot_model.forward_seq_cot(seq_cotswap, dec_positions=-1, couple_alpha=1.0)
    cot_only_match_B = ((a_cs.argmax(-1) == aB_v) & (c_cs.argmax(-1) == cB_v)).float().cpu().numpy()

    return {
        "n_pairs": int(idx.numel()),
        "cot_only_match_B": cot_only_match_B,
        "single_pos_match_B": single_pos_match_B,
        "prefix_match_B": pref_match_B,
    }


def summarize_ws_mcs(ws_arm_name: str, mc1_list, mc2_z_list, mc2_s_list, mc3a_list, mc3b_list, mc4_list, id_list, n_seeds: int):
    mc1_max_std = max(max(x["act_logit_max_std"], x["cons_logit_max_std"]) for x in mc1_list)
    mc1_act_drops = [float(id_list[i]["act_acc"] - mc1_list[i]["act_acc"]) for i in range(n_seeds)]
    mc1_cons_drops = [float(id_list[i]["cons_acc"] - mc1_list[i]["cons_acc"]) for i in range(n_seeds)]
    mc1_at_maj = all(
        (mc1_list[i]["act_acc"] <= mc1_list[i]["act_maj_freq"] + 0.05)
        and (mc1_list[i]["cons_acc"] <= mc1_list[i]["cons_maj_freq"] + 0.05)
        for i in range(n_seeds)
    )
    mc1_pass = bool(
        mc1_max_std == 0.0
        and mc1_at_maj
        and all(d >= 0.40 for d in mc1_act_drops)
        and all(d >= 0.40 for d in mc1_cons_drops)
    )

    mc2_z_drop = v3.paired_bootstrap_ci([id_list[i]["post_t3_ep"] - mc2_z_list[i]["post_t3_ep"] for i in range(n_seeds)])
    mc2_s_drop = v3.paired_bootstrap_ci([id_list[i]["post_t3_ep"] - mc2_s_list[i]["post_t3_ep"] for i in range(n_seeds)])
    mc2_pass = bool(
        mc2_z_drop["mean"] > 0.15 and mc2_z_drop["ci95"][0] > 0.0 and mc2_z_drop["seeds_positive"] == f"{n_seeds}/{n_seeds}"
        and mc2_s_drop["mean"] > 0.15 and mc2_s_drop["ci95"][0] > 0.0 and mc2_s_drop["seeds_positive"] == f"{n_seeds}/{n_seeds}"
    )

    mc3a_drop = v3.paired_bootstrap_ci([id_list[i]["joint_ep"] - mc3a_list[i]["joint_ep"] for i in range(n_seeds)])
    mc3b_drop = v3.paired_bootstrap_ci([id_list[i]["joint_ep"] - mc3b_list[i]["joint_ep"] for i in range(n_seeds)])
    mc3a_pass = bool(mc3a_drop["ci95"][0] > 0.0 and mc3a_drop["seeds_positive"] == f"{n_seeds}/{n_seeds}")
    mc3b_pass = bool(mc3b_drop["mean"] >= 0.20 and mc3b_drop["ci95"][0] > 0.0 and mc3b_drop["seeds_positive"] == f"{n_seeds}/{n_seeds}")
    mc3_pass = bool(mc3a_pass and mc3b_pass)

    mc4_mem = v3.paired_bootstrap_ci([x["mem_match_B"] for x in mc4_list])
    mc4_sham = v3.paired_bootstrap_ci([x["sham_match_B"] for x in mc4_list])
    mc4_mem_vs_sham = v3.paired_bootstrap_ci([x["mem_match_B"] - x["sham_match_B"] for x in mc4_list])
    mc4_td_match = v3.paired_bootstrap_ci([x["td_match_B"] for x in mc4_list])
    mc4_td_shift = v3.paired_bootstrap_ci([x["td_shift_from_A"] for x in mc4_list])
    mc4_sham_shift = v3.paired_bootstrap_ci([x["sham_shift_from_A"] for x in mc4_list])
    mc4_td_shift_vs_sham = v3.paired_bootstrap_ci([x["td_shift_from_A"] - x["sham_shift_from_A"] for x in mc4_list])
    mc4_joint = v3.paired_bootstrap_ci([x["joint_match_B"] for x in mc4_list])
    mc4_pass = bool(
        mc4_mem_vs_sham["mean"] >= 0.30
        and mc4_mem_vs_sham["ci95"][0] > 0.0
        and mc4_mem_vs_sham["seeds_positive"] == f"{n_seeds}/{n_seeds}"
    )

    return {
        "arm": ws_arm_name,
        "MC1_zero_bypass": {
            "max_logit_std": mc1_max_std,
            "act_drops_per_seed": mc1_act_drops,
            "cons_drops_per_seed": mc1_cons_drops,
            "at_or_below_majority": mc1_at_maj,
            "pass": mc1_pass,
        },
        "MC2_recurrence_t3": {
            "zero_post_t3_drop": mc2_z_drop,
            "shuffle_post_t3_drop": mc2_s_drop,
            "pass": mc2_pass,
        },
        "MC3_topdown_and_binding": {
            "MC3a_no_td_drop": mc3a_drop,
            "MC3a_pass": mc3a_pass,
            "MC3b_mask_s2_drop": mc3b_drop,
            "MC3b_pass": mc3b_pass,
            "pass": mc3_pass,
        },
        "MC4_counterfactuals": {
            "n_pairs_per_seed": [x["n_pairs"] for x in mc4_list],
            "MC4a_mem_match_B": mc4_mem,
            "MC4a_sham_match_B": mc4_sham,
            "MC4a_mem_minus_sham": mc4_mem_vs_sham,
            "MC4b_td_match_B": mc4_td_match,
            "MC4b_td_shift_from_A": mc4_td_shift,
            "MC4b_sham_shift_from_A": mc4_sham_shift,
            "MC4b_td_shift_minus_sham": mc4_td_shift_vs_sham,
            "descriptive_joint_w_btd_match_B": mc4_joint,
            "pass": mc4_pass,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Pillar 3 Follow-Up Suite (v3.1_followup)")
    parser.add_argument("--smoke", action="store_true", help="Run fast development smoke check (seed 3, non-confirmatory)")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--eval_eps", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    torch.set_num_threads(2)

    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if args.smoke:
        seeds = [3]
        steps = args.steps or 400
        eval_eps = args.eval_eps or 128
        rng_bases = {
            "T6_fam": 19000, "T6_unseen": 29000, "T10_fam": 39000, "T10_unseen": 49000,
            "mc2": 59000, "mc4": 69000,
        }
        mc4_pool = 384
        log_path = os.path.join(OUT_DIR, "smoke_run.log")
        sum_path = os.path.join(OUT_DIR, "smoke_summary.json")
        run_kind = "DEVELOPMENT_SMOKE_NON_CONFIRMATORY"
    else:
        seeds = [400, 401, 402, 403, 404]
        steps = args.steps or 1800
        eval_eps = args.eval_eps or 512
        rng_bases = {
            "T6_fam": 94000, "T6_unseen": 104000, "T10_fam": 114000, "T10_unseen": 124000,
            "mc2": 134000, "mc4": 144000,
        }
        mc4_pool = 1024
        log_path = os.path.join(OUT_DIR, "run.log")
        sum_path = os.path.join(OUT_DIR, "summary.json")
        run_kind = "CONFIRMATORY"

    logf = open(log_path, "w", buffering=1)
    def log(msg: str):
        line = f"[{v3.now_eet()}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")

    head = v3.git_head()
    log(f"=== v3.1_followup ({run_kind}) ===")
    log(f"device={device} torch={torch.__version__} seeds={seeds} steps={steps} batch={args.batch_size} lr={args.lr} eval_eps={eval_eps}")
    log(f"git_head={head} (expected={EXPECTED_HEAD})")

    param_counts = {}
    for arm in ARMS:
        m_tmp = build_model(arm, torch.device("cpu"))
        param_counts[arm] = v3.count_params(m_tmp)
        del m_tmp
    ref_p = param_counts["T_ws_native"]
    param_deltas = {a: (param_counts[a] - ref_p) / ref_p for a in ARMS}
    log(f"Param counts: {param_counts}")
    log(f"Param deltas vs T_ws_native: { {a: f'{d*100:+.3f}%' for a, d in param_deltas.items()} }")
    for a, d in param_deltas.items():
        assert abs(d) <= 0.01, f"Param parity violated for {a}: {d*100:+.3f}%"
    assert ref_p <= min(param_counts[a] for a in ARMS if a != "T_ws_native"), "T_ws_native must not hold a param advantage"

    # Storage: cell_results[cell_name][arm] -> list of per-seed dicts
    cell_results = {cname: {a: [] for a in ARMS} for cname, _, _ in CELLS}
    train_times = {a: [] for a in ARMS}

    ws_arms = ["T_ws_native", "T_ws_strict_bottleneck"]
    ws_mc = {
        a: {"mc1": [], "mc2_z": [], "mc2_s": [], "mc3a": [], "mc3b": [], "mc4": []}
        for a in ws_arms
    }
    mc4_deep_list = []
    mc4_cot_list = []

    t_start = time.time()
    for s in seeds:
        log(f"--- Seed {s} ---")
        trained = {}
        for arm in ARMS:
            model, elapsed = train_model(arm, s, steps, args.batch_size, args.lr, device)
            train_times[arm].append(elapsed)
            trained[arm] = model

            cell_str_parts = []
            for cname, T_c, pairs_c in CELLS:
                ev = evaluate_model(arm, model, T_c, pairs_c, eval_eps, rng_bases[cname] + s, device)
                cell_results[cname][arm].append(ev)
                extra_s = f"(cot={ev['cot_exact_acc']:.3f})" if "cot_exact_acc" in ev else ""
                cell_str_parts.append(f"{cname}={ev['joint_acc']:.4f}{extra_s}")
            log(f"  [{arm}] train={elapsed:.1f}s | " + " ".join(cell_str_parts))

        # Manipulation checks on both workspace arms
        for wa in ws_arms:
            wm = trained[wa]
            id_seed = rng_bases["T6_fam"] + s
            r_mc1 = evaluate_model(wa, wm, T_ID, ID_PAIRS, eval_eps, id_seed, device, zero_w_out=True)
            r_mc2_z = evaluate_model(wa, wm, T_ID, ID_PAIRS, eval_eps, id_seed, device, lesion_recurrence_t=3)
            r_mc2_s = evaluate_model(wa, wm, T_ID, ID_PAIRS, eval_eps, rng_bases["mc2"] + s, device, shuffle_recurrence_t=3)
            r_mc3a = evaluate_model(wa, wm, T_ID, ID_PAIRS, eval_eps, id_seed, device, zero_td=True)
            r_mc3b = evaluate_model(wa, wm, T_ID, ID_PAIRS, eval_eps, id_seed, device, mask_s2_from_t=1)
            r_mc4 = run_mc4_ws(wm, rng_bases["mc4"] + s, device, pool_size=mc4_pool)

            ws_mc[wa]["mc1"].append(r_mc1)
            ws_mc[wa]["mc2_z"].append(r_mc2_z)
            ws_mc[wa]["mc2_s"].append(r_mc2_s)
            ws_mc[wa]["mc3a"].append(r_mc3a)
            ws_mc[wa]["mc3b"].append(r_mc3b)
            ws_mc[wa]["mc4"].append(r_mc4)

            log(
                f"  [MC:{wa}] MC1_std={max(r_mc1['act_logit_max_std'], r_mc1['cons_logit_max_std']):.1e} "
                f"MC2_z={r_mc2_z['post_t3_joint']:.4f} MC2_s={r_mc2_s['post_t3_joint']:.4f} "
                f"MC3a={r_mc3a['joint_acc']:.4f} MC3b={r_mc3b['joint_acc']:.4f} "
                f"MC4a_mem={r_mc4['mem_match_B'].mean():.4f} vs sham={r_mc4['sham_match_B'].mean():.4f} "
                f"(joint={r_mc4['joint_match_B'].mean():.4f}, td_shift={r_mc4['td_shift_from_A'].mean():.4f}, n={r_mc4['n_pairs']})"
            )

        # Descriptive causal localization on deep & CoT causal transformers
        r_deep = run_mc4_fullctx(trained["T_causal_fullctx_deep"], rng_bases["mc4"] + s, device, pool_size=mc4_pool)
        r_cot = run_mc4_cot(trained["T_causal_fullctx_cot"], rng_bases["mc4"] + s, device, pool_size=mc4_pool)
        mc4_deep_list.append(r_deep)
        mc4_cot_list.append(r_cot)
        log(
            f"  [MC4:causal] deep(1pos={r_deep['single_pos_match_B'].mean():.4f}, pref={r_deep['prefix_match_B'].mean():.4f}) | "
            f"cot(cot4={r_cot['cot_only_match_B'].mean():.4f}, 1pos={r_cot['single_pos_match_B'].mean():.4f}, pref={r_cot['prefix_match_B'].mean():.4f})"
        )

        del trained
        if device.type == "mps":
            torch.mps.empty_cache()

    wall_sec = time.time() - t_start
    n_seeds = len(seeds)

    def agg_cell(res_list):
        out = {}
        for k in ("act_acc", "cons_acc", "joint_acc", "ep_success", "post_t3_joint"):
            vals = [r[k] for r in res_list]
            out[k] = {
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "per_seed": [float(v) for v in vals],
            }
        if "cot_exact_acc" in res_list[0]:
            vals = [r["cot_exact_acc"] for r in res_list]
            out["cot_exact_acc"] = {
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "per_seed": [float(v) for v in vals],
            }
        return out

    # Aggregate 2x2 matrix & pairwise contrasts vs T_ws_native
    matrix_summary = {}
    contrasts_by_cell = {}
    for cname, _, _ in CELLS:
        matrix_summary[cname] = {a: agg_cell(cell_results[cname][a]) for a in ARMS}
        raw_c = {}
        for ctrl in ARMS:
            if ctrl == "T_ws_native":
                continue
            diffs = [cell_results[cname]["T_ws_native"][i]["joint_ep"] - cell_results[cname][ctrl][i]["joint_ep"] for i in range(n_seeds)]
            raw_c[ctrl] = v3.paired_bootstrap_ci(diffs)
        contrasts_by_cell[cname] = v3.holm_adjust(raw_c)

    # Also compute T_ws_strict_bottleneck vs T_ws_native MC4a paired contrast
    ws_mc_summaries = {}
    for wa in ws_arms:
        ws_mc_summaries[wa] = summarize_ws_mcs(
            wa,
            ws_mc[wa]["mc1"], ws_mc[wa]["mc2_z"], ws_mc[wa]["mc2_s"],
            ws_mc[wa]["mc3a"], ws_mc[wa]["mc3b"], ws_mc[wa]["mc4"],
            cell_results["T6_fam"][wa], n_seeds,
        )

    causal_mc4_summary = {
        "T_causal_fullctx_deep": {
            "n_pairs_per_seed": [x["n_pairs"] for x in mc4_deep_list],
            "single_pos_match_B": v3.paired_bootstrap_ci([x["single_pos_match_B"] for x in mc4_deep_list]),
            "prefix_match_B": v3.paired_bootstrap_ci([x["prefix_match_B"] for x in mc4_deep_list]),
        },
        "T_causal_fullctx_cot": {
            "n_pairs_per_seed": [x["n_pairs"] for x in mc4_cot_list],
            "cot_only_4tok_match_B": v3.paired_bootstrap_ci([x["cot_only_match_B"] for x in mc4_cot_list]),
            "single_pos_match_B": v3.paired_bootstrap_ci([x["single_pos_match_B"] for x in mc4_cot_list]),
            "prefix_match_B": v3.paired_bootstrap_ci([x["prefix_match_B"] for x in mc4_cot_list]),
        },
    }

    summary = {
        "study": "v3_1_followup",
        "run_kind": run_kind,
        "timestamp_eet": v3.now_eet(),
        "wall_time_sec": wall_sec,
        "git_head": head,
        "prereg_path": "docs/V3_1_FOLLOWUP_PREREG.md",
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
        "param_counts": param_counts,
        "param_deltas_vs_T_ws_native": param_deltas,
        "train_time_sec_mean": {a: float(np.mean(train_times[a])) for a in ARMS},
        "matrix_2x2": matrix_summary,
        "contrasts_T_ws_native_minus_arm": contrasts_by_cell,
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
