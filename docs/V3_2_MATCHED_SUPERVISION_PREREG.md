# Pre-Registration: Pillar 3 Matched State-Supervision & Compute-Budget Study (`v3.2_matched_supervision`)

**Date:** 2026-12-19  
**Study:** *IEEE Transactions on Artificial Intelligence* (IEEE TAI) — Isolating Externalized Scratchpad vs. Matched State Supervision & Teacher-Forced Exposure (`v3.2`)  
**Target Venue:** *IEEE Transactions on Artificial Intelligence* (IEEE TAI)  
**Epistemic Boundary:** Subjective experience: undetermined; current experiments test functional indicators only and make no claim regarding phenomenal consciousness.

---

## 1. Motivation & Experimental Question

In `v3.1_followup` (seeds 400-404), the 3-layer causal Transformer with discrete CoT scratchpad (`T_causal_fullctx_cot`) beat `T_ws_native` on 5/5 seeds on both unseen specialist-pair cells (`T6_unseen` +0.1902, `T10_unseen` +0.1156), while trailing on familiar pairs (`T10_fam` -0.2892, 5/5 seeds). However, as identified in independent review, `T_causal_fullctx_cot` in `v3.1` received **two** training signals that `T_ws_native` did not receive:
1. **Auxiliary 4-field state supervision** (`s1, s2, rule, h`, `loss_weight = 1.0`, average cross-entropy across the 4 fields at `t = 0 .. T-2`).
2. **Teacher-forced state-field exposure** during training (ground-truth 4-field state tokens fed into context during training under the teacher-forcing schedule, disabled at evaluation).

`v3.2_matched_supervision` isolates whether the **externalized discrete scratchpad itself** explains the unseen-pair compositional gain once **state targets, auxiliary state-supervision loss, teacher-forced exposure, parameter budget, and training budget** are matched across architectures, while explicitly separating **predicted-state evaluation** (primary) from **oracle state replay** (diagnostic).

---

## 2. Environment (`LG-DMHCC`) & 2x2 Evaluation Matrix

Identical `LG-DMHCC` closed-loop environment and `VOCAB_SIZE = 36` as `v3_transformer_bridge` (`scripts/run_v3_transformer_bridge.py`, read-only), using `TOK_COT = 35` solely for `T_causal_cot_matched`.
- `ID_PAIRS`: 20 seen ordered specialist pairs; `OOD_PAIRS`: 10 strictly held-out unseen ordered specialist pairs.
- **2x2 Evaluation Cells (512 episodes per cell per seed, fresh disjoint eval RNGs):**
  1. `T6_fam`: `T = 6`, `ID_PAIRS` (in-distribution baseline)
  2. `T6_unseen`: `T = 6`, `OOD_PAIRS` (pure compositional pair shift at fixed horizon)
  3. `T10_fam`: `T = 10`, `ID_PAIRS` (pure horizon extrapolation on familiar pairs)
  4. `T10_unseen`: `T = 10`, `OOD_PAIRS` (joint horizon + pair-novelty OOD shift)

---

## 3. Four Parameter-Matched & Compute-Instrumented Arms (Exact Hyperparameters)

All four arms use RoPE and RMSNorm, receive the **exact same 4-field state-supervision targets** `(s1, s2, rule, h)` at `t = 0` (after cue) and `t = 1 .. T-2` (post-action state after executing `exec_act`), and train with the **exact same loss**:
`L_total = act_loss + 1.0 * cons_loss + 1.0 * state_loss`, where `state_loss = 0.25 * (CE(s1) + CE(s2) + CE(rule) + CE(h))`.

All four arms are parameter-matched within **+/-0.15%** of `T_causal_cot_matched` (`168,021` params); neither workspace arm holds a parameter or forward-FLOPs advantage over `T_causal_cot_matched`. Every hyperparameter below matches `scripts/run_v3_2_matched_supervision.py` 1-to-1:

| Arm | Layers | `d_model` | `n_heads` | `d_ff` | State Supervision & Exposure | Exact Params | Delta vs CoT | Single-Pass MACs (`T=6`) |
|---|---|---|---|---|---|---|---|---|
| `T_ws_sup_tf` | 2 (enc) | 64 | 4 | **157** | `d_reg=32` (`d_w=96`), `d_b=64`; 4-field `state_head(cat([w, act_emb]))` (`160 -> 17`); factorized token state injection (`inj_s1, inj_s2, inj_ctx: 64 -> 32`, `tanh(r + d)`) into `(r_s1, r_s2, r_ctx)` + recomputed `b_td`; **teacher-forced state tokens during training**, predicted discrete state tokens at primary eval, ground-truth state tokens at `oracle_replay` diagnostic | **167,844** | -0.105% | 15,124,768 (0.397x CoT) |
| `T_ws_sup_notf` | 2 (enc) | 64 | 4 | **181** | `d_reg=32` (`d_w=96`), `d_b=64`; identical 4-field `state_head(cat([w, act_emb]))` (`160 -> 17`); **NO state-token injection / NO teacher-forced state exposure** | **167,796** | -0.134% | 16,273,696 (0.427x CoT) |
| `T_causal_cot_matched` | 3 | 64 | 4 | **281** | Standard causal RoPE Transformer + 4-field `cot_head` (`64 -> 17`); emits `[<COT>, S_{s1}, S_{s2}, RULE_r, HAZ_h]` after cue and `[<COT>, ACT_exec, S_{s1'}, S_{s2'}, RULE_r, HAZ_{h'}]` after `t = 1..T-2`; **teacher-forced during training**, strictly autoregressive predicted state at primary eval, ground-truth CoT tokens at `oracle_replay` diagnostic | **168,021** | 0.000% | 38,090,560 (1.000x CoT) |
| `T_causal_sup_noscrat` | 3 | 64 | 4 | **278** | Standard causal RoPE Transformer over full episode history (`flat_cue + flat_1..T-1`, **ZERO scratchpad tokens in context**); 4-field `state_head(cat([h_t, act_emb]))` (`128 -> 17`) at `t = 0` and `t = 1..T-2` | **167,948** | -0.043% | 29,892,224 (0.785x CoT) |

**Compute-budget instrumentation:** All four arms train for identical `steps = 1800`, `batch_size = 128`, `lr = 3e-3`. Per-arm exact parameter counts, theoretical single-pass forward MACs/FLOPs (`FLOPs = 2 * MACs`) per `T = 6` episode, and empirical MPS wall-clock training time (s/seed) are recorded in `results/v3_2_matched_supervision/summary.json`.

---

## 4. Pre-Registered Hypotheses & Falsifiers

Primary evaluation is strictly **predicted-state evaluation** (`oracle_replay = False`, teacher forcing disabled). Within each 2x2 cell, we run paired episode-level bootstrap (`B = 2000`, default `v3` fixed RNG seed `20261219`) with Holm-Bonferroni adjustment across the **4 primary pairwise contrasts** (`alpha = 0.05`):
1. `T_causal_cot_matched - T_causal_sup_noscrat`
2. `T_ws_sup_tf - T_causal_cot_matched`
3. `T_ws_sup_notf - T_causal_cot_matched`
4. `T_ws_sup_tf - T_ws_sup_notf`

Secondary supporting contrasts (`T_ws_sup_tf - T_causal_sup_noscrat`, `T_ws_sup_notf - T_causal_sup_noscrat`) are also reported with bootstrap 95% CIs and seed-win counts.

### Competing Hypotheses & Falsifiers
1. **H-Scratchpad (Externalized Discrete Scratchpad Effect):**
   - *Support:* `T_causal_cot_matched > T_causal_sup_noscrat` on unseen pairs (`T6_unseen` and `T10_unseen`) under predicted-state eval with Holm-adjusted `p < 0.05`, 95% CI `> 0`, and `5/5` seeds positive.
   - *Falsifier:* `T_causal_sup_noscrat` matches or exceeds `T_causal_cot_matched` on unseen pairs (or fails the 5/5 / Holm gate), showing auxiliary state supervision alone - not the discrete scratchpad - explains the causal Transformer's gain.
2. **H-Supervision-Equalizes (Matched Supervision / TF Closes Unseen-Pair Gap):**
   - *Support:* Once state supervision (and TF state exposure) are matched, `T_ws_sup_tf` or `T_ws_sup_notf` closes or reverses the `v3.1` unseen-pair deficit against `T_causal_cot_matched` (i.e., `T_causal_cot_matched` no longer beats the matched workspace arm on 5/5 seeds with Holm `p < 0.05`, or the workspace arm outperforms `T_causal_cot_matched` on `T6_unseen` / `T10_unseen`).
   - *Falsifier:* `T_causal_cot_matched` still decisively beats BOTH `T_ws_sup_tf` and `T_ws_sup_notf` on `T6_unseen` and `T10_unseen` (5/5 seeds, Holm `p < 0.05`), demonstrating an unseen-pair advantage specific to the externalized causal scratchpad even under matched supervision and TF exposure.
3. **H-Workspace-Horizon (Familiar-Pair & Horizon Advantage):**
   - *Support:* `T_ws_sup_tf` and/or `T_ws_sup_notf` retain a statistically significant advantage over both causal arms on `T6_fam` and `T10_fam` (5/5 seeds, Holm `p < 0.05`, 95% CI `> 0`).
   - *Falsifier:* Either causal arm matches or exceeds both workspace arms on `T6_fam` or `T10_fam`.
4. **Exposure-Bias Diagnostic (`oracle_replay - predicted_state`):**
   - Evaluated on the **exact same 512 episodes per cell per seed** for both `T_ws_sup_tf` and `T_causal_cot_matched` (actions remain strictly model-predicted; only the 4 state tokens fed into the next step are replaced with ground truth). Quantifies whether predicted-state error compounding disproportionately limits one architecture at `T = 6` or `T = 10`.

---

## 5. Manipulation Checks & Causal Localization

- **Workspace arms (`T_ws_sup_tf` and `T_ws_sup_notf`):** Full MC1 (zero-bypass), MC2 (recurrence zero/shuffle at `t = 3`), MC3a (zero top-down `b_td`), MC3b (mask `s_2` from `t >= 1`), and MC4 (MC4a gated memory-only swap `>= 0.30` over sham, MC4b descriptive top-down swap, and descriptive joint swap) with identical gates as `v3.1`.
- **Causal arms:**
  - `T_causal_cot_matched`: descriptive 4-token CoT-only swap vs 1-position boundary swap vs full-prefix swap at `t = 3`.
  - `T_causal_sup_noscrat`: descriptive 1-position boundary swap vs full-prefix swap at `t = 3`.

---

## 6. Training Protocol, RNG Hygiene & Hardware Controls

- **Training:** `steps = 1800`, `batch_size = 128`, `lr = 3e-3`, AdamW (`weight_decay = 1e-3`), cosine LR schedule with warmup (`min(100, steps // 15)`), gradient clip `1.0`, teacher-forcing `1.0` for first 45% of steps decaying linearly to `0.0` by 70% of steps, `couple_alpha` ramped `0 -> 1` over first 25% of steps.
- **Development smoke run (non-confirmatory):** `--smoke`, seed `5`, 200 steps, 128 eval episodes, saved to `results/v3_2_matched_supervision/smoke_summary.json`.
- **Confirmatory benchmark (untouched):** Fresh training seeds `500, 501, 502, 503, 504`; fresh disjoint eval RNG bases:
  - `T6_fam`: `154000 + seed`
  - `T6_unseen`: `164000 + seed`
  - `T10_fam`: `174000 + seed`
  - `T10_unseen`: `184000 + seed`
  - `MC2 shuffle`: `194000 + seed`
  - `MC4 counterfactuals`: `204000 + seed`
- **Hardware:** Apple M5 Max MPS (`torch.set_num_threads(2)`, MPS memory guard `<= 20 GB`), single sequential process.
