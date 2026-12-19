# Pre-Registration: Pillar 3 Follow-Up Suite (`v3.1_followup`)

**Date:** 2026-12-19  
**Study:** IEEE Transactions on Artificial Intelligence — Conditional Architectural Taxonomy Follow-Up (`v3.1`)  
**Target Standard:** *IEEE Transactions on Artificial Intelligence*  
**Epistemic Boundary:** Subjective experience: undetermined; current experiments test functional indicators only and make no claim regarding phenomenal consciousness.

---

## 1. Motivation & Three Reviewer Questions

Pillar 3 (`v3_transformer_bridge`, seeds 300-304) established that a ~168k-parameter workspace-native recurrent Transformer (`T_ws_native`, 0.8126 ID / 0.3098 OOD) decisively outperforms parameter-matched 3-layer standard causal Transformers (`T_causal_step` 0.2084 ID; `T_causal_fullctx` 0.2722 ID / 0.2178 OOD) and local-routing recurrent Transformers (`T_local_perm` 0.2366 ID) while passing MC1-MC3, **but** falsified H3-B in that regime because independent memory counterfactual swaps (MC4a) scored `+0.2093` over sham (below the `>= 0.30` gate), and because OOD evaluation conflated horizon extrapolation (`T=6 -> T=10`) with pair novelty (`ID_PAIRS -> OOD_PAIRS`).

This pre-registered follow-up suite (`v3.1_followup`) directly tests three targeted hypotheses to resolve those three open questions:

1. **Exp A1 — Depth Scaling (`T_causal_fullctx_deep`):** Does doubling standard causal Transformer depth (3 -> 6 layers, parameter-matched at ~168k params) close the performance gap with `T_ws_native`?
   - *H-A1-Null (Depth-insufficiency):* `T_ws_native` retains a statistically significant advantage over `T_causal_fullctx_deep` on ID and OOD (Holm-adjusted p < 0.05, 95% CI > 0, 5/5 seeds).
   - *H-A1-Alt (Depth-sufficiency):* `T_causal_fullctx_deep` closes the gap and matches or exceeds `T_ws_native` on ID or OOD.
2. **Exp A2 — Externalized Token Scratchpad / CoT (`T_causal_fullctx_cot` — Scenario Z):** Does giving a parameter-matched 3-layer standard causal Transformer explicit step-by-step discrete state-summary scratchpad tokens (`<COT> S_{s1} S_{s2} RULE_r HAZ_h`, supervised during training and generated strictly autoregressively at evaluation, with zero hidden-state recurrence) allow it to emulate a recurrent workspace?
   - *H-A2-Alt (Scenario Z Externalized Recurrence):* `T_causal_fullctx_cot` closes or reverses the accuracy gap with `T_ws_native` across the 2x2 generalization matrix, and swapping only the 4 CoT tokens at the end of t=2 transfers latent state causally (`cot_swap_match_B > single_pos_match_B`).
   - *H-A2-Null (Token-CoT Failure):* Autoregressive CoT error compounding causes `T_causal_fullctx_cot` to fall significantly below `T_ws_native` on ID and/or long-horizon (`T=10`) cells.
3. **Exp B — 2x2 Generalization Matrix (All 4 Arms):** Crossing horizon (`T=6` vs `T=10`) with pair novelty (`familiar ID_PAIRS` vs `unseen OOD_PAIRS`) across all 4 arms separates length extrapolation from compositional specialist-pair shift.
4. **Exp C — Strict-Bottleneck Workspace (`T_ws_strict_bottleneck`):** In v3 `T_ws_native`, the top-down broadcast `b_td` had width `d_b=64` with an unbounded additive FiLM bias `beta`, allowing persistent state to leak redundantly into `b_td` and diluting memory-only swaps (MC4a = +0.2093 vs sham). `T_ws_strict_bottleneck` restricts `b_td` to a normalized low-rank bottleneck (`d_b=16`, `LayerNorm + tanh`, bounded FiLM bias `0.25 * tanh(beta)`) with `p_td_drop=0.25` random top-down dropout during training (0.0 at evaluation).
   - *H-C-Localized:* `T_ws_strict_bottleneck` clears the pre-registered MC4a sufficiency gate (`mem_B - sham_B >= 0.30`, 95% CI > 0, 5/5 seeds positive) while preserving MC1-MC3 and strong ID accuracy.
   - *H-C-Tradeoff (Falsifier):* Either MC4a remains `< 0.30`, or tightening `b_td` breaks MC3a (top-down necessity) or degrades ID/OOD accuracy — demonstrating a fundamental distributed-encoding trade-off.

---

## 2. Environment (`LG-DMHCC`) & 2x2 Evaluation Matrix

Identical `LG-DMHCC` closed-loop environment and `VOCAB_SIZE = 36` as `v3_transformer_bridge` (`scripts/run_v3_transformer_bridge.py`, read-only), using token ID `35` (`TOK_COT = 35`, previously unused inside `VOCAB_SIZE = 36`) solely for `T_causal_fullctx_cot`.
- `ID_PAIRS`: 20 seen ordered specialist pairs; `OOD_PAIRS`: 10 strictly held-out unseen ordered specialist pairs.
- **2x2 Evaluation Cells (512 episodes per cell per seed, disjoint eval RNGs):**
  1. `T6_fam`: `T=6`, `ID_PAIRS` (ID baseline)
  2. `T6_unseen`: `T=6`, `OOD_PAIRS` (pure compositional pair shift at fixed horizon)
  3. `T10_fam`: `T=10`, `ID_PAIRS` (pure horizon extrapolation on familiar pairs)
  4. `T10_unseen`: `T=10`, `OOD_PAIRS` (joint horizon + pair-novelty OOD shift)

---

## 3. Four Parameter-Matched Transformer Arms (Exact Hyperparameters)

All four arms use RoPE and RMSNorm and are parameter-matched within **+0.25%** of `T_ws_native` (167,897 params); `T_ws_native` never holds a parameter advantage over any other arm. Every hyperparameter below is verified 1-to-1 against `scripts/run_v3_1_followup.py`:

| Arm | Layers | `d_model` | `n_heads` | `d_ff` | Extra Architectural Spec | Exact Params | Delta vs `T_ws_native` |
|---|---|---|---|---|---|---|---|
| `T_ws_native` | 2 (enc) | 64 | 4 | **192** | `d_reg=32` (`d_w=96`), `d_b=64`, unbounded FiLM `beta`, `p_td_drop=0.0` | **167,897** | +0.000% |
| `T_causal_fullctx_deep` | 6 | 64 | 4 | **78** | Standard causal RoPE Transformer over full episode history | **168,269** | +0.222% |
| `T_causal_fullctx_cot` | 3 | 64 | 4 | **281** | Standard causal RoPE Transformer + 4-field discrete CoT head (`s1(6), s2(6), r(2), h(3)` = 1,105 params); emits `[<COT>, S_{s1}, S_{s2}, RULE_r, HAZ_h]` after cue and `[<COT>, ACT_exec, S_{s1'}, S_{s2'}, RULE_r, HAZ_{h'}]` after steps t=1..T-2; strictly autoregressive at eval | **168,021** | +0.074% |
| `T_ws_strict_bottleneck` | 2 (enc) | 64 | 4 | **250** | `d_reg=32` (`d_w=96`), `d_b=16`, `b_td = tanh(LayerNorm(Linear(96, 16)(w)))`, bounded FiLM `beta = 0.25 * tanh(beta_raw)`, `p_td_drop=0.25` during training (0.0 at eval) | **167,933** | +0.021% |

---

## 4. Training Protocol, Manipulation Checks & Statistical Plan

- **Training:** `steps = 1800`, `batch_size = 128`, `lr = 3e-3`, AdamW (`weight_decay = 1e-3`), cosine schedule with warmup, gradient clip `1.0`, teacher-forcing `1.0` for first 45% of steps decaying linearly to `0.0` by 70% of steps, `couple_alpha` ramped `0 -> 1` over first 25% of steps. For `T_causal_fullctx_cot`, total loss is `act_loss + 1.0 * cons_loss + 1.0 * cot_loss`; for all other arms, `act_loss + 1.0 * cons_loss`.
- **Manipulation Checks (run on BOTH `T_ws_native` and `T_ws_strict_bottleneck`):**
  - **MC1 (Zero-Bypass):** Zeroing `w_out` yields `max_logit_std == 0.0`, drops action & consequence accuracy to/below majority level, and drops ID accuracy by `>= 0.40` on 5/5 seeds.
  - **MC2 (Recurrence at t=3):** Zeroing `w_2` AND shuffling `w_2` at t=3 each drop `post_t3_joint` by `> 0.15` (95% CI > 0, 5/5 seeds).
  - **MC3 (Top-Down & S2 Binding):** MC3a (zero `b_td`) drops ID `joint_acc` (95% CI > 0, 5/5 seeds); MC3b (mask `s_2` from t >= 1) drops ID `joint_acc` by `>= 0.20` (95% CI > 0, 5/5 seeds).
  - **MC4 (Fixed-Input Answer-Changing Counterfactuals at t=3):**
    - **MC4a (Gated):** Memory-only swap `(w2_B, btd2_A)` exact match to donor ground truth `(a*_B, c*_B)` minus matched distractor-specialist sham `>= 0.30` (95% CI > 0, 5/5 seeds positive).
    - **MC4b (Descriptive):** Top-down-only swap `(w2_A, btd2_B)` donor match and prediction-shift rate vs matched sham.
    - **Descriptive Causal Localization on `T_causal_fullctx_deep` and `T_causal_fullctx_cot`:** Single boundary-token layer-1 swap vs full prefix swap (and, for `T_causal_fullctx_cot`, **4-token CoT-only swap** at the end of t=2).
- **Statistical Inference:** Paired episode-level bootstrap (`B = 2000`, fixed RNG seed `20261219`) with Holm-Bonferroni correction across the 3 pairwise contrasts against `T_ws_native` within each 2x2 cell (`alpha = 0.05`). All negative results and failed checks are reported verbatim without relaxing gates.

---

## 5. RNG Hygiene & Hardware Controls

- **Development smoke run (non-confirmatory):** `--smoke`, seed `3`, 400 steps, 128 eval episodes, saved to `results/v3_1_followup/smoke_summary.json`.
- **Confirmatory benchmark (untouched):** Fresh training seeds `400, 401, 402, 403, 404`; disjoint eval RNG bases:
  - `T6_fam`: `94000 + seed`
  - `T6_unseen`: `104000 + seed`
  - `T10_fam`: `114000 + seed`
  - `T10_unseen`: `124000 + seed`
  - `MC2 shuffle`: `134000 + seed`
  - `MC4 counterfactuals`: `144000 + seed`
- **Hardware:** Apple M5 Max MPS (`torch.set_num_threads(2)`, MPS memory guard `<= 20 GB`), single sequential process.
