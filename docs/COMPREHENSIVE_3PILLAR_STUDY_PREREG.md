# Comprehensive 3-Pillar Study Pre-Registration: Functional Workspace Indicators in Feedforward LLMs vs. Workspace-Native Architectures

- **Date:** 2026-12-19 03:33:56 EET
- **Git HEAD (verified unchanged):** `55294906fdfdc372cfb4ba8ebe41f986a7345ba8`
- **Scientific Standard:** *IEEE Transactions on AI* — pre-registered hypotheses, parameter-matched controls, stratified paired bootstrap (`B = 2000`), Holm-Bonferroni familywise error control (`alpha = 0.05`), and full reporting of negative results and failed manipulation checks.
- **Reality Boundary:** Subjective experience: undetermined; current experiments test functional indicators only. No experiment in this study tests, proves, or disproves phenomenal consciousness.

---

## 1. Research Question & Competing Predictions

Prior experiments on a frozen feedforward LLM (`google/gemma-4-E4B`) consistently failed to engage post-hoc recurrent workspace adapters. This study tests whether that failure reflects an inherent impossibility of functional workspace mechanisms in neural/transformer systems, or a structural bottleneck of **frozen feedforward backbones trained under passive next-token prediction**.

We test a **3-pillar double dissociation**:
- **Prediction A (Structural Bottleneck Hypothesis):** Post-hoc recurrent patches on a frozen feedforward LLM under passive LM loss fail to engage recurrence (Pillar 1), whereas removing the feedforward bypass and training natively in a closed-loop multi-specialist task yields genuine recurrent workspace engagement, top-down broadcast, zero-shot OOD compositionality, and non-tautological causal counterfactual steering (Pillar 2), and this architectural gap persists in a head-to-head language-grounded transformer comparison (Pillar 3).
- **Prediction B (Standard Transformer Sufficiency / Universal Null):** Either (i) workspace-native architectures still fail seed reliability, OOD generalization, or causal counterfactual checks against parameter-matched controls (falsifying Pillar 2), or (ii) a standard causal feedforward transformer trained under the same closed-loop objective matches or exceeds the workspace-native recurrent transformer on functional indicators (falsifying Pillar 3's architectural necessity claim).

---

## 2. Pillar 1 — Frozen Feedforward LLM & Post-Hoc Patch Limit (Compiled Evidence Ledger)

**Machine-readable ledger:** `results/comprehensive_study/pillar1_ledger.json` (SHA-256: `87d71f153f800921f577568466deef876584ec6048220dc36e2cc02f2be1b42a`)

All Pillar 1 metrics are compiled read-only from verified result files on disk (zero new training, zero edits to frozen files):
1. **v1.0 Frozen Battery (`docs/FREEZE_v1.0_PASSES.md`, `results/phase3_battery/gemma/STATS.json`):** 2 of 8 hypotheses supported (`H6` preliminary pending C8 control; `H8` capability preservation, not consciousness evidence), 1 mixed (`H4`), 5 not supported (`H1, H2, H3, H5, H7`).
2. **v1.1 S5 Extension (`results/phase5_battery/gemma/STATS_v11.json`, `SUMMARY_v11.md`):** 0 of 4 passed (`MC1` failed; `H9/H10/H11` did not pass pre-registered criteria against controls/lesions).
3. **v1.2 Floor Pilots P1 & P1b (`results/pilot_v12/P1_floor.json`, `results/pilot_v12_p1b/P1b_floor.json`):** Both recorded as failed pilots (`0/8` runs passed in P1; `0/8` runs passed in P1b across all tested floor multipliers and seeds).
4. **v1.2 C8 Option A / H12 (`results/c8_option_a_h12/summary.json`, frozen prereg `395137e0...`):**
   - **Pre-registered verdict:** `INCONCLUSIVE_MANIPULATION_CHECK_FAILED`; **H6 stays preliminary.**
   - **Manipulation check failure:** Recurrence engagement (`r_S2 >= rho_min12 = 0.044352`) failed on `0/5` seeds (`r_S2` in `0.01780..0.02106`).
   - **Descriptive contrast only:** `S2 > C8_matched` was `+0.05405` (95% CI `[0.04148, 0.06758]`, `p_Holm = 0.0015`, 5/5 seeds), but because the pre-registered engagement check failed, this contrast is **descriptive only** and neither rules out placement nor resolves H6.
   - **Methods disclosures:** (a) The earlier C8 smoke run evaluated the first 10 of the 100 held-out test chunks (overlap disclosed verbatim; frozen run untouched); (b) `C9` failed the capability gate (mean NLL `2.953` vs. `S2`'s `2.270`).

---

## 3. Pillar 2 — Workspace-Native Causal Proof (`v2.1_workspace_native`)

**Runner:** `scripts/run_v2_1_workspace_native.py`  
**Outputs:** `results/v2_1_workspace_native/summary.json`, `run.log` (confirmatory); `smoke_summary.json`, `smoke_run.log` (development only)  
**Hardware:** CPU-only (`torch.set_num_threads(2)`, at most 4–5 parallel workers) so MPS remains 100% free for Pillar 3.

### 3.1 Task (`DMHCC-v2`) & Architectural Upgrades over `v2`
`DMHCC-v2` is a closed-loop multi-step decision-and-consequence task with `K = 6` specialists, `20` ID initial specialist pairs (`T = 6`), and `10` unseen OOD initial specialist pairs (`T = 8`). In `v2`, `W_native` passed MC2/MC3/MC4 but failed seed grokking reliability (`2/5` seeds) and zero-shot OOD pair compositionality (`0.2469`). `v2.1` introduces two targeted architectural fixes:
1. **Factorized Slot-Indexed Recurrent Registers (targeting OOD compositionality):** The recurrent workspace state `w_t = [w_s1, w_s2, w_hr]` is partitioned into three explicit registers:
   - `w_s1` (slot-1 recurrent register, `GRUCell` reading only slot-1 attended vector `z1` and `w_s1_prev`),
   - `w_s2` (slot-2 recurrent register, `GRUCell` reading only slot-2 attended vector `z2` and `w_s2_prev`),
   - `w_hr` (shared hazard/rule register, `GRUCell` reading fused `(z1, z2)` and `w_hr_prev`).
   - Top-down broadcast is additive-factorized across the workspace registers: `b_td = b_td_s1(w_s1) + b_td_s2(w_s2) + b_td_hr(w_hr)`.
   - **Strict zero-bypass invariant:** Output heads (`act_head`, `cons_head`) read **exclusively** from `w_t = [w_s1, w_s2, w_hr]` via `decode_from_w(w_t)`.
2. **Slot-Asymmetric Queries & Annealed Consequence-to-Action Coupling (targeting 5/5 seed reliability):**
   - Each slot has a distinct learned slot embedding and `LayerNorm` on both queries and keys (`q_ln`, `k_ln`) to prevent symmetry collapse.
   - Consequence-to-action coupling `e_c = cons_embed(softmax(cons_logits))` is scaled by a smooth annealing schedule `alpha_c(step)` ramping from `0.0 -> 1.0` after warmup (`0.0` for steps `<= 20%`, linear ramp `0 -> 1` over `20%..45%`, `1.0` thereafter and at all evaluations).

### 3.2 Five Parameter-Matched Arms
1. `W_native`: Full workspace-native recurrent architecture (recurrence on, consequence loss on, annealed `e_c` coupling on).
2. `C_feedforward`: Exact same architecture (`0.0%` param diff), recurrence disabled (`w_prev = w0`, `b_td_prev = 0` at every step).
3. `C_local_perm`: Parameter-matched (within `<= 1.0%` of `W_native`) local recurrent control with fixed ring-permutation routing and no global broadcast hub.
4. `C_no_consequence`: Exact same architecture (`0.0%` param diff), consequence gradients detached from workspace and `e_c = 0`.
5. `C_detached_cons`: Exact same architecture (`0.0%` param diff), consequence gradients flow into workspace, but `e_c = 0` (isolating action coupling alone).

### 3.3 Strict Smoke vs. Confirmatory RNG Separation
- **Development Smoke (`--smoke`, non-confirmatory):** `seed = 1`, eval RNGs `11000` (ID), `21000` (OOD), `31000` (MC2), `41000` (MC4). Saved strictly to `smoke_summary.json` / `smoke_run.log`.
- **Confirmatory Run (untouched):** 5 fresh seeds `200, 201, 202, 203, 204`; disjoint evaluation RNGs `52000+s` (ID, 512 eps/seed), `62000+s` (OOD, 512 eps/seed), `72000+s` (MC2 shuffle), `82000+s` (MC4 counterfactuals).
- **Inference:** Stratified paired bootstrap (`B = 2000`, fixed seed `20261219`), Holm-Bonferroni correction across the 4 primary contrasts at `alpha = 0.05`.

### 3.4 Pre-Registered Manipulation Checks & Falsifiers (MC1–MC5)
- **MC1 (Zero-bypass):** Setting `w_t = 0` yields `max_logit_std == 0.0` on 5/5 seeds AND drops both `act_acc` and `cons_acc` by `>= 0.45` (95% CI `>= 0.45`, 5/5 seeds).
- **MC2 (Recurrence engagement at `t = 3`):** Zeroing `w_2` and batch-shuffling `w_2` at `t = 3` each drop `post_t3_joint` by `>= 0.25` (95% CI `> 0`, 5/5 seeds).
- **MC3 (Broadcast & multi-specialist binding):** Masking active specialist `s_2` drops `joint_acc` by `>= 0.20` (95% CI `> 0`, 5/5 seeds) AND zeroing top-down broadcast `b_td` drops `joint_acc` by `>= 0.05` (95% CI `> 0`, 5/5 seeds).
- **MC4 (Tightened Fixed-Input Ground-Truth Counterfactual Suite — no tautology):**
  - The tautological whole-state `decode_from_w(w_donor)` check from `v2` is **dropped**.
  - Paired episodes `(A, B)` at `t = 3` share **bitwise identical** step-3 observations (`x3_A == x3_B`, including identical `v_3`, `u_3`, and `prev_act`), differ in latent history `(s1_3, s2_3, h_3, r)`, and have strictly different ground-truth optimal targets (`a*_A != a*_B` AND `c*_A != c*_B`).
  - **MC4a (Memory-only counterfactual swap):** Swapping only `w_2^(A) <- w_2^(B)` (holding `x3_A` and `b_td2_A` fixed) must achieve ground-truth counterfactual joint accuracy `>= 0.50` (95% CI `>= 0.50`, 5/5 seeds) AND exceed the matched distractor-specialist hidden-state sham (`Delta > 0`, 95% CI `> 0`, 5/5 seeds).
  - **MC4b (Independent top-down broadcast perturbation):** Swapping only `b_td2^(A) <- b_td2^(B)` (holding `x3_A` and `w_2^(A)` fixed) must exceed the matched distractor-specialist sham on output perturbation (flip-from-A rate `Delta > 0`, 95% CI `> 0`, 5/5 seeds). Joint `(w_2 + b_td2)` swap is also reported to cleanly dissociate memory from broadcast.
- **MC5 (Control separation on ID and OOD):** All 4 Holm-adjusted contrasts (`W_native > C_feedforward`, `C_local_perm`, `C_no_consequence`, `C_detached_cons`) on `joint_acc` pass (`p_Holm < 0.05`, 95% CI `> 0`, 5/5 seeds positive) on both ID and OOD. Any failing contrast is reported verbatim without relaxing gates.

---

## 4. Pillar 3 — The LLM Bridge (`v3_transformer_bridge`)

Executed in parallel on MPS under `docs/V3_TRANSFORMER_BRIDGE_PREREG.md` and `results/v3_transformer_bridge/`:
- Head-to-head comparison on a language-grounded closed-loop task between a **standard causal feedforward transformer** and a **workspace-native recurrent transformer** (same context, matched parameters, same closed-loop objective), evaluated with the same non-tautological causal intervention suite (MC1–MC5).
