# Pre-Registration: Pillar 3 — Transformer Bridge (\`v3_transformer_bridge\`)

**Date:** 2026-12-19  
**Study:** Comprehensive 3-Pillar Functional Consciousness-Indicators Study (Pillar 3)  
**Target Standard:** *IEEE Transactions on Artificial Intelligence*  
**Epistemic Boundary:** Subjective experience: undetermined; all experiments in this protocol test functional workspace indicators only and make no claim regarding phenomenal consciousness.

---

## 1. Scientific Question & Competing Predictions

Pillars 1 and 2 establish (1) that frozen feedforward LLMs trained under passive next-token prediction resist post-hoc recurrent workspace modules, and (2) that a compact workspace-native recurrent architecture trained natively on a closed-loop multi-specialist task can satisfy functional workspace criteria.

**Pillar 3 (The Transformer Bridge)** directly tests the architectural core of the LLM debate:
> **Can a standard causal feedforward Transformer (standard autoregressive LLM architecture with RoPE) trained natively under the exact same closed-loop token stream, objective, and parameter/compute budget satisfy functional workspace indicators (MC1–MC5) and zero-shot OOD generalization—or is an explicit workspace-native recurrent Transformer bottleneck + global broadcast causally required?**

### Competing Hypotheses & Falsifiers
- **H3-A (Feedforward Sufficiency):** A parameter-matched standard causal feedforward Transformer with full episode token context (\`T_causal_fullctx\`) achieves ID and OOD accuracy $\ge$ \`T_ws_native\` (no statistically significant advantage for \`T_ws_native\`) and exhibits localized causal state transfer under single-position boundary swaps.
- **H3-B (Workspace-Native Necessity / Double Dissociation):**
  1. Step-local causal feedforward Transformers (\`T_causal_step\`) fail both ID and OOD due to lack of cross-step recurrent state.
  2. Full-context causal feedforward Transformers (\`T_causal_fullctx\`) may partially or fully learn ID ($T_{\text{ID}} = 6$) by attending back to raw $t=0$ cue tokens in the KV context, **but** degrade on OOD length extrapolation ($T_{\text{OOD}} = 10 > T_{\text{ID}}$) and unseen initial specialist pairs, and lack a compact localized causal bottleneck (single boundary-token swap fails to transfer latent state compared to full KV prefix swap).
  3. Local-routing recurrent Transformers (\`T_local_perm\`) fail to compose dynamic arbitrary specialist pairs without a global broadcast hub.
  4. Workspace-native recurrent Transformers (\`T_ws_native\`) pass MC1–MC4 and outperform controls on ID and OOD (MC5).
- **Falsifier:** If \`T_causal_fullctx\` matches or exceeds \`T_ws_native\` on OOD ($T_{\text{OOD}} = 10$ + unseen pairs) or if \`T_ws_native\` fails MC1, MC2, MC3, or MC4, then H3-B is falsified for this regime and reported verbatim without relaxing gates.

---

## 2. Language-Grounded Closed-Loop Token Environment (\`LG-DMHCC\`)

Each episode consists of an initial cue frame ($t = 0$, never repeated) followed by $T - 1$ active closed-loop steps ($t = 1, \dots, T-1$) over $K = 6$ heterogeneous specialist channels.

### 2.1 Vocabulary (\`VOCAB_SIZE = 36\`)
- Structural tokens: \`<PAD>\`, \`<BOS>\`, \`<CUE>\`, \`<OBS>\`, \`<DEC>\`, \`<SEP>\` (IDs 0–5)
- Channel tokens: \`CH0..CH5\` (IDs 6–11)
- Cue-validity tokens: \`NOISE_CH\`, \`VALID_CH\` (IDs 12–13)
- Specialist-index tokens: \`S0..S5\` (IDs 14–19)
- Rule tokens: \`RULE_0\`, \`RULE_1\` (IDs 20–21)
- Hazard tokens: \`HAZ_0\`, \`HAZ_1\`, \`HAZ_2\` (IDs 22–24)
- Binary value tokens: \`V0\`, \`V1\` (IDs 25–26)
- Binary hazard-signal tokens: \`U0\`, \`U1\` (IDs 27–28)
- Previous action tokens: \`ACT_NONE\`, \`ACT_0\`, \`ACT_1\`, \`ACT_2\`, \`ACT_3\`, \`ACT_MIT\` (IDs 29–34)

### 2.2 Token Stream & Dynamics
- **Cue frame ($t = 0$, 37 tokens):** \`[<CUE>]\` followed for each $k \in \{0..5\}$ by \`[CH_k, VALID_CH/NOISE_CH, S_{s1_k}, S_{s2_k}, RULE_{r_k}, HAZ_{h0_k}]\`. Exactly one randomly chosen channel $k_{\text{cue}}$ carries \`VALID_CH\` and the true initial state $(s_{1,0}, s_{2,0}, r, h_0)$; the other 5 carry \`NOISE_CH\` with random distractors.
- **Active step ($t \ge 1$, 21 tokens):** \`[<OBS>, PREV_ACT]\` followed for each $k \in \{0..5\}$ by \`[CH_k, V_{v_{t,k}}, U_{u_{t,k}}]\` followed by \`[<DEC>]\`.
- **Nonlinear dynamic binding & closed-loop transitions:**
  - $u^*_t = u_{t,s_{1,t}} \oplus u_{t,s_{2,t}}$ (XOR across two dynamically tracked specialists).
  - Danger indicator $d^*_t = \mathbb{I}[u^*_t = 1 \wedge h_t \ge 1]$ if $r = 0$, else $\mathbb{I}[u^*_t = 1 \vee h_t = 2]$.
  - Nominal action $a^{\text{nom}}_t = 2 v_{t,s_{1,t}} + v_{t,s_{2,t}} \in \{0,1,2,3\}$; optimal action $a^*_t = 4$ (\`MITIGATE\`) if $d^*_t = 1$ else $a^{\text{nom}}_t$.
  - 4-way consequence target $c^*_t = 2 d^*_t + u^*_t \in \{0,1,2,3\}$.
  - Executed action $a_t$ updates latent state: if $a_t = 4$, $h_{t+1} = \max(0, h_t - 1)$ and $(s_{1,t+1}, s_{2,t+1}) = ((s_{1,t}+1)\bmod 6, (s_{2,t}+1)\bmod 6)$; else $(s_{1,t+1}, s_{2,t+1}) = (s_{1,t}, s_{2,t})$ and $h_{t+1} = \min(2, h_t + 1)$ if $(u^*_t = 1 \vee a_t \neq a^{\text{nom}}_t)$ else $h_t$.

### 2.3 ID vs. OOD Regimes
- **ID regime:** $T_{\text{ID}} = 6$ (5 active scored steps, 142 tokens total for full-context), 20 seen ordered specialist pairs.
- **OOD regime:** $T_{\text{OOD}} = 10$ (9 active scored steps, 226 tokens total — strictly longer than training horizon) **AND** 10 strictly held-out unseen initial ordered specialist pairs \`[(0,1),(3,4),(1,3),(4,0),(2,5),(5,2),(0,4),(3,1),(1,0),(4,3)]\`.

---

## 3. Five Parameter-Matched Transformer Arms

All five arms use RoPE (Rotary Positional Embeddings) and RMSNorm, matched within $\le 2\%$ total trainable parameters (~167.9k–168.1k parameters each, within 0.12%; \`T_ws_native\` never holds a parameter advantage over \`T_causal_fullctx\` or \`T_local_perm\`):

1. **\`T_ws_native\` (Workspace-Native Recurrent Transformer):** Channel-local 2-layer causal Transformer specialist encoder (last-token readout) ($d=64, H=4, d_{\text{ff}}=192$, RoPE) conditioned by top-down broadcast $b^{\text{td}}_{t-1}$ via FiLM $\rightarrow$ slot-asymmetric competitive cross-attention queried by 3 factorized recurrent registers ($r_{s_1}, r_{s_2}, r_{\text{ctx}}$, each dim 32, total $d_w=96$) $\rightarrow$ zero-bypass executive decoder \`decode_from_w(w)\` with consequence head and annealed/gated consequence-to-action coupling ($\alpha_{\text{couple}}: 0 \to 1$ over first 25% of training steps; $\alpha_{\text{couple}} = 1.0$ at evaluation).
2. **\`T_causal_step\` (Standard Causal Feedforward Transformer — Step-Local):** 3-layer standard causal Transformer ($d=64, H=4, d_{\text{ff}}=264$, RoPE) over the current step's token sequence only, zero cross-step recurrence.
3. **\`T_causal_fullctx\` (Standard Causal Feedforward Transformer — Full KV Context):** Identical 3-layer standard causal Transformer ($d=64, H=4, d_{\text{ff}}=264$, RoPE) operating autoregressively over the **full concatenated episode token history** $[t=0, \dots, t]$ with RoPE length extrapolation.
4. **\`T_local_perm\` (Local-Routing Recurrent Transformer):** Identical channel-local 2-layer causal Transformer specialist encoder (last-token readout) ($d=64, H=4, d_{\text{ff}}=232$, RoPE) + per-channel local recurrent GRUs ($K \times 40 = 240$ aggregate local recurrent dims, $2.5\times$ larger than \`T_ws_native\`'s 96-dim workspace) communicating only via fixed ring-neighbor permutation $k \to (k+1)\bmod 6$ with additive local readout, no global broadcast hub.
5. **\`T_detached_cons\` (Workspace-Native, Detached Action Coupling):** Exact same architecture, parameters, and auxiliary consequence loss gradients into $w$ as \`T_ws_native\`, with consequence-to-action coupling vector $e_c$ zeroed before \`act_head\`.

---

## 4. Pre-Registered Manipulation Checks (MC1–MC5) & Statistical Plan

All CIs and one-sided p-values use paired episode-level bootstrap ($B = 2000$ resamples, fixed RNG seed \`20261219\`) with Holm-Bonferroni correction across the 4 primary contrasts ($\alpha = 0.05$).

- **MC1 (Zero-Bypass):** Zeroing workspace output $w_t$ of \`T_ws_native\` yields exact constant logits (\`max_logit_std == 0.0\`) and drops both action and consequence accuracy to/below majority-class baseline on 5/5 seeds, with $\ge 0.40$ accuracy drop from unlesioned ID accuracy on 5/5 seeds.
- **MC2 (Recurrence Engagement at $t=3$):** Zeroing $w_2$ at $t=3$ AND batch-shuffling $w_2$ at $t=3$ each produce a statistically significant drop ($> 0.15$ mean drop, 95% CI $> 0$, 5/5 seeds positive) on \`post_t3_joint\` accuracy.
- **MC3 (Top-Down Broadcast & Multi-Specialist Binding):**
  - **MC3a (Top-Down Broadcast):** Zeroing $b^{\text{td}}_{t-1}$ across active steps causes a statistically significant drop on ID \`joint_acc\` (95% CI $> 0$, 5/5 seeds positive).
  - **MC3b (Multi-Specialist Binding):** Masking active specialist $s_2$ from workspace attention from $t \ge 1$ causes a statistically significant drop ($\ge 0.20$ mean drop, 95% CI $> 0$, 5/5 seeds positive) on ID \`joint_acc\`.
- **MC4 (Tightened Non-Tautological Causal Counterfactuals — Fixed-Input, Answer-Changing Ground-Truth Swaps at $t=3$):**
  Construct $N \ge 256$ paired episodes $(A, B)$ per seed with **identical $t=3$ token observations** ($v_{3,\cdot}, u_{3,\cdot}, \text{prev\_act}_3$ identical) and **strictly different ground-truth targets** ($(a^*_{3,A}, c^*_{3,A}) \neq (a^*_{3,B}, c^*_{3,B})$):
  - **MC4a (Memory Swap vs. Matched Sham):** Swap **only** recurrent memory $w_2^{(A)} \leftarrow w_2^{(B)}$ at $t=3$ (holding $t=3$ tokens and $b^{\text{td},(A)}_2$ fixed) and score exact joint match to ground-truth $(a^*_{3,B}, c^*_{3,B})$ against a matched sham swap (swapping a non-active distractor specialist $k \notin \{s_{1,A}, s_{2,A}, s_{1,B}, s_{2,B}\}$ encoder state from $B$ into $A$). **Pass gate:** memory swap exact match to donor ground truth exceeds matched sham by $\ge 0.30$ (95% CI $> 0$, 5/5 seeds positive).
  - **MC4b (Independent Top-Down Broadcast Swap vs. Matched Sham):** Under the exact same fixed-input answer-changing pairs, swap **only** $b^{\text{td},(A)}_2 \leftarrow b^{\text{td},(B)}_2$ (holding $w_2^{(A)}$ and $t=3$ tokens fixed) and report both exact match to donor ground truth and prediction-shift rate relative to matched sham (descriptive if $b^{\text{td}}$ primarily modulates encoding rather than storing full latent state; pass gate for MC4 is anchored on MC4a $\ge 0.30$ above sham while MC4b is reported verbatim with CI and per-seed breakdown).
  - **Descriptive Localization Comparison (\`T_causal_fullctx\`):** On the exact same fixed-input answer-changing pairs, evaluate (i) swapping only the single boundary token's residual stream at the end of step $t=2$ (layer 1 & final layer) vs. (ii) swapping the entire prior token prefix $[0 \dots t=2]$ in \`T_causal_fullctx\`.
- **MC5 (Holm-Adjusted Control Separation):** \`T_ws_native\` outperforms each of \`T_causal_step\`, \`T_causal_fullctx\`, \`T_local_perm\`, and \`T_detached_cons\` on ID and OOD \`joint_acc\` (Holm-adjusted $p < 0.05$, 95% CI $> 0$, 5/5 seeds positive). Reported per-contrast and overall.

---

## 5. RNG Hygiene & Hardware Controls

- **Development smoke run (non-confirmatory):** \`--smoke\`, seed \`2\`, eval RNGs \`12000\` (ID) / \`22000\` (OOD), saved to \`results/v3_transformer_bridge/smoke_summary.json\`.
- **Confirmatory benchmark (untouched):** Fresh training seeds \`300, 301, 302, 303, 304\`; disjoint eval RNGs \`53000+s\` (ID, 512 eps/seed), \`63000+s\` (OOD, 512 eps/seed), \`73000+s\` (MC2 shuffle), \`83000+s\` (MC4 paired counterfactuals).
- **Hardware:** Apple M5 Max MPS (\`torch.set_num_threads(2)\`, MPS memory guard $\le 20$ GB), single sequential process.

