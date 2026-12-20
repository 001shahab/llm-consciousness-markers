# v3.3 Protocol Lock — Prospective Amendment 1

- **Timestamp:** 2026-12-20 00:35 EET (Europe/Tallinn)
- **Parent lock:** `docs/V3_3_ORBIT_DISJOINT_PREREG_DOT.md`
- **Parent lock SHA-256:** `1f0e2b3849abcc3226f1eea0406c3968742eac1c26adedbc2756025af44a0300`
- **Status:** Prospective amendment frozen before any test-stream access, training, or confirmatory evaluation. The parent lock is untouched.

## Purpose
This amendment resolves six implementation-level ambiguities identified during read-only audit of the parent lock against the frozen `v3.2` template (`WorkspaceSupervisedTransformer` in `scripts/run_v3_2_matched_supervision.py`), ensuring strict cross-specialist isolation in `P`, exact parameter and executed-operation FLOPs parity between `W` and `P`, and unambiguous execution of the training schedule and secondary mechanism check.

## Prospective Resolutions

### 1. Feedback Boundary and Executed-FLOPs Symmetry
- `encode_specialists(ch_toks)` runs **once** per step without top-down FiLM (an unconditioned 2-layer causal RoPE Transformer over the `K = 6` channels, `d_model = 64`, `n_heads = 4`, `d_ff = 157`), producing `h_spec` of shape `[B, K, d_model]`.
- Top-down feedback enters **after** `encode_specialists` as per-recipient FiLM conditioning on `h_spec`. For each recipient consumer `m in {s1, s2, ctx}`:
  - In **W (shared feedback):** `b_td_m = b_td_net(cat([r_s1, r_s2, r_ctx], dim=-1))` for each `m in {s1, s2, ctx}`.
  - In **P (private feedback):** `b_td_m = b_td_net(cat([r_m, r_m, r_m], dim=-1))` for each `m in {s1, s2, ctx}`.
- Both `W` and `P` execute the exact same dense `b_td_net` projection 3 times per step (once per recipient) with no dummy operations, then apply `film_proj(b_td_m)` to `h_spec` to produce `h_spec_m = h_spec * (1 + 0.5 * tanh(gamma_m)) + beta_m`, which feeds recipient `m`'s own slot attention `(q_m, k_m, v_m)` and recurrent cell `gru_m`.
- At `t = 0` (cue step), initial feedback `b_td_m` is the zero vector `[B, d_b]` for all `m`, matching `v3.2`.

### 2. `gru_ctx` Cross-Slot Edge Removal
- In `v3.2`, `gru_ctx` ingested `cat([att_s1, att_s2, att_ctx, pa_emb])` (dimension `4 * d_reg`), which would create a direct cross-specialist path into `r_ctx` in `P`.
- In `v3.3`, `att_s1` and `att_s2` are removed from `gru_ctx` in **both** `W` and `P`. All three recurrent cells (`gru_s1`, `gru_s2`, `gru_ctx`) take `cat([att_m, pa_emb])` of dimension `2 * d_reg = 64` and output `d_reg = 32`.
- Consequently, cross-specialist feedback enters recipient computation solely through `b_td_m` in `W`, and is identically zero (`max |d r_m(t+1) / d r_{m'}(t)| == 0.0` for all `m' != m`) in `P`.

### 3. Owner-Local State Heads, Owner-Local Readback, and Centralized Executive
- Auxiliary state heads are strictly owner-local in **both** `W` and `P`:
  - `state_head_s1`: `Linear(d_reg + d_model, 6)` taking `cat([r_s1, act_emb])` -> `s1` logits.
  - `state_head_s2`: `Linear(d_reg + d_model, 6)` taking `cat([r_s2, act_emb])` -> `s2` logits.
  - `state_head_ctx`: `Linear(d_reg + d_model, 5)` taking `cat([r_ctx, act_emb])` -> `rule` (2) and `hazard` (3) logits.
- Readback injection is strictly owner-local in **both** `W` and `P`:
  - `r_s1 <- tanh(r_s1 + inj_s1(tok_emb(s1_tok)))`
  - `r_s2 <- tanh(r_s2 + inj_s2(tok_emb(s2_tok)))`
  - `r_ctx <- tanh(r_ctx + inj_ctx(0.5 * (tok_emb(r_tok) + tok_emb(h_tok))))`
  followed by recomputing `b_td_m` from the post-injection registers.
- The centralized executive readout (`b_exec`, `cons_head`, `cons_embed`, `cons_gate`, `act_head`) operates on `w = cat([r_s1, r_s2, r_ctx])` in both `W` and `P`, with no extra pooled state head and no feedback from executive outputs back into the registers.

### 4. Teacher-Forcing Bernoulli Granularity and `couple_alpha`
- The linear teacher-forcing probability for state-token readback is `p_tf(u) = 1.0 - u / 1799.0` for training update `u in {0, ..., 1799}`.
- Bernoulli draws are sampled **per episode-step** (`shape = (B,)` at each state-readback step `t in {0, ..., T-2}`) from stream 5 (`PCG64/SeedSequence([330330, 5, s, f, 6])`), using the exact same boolean masks for `W` and `P`.
- `couple_alpha = 1.0` is fixed throughout training and evaluation in both arms.

### 5. Executed-Operation FLOPs Profiling via Explicit Linear GRU Cells
- The three recurrent cells (`gru_s1`, `gru_s2`, `gru_ctx`) are implemented as `LinearGRUCell` using explicit `nn.Linear` input-to-gate (`x2h`) and hidden-to-gate (`h2h`) projections. This is mathematically identical to `nn.GRUCell` (identical parameter count and forward/backward equations) while ensuring PyTorch's `torch.utils.flop_counter.FlopCounterMode` natively traces 100% of executed matrix operations during both training (forward + backward) and inference.

### 6. Secondary Donor-Swap Mechanism Check Specification
- At a fixed mid-episode decision step (`t = 3` on `T = 6` test episodes), for each recipient episode `i`:
  - Hold recipient `i`'s current inputs `ch_t_i`, previous action `pa_tok_i`, and pre-step register state `w_prev_i` (reflecting recipient `i`'s prefix `0..t-1`) **fixed**.
  - Evaluate candidate donors `j != i` (whose earlier prefixes `0..t-1` differ, yielding `b_td_prev_j != b_td_prev_i`) on recipient `i`'s exact current input `(ch_t_i, pa_tok_i)` with donor `j`'s own state `(w_prev_j, b_td_prev_j)` to obtain donor `j`'s predicted answer `(a_donor, c_donor)` on that input.
  - Select an **answer-changing donor** `j` where `(a_donor, c_donor) != (a_rec, c_rec)` and a **same-location, same-answer sham donor** `j_sham` from the eligible donor pool where `(a_sham, c_sham) == (a_rec, c_rec)` and `b_td_prev_j_sham != b_td_prev_i`.
  - Swap **only** the cross-specialist feedback `b_td_prev` at the declared `b_td` boundary (`b_td_prev_i -> b_td_prev_j` vs `b_td_prev_j_sham`) while keeping `ch_t_i`, `pa_tok_i`, and `w_prev_i` fixed.
  - Report donor-target match, recipient-target loss, separate action and consequence-label counts, and unavailable eligible pair counts (never silently excluding unavailable pairs from primary analysis).
