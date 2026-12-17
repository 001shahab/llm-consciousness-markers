# Deviation R10 and pilot P1b: pre-registration (NOT FROZEN, NOT YET RUN)

> Draft history: drafted 2026-12-17 about 14:05 EET as docs/R10_P1b_PREREG_DRAFT.md; revised about 14:50 EET (Dot 14:29 and 14:48)
> and about 15:00 EET (Dot's review of the first micro-batch, outcome (ii) wording, bootstrap unit); revised about 17:20 EET with
> Dot's 15:30 preflight corrections, then copied to this file, docs/R10_P1b_PREREG.md. The draft file is kept unchanged.
> Launch approval: Shahab Anbarjafari, 17:15 EET ("please focus and let's make it"); Dot supports launch once these corrections are in.
>
> Status: pre-launch version. Nothing in this file has been run. It changes no existing document,
> script, result or manifest. It does not change PROTOCOL.md (v1.0), PROTOCOL_v1.1_extension.md, or the v1.2 pilot plan.
> Drafted 2026-12-17, about 14:05 EET (Europe/Tallinn); revised about 14:50 EET to fold in Dot's reviews of 14:29 and 14:48;
> revised again about 15:00 EET for Dot's 14:5x review (zero offset on the first micro-batch, outcome (ii) wording, bootstrap unit).
> Drafted at Shahab Anbarjafari's (PI) delegation, on an agreement with Dot. Code revision at drafting: v12-draft @ a2c39d5.
> No launch and no commit until Dot has reviewed this revised draft and Shahab has approved.
> Scope: engineering and measurement only. Nothing here claims or implies subjective experience.

## 0. Question

P1b is a bounded pilot. It asks whether **training with centring** achieves basin switching and capability **together**.
The original joint pass rule and thresholds are kept. Switching alone counts as a FAIL.

## 1. Motivation and evidence

**P1 result (kept on record as FAIL).** results/pilot_v12/P1_floor.json (written 2026-12-17 12:51:03 EET): chosen_f = null.
No grid floor (f = 0.0703, 0.1054, 0.1406) passed in either seed, and the f = 0 reference failed both seeds. F_sw was at most
0.0194 against F_sw >= 0.20. F_noise and rho_28 passed. The capability gate failed in every run and got worse as f rose
(mean NLL difference about 0.04-0.05 at f = 0, about 0.88-0.97 at f = 0.1406; margin log(1.02) = 0.0198).

**Diagnostic** (results/pilot_v12_diag_fsw/, untracked scripts/diag_fsw_v12.py and scripts/diag_offset_v12.py):
- controls.json: the existing F_sw code, unchanged, scored every synthetic control as pre-registered in EXPECTATIONS.md
  (written 13:42:38 EET, before any run). Known switch: 0.50394 (expected 64/127). No switch: 0. So the metric is not the cause.
- p1_diag.json: the P1 F_sw values were reproduced exactly. Sign readout is saturated (|w| > 0.95 in >= 99.4% of entries), and
  removing carry or A at test time left F_sw <= 0.044. The workspace input u was nearly constant across positions: its constant
  component held 94.6-98.9% of its energy, against 59% for rms(h14).
- offset_attribution.json: on the evaluation half, u = W(m - mu) + W mu + b, where m is the candidate mixture.
  ||W mu|| was 156-259 and ||b|| about 1.6 in trained runs; cos(W mu, b) was 0.07-0.21. In the untrained run, ||W mu|| = 2.5.
  The constant energy share of m was 0.93-0.98 when trained and 0.45 when untrained.
- **Descriptive what-if only:** replacing u by W(m - mu) + b, or by W(m - mu), at test time on models trained without centring
  raised F_sw from <= 0.022 to 0.983-0.989, with F_noise = 0. The untrained run stayed at 0. This is suggestive. It is not evidence
  that a model *trained* with centring will engage or keep capability.

**Code references** (a2c39d5):
- build_v12.py: read hook l.446-452; _compute_ws l.303-314 (rms at l.306, cand without bias l.190/309, inp with bias l.192/314);
  threshold l.345; broadcast_add l.86-100, which acts after w and does not enter u.
- engagement_v12.py: switch_fraction l.77, basin_switch l.94, workspace_engaged l.107, capability_gate l.135.
- pilot_v12.py: ws_evaluate l.968-1003, stage_p1 l.1043-1064.

### 1a. Frozen-checkpoint centring result (descriptive)

Source: results/pilot_v12_diag_fsw/centring_frozen.json. Expectations were written in EXPECTATIONS_centring.md at 14:31:41 EET,
before the run. mu was fitted on [100,150). Centring u = inp(m - mu) was applied in the full-model forward pass, and evaluation
was on [150,200) (50 chunks).
- **Switching:** with centring on, all 8 trained P1 checkpoints reach F_sw 0.983-0.989, with F_noise = 0, and pass engagement.
  With centring off on the same items, F_sw is <= 0.0217. The untrained seed-90 build stays at F_sw 0 either way.
- **Capability:** with centring on, every trained checkpoint fails the capability gate. The mean paired dNLL to S0 is 1.57-6.27,
  and every 95% paired bootstrap CI (10,000 resamples, seed 20261217) lies well above the margin 0.0198.
  With centring off, dNLL is 0.053-0.960, and those runs also fail the gate.
- **C-OOD:** the C-OOD dNLL to S0 is 1.27-5.72 with centring on, against 0.72-2.20 with centring off.
- **Status:** this is a test-time intervention on models trained without centring. It is descriptive and selects no floor.

**Rationale for P1b.** The trained write path (write, gains and downstream layers) co-adapted to a near-constant w. Removing the
offset at test time therefore changes the broadcast content the model never saw during training, which plausibly explains the
capability loss. Only training with centring can test whether the write path adapts to a centred, input-dependent w.
The frozen result neither passes nor fails P1b in advance.

## 2. The change (R10)

**Definition.** Centre the candidate mixture before inp: m~ = m - mu, and u = W m~ + b. Nothing else in the forward path changes.
The per-position rms normalisation and the broadcast normalisation are unchanged, so the per-position scale is not altered.

**Training: causal running mean.**
- mu is a per-unit exponential moving average of m over the training stream. beta = 0.01 is the **weight on the new batch**:
  mu_k = (1 - beta) mu_(k-1) + beta * mean(m_k), where mean(m_k) is the mean over batch and positions 1..T-1 of micro-batch k.
- **Initialisation:** mu_0 = 0, mu_hat_0 = 0, and k = 0.
- **Update order, for each micro-batch k = 1, 2, ...:**
  1. **Forward pass** of micro-batch k: centre with mu_hat_(k-1), which is computed only from batches 1..k-1.
     For k = 1 this is a **zero offset** (mu_hat_0 = 0), so the first micro-batch is not centred. The first micro-batch is never
     centred by its own batch mean.
  2. **Backward pass** of micro-batch k. P1 accumulates gradients over ACCUM = 2 micro-batches before each optimiser step, so the
     optimiser step happens only after every second micro-batch.
  3. **One detached EMA update, after this micro-batch's backward pass**, independent of optimiser steps:
     mu_k = (1 - beta) mu_(k-1) + beta * mean(m_k), where mean(m_k) is detached. Then mu_hat_k = mu_k / (1 - (1 - beta)^k).
- **Count:** 300 optimiser steps x 2 micro-batches = **exactly 600 EMA updates per training run**. The driver asserts this count
  at the end of each run.
- **No updates outside training:** replays (including the uncentred P1 replay) and all evaluation make no EMA update and take no
  optimiser step. The driver asserts that the update count is unchanged across evaluation.
- **Saved, restored, frozen:** the checkpoint stores mix_mean, mix_count, mix_frozen and the refitted mu, with a fit-subset tag.
  After loading, the frozen mu and the frozen flag must be restored exactly, and evaluation must not change them. The driver and
  the unit tests assert this.
- So no batch, and no later token or other example within a batch, contributes to the offset used on that batch's own outputs.
- **Bias correction:** divides by 1 - (1 - beta)^k after k updates, as in Adam, to remove the start-up lag from mu_0 = 0.
- **No gradient:** mu is a buffer, updated under no_grad and detached. No gradient flows through it.
- **Justification for beta = 0.01:** the effective window is about 1/beta = 100 micro-batches, about 50 optimiser steps, or roughly a
  sixth of the 300-step run. This averages out batch noise while still tracking drift in m as the candidate stage learns.
  Bias correction removes the start-up lag from mu_0 = 0.
- The training stream is the same WikiText-train data as P1. No calibration chunk enters the running mean.

**After training: independent refit.**
- mu is refitted once: the exact mean of m over the fit subset wikitext_val_200x128.npy[100,150) (50 chunks), positions 1..127,
  in evaluation mode. It then replaces the EMA value and is frozen (stored in the checkpoint with a fit-subset tag).
- The refit is independent of evaluation: it reads only [100,150), never [150,200) and never C-OOD.
- The EMA value and the refitted value are both logged, as a diagnostic of drift.

**Evaluation.**
- Every engagement check, the capability gate and the C-OOD NLL use the frozen mu.
- Engagement and the capability gate are computed on the evaluation subset [150,200) (50 chunks), disjoint from the fit subset.
- **S0 reference for the slice:** ctx.cache['s0'] is rebuilt for exactly [150,200), or invalidated before use, so that S0 NLL and
  S0 layer-14 states come from the same 50 chunks as the build. The driver asserts the paired chunk IDs and their order on both
  sides (build and S0): file indices 150..199 in order.
- **F_sw estimator:** the exact adjacent-batch estimator of P1 is kept, including the wraparound: batch j is paired with batch
  j+1, and the last batch with batch 0. Batches hold BS = 2 chunks.
- **Versioned change (pairing v2):** with 50 chunks there are 25 batches instead of 50, so the wraparound pair changes from
  (batch 49, batch 0) on P1's 100 chunks to (batch 24, batch 0) on [150,200). F_sw values from P1b are therefore computed on a
  different set of pairs from P1's. The uncentred replay on the same [150,200) items uses the same pairing v2.
- C-OOD NLL uses the calibration OOD set (data/ood_v12/ood_calibration_pg308.npy), as in P1. It is not part of the fit.
- **Document separation** (results/pilot_v12_diag_fsw/document_separation.json): the file was rebuilt identically from the
  WikiText-103 validation parquet, which recovers paragraph and article membership.
  - [100,150) holds 43 paragraphs from articles 10-15. [150,200) holds 42 paragraphs from articles 16-18 and 20-23.
  - The halves share no paragraph and no article. Chunk 149 (article 15) does not continue into chunk 150 (article 16).
  - n-gram overlap between the halves: 5-grams, 30 shared (Jaccard 0.0026); 8-grams and 13-grams, none shared.
  - Neither half shares paragraph text or an article title with the training stream.
- **Item count: a pilot.** P1 used all 100 C-text chunks; P1b uses 50 evaluation chunks. This is labelled a **pilot**, because no
  larger untouched calibration set exists.
  - The gate statistic and the original margin log(1.02) are unchanged, but the standard error is larger by about sqrt(2).
  - The F_sw denominator is 25 pairs x 127 positions instead of 50 x 127.
  - Paired NLL differences are reported with 95% paired bootstrap CIs. **Sampling unit: the evaluation chunk.** Each of the
    50 chunks in [150,200) contributes one paired difference in mean per-token NLL between the system and S0. The bootstrap draws
    10,000 resamples of these chunks with replacement, seed 20261217. Tokens and positions are not resampled.
  - **No independent-pair CI is given for F_sw.** Adjacent pairs share chunks and the wraparound links the ends, so pairs are not
    independent, and resampling them as if they were would understate uncertainty.
  - **The capability gate stays the unchanged point estimate:** mean paired dNLL <= log(1.02).
  - **Chunk-bootstrap intervals are labelled descriptive.** The 50 chunks come from 7 articles (document_separation.json), so
    chunks within an article are dependent. If an interval is used to discuss uncertainty, an article-cluster bootstrap
    (resampling the articles of [150,200)) is reported beside it as a sensitivity check.
  - **A miss within noise is never read as equivalence.** If the mean is above the margin but the CI includes it, the result is a
    fail, reported as "fails; CI includes the margin". If the mean is below the margin but the CI extends above it, the result is
    reported as "passes on the point estimate; CI does not exclude a miss".
- **Comparison on the same items.** The uncentred P1 checkpoints are evaluated with centring off on exactly the same [150,200)
  items, with the same bootstrap. This has already been recorded in centring_frozen.json. It is a descriptive comparison only,
  not a replacement for the original P1 result.
- **Separate numbers:** P1's recorded result is its peak F_sw of **0.0194** (P1_floor.json, 100 C-text chunks, pairing v1).
  The replay numbers on [150,200) (pairing v2; for example 0.0217 for f = 0.0703, seed 91, centring off) are reported separately
  and are not P1's recorded values.

**Unchanged from P1.**
- Floor grid f in {0.0703, 0.1054, 0.1406} plus the f = 0 reference; seeds {90, 91}; 300 steps; lr 1e-3; O2r.
- Thresholds: h_min 0.10, F_sw >= 0.20, nu 0.01, F_noise <= 0.05, rho_28 >= rho_min(28).
- Capability gate: mean paired NLL difference to S0 <= log(1.02).
- 5% training-failure rule.
- Joint decision rule (unchanged from P1): the same positive floor must meet the existing joint gates in both seeds; the chosen f
  is the smallest such positive grid f. The gates are engagement, the capability gate and the failure rule, with finite training. The f = 0 run is descriptive. Switching alone does not pass.
- The untrained S1' reference is reported with centring on, using the same fit-subset mu procedure.

## 3. Pre-registered outcomes and interpretation

| Case | Outcome | Interpretation and action (fixed in advance) |
|---|---|---|
| (i) | Some positive f passes all checks in both seeds | P1b selects the smallest such f. R10 is proposed as part of the v1.2 build, pending Shahab's freeze go-ahead. |
| (ii) | Engagement passes in both seeds at some positive f, but the capability gate or the 5% rule fails there | Centering recovered the prespecified switching score, but no configuration met the joint switching and capability rule. This supports an input-offset contribution to low switching, not a sufficient explanation of workspace failure or evidence of subjective experience. No f is chosen. Reported to Shahab; any follow-up is a new, separately pre-registered decision. |
| (iii) | Engagement fails at every positive f in at least one seed | This tested centering recipe did not recover engagement. No claim is made that the offset mechanism is disproved. Reported as such. No further tuning of centring, beta, the fit subset or thresholds on this question. |

- Mixed cases (for example, engagement passes in one seed only) are treated as (iii) for engagement, because the rule requires both seeds.
- If the f = 0 reference passes while no positive f does, this is reported descriptively and does not select a floor.
- **The original P1 result stays on record as FAIL, with no floor chosen.** P1b is a separate pilot and does not replace, overwrite
  or re-label P1.

**Outcome (ii) wording.** The interpretation of case (ii) uses Dot's wording of 2026-12-17. The earlier flag on its wording is closed.
Case (ii) remains a FAIL of the joint rule (section 0).

## 4. Diagnostics only (never gates, never used in the decision)

- **Paired S0 capability checks on identical examples** ([150,200) and C-OOD): per-chunk NLL differences to S0 for
  - the whole S1' adapter;
  - the workspace component alone;
  - a **no-writeback / S0 sanity check**, via the existing test-time switch broadcast=False (build_v12.py l.128), which should
    reproduce S0. This is not a broadcast-only ablation: it removes the adapter's write-back entirely. A real broadcast-only
    ablation is deferred.
  Per-chunk differences and their distributions, with paired bootstrap CIs, are reported. The aggregate gate and the P1 record
  are left intact.
- Logged through training, at every 20 steps: constant energy share of m and of u, ||W mu||, ||b||, cos(W mu, b), and 2<W mu, b>.
- At evaluation: H_t distributions (x vs x', and noise), the |w| saturation fraction (|w| > 0.95), the small-w fraction,
  and the per-unit spread ratio as in offset_attribution.json.

## 5. Implementation plan (not started)

**Code.**
- New flag centre_mixture: bool = False in V12Config (src/lcm/architectures/build_v12.py), plus buffers mix_mean, mix_count and
  mix_frozen. With the flag off, the forward path is bit-identical to the current code.
- The centring is applied at l.314: u = inp(m - mu_hat), using the causal mean described in section 2. The EMA update runs only
  in training mode, after the forward and backward pass. At evaluation the fixed refitted mu is used.
- Frozen v1.0/v1.1 files (build.py, run_battery.py, train_build.py) are not touched.
- New driver scripts/pilot_p1b_v12.py imports pilot_v12 and runs the P1 loop with centre_mixture=True. It writes only to
  results/pilot_v12_p1b/ (results and checkpoints), so results/pilot_v12 is never written.
- scripts/pilot_v12.py is not edited. If an edit proves unavoidable, it is logged as a pilot deviation before any run.

**Unit tests** (CPU, dry-run toy model):
1. centre_mixture=False reproduces the P1 forward outputs and F_sw exactly on the toy model.
2. mix_mean has no gradient: it is not in the autograd graph, and its grad is None after backward.
3. Causality: the offset subtracted at micro-batch k equals mu_hat_(k-1), the bias-corrected EMA of micro-batches 1..k-1, with
   mu_hat_0 = 0 for k = 1.
4. In evaluation mode mu does not change, and a frozen mu is loaded unchanged from the checkpoint.
5. The fit uses only [100,150): the fit routine receives only that slice, and a test asserts that changing [150,200) leaves mu unchanged.
6. Bias correction: after the update following the first micro-batch, mu_hat_1 equals that micro-batch's mean of m.
7. No cross-example dependence through centring: perturbing later tokens within a chunk, or perturbing other examples in the same
   micro-batch or in later batches, leaves the centring offset used for earlier outputs bit-identical. This is checked for k = 1
   and for k > 1, on the workspace outputs and the logits at the earlier positions.
   Evaluation uses the fixed refitted mu, so evaluation outputs have no cross-example dependence through centring.

**Run command** (only after Dot has reviewed this draft and Shahab approves; one heavy job at a time, after checking that no other
Python job is running):
    PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 LCM_MEM_LIMIT_GB=21 \
    nohup .venv/bin/python scripts/pilot_p1b_v12.py --device mps --allow-gpu --out results/pilot_v12_p1b > results/pilot_v12_p1b/run.log 2>&1 &

**Estimated wall time.** About 90 minutes, as for P1 (8 training runs of about 10-11 minutes each, plus references and diagnostics).
The refit of mu and the evaluation on 50 chunks add a few minutes at most.

## 6. Open items and questions for the reviewer

1. **Cue versus paraphrase sensitivity is untested (open item).** In F_sw, x' is an unrelated chunk, so F_sw cannot tell whether
   switching tracks relevant cue changes or reacts to surface wording. Proposal: a separate, pre-registered minimal-pair set built
   from calibration text only, with (a) a one-change cue pair and (b) a wording-only paraphrase pair. It would be a later
   diagnostic, **not part of P1b's pass criteria**, and would need its own review before it is built.
2. EMA beta = 0.01 with the causal update order in section 2 (zero offset on the first micro-batch): acceptable?
   (The first-micro-batch question is closed: zero offset, per Dot's review.)

## 7. Claims ledger

No threshold is changed by anything in this ledger. The ledger states what P1b can and cannot distinguish.

| # | Claim / quantity | Assumptions | Competing predictions | Falsifier | Distinguishes GWT sufficiency vs deflationary routing? |
|---|---|---|---|---|---|
| L1 | P1 F_sw peak 0.0194 < 0.20 (P1_floor.json, 100 chunks, pairing v1) | F_sw code correct (controls.json) | Offset suppresses switching vs workspace cannot switch | A trained build with F_sw >= 0.20 under the same metric | No. It is an engagement measurement only. |
| L2 | The offset is the projected mean W mu, not b (offset_attribution.json) | Affine decomposition in m | Offset from b vs from W mu | ||b|| comparable to ||W mu|| | No. |
| L3 | Test-time centring of frozen P1 builds gives F_sw 0.983-0.989 but dNLL 1.57-6.27 (centring_frozen.json) | Descriptive; trained without centring | Write path co-adapted to constant w vs centring itself harmful | n/a (descriptive) | No. |
| L4 | P1b: training with centring reaches F_sw >= 0.20 and the capability gate, both seeds, at some positive f | Centring implemented causally; 600 updates; frozen mu | Switching and capability together vs switching only vs neither | Outcome (ii) or (iii) | No. Passing shows a functional engagement criterion is met; it does not show that a global workspace is sufficient for, or identical to, experience, and it does not rule out deflationary routing accounts. |
| L5 | Cue vs paraphrase tracking (open item, section 6) | Minimal pairs from calibration text | Content-sensitive switching vs surface-driven switching | Not yet specified | Potentially informative about routing vs content sensitivity; still not about subjective experience. |

Subjective experience: undetermined; current experiments test functional indicators only.
