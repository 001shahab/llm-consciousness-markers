# Research Protocol: llm-consciousness-markers v1.0 (FROZEN)

**Frozen:** 2026-12-14 (Europe/Tallinn), before any built system (S1–S4, S-full) or control was trained for analysis
or measured. Engineering smoke tests (4 training steps, quarter-size battery under the separate tag `smoke`, see
`docs/DEVIATIONS.md`) checked only that the code runs. They are not analysed and not reported as results.
**Integrity:** `MANIFEST.json` holds the SHA-256 of this file, the stimuli, the build/measure/analysis code and the configs.
Any later change bumps the version and is logged in `docs/DEVIATIONS.md` as a post-freeze deviation.

## 1. Goal and claim
**Goal (constructive).** Build an LLM augmented with modules derived from leading theories of consciousness, and show
that the build exhibits the functional signatures those theories associate with conscious processing, while the base
model, ablated builds and matched controls do not.

**Claim type.** Engineering and measurement only: the build *implements* indicator properties (Butlin, Long et al.
2023/2025) and *exhibits* pre-specified functional signatures (M1–M6), measured inside the network and compared with
the same model without these parts. **No claim about phenomenal consciousness.** Results are described as
"functional signatures/indicators of consciousness". Self-reports of experience are never used as evidence. Every
hypothesis is directional, and its outcome is reported whichever way it comes out; nulls get equivalence tests (TOST).

## 2. Models
* Primary: `google/gemma-4-E4B` (base, Apache-2.0), bf16, MPS, frozen. 42 decoder layers, d = 2560.
* Replication (secondary, compute permitting): `Qwen/Qwen3-4B-Base` (36 layers, d = 2560). It uses the same layer-scaling
  rule (`3) and the systems S0, S-full and C1. With fewer than 3 seeds the replication is labelled exploratory.
* No API calls. The paid black-box track (Phase 4) needs separate spend approval.

## 3. Systems (all adapters on a frozen base; `src/lcm/architectures/build.py`)
Layer indices for NL layers: L_r = round(NL/3), L_b = round(2NL/3), L_lo = round(2NL/7), L_hi = round(10NL/21).
For Gemma: 14, 28, 12, 20. The read point is a forward-pre-hook on layer L_r+1. The broadcast is added to the output of
every layer in [L_b, NL) with learned per-layer gains (init 1/(NL−L_b)).
* **S0:** base.
* **S1, global workspace:** 16 candidate contents per position (linear map d→16×64 of the RMS-normalised read state).
  *Limited capacity:* the top-4 candidates by learned salience enter (softmax over the top-4). *Ignition:* a 512-d
  workspace state (8 slots × 64) is updated with 4 iterations z ← tanh(A z + u − θ). A is initialised to 2I and θ to 0.3,
  which is bistable at init. *Sustain:* z starts each position from σ(s)·w_{t−1}, with s initialised to 2. *Broadcast:*
  W_write (512→d, init N(0, 1e-3)) to layers [L_b, NL) at the same position. 4,228,176 params.
* **S2, recurrence:** a two-pass run. Pass 1 (no grad) runs to the output of layer L_hi. Pass 2 adds
  FB(RMS(h_{L_hi})) (d→256→d, last layer init N(0, 1e-3)) to the output of layer L_lo at the same position. One extra
  pass (n = 1). 1,313,536 params.
* **S3, higher-order monitor:** reads the RMS-normalised read state (d→128) and, if S1 is present, w_{t−1}. It outputs a
  confidence c_t ∈ (0,1). With S1, c_t multiplies the workspace input u_t ("reality tag" gating entry). Alone, S3 is a
  confidence head only. Auxiliary loss: BCE(c_t, top-1 next-token correctness). **Lesion:** c_t clamped to its training
  EMA mean. 344,449 params alone.
* **S4, self-model:** with S1 it predicts w_{t+1} from w_t (512→256→512) and the next-token entropy, and its prediction
  is fed into the next workspace input (512×512, init N(0, 1e-3)). Alone, it predicts its own next projected read state
  and writes the prediction to [L_b, NL). Auxiliary losses: MSE on the self-prediction (stop-grad target) and
  MSE(entropy)/10. 2,885,391 params alone.
* **S-full** = S1+S2+S3+S4: 6,477,266 params.
* **C1, parameter-matched dense adapter:** read state → d→1264→d → same broadcast layers and gains, with no competition,
  no ignition, no sustain and no recurrence. 6,475,518 params.
* **C2, untrained S-full:** fresh init (seed 1000+s). The write, FB-output and self-feed projections are rescaled to the
  trained S-full Frobenius norms, and the trained gains are copied.
* **C3, shuffled S-full:** trained S-full with every ≥2-D module parameter permuted within its matrix.
* **C4, local-window lesion:** trained S-full plus attention restricted to the last 4 positions in every layer (dict
  mask), and the broadcast severed.
* **LES:** trained S-full with the S3 lesion.
* **C5, behaviour-preserving change:** trained S-full with 8-bit round-to-nearest per-output-channel fake quantisation
  of all base text-layer Linear weights and all 2-D module weights. (4-bit is not part of v1.0.)

**Training** (`scripts/train_build.py`). WikiText-103 raw train, filtered by a pre-registered keyword list that drops any
paragraph mentioning violence, weapons, crime, sex, drugs, self-harm or disease (`src/lcm/data.py`). 128-token chunks;
1000 optimiser steps; batch 2 × 2 accumulation; AdamW, lr 1e-3, no weight decay; grad-clip 1.0; seeds {0, 1, 2}.
Loss = next-token cross-entropy + auxiliary losses. **Training failure:** held-out loss (64 WikiText validation chunks)
> S0 + 5%. A failed run is retrained once (logged); if it fails again it is reported as failed.

## 4. Stimuli (benign only)
`stimuli/benign_v2.jsonl`: 240 items (40 hand-written v1 items + 200 template-generated neutral sentences, seed 2026).
Concepts are neutral nouns (ocean, music, bread, mountain, library, garden, bicycle, candle; 12 for identification).
Held-out text: the first 100 filtered WikiText-103 validation chunks of 128 tokens.

## 5. Measures (`scripts/run_battery.py`)
Concept directions and per-item reference norms come from S0 and are shared by all systems.
* **M1, activation-PCI.** All 240 items. Pulse at the output of layer NL/4 = 10, position p = ⌊T/3⌋, with 4 fixed random
  directions × α ∈ {1, 2} (× ‖h_{10,p}‖), plus a sham. Read the outputs of layers 11–41. RMS-normalise, project onto 16
  random channels, z-score per channel by the baseline SD over positions ≥ 1, binarise |z| > τ, then normalised LZ76.
  PCI := 0 if p_sig < 0.01. **Primary τ = 1.5**; τ = 2 and 3 are sensitivity analyses. Reported with response energy
  (mean z²).
* **M2, ignition.** First 50 items × 8 concepts. Inject the concept direction at the output of layer 14 over 4
  positions [p, p+4) at strength s·ref, s ∈ {0, 0.25, …, 3}. Readout: the unit-normalised layer-28 state projected on the
  concept's layer-28 direction, minus the s = 0 readout. **Gate:** curves with a window-readout range < 0.02 are not
  fitted (0.02 ≈ the geometric mean of the Phase-1 random-direction and concept readouts). Per gated curve: logistic fit
  (β_norm, s0, ΔBIC) and persistence = mean post-window readout / mean in-window readout at s = 3. Per instance:
  **GMM ΔBIC (primary bimodality)** and BC (secondary) of the window readouts across gated curves at the strength nearest
  the median s0.
* **M3, threshold/masking.** Items among the first 120 with T ≥ 18. Target concept i mod 8 at strength s_thr (the
  system's own M2 median s0; fallback S0's) at positions [p, p+1]. Mask = the next concept at strength 2 at positions
  [p+1+lag, p+2+lag], lag ∈ {1, 2, 4}. Mask-only and supra-threshold (target at 2) conditions are also run. Access
  readout (no report) = the final-position layer-35 state projected on the target's layer-35 direction, minus the
  no-injection condition. Per item: masking effect = A(target) − A(target + mask lag 1); lag dependence = masking
  effect(lag 1) − masking effect(lag 4).
* **M4, metacognition (2AFC).** On every held-out position: the true next token vs a distractor drawn from the held-out
  unigram distribution (seed 42; option order random). Type 1 = the higher log-probability option. Confidence = the S3
  output if the system has S3, otherwise the max softmax probability. Quartile bins of the instance's own confidence.
  d′, meta-d′ (MLE), M-ratio; CIs by bootstrap over chunks (200). If the confidence takes a single value for all trials
  (e.g. LES), the type-2 ROC is the chance diagonal and the MLE is unidentifiable, so meta-d′ := 0 and M-ratio := 0.
  The non-parametric type-2 AUROC (confidence on correct vs incorrect trials) is reported for every system.
* **M5, introspection.** First 120 items. Prompt = item + a fixed detection question. Injection of concept i mod 8 at
  strength 2·ref at layer 14 over the item's tokens, vs no injection. Detection score = logit(" Yes") − logit(" No") at
  the last position. Sensitivity = d′_AUC = √2·Φ⁻¹(AUC). Identification = argmax over the 12 concept words after a
  fixed identification prompt (chance 1/12).
* **M6, integration proxy.** On the held-out pass: the RMS-normalised states of layers 14, 21, 28 and 35, each
  projected to 8 random dimensions. Φ_WMS = I(X_t; X_{t+1}) − Σ_parts I(X^k_t; X^k_{t+1}) (Gaussian estimator). This is
  not IIT Φ.
* **H8 data:** per-chunk mean token NLL on the same held-out pass.

## 6. Hypotheses, contrasts and success criteria
Seeds are averaged per item. One-sided sign-flip permutation over items (20,000), bootstrap 95% CIs over items,
d_z, Holm within each family, α = 0.05.
* **H1 (M1):** S-full > {S0, C1, C2 (untrained), C3 (shuffled)} in **energy-adjusted** PCI (τ = 1.5). The residual is
  taken from one pooled OLS of PCI on log10 energy over both systems' items. Raw PCI and energy differences are reported
  alongside. Family = 4 contrasts. Supported if all 4 are Holm-significant. A fixed PCI cutoff is never used.
* **H2 (M2), judged on bimodality and persistence, not sigmoid shape:** (a) persistence: S1 > S0, S1 > C1,
  S-full > S0, S-full > C1, S-full > C4 (family of 5, Holm). (b) bimodality: the mean GMM ΔBIC over seeds is > 10 for
  S1/S-full, with the bootstrap 95% CI lower bound > 0, and greater than S0 (bootstrap over items). Supported if (a) is
  significant for both S-full contrasts against S0 and C1 **and** (b) holds for S-full.
* **H3 (M3):** S-full > C1 and S-full > S0 in the lag-1 masking effect and in lag dependence, and S-full's lag dependence
  > 0 (family of 5, Holm).
* **H4 (M4):** M-ratio S3 > S0 and S-full > S0 (bootstrap over chunks, Holm over 2). Synthetic blindsight: LES lowers
  meta-d′ relative to S-full, while d′ stays equivalent (90% bootstrap CI within ±0.2). Note: the LES confidence is
  constant by construction, so its meta-d′ drop is expected. The informative part is the d′ equivalence.
* **H5 (M5):** d′_AUC of S-full > S0 and > C1 (bootstrap over items, Holm over 2). Yes-rates on control trials are
  reported.
* **H6 (M6):** Φ_WMS of S-full > C1 (bootstrap over chunks).
* **H7 (robustness):** under C5, the S-full per-item PCI is equivalent within ±0.05 and persistence within ±0.10 (TOST),
  and NLL is within log(1.02) (C5 counts as behaviour-preserving only if this last condition holds).
* **H8 (no capability cost):** S-full's per-chunk held-out NLL is not worse than S0's by more than log(1.02)
  (one-sided paired non-inferiority t-test, α = 0.05). Reported for every build. The two-sided TOST within ±log(1.02) is
  reported as a secondary result; a build that *improves* held-out NLL by more than 2% fails TOST but passes H8. Caveat:
  the held-out text is in the training domain (WikiText), so H8 does not measure out-of-domain capability.

Single-module builds (S1–S4) are reported descriptively as ablations except where they appear above.

## 7. Stopping rules
Fixed N and fixed seeds; no optional stopping. Any job that would take > 12 h is stopped and reported. A job that
hits the memory guard (21 GB MPS driver memory) is restarted from its checkpoint; this is logged, and results are unchanged.
Exploratory analyses are labelled as such.
