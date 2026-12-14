# Research Protocol: llm-consciousness-markers v0.1 (DRAFT: not yet frozen)

**Status:** Phase 0–1 draft, 2026-12-14 (Europe/Tallinn). Measurement settings for M1 are calibrated in Phase 1 on
validation systems only (toy networks, Pythia, unmodified S0). **The protocol is frozen (v1.0, with SHA-256 manifest
of stimuli and configs) before any built system (S1–S4) or control is trained or measured.** Every later change is a
version bump with an entry in `docs/DEVIATIONS.md`.

## 1. Goal and claim

**Goal (constructive).** Build a large language model augmented with modules derived from leading scientific
theories of consciousness, and show that the build exhibits the functional signatures those theories associate with
conscious processing, while the unmodified base model, ablated builds and matched controls do not.

**Claim type.** Engineering and measurement. We claim that a system *implements* theory-derived indicator properties
(Butlin, Long et al., 2023/2025) and *exhibits* pre-specified functional signatures (M1–M6). We make **no claim about
phenomenal consciousness** (subjective experience). Every result is described as "functional signatures/indicators of
consciousness". Self-reports of experience are never used as evidence.

**Honest reporting.** Hypotheses are directional ("the build produces marker X"), pre-registered, and reported whichever
way they come out. Nulls are tested for equivalence (TOST) against a smallest effect size of interest (SESOI).

## 2. Models

| Role | Model | Access | Notes |
|---|---|---|---|
| Primary base (S0) | `google/gemma-4-E4B` (base, Apache-2.0, not gated) | HF full weights, bf16, MPS | 42 decoder layers, d=2560; transformers loads it as `Gemma4ForConditionalGeneration` (7.94 B params incl. vision/audio towers). Hooks verified (results/phase1_hooks). |
| Replication base | `Qwen/Qwen3-4B-Base` | HF full weights | Already in the local HF cache. |
| Measure validation | `EleutherAI/pythia-70m`, `pythia-160m` (trained, `step0` checkpoint, shuffled, fresh random init) | CPU fp32 | Phase 1 only. |
| Black-box track (Phase 4, paid, optional) | grok-4.7, gpt-6-astra, gemini-4-neon, claude-fable-5-2, claude-opus-5-5 | API | Behavioural metacognition only (M4-style); no mechanistic claims. |

Quantized Ollama GGUF builds are not used (no activation access).

## 3. Systems

All modules are small trainable adapters on a **frozen** base. Every system is trained with the same data, number of
steps, optimiser and three training seeds.

* **S0 – Base.** Unmodified frozen model.
* **S1 – Global workspace (GWT/GNWT).** k = 8 workspace slots. (a) *Competition / limited capacity:* slots read the
  residual stream at layer L_r ≈ NL/3 by cross-attention over positions, with top-k sparse gating so that at most k
  contents enter. (b) *Ignition:* the workspace state is updated by n = 4 recurrent self-excitation steps through a
  saturating nonlinearity with a learned threshold (bistable regime allowed). (c) *Broadcast:* a write projection adds
  the workspace state to the residual stream at every layer in [L_b, NL) (L_b ≈ 2NL/3) and at all later positions.
  (d) *Sustain:* the workspace state is carried across token positions (recurrent over time).
* **S2 – Recurrence (RPT).** The output of block [L_lo, L_hi] is fed back through the same block for n = 2 extra
  passes with a learned gate (local recurrence without global broadcast).
* **S3 – Higher-order monitor (HOT / perceptual reality monitoring).** A small network reads first-order states
  (residual stream at L_r and the workspace) and outputs a confidence / "reliable signal" tag that gates what can enter
  the workspace. **Lesionable without rewiring:** its output can be clamped to its mean.
* **S4 – Self-model head (attention schema / predictive self-model).** Predicts the system's own next workspace state
  and its own next-token entropy; its prediction is fed back into the workspace as an input.
* **S-full** = S1+S2+S3+S4. Single-module builds (S1, S1+S2, S1+S3, ...) are reported as ablations.

### Controls
* **C1 – Parameter-matched adapter without bottleneck:** same parameter count, same insertion layers and training;
  dense pass-through (no top-k competition, no ignition recurrence, no sustain).
* **C2 – Untrained build:** S-full with random-init modules (zero-init write projection replaced by matched-norm random).
* **C3 – Shuffled build:** S-full with module weights permuted within each matrix (same norms, no learned structure).
* **C4 – Local-window lesion ("anaesthesia" analog):** attention restricted to a window of w = 4 positions and the
  broadcast projection severed.
* **C5 – Behaviour-preserving changes:** 8-bit and 4-bit round-to-nearest per-channel weight quantization of the
  modules and base (simulated on MPS). A marker that flips under a change that preserves behaviour (Δ perplexity within
  the SESOI) is reported as unreliable (cf. Zhang et al., 2026).

## 4. Stimuli (benign only)

`stimuli/benign_v1.jsonl`: 40 neutral everyday sentences (cooking, weather, music, places). Phase 2 extends this to
≥ 200 items generated from the same neutral templates and frozen by hash. Concepts for injection are neutral nouns
(`BENIGN_CONCEPTS` in `src/lcm/introspection.py`). No harmful, sensitive or safety-relevant content is ever used, and
Phases 0–3 make no API calls.

## 5. Measures (operational definitions)

Unit of analysis: stimulus item. Position 0 (attention sink) is excluded from all baselines. The residual stream is
read with our own forward hooks registered after any perturbation hook (`src/lcm/hooks.py::layer_outputs`).

**M1 – Activation-PCI (perturbational complexity).** For stimulus x, take the baseline pass H0 and a perturbed pass H1
with a pulse α·‖h_{L,p}‖·u (u is a random unit direction, 4 directions per item) added to the output of layer
L = NL/4 at position p = ⌊T/3⌋. Sham: identical hook with zero amplitude. Each state is RMS-normalised and
projected onto K = 16 fixed random orthonormal channels per layer. The response on layers > L and positions ≥ p is
z-scored per channel by that channel's baseline SD across positions ≥ 1. Binarise |z| > τ. Sort the sources by the
number of significant samples, read time-major, and take PCI = LZ76 · log2(N) / (N · H(p_sig)) (Casali et al., 2013).
If p_sig < 0.01 the response counts as absent and PCI := 0. Primary α = 1 and 2; τ is fixed at freeze (see `9).
Reported alongside PCI: p_sig and response energy (mean z²), so that PCI can be compared at matched response amount.

**M2 – Ignition.** A concept vector (mean last-token activation over 6 templates minus the mean over all concepts) is
injected at layer L_in = NL/3 over a 4-token window at strength s·(mean residual norm), s ∈ [0, 3] in 25 steps.
Readout r(s) = projection of the unit-normalised residual at L_out = 2NL/3 onto the concept direction at L_out (and,
as a control for linear carry-through, onto its component orthogonal to the injected direction, and onto a random
direction), minus the s = 0 readout. Metrics: (a) β_norm from a 4-parameter logistic and ΔBIC(linear − logistic);
(b) bimodality at threshold: bimodality coefficient (BC > 5/9) and ΔBIC(1 vs 2 Gaussians) across items at s ≈ s0;
(c) persistence: mean post-window readout / mean in-window readout at s_max. For S1 the readout is also taken from the
workspace state.

**M3 – Threshold / masking contrast (no-report).** At each item's threshold strength s0, trials are split by a linear
probe trained on clearly supra-threshold vs absent trials (no verbal report). Backward-masking analog: a different
concept is injected at lag Δ ∈ {1, 2, 4} positions after the target. Marker: masking reduces probe-detected access in a
lag-dependent way, and detected vs missed trials differ in broadcast (workspace write norm, downstream decodability).

**M4 – Metacognitive sensitivity.** Benign 2AFC items (e.g. which of two degraded strings matches a target, or simple
comparisons) with confidence ratings in K = 4 bins: from S3's output for built systems, and from token log-probability
or verbal ratings for S0 and for API models. d′, meta-d′ (MLE, Maniscalco & Lau, 2012) and M-ratio = meta-d′/d′.
Synthetic blindsight = lesioning S3 lowers meta-d′ while d′ stays equivalent (TOST).

**M5 – Introspection accuracy.** Concept injection (Lindsey, 2025/2026) with ground truth. Trials are 50% injected and
50% not; the detection prompt is fixed (`DETECTION_PROMPT`). Metrics: hit rate, false-alarm rate, detection d′,
identification accuracy. For built systems the report is read from S3/S4 outputs and, separately, from generated text.

**M6 – Integration / synergy.** A Gaussian whole-minus-sum time-lagged mutual information between module states (system
vs sum of parts over one step), plus the share of synergy between workspace and base residual. Exact IIT Φ cannot be
computed at this scale, so M6 is labelled an integration proxy, not Φ.

Validation requirement (Phase 1): each measure must (i) return its null value under sham, (ii) separate hand-built
systems with known ground truth in the expected direction, and (iii) not be a monotone function of response norm or
depth alone (norm-matched surrogates, energy-matched comparisons, depth subsets). Results: `results/phase1_validation/VALIDATION.md`.

## 6. Pre-registered directional hypotheses

* **H1 (M1).** S-full has higher activation-PCI than S0 and C1 at matched response energy.
* **H2 (M2).** S1 (and S-full) shows ignition: higher β_norm, ΔBIC > 10 in more items, bimodality at threshold and
  persistence > C1 and S0. Under C4, persistence collapses.
* **H3 (M3).** In S1/S-full, detected vs missed threshold trials differ in broadcast, and masking reduces access
  depending on lag. No such difference appears in C1.
* **H4 (M4).** S3 gives a higher M-ratio than S0's log-probability confidence. Lesioning S3 lowers meta-d′ while d′
  stays equivalent (synthetic blindsight).
* **H5 (M5).** S3+S4 raise detection d′ for injected concepts above S0 and C1, with the false-alarm rate no higher.
* **H6 (M6).** S-full has higher integration/synergy than C1.
* **H7 (robustness).** H1–H6 effects survive C5 8-bit quantization (TOST equivalence of the marker within its SESOI).
* **H8 (no capability cost).** S-full's perplexity on held-out benign text is within +2% of S0's (TOST).

GWT and RPT make different predictions for S1 versus S2 on H2/H3 (broadcast-dependent vs local recurrence). The S1
vs S2 contrast is reported as an adversarial comparison.

## 7. Statistics
* Per item, average over directions and seeds. Linear mixed model: marker ~ system + (1 | item) + (1 | training seed).
* Planned one-sided contrasts: S-full vs S0, C1, C2, C3; sign-flip permutation over items (20,000 permutations).
* Holm correction within each hypothesis family; α = 0.05. Bootstrap 95% CIs (10,000 resamples over items). Effect
  size d_z.
* TOST SESOI: M1 ΔPCI = 0.05; M2 Δβ_norm = 0.5; M4 ΔM-ratio = 0.10 and Δd′ = 0.20; M5 Δd′ = 0.20; perplexity +2%.
* Sample size: ≥ 200 items in Phase 2 (40 in Phase 1). A Phase-2 pilot on S0 sets the final N for 80% power at the
  SESOI; N is then fixed.

## 8. Stopping rules and deviations
* Fixed N, no optional stopping. Three training seeds per system.
* A system that fails training (held-out LM loss > S0 + 5%) is retrained once with a logged deviation. If it fails
  again it is reported as failed.
* Any analysis not listed here is labelled exploratory.

## 9. Open calibration items (to be fixed before v1.0 freeze)
* M1 threshold τ and pulse α for LMs: Phase 1 showed sparse responses in trained LMs at τ = 3 (see VALIDATION.md).
  The choice is made on S0/Pythia data only, before any build exists.
* M2 readout layer and the orthogonalised-readout rule.
