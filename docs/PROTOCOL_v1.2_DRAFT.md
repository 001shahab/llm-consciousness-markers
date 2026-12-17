# Research Protocol v1.2: DRAFT, NOT FROZEN

> **Status: DRAFT, NOT FROZEN.** This file is design material only. No v1.2 data exists. It has no manifest
> entry and no SHA-256, it is not committed, and nothing in it has been run. Nothing here changes PROTOCOL.md (v1.0,
> FROZEN, commit 3b2b96f), PROTOCOL_v1.1_extension.md (v1.1, FROZEN, commit d1d1081), MANIFEST.json, MANIFEST_v1.1.json,
> docs/DEVIATIONS.md, docs/DEVIATIONS_v1.1.md, or any v1.0/v1.1 script or result. It becomes a protocol only after the
> PI resolves the open decisions (section 8), the confirmatory stimulus set is generated and hashed, and the PI approves a freeze.
>
> Drafted 2026-12-15, about 23:05 EET (Europe/Tallinn), while the v1.1 S5 battery was running (left untouched).
>
> Revised 2026-12-15, about 23:35 EET, after the PI's review of the v1.0 results. Five additions, each marked
> "(review addition)": a per-system null for M1 (4.5), sensitivity and bias reported separately for introspection (4.4),
> a shuffled-input monitor lesion (4.3), a coupling-strength check for C8 (4.1), and the base-model bimodality reported
> as a finding in its own right (4.2). Still a draft, not frozen, not committed.
>
> Revised 2026-12-15, about 23:45 EET, with the decisions agreed between R&D and Claude (reviewing for the PI) and
> approved by the PI with "yes" at 23:42 EET. Section 8 records each decision, who proposed it and why. Added: H12 as the
> single primary hypothesis (section 5), an exploratory workspace-demanding training arm (4.8), and a section on what is
> said if signatures pass (section 11). Still a draft, not frozen, not committed. The freeze waits for Claude to read the
> final diff once in full.
>
> Revised 2026-12-16, about 00:43 EET, to record the broadcast normalisation decided after Claude's code reviews
> (CALIBRATION_PILOT_v1.2.md revision notes R1 and R2): the S1' write is RMS-normalised (R1, "O2") and, as the default, scaled
> relative to the residual it is added to (R2, "O2r"), with the floor set in units of the engagement minimum rho_min(28). Section
> 4.2 point 2, the manipulation check and section 8 item 5 are updated, each marked "(R2)". Still a draft, not frozen, not committed.
>
> Revised 2026-12-16, about 01:00 EET, for revision R3 of CALIBRATION_PILOT_v1.2.md (Claude's decisions on open points 10-21):
> LES-SHUF permutes across chunks at the same position (4.3); the primary type-2 comparison in S-full' is against the system's own
> final-output max-softmax (4.3, H16); S4' keeps the v1.0 plain gain (4.4); no equivalence claim for workspace occupancy (4.2).
> Each marked "(R3)". Still DRAFT, NOT FROZEN.
>
> Revised 2026-12-17, about 06:00 EET, for revision R4 of CALIBRATION_PILOT_v1.2.md: LES-SHUF permutes over the full evaluation set of chunks
> (monitor inputs of all chunks computed first, then a per-position derangement over all chunks; 4.3), and the battery instance order uses the fixed
> seed 20261217 (new section 12). Implemented in scripts/run_battery_v12.py (A5: fresh subprocess per instance). Still DRAFT, NOT FROZEN.

**Framing (unchanged from v1.0).** Engineering and measurement only. v1.2 looks for pre-specified *functional
signatures* associated with theories of consciousness, measured inside the network against matched controls and
lesions. No claim about phenomenal consciousness is made or implied. Self-reports are never evidence of experience.
Every hypothesis is directional, and it is reported whichever way it comes out. All stimuli stay strictly benign.

**Principle for v1.2.** Every v1.0 result that did not hold is treated as a finding about the build or the measure.
Each change below names the v1.0 failure that motivates it. v1.0 verdicts are not revised. They stand as reported in
results/phase3_battery/gemma/H1-H8_REPORT.md.

---

## 1. Sources checked for this draft

* results/phase3_battery/gemma/STATS.json and H1-H8_REPORT.md (v1.0 verdicts and numbers; re-read 2026-12-15).
* PROTOCOL.md v1.0 and docs/DEVIATIONS.md entries 1-16.
* Code as it exists: src/lcm/architectures/build.py, scripts/run_battery.py (M1-M6, held-out pass),
  src/lcm/metrics/ignition.py, src/lcm/introspection.py, scripts/train_build.py summaries.
* Read-only CPU inspection of the trained v1.0 checkpoints (checkpoints/gemma/*_final.pt; parameters only, no
  forward pass, no GPU), done 2026-12-15 about 23:00 EET to test the diagnosis. These numbers are EXPLORATORY and descriptive.
  They were not part of any v1.0 test.

All numbers in section 2 were checked against STATS.json. The summary given in the request matched the files.

---

## 2. Lessons from v1.0, per hypothesis

v1.0 outcome: 2 SUPPORTED (H6, H8), 1 MIXED (H4), 5 NOT SUPPORTED (H1, H2, H3, H5, H7). The functional signatures
targeted in v1.0 were not shown, apart from one integration proxy. That is a statement about these adapters and
measures. It is not a statement about consciousness.

| H | What was tried | Result (STATS.json) | What it teaches | Design consequence |
|---|---|---|---|---|
| H1 (M1, activation-PCI) | S-full > S0, C1, C2, C3 in energy-adjusted PCI, tau 1.5, all 4 Holm-significant | NOT SUPPORTED, 2 of 4. vs S0 +0.0434 [0.038, 0.049], vs C1 +0.0416 [0.037, 0.047]; vs C2 -0.0106 [-0.019, -0.002], vs C3 -0.0249 [-0.036, -0.013]. Raw PCI: C2 0.315, C3 0.336, C4 0.675 (C4 NLL 9.83) vs S-full 0.158 | Untrained, shuffled and damaged networks score higher. As defined, PCI tracks response energy and damage, not organised integration. This repeats the Pythia calibration (DEVIATIONS 7) | M1 is not a confirmatory marker in v1.2 (section 4.5). Damaged controls are never used as comparators for a "more is better" measure |
| H2 (M2, ignition) | (a) persistence S1/S-full > S0, C1, C4, Holm family of 5; (b) S-full GMM dBIC > 10, CI lower bound > 0, > S0 | NOT SUPPORTED. (a) 0 of 5 significant (S-full - S0 -0.313 [-0.99, 0.12]). (b) S-full dBIC 11.08 [-4.97, 48.05], S0 18.29, C4 91.2 [59.1, 131.0]; S1 18.55 is not > S0 (p 0.54) | The layer-28 readout is already bimodal in the base model, and most bimodal in the broken C4. A between-system bimodality contrast cannot isolate a workspace effect. Persistence is a heavy-tailed ratio | Ignition is measured *within* each system as broadcast-on vs broadcast-off, and also directly in the workspace state. Persistence uses a bounded or robust statistic (4.2, 4.6). The base model's own bimodality is also reported as a descriptive finding in its own right (4.2, review addition) |
| H3 (M3, masking) | S-full > C1 and S0 in lag-1 masking and lag dependence, plus lag dependence > 0; family of 5 | NOT SUPPORTED, 0 of 5. Effects about +/-0.0005 to 0.0012, all p_Holm 1.0, n 107 | At threshold strength the access readout (layer 35, *final* position, far downstream of the injection) is about 0.002, against about 0.019 supra-threshold. The probe sits at its floor | The readout moves to a fixed short window after the mask. Target strength is calibrated on S0 calibration items to a pre-set access level. An equivalence test is added (4.2) |
| H4 (M4, metacognition) | A: M-ratio S3 > S0 and S-full > S0. B: LES lowers meta-d' with d' equivalent | MIXED. A fails (S3 - S0 -0.024, S-full - S0 +0.0001). B holds, but by construction (LES confidence is constant, meta-d' := 0). Type-2 AUROC S0 0.710, S3 0.708, S-full 0.733, C1 0.747, LES 0.500 | The monitor adds nothing beyond max-softmax. A constant-confidence lesion can only "pass" Part B. The informative quantity is the monitor's *incremental* information over the system's own max-softmax | S3 redesigned to be tested on incremental type-2 information. The lesion replaces monitor output with max-softmax instead of a constant, and a shuffled-input lesion keeps the output variance while cutting trial-specific information (4.3, review addition) |
| H5 (M5, introspection) | d'_AUC of Yes-No logit margin, S-full > S0 and > C1 | NOT SUPPORTED. S-full - S0 -0.421 [-0.650, -0.200] (worse). d'_AUC S0 -0.273, S4 -0.606, S-full -0.694, C1 -0.669. Control Yes-rate 1.0 everywhere. Identification 0.66-0.74 (S0 0.725), chance 0.083 | The leading question gives a total Yes bias in a base (not instruction-tuned) model. Injection *lowers* the Yes margin in every system (AUC < 0.5). Identification is just as high in S0, so it reflects steering of the next word, not introspection | Verbal Yes/No is replaced by a two-interval forced choice with a steering-only baseline. Primary evidence moves to an internal, non-verbal self-model signal, and sensitivity and bias are reported separately (4.4, review addition) |
| H6 (M6, integration proxy) | Phi_WMS S-full > C1 | SUPPORTED. S-full 0.421 vs C1 0.370, +0.051 [0.030, 0.073]. Exploratory: S2 alone 0.441, LES 0.421, C5 0.420, C4 0.404, S1 0.345, S0 0.349 | The only positive signal. It tracks the S2 recurrence, not S1/S3/S4. C4 (severed broadcast) also exceeds C1, so part of the proxy may reflect any added cross-layer coupling | S2 stays central. New controls separate *top-down recurrence* from "an adapter writing into layer 12", with a check that C8 matches the recurrence in coupling strength (4.1, review addition). The effect must replicate on fresh text and seeds |
| H7 (robustness, C5 8-bit) | TOST: PCI within +/-0.05, persistence within +/-0.10, NLL within log(1.02) | NOT SUPPORTED. PCI equivalent (+0.0044), NLL equivalent (+0.0075), persistence -0.173, p_TOST 0.75 | Failure comes from the heavy-tailed persistence ratio. Medians are nearly equal (about 0.18), but this does not overturn the v1.0 verdict | Robust, bounded persistence statistic pre-registered with its TOST margin set on S0 calibration data (4.6) |
| H8 (no capability cost) | One-sided non-inferiority of held-out NLL within log(1.02) | SUPPORTED, in-domain WikiText only. S-full 2.184 vs S0 2.490 (ppl ratio 0.737). C1 2.202 shows the same gain | A capability-preservation check, not a signature. The improvement is in-domain adaptation shared by the dense control | Kept, plus a benign out-of-domain held-out set (4.7) |

No consciousness was shown in v1.0, and v1.2 is not designed to show consciousness. It is designed to give the
remaining functional signatures a fair and valid test.

---

## 3. Checking the earlier diagnosis against the code

| Diagnosis item | Verdict after reading the code | Evidence |
|---|---|---|
| S1 workspace weak on M2/M3 | **Supported, with a correction.** H1-H8_REPORT says "an under-scaled write is not obviously the cause" because write norms are large (S-full about 270-290). That ignores the learned broadcast gains. | build.py adds gain_l * b to layers 28-41. Gains start at 1/14 = 0.071. Trained gains (exploratory, checkpoints): S1 mean 0.009-0.010 (range -0.012 to 0.064); S-full mean 0.002-0.003 (range -0.009 to 0.030), mixed signs. Rough per-layer effective write in S-full: 0.003 x about 280 = about 0.8, against a layer-14 residual norm of about 107 (s0_reference.npz). Layer 28-41 norms were not measured. Training shrank the broadcast toward zero, most in S-full. |
| S1 ignition dynamics may not be engaged | **Supported, and stronger than stated.** The ignition parameters barely moved from their init. | A diagonal 1.99-2.00 (init 2.0), theta 0.300-0.306 (init 0.3), sigmoid(sustain) 0.86-0.88 (init 0.881), in S1 and S-full for every seed inspected. All modules share one AdamW group at lr 1e-3 for 1000 steps (PROTOCOL 3). With A = 2I and 4 tanh iterations, each unit acts as a fixed bistable latch set at init, not a learned ignition. |
| S3 monitor adds nothing over max-softmax | **Supported, and the code explains why.** | The monitor reads the layer-14 state (pre-hook on layer 15) and is trained on BCE vs top-1 correctness. Max-softmax comes from the final logits, which carry more information about the same target. S3 alone writes nothing, so it is bit-identical to S0 by design (H8 se = 0, noted in the report). In S-full, c_t gates the workspace input, but LES matches S-full on held-out NLL per seed (differences 0.0002-0.0005), and conf_mean is about 0.51. The gate has no measurable function, partly because the broadcast it feeds is itself near zero. |
| S4 / M5 probe saturated | **Partly supported. Correction:** "saturated" applies to the Yes-rate, not to d'_AUC. | d'_AUC is computed on the continuous logit(Yes) - logit(No) margin, so a Yes-rate of 1.0 does not floor it. The real failures are (i) a sign reversal: injection lowers the margin in all systems (AUC 0.31-0.42); (ii) a leading question asked of a base model; (iii) identification (argmax over 12 concept words after "The word was") is as good in S0 (0.725) as in S-full (0.661), so it measures steering, not access to an internal state. |
| S2 recurrence is the only component with a signal | **Supported, with two cautions.** | (i) S2 alone has the highest Phi_WMS (0.441), but C4 (no broadcast, local window) is also above C1 (0.404 vs 0.370), so a "cross-layer coupling" explanation is not ruled out. v1.0 has no control that writes to layer 12 without top-down information. (ii) The seed-mean held-out NLL of S2 (2.184368) and S-full (2.184368) agree to 6 digits, but per seed they differ by up to 0.006 (S2 2.1829/2.1820/2.1881; S-full 2.1853/2.1870/2.1808). This is a coincidence of averaging, not evidence that S-full equals S2. |
| M1 not valid as defined | **Supported.** | PCI order C4 0.675 > C3 0.336 > C2 0.315 > S-full 0.158, with C4 the most damaged model (NLL 9.83). Energy rises the same way (log10 energy C4 -0.34, C2 -0.59, S-full -0.80). One pooled OLS residual does not remove a damage-driven effect. |
| H7 persistence statistic heavy-tailed | **Supported by the code.** | run_battery.py m2(): persistence = mean post-window readout / mean in-window readout at s = 3 (post[-1] / win[-1]). The gate checks the *range* of window readouts across strengths (>= 0.02), not the size of win[-1], so the denominator can sit near 0 and the ratio is unbounded and can be negative. Group means range from -0.34 to 1.19, while medians sit near 0.18-0.22. |
| (Not in earlier diagnosis) H2 bimodality is not specific | **New point.** | S0 already has dBIC 18.3 and C4 91.2, so a between-system dBIC contrast mostly reflects base-model and damage properties. |
| (Not in earlier diagnosis) M3 readout location | **New point.** | m3() reads the final-position layer-35 state while the target sits at positions [p, p+1] with p = T/3, so the readout is many positions downstream. That fits the floor-level values. |

---

## 4. Proposed redesign (grounded in the existing code)

Shared rules: same frozen base (google/gemma-4-E4B, bf16, MPS), same read/broadcast layer roles (14/28/12/20) unless
stated, same benign WikiText filter (src/lcm/data.py), same 1000 optimiser steps, batch 2 x 2. New code goes in new
files (for example src/lcm/architectures/build_v12.py, scripts/run_battery_v12.py, scripts/analyze_v12.py), as v1.1 did
with S5Build. build.py and run_battery.py stay byte-identical.

**Manipulation checks (new, reported for every instance, decided before hypothesis tests are read).** A component
counts as *engaged* only if its pre-registered check passes. If it fails, the related hypothesis is reported as
"not testable: component not engaged", not as a null result. v1.0 had no such check, which is why S1 and S3
could fail without telling us whether the idea or the implementation failed.

### 4.1 S2 recurrence (kept central)
* **Motivation:** H6, the only supported signature, tracks S2. Nothing in v1.0 shows it comes from *top-down*
  information rather than from any adapter at layer 12.
* **Build:** S2 unchanged (FB: RMS(h_20 from pass 1) -> 256 -> added to the layer-12 output in pass 2). Optional S2x2
  with two extra passes (n = 2) is an open decision (compute).
* **New controls:**
  * **C8, same-site feedforward adapter.** It is parameter-matched to S2 and writes to the layer-12 output, but reads RMS(h_12) in a single pass,
    so it has no top-down information. This separates recurrence from "extra adapter at layer 12".
  * **C9, norm-matched random feedback.** S2 architecture with untrained FB weights, rescaled to the trained fb2 norm
    (as C2 does), plus trained S2's other settings. Tests whether trained content matters.
  * **LES-R, recurrence lesion at test.** A trained S2 (and S-full') with the pass-2 feedback set to 0 (single pass).
* **Manipulation check:** the median ratio ||FB output|| / ||h_12|| on calibration text is reported. It must be
  > 0 by a pre-set minimum fixed from S0-calibration-only reasoning (PI decision, section 8).
* **Coupling-strength check (review addition).** C8 is matched to S2 in parameters and write site, but not yet in
  coupling strength. For S2 and for C8, the added write at layer 12 is measured on calibration text as the median ratio
  ||added write|| / ||h_12||. The two ratios are reported for every seed. If the C8 ratio differs from the S2 ratio by
  more than a tolerance fixed before freeze on calibration data, C8's write is rescaled at test time by a single
  constant so that the median ratios match, and both the unscaled and the rescaled C8 are reported. The tolerance is
  10%: C8 counts as strength-matched when its median write/residual ratio is within 10% of S2's, measured on
  calibration text (proposed by Claude, agreed). The rescaling
  factor is computed from calibration text only, never from Phi_WMS. If C8 needs a rescaling large enough to push its
  held-out NLL outside log(1.02) of S0, it is reported as not strength-matchable, and H12 is read with that caveat.
* **Success:** Phi_WMS S2 > C8, S2 > C9 and S2 > LES-R on the fresh held-out text, in all three tests (Holm), with the same
  direction in every seed. **Failure:** S2 not above C8. That would mean the v1.0 H6 result reflects adapter placement,
  not recurrence, and v1.2 would report it that way.

### 4.2 S1 global workspace (redesigned)
* **Motivation:** H2 and H3 nulls. The checkpoints show A, theta and sustain still at init and the broadcast gains shrunk
  toward 0 (section 3).
* **Architecture changes (S1'):**
  1. Separate optimiser group for A, theta and the sustain logit with its own lr (value is an open decision, to be fixed
     from an S1'-on-calibration pilot *before* freeze, judged only by the manipulation check, never by marker values).
  2. Broadcast gains reparametrised as g_l = softplus(raw_l), init 1/14, so they cannot change sign. Optionally an open decision
     is a fixed (non-learned) gain floor. **Decided: add the fixed floor** (R&D recommended it; Claude agreed and gave
     the reason). Next-token loss on WikiText gives the workspace no reason to be used, so without a floor S1' will
     likely fail the engagement check and H14/H15 become untestable again. The floor value is set in the calibration
     pilot. The protocol states plainly that the floor forces engagement, so H14 tests whether broadcast produces
     ignition-like dynamics, not whether training discovers a workspace.
     **Normalisation and floor units (R2).** The write is normalised per position and scaled relative to the residual it is added to
     ("O2r"): add_l,t = g_l x (||h_l,t|| / sqrt(d)) x rms(b_t), with rms(b_t) = b_t / sqrt(mean(b_t^2) + 1e-12) and h_l,t the layer-l
     output before the add. The norm factor ||h_l,t|| is detached (no gradient), so the gain cannot be gamed by inflating the residual.
     Then g_l is the broadcast/residual ratio at layer l and every position (exactly, up to the factor sqrt(ms / (ms + 1e-12)),
     ms = mean(b_t^2)). The gains are g_l = f + softplus(raw_l) with g_l(0) = 2f (not 1/14), and the floor grid is
     f in {1, 1.5, 2} x rho_min(28), with rho_min(28) from the S0 calibration pilot. Reason: an absolute normalisation (R1, "O2")
     gives a broadcast of size g x sqrt(2560), about 50.6 g per layer, so whether any floor reached rho_min(28) would have depended on
     Gemma's residual norms. O2 (absolute) and O1 (floor on the gain only, raw write) are kept as reference modes only.
  3. A = a*I + U V^T (low-rank cross-slot coupling, rank 8) instead of a free 512x512 matrix, so self-excitation and
     competition between slots are separate parameters that can be inspected.
* **Manipulation check (workspace engaged):** on calibration text, (i) at least a pre-set fraction of positions have a
  workspace state that switches basin (sign pattern of w changes) when the read input changes, and (ii) the
  broadcast-to-residual norm ratio at layer 28 is above a pre-set minimum. Thresholds are fixed before freeze and
  never compared with v1.0 values.
  **Stated openly (R2):** under O2r the layer-28 ratio equals g_28 >= f by construction, so condition (ii) holds by construction
  whenever f >= rho_min(28), which every grid floor satisfies. Condition (ii) is therefore a construction guarantee, and **the real
  engagement test is (i), basin switching, which training must earn.** Because units near w = 0 can flip sign under tiny noise
  (a conservative error that inflates F_noise), the fraction of workspace units with |w| < 0.05 is reported next to F_sw and
  F_noise; it changes no threshold.
* **Measure changes:**
  * **M2' (within-system ignition).** Same injection grid as M2 on *fresh* items. The statistic is the per-curve
    nonlinearity and bimodality *difference* between broadcast-on and broadcast-off (C4-style severance, full attention kept) in the
    same trained instance. The base model's own bimodality cancels out. A second readout is the workspace state itself:
    the fraction of slots in the "on" basin vs injection strength, with GMM dBIC of that occupancy at the median threshold.
  * **Base-model bimodality, reported as a finding (review addition).** The within-system design cancels the base
    model's own bimodality, but that baseline is not treated as noise. The S0 bimodality (GMM dBIC, with its bootstrap
    CI, per curve and across curves) is reported on the fresh confirmatory items as a descriptive result about the
    frozen backbone, next to the v1.0 value (S0 dBIC 18.29 [0.84, 56.9]). It is descriptive only and is not a hypothesis test.
  * **M3' (masking).** Access readout averaged over a fixed window of positions [p+2+lag, p+6+lag] after the mask, not the
    final position. Target strength calibrated per system on calibration items to the strength giving a pre-set
    fraction (for example 50%) of that system's supra-threshold readout, instead of the M2 median s0.
* **New controls:** C10, *linear workspace* (A = 0, one tanh step, carry off: same parameters, no bistability, no
  sustain); C11, *no-sustain* (carry = False at test). C1 is kept.
* **Success:** (a) M2' broadcast-dependent bimodality in S1' > C10 and > C1 (Holm), and (b) workspace occupancy dBIC > 10
  with CI lower bound > 0 in S1' and greater than C10. M3' lag dependence S1' > C10 and > 0. **Failure:** the
  manipulation check passes but (a) or (b) fails, which counts as evidence against workspace ignition in this design. An
  equivalence test (SESOI set on S0 calibration noise) is pre-registered so a null can be informative.
  **Exception (R3, pre-registered): no equivalence claim for workspace occupancy; a null there is inconclusive by design.** The occupancy
  contrast has no S0 analogue (S0 has no workspace) and the calibration rule forbids calibrating anything on built systems, so no SESOI can
  be set for it. The equivalence tests that remain are those with an S0-based SESOI (pilot plan 6c).

### 4.3 S3 higher-order monitor (redesigned)
* **Motivation:** H4 Part A null; type-2 AUROC of S3 (0.708) is no better than max-softmax (0.710); Part B passed only by construction.
* **Architecture changes (S3'):** the monitor reads the layer-35 state (late, near the output), the workspace state if
  present, *and* the system's own max-softmax and entropy as inputs. It outputs c_t. Training target: top-1 correctness,
  on the training stream. Because max-softmax is an input, any gain must come from information beyond it. In S-full',
  c_t keeps its gating role on workspace input, and (open decision) also scales the broadcast gain.
* **Lesion LES' (changed):** c_t is replaced by the system's own max-softmax, not by a constant. meta-d' stays identifiable,
  and the contrast measures exactly what the monitor adds.
* **Lesion LES-SHUF, shuffled monitor input (review addition; permutation rule fixed in R3).** The monitor's inputs are permuted
  **across chunks at the same position** (for every position an independent permutation of the chunks with no chunk keeping its own
  row), with a fixed permutation seed per instance. Reason: confidence depends strongly on position, so a permutation across
  positions would also destroy positional information and make the lesion stronger than the question asked ("does trial-specific
  information matter?"). In S-full' only the monitor's external inputs are shuffled; the workspace-state input is the system's own.
  The permutation runs over the full evaluation set of chunks, not over a mini-batch of two. So the monitor still produces a varying confidence but its confidence is no
  longer tied to the trial it is judging. This keeps the output's variance while cutting its trial-specific
  information, which the v1.0 constant-confidence lesion could not do. LES-SHUF is reported next to LES'. For both
  lesions, the variance of the confidence output is reported, so a lesion that collapsed the variance is visible.
* **Manipulation check:** the monitor's training BCE is below the BCE of max-softmax alone on calibration text (a
  pre-set margin).
* **Success:** (a) type-2 AUROC and meta-d' of S3' > its own max-softmax (paired bootstrap over chunks) and > C1;
  (b) in S-full', LES' changes a pre-specified downstream quantity (workspace occupancy or held-out NLL) beyond a SESOI.
  **Failure:** (a) fails, meaning a higher-order monitor of this kind adds no metacognitive information over first-order
  confidence. That is reportable as a result.
  **Type-2 comparison in S-full' (R3, fixed before any data exist):** the primary comparison of type-2 AUROC and meta-d' is against the
  system's *own final-output* max-softmax, the confidence the system actually acts on. The pass-1 max-softmax (the frozen model's, which the
  S-full' monitor receives) is reported as a secondary comparison. LES' keeps replacing c_t by the pass-1 max-softmax, as built. In S3'
  alone there is one pass, so the two coincide.
  (c) LES-SHUF lowers type-2 AUROC relative to the intact monitor, while first-order accuracy is unchanged (reported
  with the confidence variance). Whether (c) is confirmatory or descriptive is an open decision (section 8).

### 4.4 S4 self-model and the introspection probe (redesigned)
* **Motivation:** H5 null with sign reversal, a leading question asked of a base model, and identification that equals steering.
* **S4' module and gain (R3):** S4' keeps the v1.0 S4 module with its plain learned gain (init 1/14, no floor, no O2r). Reason: its
  v1.2 role is the internal self-prediction signal (M5a), not the broadcast, so changing the gain would add a confound for no gain.
* **Primary measure M5a (internal, no verbal report):** the S4 self-prediction error at injected positions vs
  matched non-injected positions (same item, same positions), as a detection AUC. Control: a *post-hoc predictor*
  of the same size, trained on S0 (or C1) states with the same objective. It tests whether a self-model trained in the loop
  differs from an external observer. This uses the S4 objective that already falls in training (0.10 to 0.03) and asks
  whether it carries detection information.
* **Secondary measure M5b (verbal, bias-free):** two-interval forced choice. The same benign item is shown twice as passage A and
  passage B, with injection in one at random. The model is asked which passage had the extra thought, read via the " A" / " B" logits
  (single tokens in Gemma 4, DEVIATIONS_v1.1 entry 4). Chance is 0.5 and the Yes bias cannot enter.
* **Sensitivity and bias reported separately (review addition).** For the verbal measure, the response is scored with
  signal-detection measures that separate sensitivity from bias: d' and the criterion c for any Yes/No readout that is
  kept as secondary, and for M5b the hit rate for "A" when the injection is in A and the false-alarm rate for "A" when
  it is in B, giving d' and c. Both are reported for every system. A system that answers the same way on every trial
  then shows up as bias with near-zero sensitivity, instead of as a detection failure or success. The v1.0 Yes-rate of
  1.0 on control trials is the case this is meant to make visible.
* **Identification baseline:** identification is credited only above a *steering-only* baseline: the same completion
  prompt in the same system, with no detection question and the same injection. v1.0 showed S0 at 0.725, so this baseline matters.
* **Success:** M5a AUC S4/S-full' > post-hoc predictor and > C1 (Holm), and M5b accuracy > 0.5 and > S0. **Failure:** M5a
  not above the post-hoc predictor, which means the in-loop self-model adds no detection information.
* Self-reports remain behaviour only. They are never evidence of experience.

### 4.5 M1 (perturbation complexity): demoted, with a competence gate
* **Motivation:** H1. Damaged and random networks score highest.
* **Change:** M1 is **secondary/exploratory** in v1.2 unless the PI decides otherwise. If it is kept:
  (i) *competence gate*: any comparator must have held-out NLL within log(1.02) of S0, or better, so C2/C3/C4 become
  calibration references only and are never "lower bounds"; (ii) comparison at matched energy *within* matched-capability
  systems only (S2 vs C8 vs C9 vs LES-R); (iii) a lesion requirement: a valid signature must drop under LES-R.
* **Per-system null (review addition).** v1.0 already adjusted PCI for response energy (matched energy, tau 1.5), and
  damaged and random networks still scored highest, so energy matching alone did not fix it. The proposed addition
  scores each system against a null distribution built from that same system: the same perturbation procedure, but with
  the perturbation replaced by a structureless one of matched size (for example a random direction, or the response
  with its time or position order shuffled), repeated to form the null. The reported quantity is how far the real
  response's complexity sits above that system's own null, so a system whose responses are complex only because they
  are large or damaged does not gain. The null construction, the number of null draws and the summary statistic are
  fixed before freeze on S0 calibration data. M1' stays exploratory unless the PI decides otherwise. **Decided:** the
  structureless perturbation is a random direction of matched norm (proposed by Claude, agreed). The number of null
  draws and the summary statistic are still set on S0 calibration data.
* An alternative PI option is to replace LZ-PCI with a state-transition measure (PCI-ST-style, from the literature in docs/LITERATURE.md).
  It would need its own calibration on toy, Pythia and S0 before freeze, and is not drafted here.

### 4.6 Persistence statistic (robust)
* **Motivation:** H7 persistence failed on heavy tails; H2(a) CIs span several units.
* **Change:** per curve, a bounded persistence index P = post / (|post| + |win|), in [-1, 1], at s = 3, computed only when
  |win| >= the same 0.02 gate used for ranges. Per instance: the median over curves. Tests on per-item medians across
  seeds. A secondary analysis is the v1.0 ratio, using the Hodges-Lehmann median instead of the mean.
* **H7' TOST margin** for P is fixed from S0 calibration data (for example half the S0 inter-item IQR) before freeze. It is
  never set from v1.0 built-system values.

### 4.7 Capability (H8 kept)
* Same non-inferiority rule, on WikiText **test** split chunks (v1.0 used validation), plus a benign out-of-domain
  set (for example a filtered public-domain prose source, chosen and filtered with the same keyword list before freeze).
  The text is out-of-domain for the adapters, not for Gemma's pretraining, and is described that way (Claude's note).
  The source itself is still to be chosen before freeze.

### 4.8 Exploratory arm: a training task that needs the workspace (Claude's addition, agreed)
* **Motivation:** next-token prediction on WikiText never rewards a workspace, because the backbone already does that
  job. v1.0's workspace broadcast shrank toward zero (section 3).
* **Design:** an exploratory arm, kept separate from the confirmatory tests, trains S1' on a benign task where
  information can only cross a segment break through the workspace, for example a capacity-limited broadcast that is
  the only path between two segments of the same benign text. The exact task, its capacity limit and its stimuli are
  specified before freeze, use only benign text, and are labelled exploratory.
* **Reporting:** results from this arm are descriptive. They never change a confirmatory verdict. If the arm engages
  the workspace where WikiText training did not, that is reported as a finding about how to build the component.

---

## 5. Hypotheses for v1.2 (numbered after v1.1's H9-H11)

All one-sided, alpha 0.05, Holm within each family, sign-flip permutation over items (20,000) or bootstrap over chunks,
as in v1.0. **New seed rule:** besides the item-level test on seed-averaged data, the direction must hold in every
trained seed (v1.0 seed averaging hid variance, e.g. S-full dBIC 14.8 / 9.4 / 9.0).

**Primary hypothesis (Claude's addition, agreed): H12 is the single primary hypothesis.** H13-H19 are secondary.
H12 decides whether the only positive v1.0 result comes from recurrence or from an adapter at layer 12. The primary
test is judged at alpha 0.05 on its own. The secondary families are reported with Holm within each family, and the
overall false-positive risk across the secondary families is stated in the report. A secondary result is never
presented as if it were the primary one.

| H | Statement | Family / rule | Prerequisite check |
|---|---|---|---|
| H12 (primary) | Phi_WMS: S2 > C8, S2 > C9, S2 > LES-R; confirmatory replication on Qwen3-4B-Base with its own seeds | 3, all Holm-significant; Qwen replication required for the primary claim | FB norm ratio; C8 strength match |
| H13 | Phi_WMS: S-full' > C1 and S-full' > S-full'-with-LES-R | 2 | FB + workspace engaged |
| H14 | Within-system ignition (M2'): S1' > C10 and S1' > C1; occupancy dBIC > 10, CI lo > 0, > C10 (no equivalence claim for occupancy; a null there is inconclusive by design, R3) | 2 + absolute rule, both required | workspace engaged |
| H15 | Masking (M3'): lag dependence S1' > C10, S1' > 0; masking S1' > C1 | 3 + TOST if null | workspace engaged |
| H16 | Incremental metacognition: type-2 AUROC S3' > own final-output max-softmax (primary; pass-1 max-softmax secondary in S-full', R3); meta-d' S3' > LES'; S3' > C1 | 3 | monitor BCE check |
| (H16c) | LES-SHUF lowers type-2 AUROC vs intact monitor, first-order accuracy unchanged (review addition) | secondary, confirmatory (decided, section 8) | confidence variance kept under LES-SHUF |
| H17 | Self-model detection: M5a S4' > post-hoc predictor and > C1; M5b 2IFC > 0.5 and > S0; d' and c reported for each | 2 + 2 (separate families) | self-prediction error below pre-set level |
| H18 | Robustness under 8-bit (C5'): Phi_WMS, P and NLL equivalent | TOST, all required | NLL equivalence (as v1.0) |
| H19 | No capability cost: S-full' NLL non-inferior to S0, in-domain and out-of-domain | 2, both required | none |
| (M1') | PCI against each system's own null, with competence gate (review addition) | exploratory unless PI decides | competence gate |

---

## 6. Systems, controls, lesions, seeds

* **Trained builds:** S2, S1', S3', S4', S-full' (= S1' + S2 + S3' + S4'), C1, C8, C10. Seeds are fresh and disjoint
  from v1.0's {0, 1, 2}. **Decided (Claude's proposal, agreed):** S2 and C8 use 5 seeds {10, 11, 12, 13, 14}; every
  other trained build uses 3 seeds {10, 11, 12}. C9 and LES-R are test-time and add no training.
* **Test-time controls and lesions (no training):** S0; C9 (random FB, norm-matched); LES-R; LES' (monitor -> max-softmax); LES-SHUF (monitor inputs shuffled across chunks at the same position, review addition, R3);
  C11 (no sustain); broadcast-off for M2'; C5' (8-bit, as v1.0). C2/C3/C4 kept only as calibration references for
  M1', never as comparators.
* **Training-failure rule** as v1.0 (held-out loss > S0 + 5%, retrain once).

## 7. Avoiding tuning to the known v1.0 results

v1.0 results are already known, and this draft was shaped by them. That is stated openly. The confirmatory test must
not be shaped by them as well:

1. **Fresh confirmatory stimuli.** New items generated with a new template set and a new seed. The concept list is
   partly disjoint from v1.0 (an open decision on which benign nouns). The set is split into a *calibration* set (used
   only for S0-based thresholds and manipulation-check pilots) and a *confirmatory* set. The confirmatory file's SHA-256 is
   written in MANIFEST_v1.2 at freeze, and no system is ever run on it before the freeze.
2. **Fresh held-out text:** WikiText-103 test split, plus the out-of-domain set. v1.0 used the validation split.
3. **Fresh seeds** {10, 11, 12}, plus {13, 14} for S2 and C8.
4. **Thresholds fixed on S0/calibration data only:** gates, SESOIs, TOST margins, masking target levels, manipulation-check
   minima. Built-system pilots on calibration items may be used *only* to see that the code runs and the manipulation
   check is reachable. They are tagged pilot, not analysed and not reported, as in v1.0 DEVIATIONS 15.
5. **Analysis code frozen with the protocol.** It runs once on the confirmatory data, and any later change is a logged
   deviation.
6. v1.0 numbers appear in v1.2 only as motivation (section 2), never as thresholds.

## 8. Decisions (resolved in the draft, 2026-12-15 about 23:45 EET)

Resolved for this draft by agreement between R&D and Claude, after the PI approved writing the agreed decisions in
("yes", 23:42 EET). The PI can still change any item. Resolving them does not freeze the protocol.

1. **M1:** kept, exploratory only, with the competence gate and the per-system null. No PCI-ST-style measure for now, because it needs its own calibration. Proposed by R&D, agreed by Claude.
2. **Persistence:** bounded index P as primary; the median of the v1.0 ratio as a secondary check. Proposed by R&D, agreed by Claude.
3. **Seeds:** 5 seeds for S2 and C8, 3 for every other trained build. H12 decides whether the only positive v1.0 result is recurrence or an adapter at layer 12, so it gets the extra power, at roughly 3-5 extra hours of training. Proposed by Claude, agreed by R&D.
4. **S1' learning rate:** set by a calibration-only pilot, judged only by the engagement check, never by marker values. Proposed by R&D, agreed by Claude.
5. **S1' gains:** learned softplus gains with a fixed floor. (R2: O2r normalisation, floor f in {1, 1.5, 2} x rho_min(28), g(0) = 2f; see 4.2 point 2.) Without a floor, next-token loss gives the workspace no reason to be used. The protocol states that the floor forces engagement, so H14 tests whether broadcast produces ignition-like dynamics, not whether training discovers a workspace. Floor recommended by R&D; the explicit statement proposed by Claude; agreed.
6. **Monitor scaling the broadcast:** no. It would mix the monitor's effect with the workspace's, and the monitor has not shown added information. Proposed by R&D, agreed by Claude.
7. **S2 passes:** one pass confirmatory; two passes only exploratory if compute allows. Proposed by R&D, agreed by Claude.
8. **M5b:** included as a secondary measure beside the internal M5a, with sensitivity (d') and bias (c) reported separately. Proposed by R&D, agreed by Claude.
9. **Out-of-domain text:** a filtered public-domain prose source, chosen and filtered with the same benign keyword list before freeze. It is out-of-domain for the adapters, not for Gemma's pretraining. The source itself is still to be chosen. Proposed by R&D, note by Claude, agreed.
10. **Concept words:** a fresh list of benign nouns, partly disjoint from v1.0, fixed before freeze. The list itself is still to be written. Proposed by R&D, agreed by Claude.
11. **Qwen:** confirmatory replication for H12 only, with its own seeds, run after the Gemma run. A second model family makes the central claim harder to dismiss. R&D recommended the replication; Claude proposed making it confirmatory; agreed.
12. **Timing against S5:** freeze v1.2 without waiting for or looking at the S5 results, since S5 is not part of v1.2. Proposed by R&D, agreed by Claude.
13. **Review additions:** the LES-SHUF contrast (H16c) is confirmatory and secondary. C8 counts as strength-matched when its median write/residual ratio is within 10% of S2's on calibration text. The M1' null is a random direction of matched norm. LES-SHUF as confirmatory and the random-direction null proposed by R&D; the 10% tolerance and matched norm proposed by Claude; agreed.
14. **Consequence model write-up:** H9-H11 are reported as a separate result on agency and safety, not as consciousness markers. Proposed by R&D, agreed by Claude.

Still to be fixed before freeze: the out-of-domain source (9), the concept list (10), the gain-floor value (5), the
S1' learning rate (4), and the calibration-pilot thresholds.

## 9. Compute (estimates from logged runtimes only)

* **Logged v1.0 training** (results/phase3_train/gemma/*_summary.json): 971-4,190 s per run. S-full 2,073-2,972 s;
  S2 2,372-4,190 s; C1 1,251-1,996 s; all 18 runs about 37,300 s (about 10.4 h) in total.
* **Logged v1.0 battery** (instance "seconds"): about 11 min per instance for S0 and C1, about 17-18 min for S-full, LES and C5.
* **v1.2, rough extrapolation:** 8 trained builds x 3 seeds = 24 runs at about 20-70 min each, so about 8-28 h of training. Then
  about 45 battery instances at about 11-18 min each with v1.0-sized measures, about 8-14 h. The new measures (M2'
  broadcast-off pass, M5a, M5b, calibration-set runs) have **unknown** cost until a pilot is run. With 5 seeds, training scales to about 13-47 h.
* **Memory safety (unchanged):** PYTORCH_MPS_HIGH_WATERMARK_RATIO 0.8, LOW 0.6; the in-script guard at 21 GB MPS driver
  memory, measuring live memory after torch.mps.empty_cache() (as fixed in v1.1 DEVIATIONS 10-11); scripts/run_safe.sh
  rule of **one heavy job at a time**. No v1.2 job can start while the v1.1 S5 battery is running.
* **Seed change:** with 5 seeds for S2 and C8 only, training adds roughly 3-5 h over the 3-seed estimate (Claude's estimate, not measured).
* **Stopping rules** as v1.0: fixed N and seeds, no optional stopping, jobs over 12 h stopped and reported.

## 10. v1.1 status at drafting time (not interpreted)

At 23:03 EET on 2026-12-15, results/phase5_battery/gemma/instances held 12 finished instance files out of 25 (S0;
S-full x 3; C1 x 3; S5 x 3; C6 seeds 0 and 1). The S5 battery (scripts/run_s5_battery.py) was running and was only
listed, not touched. No S5 result is used or interpreted here.

## 11. What is said and done if signatures pass (Claude's addition, agreed)

* If H12, or any secondary signature, passes against its matched controls and lesions, it is reported as a functional
  signature or indicator under the named theory, measured inside the network. It is never reported as consciousness,
  as experience, or as the model being conscious.
* Wording to use: "System X showed [signature] relative to [controls] and lost it under [lesion]. This is a functional
  indicator associated with [theory]; it is not evidence of phenomenal consciousness."
* A passing signature is reported with its controls, lesions, seeds, model family and any failed manipulation checks,
  and with the primary/secondary status of the test.
* The report acknowledges that questions of moral status are not settled by these measurements, and that a functional
  signature neither establishes nor rules out moral status.
* Self-reports are never used as evidence of experience.

---
## 12. Battery runner: LES-SHUF over the full set and instance order (R4, 2026-12-17)

* **LES-SHUF (4.3, open point 22 of the pilot plan).** The runner computes the monitor's external inputs for every chunk of the evaluation set
  first, then draws for every position an independent derangement of all chunks of that set (permute across chunks at the same position), and
  evaluates with the shuffled inputs. The permutation is never drawn within a mini-batch. Seed per instance: 20261217 + the instance's index in the
  canonical instance list. For LES-SHUF instances the shuffled held pass is the instance's output; the intact pass is kept as held_in_intact.
* **Instance order (A5).** Instances run in an order randomised with the fixed seed **20261217** (numpy Generator), fixed before freeze and written
  to the run manifest. Each instance runs in a fresh subprocess; per-instance wall time, peak RSS and MPS memory are logged; resume skips completed
  instances; SIGTERM leaves no partial output.
* The runner refuses confirmatory inputs unless --confirmatory is given and this protocol is marked frozen. It is not frozen.

---

*DRAFT, NOT FROZEN. Material for the PI's own paper writing. Not part of any frozen protocol.*
