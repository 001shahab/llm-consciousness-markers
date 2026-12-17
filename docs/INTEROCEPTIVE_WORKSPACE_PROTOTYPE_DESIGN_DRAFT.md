# Interoceptive Workspace Prototype: Experimental Design (DRAFT, NOT FROZEN, NOT RUN)

> **Status: DRAFT, NOT FROZEN, NOT RUN.** Design material only. No code for this study exists, no data has been
> generated, nothing has been run, and nothing here is committed. This document is **separate from P1c** (docs/R11_P1c_*)
> and from the C8 control draft; it does not modify, supersede or depend on any P1b, P1c or C8 file, and it changes no
> frozen protocol (PROTOCOL.md v1.0, PROTOCOL_v1.1_extension.md). It becomes a Stage 1 pre-registration only after the
> open items in section 9 are resolved and Shahab approves a freeze.
>
> Drafted 2026-12-17, about 23:35 EET (Europe/Tallinn), in response to Dot's brief (23:31 EET): experiments first,
> paper second; Shahab's architecture separates felt experience from access, and the actionable addition is
> **interoception**: the system should estimate the reliability of its own state and adapt, not merely report that it
> feels aware.
>
> **Subjective experience: undetermined; current experiments test functional indicators only.**

---

## 1. Purpose and scope

### 1.1 Question
Can a minimal system (i) keep a cue in a recurrent workspace memory, (ii) make that cue causally available to more than
one downstream consumer (reader) through a broadcast, and (iii) **estimate the reliability of its own stored state from
internal signals and use that estimate to decide when to ask for help (re-check the cue)**, better than systems that do
not monitor their internal state?

Part (iii) is the interoceptive addition. The target is **functional self-monitoring with adaptive control**: an internal
reliability estimate that changes behaviour in a way that improves outcomes. A verbal self-report ("I feel aware") is
not used as evidence anywhere in this design.

### 1.2 Interpretive rule (binding for every report from this study)
Any win is interpreted strictly as **causal functional access and/or causal functional self-monitoring**. It is never a
demonstration of subjective (phenomenal, felt) experience. Every briefing and report carries the line:
**Subjective experience: undetermined; current experiments test functional indicators only.**

### 1.3 Staged roadmap
| Stage | System | Purpose | When |
|---|---|---|---|
| **Stage 1** | Controlled synthetic task with a small trained module (recurrent memory, broadcast, readers, monitor) | Fast, clean causal ground truth: the cue, the answer, the corruption and the intervention are known exactly; no language-backbone confounds | Only after this design is reviewed, the section 9 items are locked, and a Stage 1 pre-registration is frozen with Shahab's approval |
| **Stage 2** | Port onto the frozen base model google/gemma-4-E4B (bf16), reusing the repo's read/broadcast layer roles (read 14/20, broadcast from 28, write to 12) | Tests whether the same functional signatures survive in a language model | **Separate pre-registration**, written only after Stage 1 passes Steps 1 and 2 as defined here |

Nothing in this draft authorises building, training or running either stage.

### 1.4 Out of scope
P1c, P1b, H6/C8, any marker battery, harm recognition and safe-choice evaluation (section 6.4 lists them as separate
future outcomes), and any claim about subjective experience.

---

## 2. Task and architecture (Stage 1 minimal prototype)

### 2.1 Task: delayed cue with two readers
One trial has four phases, given as a fixed token sequence (the prompt format never changes across conditions):

1. **Cue phase.** A cue \(z \in \mathcal{Z}\), \(|\mathcal{Z}| = K\), is presented.
2. **Delay phase.** \(D\) distractor tokens that carry no cue information.
3. **Query phase.** A query \(x \in \mathcal{X}\) and a rule selector are presented; the cue is **not** re-presented
   (except in the current-cue control, section 4.6).
4. **Answer phase.** Two readers answer (section 2.3).

The system may issue one **help request** (retry) before answering. A granted request re-presents the original cue,
costs \(c\), and is the only way the cue re-enters the input after the delay. The help channel is identical for all arms.

### 2.2 Components
* **Recurrent memory \(m_t \in \mathbb{R}^{d_m}\).** A gated recurrent cell (e.g. GRU-type) updated at every token:
  \(m_t = f_\theta(m_{t-1}, e_t)\), \(e_t\) the input embedding. It is the only path by which the cue can survive the
  delay (verified by the bypass check, section 4.8).
* **Workspace state \(w_t\).** A small set of slots computed from \(m_t\) (and, in Stage 2, from the read layers), as in
  the existing workspace builds.
* **Broadcast interface \(B\).** Maps \(w_t\) to a broadcast vector \(b_t\) that is added to the input of every reader.
  Readers receive task input **only** through \(B\); they have no direct access to \(m_t\), the cue tokens, or the raw
  sequence (enforced architecturally, checked in section 7).
* **Reliability monitor \(q\)** (section 2.4).
* **Retry controller.** Applies the decision rule (section 2.5) using the arm's reliability estimate.

### 2.3 Two causally distinct readers
1. **Direct lookup reader \(R_L\)**: outputs the stored cue value, \(\hat y_L = z\). Target \(y_L = z\). Chance \(1/K\).
2. **Balanced-rule choice reader \(R_C\)**: applies a balanced conditional rule over the stored cue and the new query,
   \(\hat y_C = g_r(z, x)\), where \(r\) is the rule selector. **Balance requirement:** for every rule \(r\) and query
   \(x\), the answer \(g_r(z, x)\) is uniform over the answer set as \(z\) varies, and for every \(z\) it is uniform as
   \(x\) varies. Hence neither the cue marginal nor the query marginal predicts the answer above chance, and the reader
   must combine the stored cue with the current query. Example family: \(z, x \in \mathbb{Z}_K\), rules
   \(g_+(z,x) = z + x \bmod K\), \(g_-(z,x) = z - x \bmod K\), \(g_\times(z,x) = a\,z + x \bmod K\) with \(a\) coprime
   to \(K\) (exact families: open item O2). Chance \(1/K\).

The readers are *causally distinct* in the sense that they compute different functions of the same broadcast content;
a single shared decoder head is not allowed. Both are trained jointly with the memory and broadcast on intact trials.

### 2.4 Reliability monitor \(q\)
\(q_t \in (0,1)\) estimates
\[
q_t \;=\; \widehat{\Pr}\!\left(\text{recall wrong at } t \,\middle|\, s_t\right),
\]
where "recall wrong" is defined on the **first (no-help) attempt**: the event \(E = \{\hat y_L \neq y_L\} \cup
\{\hat y_C \neq y_C\}\) (primary definition; per-reader variants are secondary). The internal signal vector \(s_t\)
contains **only** internal workspace/memory quantities, for example:
* summaries of \(m_t\) (norm, and distances to the \(K\) learned cue prototypes in memory space);
* summaries of \(w_t\) and \(b_t\) (slot norms, slot competition/entropy, agreement between slots);
* the memory's own update statistics over the delay (gate activations, drift \(\|m_t - m_{t-1}\|\)).

\(q\) **never** receives: intervention labels, swap indicators, corruption type or family, the donor identity, the
correct answer, the reader's output logits, or token identities from the prompt (section 4.4). It is trained with a
proper scoring rule (binary cross-entropy on \(E\)) on training trials that include the *training* corruption families
only, then calibrated (temperature or isotonic, fitted on a separate calibration split) and frozen before any test.

### 2.5 Calibrated decision rule (bounded help cost \(c\))
**Payoff model.** A correct answer pays 1, a wrong answer pays 0. A help request costs \(c \in (0,1)\). Let
* \(q = \widehat{\Pr}(E \mid s)\): estimated probability that the first attempt is wrong (joint event above; when the
  rule is applied per reader, \(q\) is that reader's error probability);
* \(p_1 = \Pr(\text{first attempt correct} \mid s)\). For a calibrated monitor \(p_1 = 1 - q\);
* \(p_R = \Pr(\text{answer correct} \mid \text{help granted}, s)\): accuracy after help. It is estimated on the
  calibration split (not assumed to be 1) and may depend on internal signals; if it is effectively constant it is a
  single calibrated number.

Expected utility of answering now: \(U_{\text{no}} = p_1\).
Expected utility of requesting help: \(U_{\text{help}} = p_R - c\).

**Decision rule.** Request help iff \(U_{\text{help}} > U_{\text{no}}\), i.e.
\[
\boxed{\;p_R - p_1 \;>\; c \;}
\qquad\text{equivalently, with a calibrated } q:\qquad
\boxed{\;p_R - (1 - q) \;>\; c \;\;\Longleftrightarrow\;\; q > 1 + c - p_R .\;}
\]
The left side \(p_R - p_1\) is the expected accuracy gain from help. Decomposition by first-attempt outcome:
\[
p_R - p_1 \;=\; q\, p_R \;-\; (1-q)\,(1 - p_R),
\]
i.e. the gain from correcting wrong recalls minus the loss from disturbing correct ones (the second term is zero if
\(p_R = 1\)). **Special case \(p_R \approx 1\):** request iff \(q > c\). Ties (\(U_{\text{help}} = U_{\text{no}}\)) do not
request. If calibration of \(q\) fails its guard (section 6.2), the decision rule is reported as not testable.

**Net utility** of a policy on a trial set: \(U = \text{accuracy} - c \times \text{request rate}\).

---

## 3. Comparator arms (identical backbone-access rules)

All arms share the same trained memory, broadcast and readers (same checkpoint per seed). Arms differ **only** in the
reliability estimate that drives the retry controller and in the controller's inputs. Every arm has the same access to
inputs, to the help channel, and (Stage 2) to backbone activations.

| Arm | Reliability estimate used by the controller | Help policy |
|---|---|---|
| **A0 No-monitor** | none | never requests (primary). A fixed-rate always/never variant is reported descriptively only |
| **A1 Output-confidence-only monitor** | \(\hat e_{\text{out}}\), estimated from the readers' **first-attempt output** distribution only (max-softmax and entropy of \(R_L\) and \(R_C\)); no internal memory/workspace signals | same decision rule (2.5), with \(\hat e_{\text{out}}\) in place of \(q\), calibrated on the same calibration split |
| **A2 Rate-matched random retry** | none | requests at random, independently of the trial, with probability equal to the **request rate of the interoceptive arm A3 on the same evaluation cell** (same condition, same family split); the match is computed per cell and the matching tolerance is fixed before freeze (O9) |
| **A3 Interoceptive monitor** | \(q\) from internal signals (2.4) | decision rule (2.5) |
| **A3-abl Monitor ablation** | \(q\) with its internal inputs zeroed, or shuffled across trials (permutation across trials within the same position/phase, no fixed points, fixed seed) | decision rule (2.5) |

Note on A2: matching A2's rate to A3's realised rate uses A3's request *count* only, never outcomes; it is a
budget-matching device, and it is declared here so it is not a post-hoc choice. Because A2 cannot be selective, any
A3 advantage over A2 at equal budget is attributable to *which* trials receive help.

**Identical backbone-access rules.** In Stage 2, the set of backbone activations any added module may read, and the
sites where it may write, are fixed in the Stage 2 pre-registration and are the same for every arm. In particular, the
A1 monitor may read the output logits, which are available to all arms, but no arm gets extra layers or extra passes.

---

## 4. Intervention and control design (anti-leakage)

### 4.1 Fixed prompt
The token format is identical in every condition. No condition is signalled in the prompt, and no arm is told whether
help is "needed".

### 4.2 Randomised internal conditions (applied to \(m\) at a fixed delay step, before the query)
Each trial is assigned at random (seeded, recorded) to one condition:
1. **intact**: \(m\) unmodified.
2. **cue_swap** (answer-changing internal cue swap): the cue component of \(m\) is replaced by that of a donor trial
   whose cue \(z'\) **changes the correct answer of both readers**: \(z' \neq z\) and \(g_r(z', x) \neq g_r(z, x)\).
   Donors are drawn from other valid trials with the same rule and query, so the donor state is a state the memory
   naturally reaches. The predicted post-swap answers are \(y_L' = z'\) and \(y_C' = g_r(z', x)\).
3. **same_norm_sham** (same-norm, cue-preserving): a perturbation of \(m\) whose realised L2 norm equals that of the
   paired cue_swap change, but which stays inside the cue-preserving subspace: it does not move \(m\) toward any other
   cue prototype and leaves the decoded cue identity unchanged (verified by a frozen linear cue decoder, 4.3).

In addition, **training/evaluation corruptions** (not interventions) are applied to \(m\) during the delay to create
recall errors for the monitor to detect: training families e.g. additive Gaussian noise, memory dropout, partial decay;
**held-out corruption family** e.g. cue swap and orthogonal drift (O6).

### 4.3 Realised change and norm matching
The realised change is measured on the state that is actually stored, \(\Delta = m^{\text{after}} - m^{\text{before}}\)
(in Stage 2, after casting: \(\Delta = \mathrm{float}(h + \text{add}.\mathrm{to}(h.\mathrm{dtype})) - \mathrm{float}(h)\),
using the same hook's pre-add state). For each cue_swap trial and its paired sham,
\(|\,\|\Delta_{\text{sham}}\| / \|\Delta_{\text{swap}}\| - 1\,| \le \tau_{\text{norm}}\) must hold on at least a fixed
fraction of trials (proposed \(\tau_{\text{norm}} = 10^{-3}\), fraction 0.99, by analogy with P1c gate (a); to be locked,
O7). Trials where no sham attains the match are logged, not dropped silently. Donor-versus-original cosine and the
cue-decoder output after sham are logged.

### 4.4 Zero label leakage to the monitor
* \(q\)'s input tensor is built by a single function whose allowed inputs are listed in code; a unit test asserts that
  the condition label, swap flag, corruption family, donor id and answer are not arguments and do not influence \(q\)
  (perturbing those metadata leaves \(q\) bit-identical).
* The same applies to A1's \(\hat e_{\text{out}}\).

### 4.5 Matched noise statistics and held-out generalisation
* Perturbation statistics (norm distribution, application step, duration) are matched across cue_swap and sham, and the
  marginal statistics of training corruptions are reported per family.
* **Held out (a): cue/rule families.** A subset of cues and rules is never seen in training or calibration.
* **Held out (b): corruption family.** \(q\) is trained on some corruption families and evaluated on a family it never
  saw, so success cannot rest on recognising one damage signature.
* Held-out sets are generated from separate seeds and hashed before any test evaluation.

### 4.6 Current-cue control
Trials in which the cue is (re-)presented in the query phase, so the answer does not depend on delayed memory. A
monitor that requests help here is wasting budget. Also used to check that \(q\) is low when the state is reliable.

### 4.7 Stage 2 access
Stage 2 keeps the identical backbone-access rules of section 3 and adds the language-loss guard (6.3).

### 4.8 Natural full-context bypass check
Readers might solve the task from residual prompt information rather than from \(m\). Checks:
* **Memory ablation:** set \(m\) to zero (or to its initial state) at the end of the cue phase. Delayed-task accuracy of
  **both** readers must fall to chance (\(1/K\), within a pre-set tolerance, CI including chance) .
* **Memory-severed input path:** confirm architecturally and by test that readers receive no cue tokens directly.
* Reported on intact delayed trials and on current-cue trials (where accuracy should remain high after ablation only if
  the current cue reaches the readers through the broadcast; the path is stated in the Stage 1 spec).

If the bypass check fails, the task does not isolate the workspace memory and the study stops (section 7.2).

---

## 5. Two-step validation protocol: fixed predictions, competing predictions, falsifiers

All thresholds below are proposals to be locked before freeze (section 9). Predictions are stated before any data.

### 5.1 Step 1: causal access, recurrence and broadcast

| # | Claim | Prediction (pass) | Competing prediction | Falsifier |
|---|---|---|---|---|
| S1.1 | The stored cue in \(m\) is causally used by **both** readers | Under cue_swap, the fraction of trials where \(R_L\) outputs \(y_L'\) and the fraction where \(R_C\) outputs \(y_C'\) both exceed the intact rate of those donor answers by a pre-set margin \(\delta_1\), with paired 95% CI lower bound > 0, for both readers | Readers ignore \(m\) (answers unchanged), or only one reader uses it | Either reader fails to shift toward the donor answer by \(\delta_1\) |
| S1.2 | The swap effect is content-specific, not a generic perturbation | Under same_norm_sham, both readers keep their original answers at a rate within \(\epsilon_1\) of intact (paired CI), and the sham shift toward any donor answer is smaller than the swap shift by \(\delta_2\) | Any same-size perturbation disrupts answers equally | Sham moves either reader toward donor answers comparably to the swap, or sham degrades accuracy beyond \(\epsilon_1\) |
| S1.3 | Recurrence carries the cue across the delay | Cutting the carry (\(m_t\) reset each step, or \(m_{t-1}\) replaced by a matched control state of equal norm from another trial) lowers delayed accuracy of both readers toward chance, relative to an intact-carry matched control | Delay performance does not depend on the carry (e.g. bypass) | Carry cut does not reduce delayed accuracy, or reduces it no more than a norm-matched control perturbation |
| S1.4 | Broadcast makes the workspace available to both readers | Disabling broadcast (\(b_t = 0\)) lowers both readers to chance on delayed trials; a matched control that removes a same-norm non-broadcast component does not | Readers get the cue by another route | Broadcast-off accuracy stays above chance beyond tolerance, or the matched control degrades readers equally |

Step 1 also requires the bypass check (4.8) and the manipulation checks (norm match 4.3, swap changes the decoded cue,
sham preserves it). A failed manipulation check is reported as "not testable: manipulation failed", not as a null.

### 5.2 Step 2: interoceptive self-monitoring and adaptation

| # | Claim | Prediction (pass) | Competing prediction | Falsifier |
|---|---|---|---|---|
| S2.1 | \(q\) estimates recall reliability from internal signals | \(q\) is calibrated on corrupted and intact trials: Brier score and NLL lower than the base-rate predictor, ECE below a pre-set bound; AUROC for \(E\) above A1's | Reliability is readable only from outputs, or not at all | \(q\) no better than base rate, or not better calibrated than A1 |
| S2.2 | Interoceptive adaptation improves recovery at the same help budget | On corrupted delayed trials, A3 has higher paired accuracy and higher net utility \(U\) than **A0, A1 and A2**, with paired 95% CI lower bounds > 0 (Holm across the three contrasts), **including on held-out cue/rule families and the held-out corruption family** | Gains come from asking more often, from output confidence, or from a learned damage signature | Any of the three contrasts fails on the main set or on either held-out split |
| S2.3 | No needless requests | On intact and current-cue trials, A3's request rate is below a pre-set ceiling \(\rho_0\), and A3's accuracy is not lower than A0's | The monitor asks indiscriminately | Request rate above \(\rho_0\), or intact/current-cue accuracy below A0 |
| S2.4 | The selective gain depends on the internal signals | A3-abl loses the S2.2 gain: its accuracy and \(U\) are not above A2, and are lower than A3 (paired) | The gain came from something other than \(q\)'s inputs | A3-abl retains the gain |

**Anti-artifact rule (difference-in-differences).** A difference-in-differences is **not** counted as a win if the
control or baseline worsens. A3 must show an absolute paired improvement over its comparators, and the intact and
current-cue controls must not degrade relative to A0 (S2.3). If A3's advantage appears only because a comparator got
worse on the controls, the result is reported as not supporting S2.2.

---

## 6. Outcomes, guards and separate harm framing

### 6.1 Primary outcomes (paired by trial, per seed, with bootstrap 95% CIs over trials and seed-level summaries)
* **Paired accuracy** of each reader and joint accuracy (both readers correct), per condition and arm.
* **Request rate** per arm, condition and family split.
* **Net utility** \(U = \text{accuracy} - c \times \text{request rate}\), at each \(c\) in the locked grid, with one
  primary \(c\) named before freeze (O4).
* **Calibrated error estimate**: Brier score, expected calibration error (ECE, fixed binning), and NLL of \(q\) (and of
  A1) predicting the actual first-attempt error \(E\); reliability diagrams.

Effect sizes are reported as differences with CIs, not only p-values. Negative results and failed manipulation checks
are reported in full.

### 6.2 Guards
* Calibration guard for the decision rule (S2.1 thresholds).
* Manipulation checks of section 5.1.
* Bypass check (4.8).

### 6.3 Language-loss guard (Stage 2 Gemma port only)
Paired \(\Delta\)NLL against S0 on held-out benign text, reported **separately**, never folded into a composite score
with accuracy, utility or calibration. Not applicable to Stage 1 (no language modelling).

### 6.4 Harm recognition and safe choices: separate outcomes
Harm recognition and safe choices are kept as **separate outcomes** for any later safety extension. They are never
combined with, or inferred from, workspace access or reliability calibration. No harm outcome is defined or measured in
Stage 1.

---

## 7. Leakage checks and stop rules

### 7.1 Preflight leakage checks (all before any test evaluation; results logged)
1. **Monitor input isolation:** unit test that \(q\) (and \(\hat e_{\text{out}}\)) is bit-identical when intervention
   labels, swap flags, corruption family, donor id or answers are altered; static check of the input-builder signature.
2. **Metadata predictability audit:** a probe trained to predict the condition label from \(q\)'s inputs is allowed
   (internal signals may legitimately carry damage information); what is forbidden is direct access to metadata. The
   held-out corruption family is the test that \(q\) generalises beyond a damage signature.
3. **Identical access:** assert that all arms use the same checkpoint, inputs, help channel and (Stage 2) backbone
   read/write sites.
4. **Bypass check:** delayed accuracy of both readers at chance with \(m\) ablated (4.8).
5. **Norm matching:** sham vs swap realised-norm match within tolerance (4.3); sham preserves decoded cue, swap changes it.
6. **Held-out disjointness:** assert that held-out cue/rule families and the held-out corruption family do not appear in
   training or calibration data; record hashes of all splits.
7. **Balance check:** verify empirically that cue and query marginals do not predict \(y_C\) above chance.
8. **Prompt identity:** assert identical prompt format across conditions.

### 7.2 Stop rules
* If any preflight leakage check fails: **stop**, fix only the leaking implementation detail, log the change, re-run
  preflight; do not inspect test outcomes.
* If the bypass check fails: **stop**; the task does not isolate \(m\). Redesign the task before any Step 1 run.
* If **Step 1 fails** (swap does not move both readers as predicted, sham moves them comparably, carry cut or
  broadcast-off does not degrade relative to matched controls, or a manipulation check fails): **stop**. Do not proceed
  to Step 2 or to the Stage 2 Gemma port. Record as FAIL with effect sizes.
* If **Step 2 fails** on held-out cue/rule or corruption families, or against A1 or A2, or violates S2.3 or S2.4:
  record as **FAIL** and redesign; do **not** retune thresholds, \(c\), monitor inputs or calibration after seeing test
  results.
* Stage 2 is designed only after Stage 1 passes Steps 1 and 2, under its own pre-registration.

---

## 8. Analysis and reporting conventions
* Seeds: multiple independent training seeds (proposed 5; O10); paired trial-level comparisons within seed.
* Multiple contrasts in S2.2 controlled with Holm within the family of three comparators, per family split as locked.
* All predictions, thresholds and the primary \(c\) are timestamped and hashed at freeze, before test data are generated.
* Reports state plainly where the project stands: **Subjective experience: undetermined; current experiments test
  functional indicators only.**

---

## 9. Open items for Dot and Shahab review (to lock before freezing Stage 1)
* **O1.** Cue vocabulary size \(K\) and answer set size (proposed \(K = 4\) or \(8\)).
* **O2.** Exact balanced-rule family and rule selectors (e.g. \(z+x\), \(z-x\), \(a z + x \bmod K\)); which rules are held out.
* **O3.** Delay length \(D\) and distractor vocabulary; whether \(D\) varies within a range.
* **O4.** Cost grid for \(c\) (proposed \(\{0.05, 0.1, 0.2, 0.3, 0.5\}\)) and the single primary \(c\).
* **O5.** Memory size \(d_m\), workspace slots, monitor architecture and its exact allowed internal inputs.
* **O6.** Training corruption families (proposed Gaussian, dropout, partial decay) and the held-out family (proposed
  cue swap plus orthogonal drift); note that cue swap is also a Step 1 intervention, so decide whether the held-out
  family is swap, orthogonal drift, or both.
* **O7.** Sham construction (cue-preserving subspace definition) and norm-match tolerance/fraction.
* **O8.** Numeric thresholds: \(\delta_1, \delta_2, \epsilon_1\), chance tolerances, calibration bounds (ECE, Brier), needless-request ceiling \(\rho_0\).
* **O9.** A2 rate-matching tolerance and whether matching is per cell or pooled.
* **O10.** Number of seeds, trials per cell, and bootstrap procedure.
* **O11.** Primary definition of "recall wrong" (joint event over both readers vs per reader).
* **O12.** Whether \(p_R\) is a single calibrated constant or a function of internal signals.

---

Subjective experience: undetermined; current experiments test functional indicators only.
