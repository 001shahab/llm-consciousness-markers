# IEEE Transactions on Artificial Intelligence (IEEE TAI) — Claims, Conditional Taxonomy, and Empirical Ledger

**Document Status:** Working manuscript framing & verified empirical ledger (Pillars 1–3 `v3.1` confirmatory follow-ups, and `v3.2` matched-supervision study complete)  
**Repository:** `llm-consciousness-markers` (`git rev-parse HEAD`: `55294906fdfdc372cfb4ba8ebe41f986a7345ba8`)  
**Date:** 2026-12-19 (Europe/Tallinn, EET / UTC+2)  
**Target Venue:** *IEEE Transactions on Artificial Intelligence* (IEEE TAI)

> **Mandatory Standing Status Lines (Verbatim)**  
> Subjective experience: undetermined; current experiments test functional indicators only.  
> Workspace-indicator markers: v1.0 passed 2 of 8 (H6 preliminary until the C8 control runs, H8 capability preservation), S5 passed 0 of 4 (MC1 failed), v1.2 has no marker passes; P1 and P1b are both recorded as failed pilots.

---

## 1. Target Venue Rationale: IEEE TAI vs. IEEE TPAMI

### 1.1 Why *IEEE Transactions on Artificial Intelligence* (IEEE TAI) Is the Primary Target
This study is designed for and targeted at ***IEEE Transactions on Artificial Intelligence* (IEEE TAI)** rather than *IEEE Transactions on Pattern Analysis and Machine Intelligence* (IEEE TPAMI):

1. **Topical & Conceptual Alignment:** IEEE TAI explicitly publishes foundational AI architecture studies, cognitively inspired computational mechanisms (including Global Workspace Theory [GWT] functional indicators), mechanistic evaluation protocols, and rigorous negative or falsification results that clarify architectural limits.
2. **Methodological Fit:** Our contribution is a preregistered, multi-pillar falsification and causal-intervention study with matched-parameter controls, paired episode-level bootstrap inference, Holm–Bonferroni multiplicity control, and explicit manipulation-check gates (MC1–MC5). IEEE TAI values cleanly isolated architectural contrasts and transparent reporting of failed gates (e.g., MC1 failure in S5/C8, MC4 falsification of H3-B in `v3_transformer_bridge`) as primary scientific findings.
3. **Scale-Appropriate Rigor:** At current experimental scales—a frozen 4B-class LLM (`google/gemma-4-E4B`) in Pillar 1, ~19.8k-parameter recurrent workspaces in Pillar 2 (`v2.1`), and ~168k-parameter RoPE causal Transformers in Pillar 3 (`v3_transformer_bridge`)—the work establishes sharp, reproducible mechanistic contrasts without requiring frontier-scale pretraining claims.

### 1.2 Why *IEEE TPAMI* Is Not the Right Venue at Current Scale
*IEEE TPAMI* is centered on computer vision, pattern recognition, and large-scale representation-learning state of the art (SOTA). Submitting this study to TPAMI at current scale would face predictable scope mismatch:
- The benchmarks are synthetic, closed-loop token/channel environments (`DMHCC` / `LG-DMHCC`) and text-based functional-indicator suites rather than vision or multimodal perception benchmarks.
- The primary conclusions are architectural falsifications and conditional functional-indicator boundaries rather than SOTA accuracy gains on large-scale recognition tasks.
- **Scale-up required if TPAMI were ever targeted later:** A TPAMI-viable extension would require scaling the workspace-native recurrent Transformer bridge to multi-billion-parameter or multimodal vision-language models (VLMs) evaluated on large-scale closed-loop embodied/visual benchmarks alongside mechanistic causal-sufficiency tests.

---

## 2. Epistemic Boundary & Reality Framing

A strict epistemic boundary governs every claim in this manuscript:

1. **Functional Indicators vs. Subjective Experience:** All experiments in this program test *functional global-workspace indicators*—specifically zero-bypass routing (MC1), recurrent state dependence (MC2), top-down broadcast and dynamic multi-specialist binding (MC3), fixed-input answer-changing counterfactual state transfer (MC4), and parameter-matched control separation (MC5). Passing or failing these indicators provides empirical evidence about *computational organization*, **not** about phenomenal consciousness or felt subjective experience. Neither positive nor negative results can prove that an AI system has—or can never have—subjective experience.
2. **Behavioral "Subjective Opinions" vs. Felt Subjectivity:** Standard LLMs routinely emit first-person preferences, evaluative judgments, and "subjective opinions" in text. Those outputs arise from next-token training priors, instruction tuning, and alignment objectives; they are linguistic behavior and provide **no** evidence of felt subjective perspective or phenomenal awareness.
3. **No Universal Impossibility Claim:** Finite experiments on specific frozen LLMs and ~168k-parameter Transformers cannot establish a universal impossibility theorem ("LLMs can never be conscious"). Instead, the evidence supports a narrower, empirically falsifiable claim: *standard feedforward LLMs under passive language-modeling loss and shallow parameter-matched causal Transformers fail our tested functional global-workspace criteria, and even native recurrent workspace architectures did not clear full single-register counterfactual sufficiency in the tested regime.*

---

## 3. Conditional Architectural Taxonomy ("Not in Standard Form; Conditional Scenarios X, Y, Z")

Rather than an unsupported binary claim ("never" vs. "already conscious"), the manuscript organizes functional global-workspace capacity into a **conditional architectural taxonomy** grounded in Pillars 1–3:

| Regime / Scenario | Architectural & Training Characterization | Empirical Status (Pillars 1–3) | Functional-Indicator Assessment |
|---|---|---|---|
| **Default Regime** (Standard LLMs & Shallow Causal Transformers) | Frozen feedforward LLMs trained under passive next-token LM loss with post-hoc bolt-on workspace adapters (Pillar 1), or shallow (~3-layer, ~168k-param) standard causal Transformers trained natively on closed-loop token streams (Pillar 3: `T_causal_step`, `T_causal_fullctx`). | **Empirically unsupported.** Bolt-on adapters failed engagement across v1.0–v1.2 and C8 (0/5 seeds engaged). Standard causal Transformers scored 0.2084 ID (`T_causal_step`) and 0.2722 ID / 0.2178 OOD (`T_causal_fullctx`) vs. 0.8126 ID / 0.3098 OOD for `T_ws_native` (Holm $p = 0.002$, 5/5 seeds). | Fails tested functional global-workspace criteria. |
| **Scenario X** (Native Recurrent Global-Workspace Architectures) | End-to-end native architectures with persistent internal workspace registers, slot-asymmetric competitive selection, zero-bypass executive readout, and top-down broadcast (e.g., FiLM conditioning) trained from scratch rather than bolted onto frozen feedforward weights. | **Partially supported; sufficiency gate failed.** `T_ws_native` passed MC1, MC2, and MC3 on 5/5 seeds and outperformed feedforward, full-context, and local-permutation controls on ID and OOD, **but** failed MC4a (+0.2093 over sham vs. $\ge 0.30$ gate in `v3`; 0.3708 vs. 0.50 floor in `v2.1`), falsifying H3-B in this regime. | Demonstrates genuine recurrence and top-down dependence, but causal state remains distributed rather than localized in a single swappable bottleneck. |
| **Scenario Y** (Closed-Loop Agency & Consequential Training Objectives) | Shifting away from passive next-token prediction toward interactive, closed-loop environments where internal workspace states must causally govern actions whose consequences alter future observations and hazard dynamics. | **Mixed / nuanced.** Closed-loop training enabled native recurrence in `W_native` and `T_ws_native` (where passive LM loss failed in Pillar 1). However, zeroing the forward consequence-to-action coupling vector `e_c` (`T_detached_cons`) produced no loss in accuracy (ID $\Delta = -0.0101$, OOD $\Delta = +0.0047$), indicating that explicit forward consequence-to-action coupling was not the active driver beyond auxiliary consequence gradients. | Necessary context for testing consequential dynamics, but specific coupling mechanisms require tighter causal isolation. |
| **Scenario Z** (Scaled/Deeper Causal Transformers with Externalized Recurrence & Metacognitive Routing) | Deeper or larger causal Transformers (e.g., 6–12+ layers), explicit token-level scratchpad/chain-of-thought (CoT) externalized recurrence, or uncertainty-driven metacognitive routing that may functionally emulate global-workspace integration without native hidden-state recurrence. | **Partially tested in `v3.1` Exp A.** A 6-layer causal Transformer did not close the familiar-pair gap. A 4-token CoT package beat `T_ws_native` on unseen pairs (5/5 seeds), but that is a full-package effect (state supervision plus teacher forcing), not an isolated scratchpad effect (§6.5). | Open empirical falsification target: determines whether the Pillar 3 standard-Transformer deficit is fundamental or depth/scratchpad-remediable. |

---

## 4. Verified Empirical Evidence Ledger (Pillars 1, 2, and 3)

All values below are verified directly from the immutable result summaries in this repository (`HEAD = 55294906fdfdc372cfb4ba8ebe41f986a7345ba8`).

### 4.1 Pillar 1 — Bolt-On Workspaces on a Frozen Feedforward LLM (`google/gemma-4-E4B`)
- **Source ledger:** `results/comprehensive_study/pillar1_ledger.json` (SHA-256 `87d71f153f800921f577568466deef876584ec6048220dc36e2cc02f2be1b42a`) and `results/c8_option_a_h12/summary.json` (SHA-256 `b43c20ee73b8374fc39d4dd80e15d0e6bbb5638a6b45b2e1062aa61a4706098b`).
- **v1.0 Battery:** 2 of 8 hypotheses supported—**H6** (`Sfull` $\phi_{\text{wms}} = 0.4209$ vs. `C1` $0.3695$, $\Delta = +0.0514$, 95% CI $[0.0301, 0.0725]$; *preliminary pending C8 control*) and **H8** (capability preservation / noninferiority, `Sfull` NLL $2.1844$ vs. `S0` $2.4895$, not consciousness evidence). 1 mixed (H4); 5 not supported (H1, H2, H3, H5, H7).
- **v1.1 (S5 Battery):** 0 of 4 passed (**MC1 failed**; H9/H10/H11 did not pass preregistered criteria against matched controls/lesions across $n = 240$ held-out items).
- **v1.2 Pilots (P1 & P1b):** Both recorded as **failed pilots** (P1: 0/8 runs passed across $\rho_{\min 28} = 0.0703$ grid; P1b: 0/8 runs passed). No v1.2 marker passes exist.
- **C8 Option A (H12 Control, seeds 10–14, 1,000 steps, 1,313,536 trainable params across S2/C8/C9/LES-R):**
  - **Verdict:** `INCONCLUSIVE_MANIPULATION_CHECK_FAILED`; **H6 stays preliminary.**
  - **Recurrence engagement (MC1) failed on 0/5 seeds:** $r_{S2} in [0.01780, 0.02106]$ (per seed: 0.01809, 0.01780, 0.01958, 0.01901, 0.02106), strictly below preregistered $\rho_{\min 12} = 0.044352$.
  - **Descriptive contrasts only (non-confirmatory due to MC failure):** `S2` ($0.5620 \pm 0.0401$) vs. `C8_matched` ($0.5079 \pm 0.0104$): $\Delta = +0.05405$, 95% CI $[0.04148, 0.06758]$, Holm $p = 0.0015$ (5/5 seeds positive); `S2` vs. `C9` ($0.4522 \pm 0.0085$): $\Delta = +0.10974$, 95% CI $[0.08043, 0.13557]$ (note: `C9` failed the capability gate with mean NLL $2.9529$ vs. `S2` $2.2703$); `S2` vs. `LES-R` ($0.4702$): $\Delta = +0.09182$, 95% CI $[0.06767, 0.11601]$.
  - **Smoke overlap disclosure:** The earlier C8 smoke check (`results/c8_option_a_h12/smoke_summary.json`) evaluated the first 10 of the 100 held-out test chunks; the frozen confirmatory run was left untouched and this 10-chunk overlap is disclosed.

### 4.2 Pillar 2 — Native Recurrent Workspace Architecture (`v2.1`, Non-Transformer)
- **Source artifacts:** Preregistration `docs/COMPREHENSIVE_3PILLAR_STUDY_PREREG.md` (SHA-256 `9f998805a1a710098a5e14f8b214c2d5fe073175dd296540a713354bf98a2a8b`); script `scripts/run_v2_1_workspace_native.py` (SHA-256 `5c572733368cbe9884c854d06781228a169cd5ff3a07345c36ce2a2a3100ae0e`); summary `results/v2_1_workspace_native/summary.json` (SHA-256 `8d634e71a0ed8746999ba93b11d7205c15be89979c84d132957f917c0c75a784`).
- **Setup:** Confirmatory 5 seeds (200–204), 4,000 steps, batch size 128, lr `3e-3`, 512 eval episodes/seed, disjoint eval RNGs (ID 52200+, OOD 62200+, MC2 72200+, MC4 82200+). Parameter counts: 19,825 on `W_native`, `C_feedforward`, `C_no_consequence`, `C_detached_cons`; 19,826 (+0.005%) on `C_local_perm`.
- **Arm Accuracy (Mean $\pm$ SD):**
  - `W_native`: ID joint $0.7977 \pm 0.2458$ (full-ep $0.6047$; 3/5 seeds near 100%), OOD joint $0.3062 \pm 0.0899$.
  - `C_detached_cons`: ID joint $0.7820 \pm 0.2647$ (full-ep $0.6000$), OOD joint $0.2996 \pm 0.0933$.
  - `C_no_consequence`: ID joint $0.7770 \pm 0.2562$ (full-ep $0.5687$), OOD joint $0.3172 \pm 0.0628$.
  - `C_local_perm`: ID joint $0.3021 \pm 0.0259$ (full-ep $0.0098$), OOD joint $0.2613 \pm 0.0182$.
  - `C_feedforward`: ID joint $0.1402 \pm 0.0664$ (full-ep $0.0004$), OOD joint $0.1432 \pm 0.0646$.
- **Manipulation Checks:**
  - **MC1 (Zero-bypass): FAIL.** Max logit std = 0.0; action drop $0.7651$ [0.7570, 0.7738] (5/5), consequence drop $0.4719$ [0.4602, 0.4841] (missed the per-seed floor on 2 non-grokked seeds: 0.1207 and 0.2277).
  - **MC2 (Recurrence): PASS.** Zeroing post-$t=3$ drop $0.5639$ [0.5526, 0.5755] (5/5); shuffling drop $0.5393$ [0.5277, 0.5518] (5/5).
  - **MC3 (Broadcast & S2 binding): PASS.** Mask-$s_2$ drop $0.5695$ [0.5604, 0.5782] (5/5); zero-top-down drop $0.4303$ [0.4194, 0.4410] (5/5).
  - **MC4 (Fixed-input answer-changing counterfactuals; 499–503 pairs/seed, `max_x3_diff = 0`):**
    - **MC4a (memory-only swap): FAIL** on the 0.50 raw floor—exact donor match $0.3708$ [0.3523, 0.3892] vs. matched sham $0.0703$ [0.0603, 0.0799] ($\Delta = +0.3005$ [0.2804, 0.3213], 5/5 positive).
    - **MC4b (top-down-only swap): PASS**—prediction flip $0.5981$ [0.5777, 0.6177] vs. sham flip $0.1634$ [0.1503, 0.1782] ($\Delta = +0.4346$ [0.4107, 0.4579], 5/5 positive).
    - **Descriptive joint MC4ab swap:** $0.8065$ [0.7937, 0.8192] overall (1.0000 on all 3 grokked seeds).
  - **MC5 (Control separation): FAIL.** ID passed vs. `C_feedforward` ($+0.6574$, Holm $p = 0.002$, 5/5) and `C_local_perm` ($+0.4955$, Holm $p = 0.002$, 5/5), but failed vs. `C_no_consequence` ($+0.0206$, 4/5) and `C_detached_cons` ($+0.0156$, 3/5). OOD passed 0/4 controls on the 5/5-seed criterion.

### 4.3 Pillar 3 — Transformer-Architecture Bridge (`v3_transformer_bridge`)
- **Source artifacts:**
  - Frozen preregistration: `docs/V3_TRANSFORMER_BRIDGE_PREREG.md` (SHA-256 `ae73da020a11c29ceda680f07c7fb0b5aec29bf35eed3e2d3e3707c8e3984a6d`)
  - Executed script: `scripts/run_v3_transformer_bridge.py` (SHA-256 `5b0e9240d51ef0ca60381db1e5ee84e47319eec3a6059541dd86b96daed8152d`)
  - Summary JSON: `results/v3_transformer_bridge/summary.json` (SHA-256 `4f99f7dfd342dc7cd17423636591ce7e122ce252445ce37669972919b71d4674`)
- **Setup:** Confirmatory 5 seeds (300–304), 1,800 steps, batch size 128, lr `3e-3`, 512 eval episodes/seed (ID $T = 6$, OOD $T = 10$ + 10 unseen initial specialist pairs), disjoint eval RNG bases (ID 53000, OOD 63000, MC2 73000, MC4 83000), PyTorch 2.15.0 on MPS, wall time 4,013.33 s (finished 2026-12-19 05:14:38 EET).
- **Parameter Parity (all within 0.11%):** `T_ws_native` 167,897; `T_detached_cons` 167,897 (+0.00%); `T_local_perm` 168,033 (+0.08%); `T_causal_step` 168,077 (+0.11%); `T_causal_fullctx` 168,077 (+0.11%).

#### Table 1: Pillar 3 Primary Accuracy Results (Seeds 300–304)

| Arm | Params | ID Joint (Mean $\pm$ SD) | ID Joint (Per Seed: 300–304) | ID Full-Ep (Mean $\pm$ SD) | OOD $T=10$ Joint (Mean $\pm$ SD) | OOD Joint (Per Seed: 300–304) |
|---|---:|---:|---|---:|---:|---|
| `T_ws_native` | 167,897 | **0.8126 $\pm$ 0.0046** | 0.8156 / 0.8113 / 0.8074 / 0.8188 / 0.8098 | 0.3746 $\pm$ 0.0471 | **0.3098 $\pm$ 0.0235** | 0.2999 / 0.2756 / 0.3197 / 0.3158 / 0.3381 |
| `T_detached_cons` | 167,897 | **0.8227 $\pm$ 0.0115** | 0.8191 / 0.8406 / 0.8121 / 0.8145 / 0.8270 | 0.4012 $\pm$ 0.0267 | **0.3051 $\pm$ 0.0217** | 0.3216 / 0.2936 / 0.2847 / 0.2910 / 0.3346 |
| `T_causal_fullctx` | 168,077 | 0.2722 $\pm$ 0.0846 | 0.3371 / 0.2816 / 0.2719 / 0.1313 / 0.3391 | 0.0043 $\pm$ 0.0064 | 0.2178 $\pm$ 0.0694 | 0.2268 / 0.2198 / 0.2025 / 0.1226 / 0.3173 |
| `T_local_perm` | 168,033 | 0.2366 $\pm$ 0.0388 | 0.2449 / 0.2379 / 0.2941 / 0.2164 / 0.1895 | 0.0023 $\pm$ 0.0021 | 0.2405 $\pm$ 0.0197 | 0.2641 / 0.2526 / 0.2452 / 0.2211 / 0.2192 |
| `T_causal_step` | 168,077 | 0.2084 $\pm$ 0.0141 | 0.2039 / 0.1930 / 0.2086 / 0.2051 / 0.2313 | 0.0004 $\pm$ 0.0009 | 0.2003 $\pm$ 0.0073 | 0.2003 / 0.1899 / 0.1979 / 0.2096 / 0.2040 |

#### Table 2: Pillar 3 Paired Contrasts (`T_ws_native` minus Control; $B = 2000$ Bootstrap, Holm–Bonferroni)

| Control Arm | ID $\Delta$ [95% CI] | ID Holm $p$ | ID Wins | OOD $\Delta$ [95% CI] | OOD Holm $p$ | OOD Wins |
|---|---|---:|---:|---|---:|---:|
| `T_causal_step` | +0.6042 [0.5949, 0.6133] | 0.0020 | 5/5 | +0.1095 [0.1013, 0.1172] | 0.0020 | 5/5 |
| `T_causal_fullctx` | +0.5404 [0.5298, 0.5506] | 0.0020 | 5/5 | +0.0920 [0.0838, 0.0997] | 0.0020 | 5/5 |
| `T_local_perm` | +0.5760 [0.5659, 0.5857] | 0.0020 | 5/5 | +0.0694 [0.0604, 0.0777] | 0.0020 | 5/5 |
| `T_detached_cons` | −0.0101 [−0.0173, −0.0035] | 0.9970 | 1/5 | +0.0047 [−0.0034, 0.0127] | 0.1319 | 3/5 |

#### Table 3: Pillar 3 Manipulation Checks (MC1–MC5) & Falsification Verdict

| Check | Result | Key Verified Statistics (Seeds 300–304) |
|---|---|---|
| **MC1 (Zero-bypass)** | **PASS** | `max_logit_std = 0.0`; action drop $0.5090$–$0.5461$ (5/5), consequence drop $0.4672$–$0.7102$ (5/5), all $\ge 0.40$ and at/below majority baseline. |
| **MC2 (Recurrence at $t=3$)** | **PASS** | Post-$t=3$ zeroing drop $0.4996$ [0.4871, 0.5122] (5/5, $p = 0.0005$); shuffling drop $0.5154$ [0.5019, 0.5284] (5/5, $p = 0.0005$). |
| **MC3 (Broadcast & Binding)** | **PASS** | MC3a (zero top-down) drop $0.3898$ [0.3794, 0.4012] (5/5); MC3b (mask $s_2$) drop $0.6011$ [0.5909, 0.6109] (5/5). |
| **MC4 (Counterfactuals)** | **FAIL** | 717–767 pairs/seed. **MC4a (gated):** memory swap donor match $0.2583$ [0.2449, 0.2726] vs. matched sham $0.0490$ [0.0424, 0.0561]; $\Delta = +0.2093$ [0.1953, 0.2243] (5/5 positive, $p = 0.0005$, **below preregistered $\ge 0.30$ gate**). **MC4b (descriptive):** top-down swap donor match $0.2144$ [0.2013, 0.2275]; shift from $A$ $0.5717$ [0.5558, 0.5859] vs. sham $0.1288$ ($\Delta = +0.4430$ [0.4269, 0.4591], 5/5). **Descriptive `T_causal_fullctx`:** 1-pos swap $0.1245$ [0.1147, 0.1345]; full-prefix swap $0.2255$ [0.2120, 0.2387]. |
| **MC5 (Control Separation)** | **FAIL** | Passed 3/4 controls on both ID and OOD (Holm $p = 0.0020$, 5/5 vs. `T_causal_step`, `T_causal_fullctx`, `T_local_perm`), but failed vs. `T_detached_cons`. |
| **Preregistered Verdict** | **H3-B Falsified** | Under `docs/V3_TRANSFORMER_BRIDGE_PREREG.md` §1 (line 24), failing MC4 falsifies **H3-B in this regime**. Reported verbatim alongside the real ID/OOD gains over `T_causal_fullctx`, without claiming a double dissociation. |

---

## 5. Mandatory Methodological Disclosures & Scope Corrections

The following disclosures—incorporating independent read-only review—must appear verbatim or equivalently in the manuscript's Methods and Limitations sections:

1. **H3-B Falsification Reported Without Softening:** The frozen preregistration (`docs/V3_TRANSFORMER_BRIDGE_PREREG.md`, line 24) states that failing MC1, MC2, MC3, or MC4 falsifies H3-B for this regime. Because `T_ws_native` missed the MC4a gate ($\Delta = +0.2093$ vs. $\ge 0.30$), **H3-B is reported as falsified in this regime** alongside the substantial, 5/5-seed ID (+0.5404) and OOD (+0.0920) gains over `T_causal_fullctx`. No double-dissociation claim is made.
2. **Scope Correction on `T_detached_cons`:** In `scripts/run_v3_transformer_bridge.py` (lines 407–410) and `docs/V3_TRANSFORMER_BRIDGE_PREREG.md` (line 67), setting `zero_cons_coupling=True` zeros **only** the forward consequence-to-action coupling vector `e_c` before `act_head`, while **preserving** auxiliary consequence-loss gradients into workspace memory `w`. Accordingly, the null contrast between `T_ws_native` and `T_detached_cons` tests *only* the added forward coupling vector `e_c`, not whether consequence-loss gradients contribute to workspace representations.
3. **Reproducibility Discrepancy in Pillar 3 Feedforward Width (`d_ff`) & Local-Routing Calibration:**
   - `docs/V3_TRANSFORMER_BRIDGE_PREREG.md` (lines 64–65) lists `d_ff = 264` for `T_causal_step` and `T_causal_fullctx`, whereas `build_model` in `scripts/run_v3_transformer_bridge.py` (line 612) instantiated `d_ff = 284` to match total parameters at 168,077 (+0.11% vs. `T_ws_native`'s 167,897).
   - Similarly, line 66 of the preregistration lists `d_ff = 232` and `d_loc = 40` for `T_local_perm`, whereas `build_model` (line 614) instantiated `d_ff = 316, d_loc = 64` (168,033 parameters, +0.08% vs. `T_ws_native`).
   - **Disclosure policy:** The frozen preregistration (`ae73da020a11c29ceda680f07c7fb0b5aec29bf35eed3e2d3e3707c8e3984a6d`) is **not** retroactively edited. Both the preregistered specification and the exact executed script (`5b0e9240d51ef0ca60381db1e5ee84e47319eec3a6059541dd86b96daed8152d`) and summary (`4f99f7dfd342dc7cd17423636591ce7e122ce252445ce37669972919b71d4674`) hashes are disclosed transparently. Notably, both adjustments gave the control arms slightly *more* width/capacity while keeping parameter parity within 0.11%.
4. **C8 Option A Descriptive-Only Status & Smoke Overlap:** Because C8 Option A failed its recurrence engagement manipulation check ($r_{S2} < \rho_{\min 12}$ on 0/5 seeds), the $+0.05405$ `S2 > C8_matched` difference is descriptive only and neither rules out placement nor resolves H6. The 10-chunk overlap between the earlier smoke test and the 100-chunk held-out set is disclosed without altering the frozen confirmatory run.
5. **Confounded OOD Shift in Pillar 3:** In `v3_transformer_bridge`, the OOD evaluation simultaneously changed episode horizon ($T = 6 \to T = 10$) and initial specialist pairs (familiar $\to$ 10 unseen pairs), conflating length extrapolation with compositional pair novelty. Separating these two factors requires a 2×2 design (Section 6, Exp B).

### 5.1 Summary of What the Paper *Can* vs. *Cannot* Claim

| What the Paper **CAN** Claim (Data-Supported) | What the Paper **CANNOT** Claim (Unsupported / Out of Scope) |
|---|---|
| Post-hoc recurrent workspace adapters bolted onto a frozen feedforward LLM (`google/gemma-4-E4B`) under passive LM loss consistently failed to engage recurrent workspace dynamics across v1.0–v1.2 and C8. | That LLMs or Transformer-based architectures can *never* possess consciousness or functional global-workspace dynamics. |
| At ~168k matched parameters on `LG-DMHCC`, a workspace-native recurrent Transformer (`T_ws_native`) decisively outperforms step-local, full-context KV, and local-permutation Transformers on both ID (+0.5404 to +0.6042) and OOD (+0.0694 to +0.1095) across 5/5 seeds (Holm $p = 0.0020$) while passing zero-bypass, recurrence, and top-down necessity checks (MC1–MC3). | That `T_ws_native` satisfies full single-register counterfactual sufficiency (H3-B was falsified because MC4a was +0.2093 vs. the $\ge 0.30$ gate). |
| Causal state in `W_native` and `T_ws_native` is distributed across recurrent memory and top-down broadcast pathways, yielding partial independent memory swaps and strong top-down shifts. | That `T_detached_cons` rules out consequence-loss gradients into memory (it only zeros the forward `e_c` vector before `act_head`). |
| Functional global-workspace indicators are absent in the tested default regimes and remain conditionally contingent on architectural and training regimes (Scenarios X, Y, Z). | Any claim—affirmative or negative—about phenomenal consciousness, qualia, or felt subjective experience. |

---

## 6. Follow-Up `v3.1` Confirmatory Results (Seeds 400–404)

Confirmatory run of `docs/V3_1_FOLLOWUP_PREREG.md` with `scripts/run_v3_1_followup.py` on Apple MPS, completed 2026-12-19 11:53 EET. Settings: 5 seeds (400–404), 1,800 training steps, 512 evaluation episodes per cell, 1,735.6 s wall time, exit 0. Source: `results/v3_1_followup/summary.json`. All arms are parameter-matched within +0.23%: `T_ws_native` 167,897; `T_ws_strict_bottleneck` 167,933 (+0.021%); `T_causal_fullctx_cot` 168,021 (+0.074%); `T_causal_fullctx_deep` 168,269 (+0.222%). Contrasts are paired `T_ws_native` minus control, with B = 2,000 bootstrap 95% CIs and Holm adjustment.

> Subjective experience: undetermined; current experiments test functional indicators only.

### 6.1 Exp B — 2×2 Generalization Matrix: Horizon × Pair Novelty (Joint Accuracy, Mean ± SD)

| Arm | $T=6$, Familiar (ID) | $T=6$, Unseen Pairs | $T=10$, Familiar Pairs | $T=10$, Unseen Pairs (Joint OOD) |
|---|---:|---:|---:|---:|
| `T_ws_native` | 0.8158 ± 0.0154 | 0.3209 ± 0.0153 | 0.7309 ± 0.0234 | 0.3099 ± 0.0125 |
| `T_ws_strict_bottleneck` | 0.8218 ± 0.0133 | 0.3451 ± 0.0505 | 0.7828 ± 0.0208 | 0.3296 ± 0.0455 |
| `T_causal_fullctx_cot` | 0.5278 ± 0.1908 | 0.5110 ± 0.1878 | 0.4417 ± 0.1371 | 0.4254 ± 0.1231 |
| `T_causal_fullctx_deep` | 0.3670 ± 0.0416 | 0.2871 ± 0.0543 | 0.3294 ± 0.0224 | 0.2699 ± 0.0485 |

Full-episode success rates for $T=6$ familiar and $T=10$ familiar were: `T_ws_strict_bottleneck` 0.4121 and 0.1508; `T_ws_native` 0.3824 and 0.0789; `T_causal_fullctx_cot` 0.1402 and 0.0070; `T_causal_fullctx_deep` 0.0059 and 0.0000.

**Interpretation.** Both workspace arms extrapolate to the longer horizon with modest loss. `T_ws_native` goes from 0.8158 to 0.7309, and `T_ws_strict_bottleneck` from 0.8218 to 0.7828. On unseen specialist pairs, both collapse to about 0.32–0.35. The Pillar 3 ID → OOD drop is therefore attributable mainly to compositional pair novelty, not to horizon length.

### 6.2 Paired Contrasts (`T_ws_native` − Control; Δ [95% CI], Holm $p$, Seeds Favoring `T_ws_native`)

| Cell | vs. `T_causal_fullctx_deep` | vs. `T_causal_fullctx_cot` | vs. `T_ws_strict_bottleneck` |
|---|---|---|---|
| $T=6$ familiar | +0.4488 [0.4384, 0.4593], $p$ = 0.0015, 5/5 | +0.2880 [0.2771, 0.2991], $p$ = 0.0015, 4/5 | −0.0060 [−0.0132, 0.0010], $p$ = 0.9535, 2/5 |
| $T=6$ unseen | +0.0338 [0.0233, 0.0443], $p$ = 0.0015, 3/5 | −0.1902 [−0.2018, −0.1772], $p$ = 1.000, 0/5 | −0.0242 [−0.0355, −0.0129], $p$ = 1.000, 3/5 |
| $T=10$ familiar | +0.4015 [0.3924, 0.4103], $p$ = 0.0015, 5/5 | +0.2892 [0.2803, 0.2981], $p$ = 0.0015, 5/5 | −0.0519 [−0.0593, −0.0444], $p$ = 1.000, 1/5 |
| $T=10$ unseen | +0.0399 [0.0322, 0.0482], $p$ = 0.0015, 4/5 | −0.1156 [−0.1243, −0.1064], $p$ = 1.000, 0/5 | −0.0197 [−0.0284, −0.0110], $p$ = 1.000, 2/5 |

### 6.3 Manipulation Checks (MC1–MC4) on Both Workspace Arms

| Check | `T_ws_native` | `T_ws_strict_bottleneck` |
|---|---|---|
| MC1 (zero-bypass) | PASS (max_std = 0.0, 5/5) | PASS (max_std = 0.0, 5/5) |
| MC2 (recurrence, $t = 3$) | PASS (zero drop 0.4882 [0.4756, 0.5007]; shuffle 0.5404 [0.5262, 0.5543]; 5/5) | PASS (zero drop 0.5237 [0.5105, 0.5357]; shuffle 0.5424 [0.5288, 0.5560]; 5/5) |
| MC3a (zero top-down) | PASS (drop 0.4158 [0.4059, 0.4263], 5/5) | **FAIL** (drop 0.0009 [−0.0018, 0.0037], 2/5) |
| MC3b (mask S2) | PASS (drop 0.6220 [0.6121, 0.6316], 5/5) | PASS (drop 0.5731 [0.5627, 0.5829], 5/5) |
| MC3 overall | PASS | **FAIL** (because of MC3a) |
| MC4a (memory swap vs. sham, gate $\ge 0.30$) | **FAIL** (mem 0.2419 [0.2282, 0.2559] vs. sham 0.0571 [0.0502, 0.0645]; Δ = +0.1848 [0.1705, 0.1999]) | PASS (mem 0.4797 [0.4642, 0.4954] vs. sham 0.0314 [0.0261, 0.0371]; Δ = +0.4483 [0.4322, 0.4657]; 5/5; per-seed 0.5013 / 0.4925 / 0.4839 / 0.4463 / 0.4746) |
| MC4b / joint $(w + b^{\text{td}})$ (descriptive) | td_shift Δ +0.5156 [0.4980, 0.5327]; joint 0.4993 [0.4832, 0.5158] | td_shift Δ +0.0643 [0.0562, 0.0726]; joint 0.4956 [0.4800, 0.5120] |

### 6.4 Descriptive Causal Localization on the Standard Causal Arms
- `T_causal_fullctx_deep`: swapping a 1-position boundary gave 0.1393 [0.1276, 0.1503], against 0.2822 [0.2674, 0.2971] for swapping the full prefix.
- `T_causal_fullctx_cot`: swapping only the 4-token CoT gave 0.5224 [0.5070, 0.5380]. This is about the same as swapping the full prefix (0.5284 [0.5134, 0.5436]) and more than 4× the 1-position residual swap (0.1229 [0.1128, 0.1339]).

### 6.5 Preregistered Verdicts and Scope Caveats
1. **Exp A1 (`T_causal_fullctx_deep`, 6 layers).** H-A1-Null holds on the familiar-pair cells only. Doubling depth from 3 to 6 layers at matched scale does not close the gap: `T_ws_native` leads by +0.4488 on $T=6$ familiar and +0.4015 on $T=10$ familiar, 5/5 seeds, Holm $p$ = 0.0015. **Scope caveat:** the 5/5 seed criterion was met in the familiar-pair cells only. It was not met in $T=6$ unseen (3/5) or $T=10$ unseen (4/5), so the full preregistered ID/OOD gate was **not** cleared. We report Exp A1 as passing on familiar cells, not as a full-gate pass.
2. **Exp A2 (`T_causal_fullctx_cot`, Scenario Z).** The results give partial support with a compositional dissociation. Training variance is high: four seeds reached 0.42–0.49, and one seed (403) reached 0.8652 ID and 0.8402 on $T=6$ unseen. Autoregressive CoT exact accuracy falls from 0.7895 to 0.6511 at $T = 10$. CoT trails `T_ws_native` on familiar pairs ($T=10$ 5/5, $T=6$ 4/5) but beats it on 5/5 seeds in both unseen-pair cells: +0.1902 on $T=6$ unseen and +0.1156 on $T=10$ unseen. Swapping only the 4 CoT tokens transfers donor state causally (0.5224). **Scope caveat:** this unseen-pair advantage is an effect of the **full trained package**, not of an isolated inference-time scratchpad. The package is autoregressive predicted-state evaluation, with teacher forcing disabled at evaluation, combined with teacher-forced state-field exposure and an auxiliary state-supervision loss during training. `T_ws_native` received neither the state targets nor the teacher-forced exposure.
3. **Exp B (2×2).** Horizon and pair novelty are separated. Pair novelty, not horizon length, drives the OOD drop (§6.1).
4. **Exp C (`T_ws_strict_bottleneck`).** H-C-Tradeoff is confirmed for the tested design. Constraining $b^{\text{td}}$ and applying dropout to it during training restores single-register counterfactual sufficiency: MC4a PASSES at +0.4483 [0.4322, 0.4657] over sham on 5/5 seeds, and $T=10$ familiar improves by 0.0519 over `T_ws_native`. The cost is that top-down broadcast becomes unnecessary (MC3a FAIL, 0.0009). `T_ws_native` shows the opposite pattern: MC3a PASS at 0.4158 and MC4a FAIL at +0.1848. **Scope caveat:** this dissociation is an empirical trade-off for this tested design ($d_b = 16$, bounded FiLM, $p_{\text{td-drop}} = 0.25$). It is **not** a fundamental architectural constraint.

### 6.6 Requirement for Any Future Matched Comparison
Any future comparison between the scratchpad and the workspace must match the following across arms:
- state targets (the same state supervision);
- teacher-forced exposure;
- compute budget.

It must also report predicted-state evaluation separately from any oracle replay. Only such a comparison can test whether the scratchpad itself explains the unseen-pair gain.

---

## 6A. Matched State-Supervision & Compute Study `v3.2` (Seeds 500–504)

**Design.** Prereg `docs/V3_2_MATCHED_SUPERVISION_PREREG.md` (SHA-256 `879cc6ede993fcedc202fef588962c8ad69e3bd3dd4fb749428e3bb2b0637b57`); executed script `scripts/run_v3_2_matched_supervision.py` (`210d839bad031b41293e364db7a1d36aba74190e625ffe3639c59ba25464025a`); results `results/v3_2_matched_supervision/summary.json` (`51c086c77311067de01db2407fb92f479853da60ed46d38a2d98f232e81c0ca2`). Anchored to `HEAD` `15f7f900`; fresh seeds 500–504; 1,800 steps, batch 128, lr 3e-3; 512 evaluation episodes per cell; MPS wall time 1,592.6 s. All four arms receive the **same** 4-field state targets (auxiliary state loss weight 1.0), meeting the §6.6 requirement on state targets. Teacher-forced exposure is varied explicitly (`ws_tf` vs `ws_notf`). Compute is instrumented but **not** matched (§6A.7).

#### Table 6A.1: Parameters and Compute

| Arm | Params | Δ vs CoT | Single-pass MACs (T=6) | FLOPs vs CoT | MPS train s/seed |
|---|---:|---:|---:|---:|---:|
| `T_ws_sup_tf` | 167,844 | −0.105% | 15,124,768 | 0.397× | 57.9 |
| `T_ws_sup_notf` | 167,796 | −0.134% | 16,273,696 | 0.427× | 57.7 |
| `T_causal_cot_matched` | 168,021 | 0.000% | 38,090,560 | 1.000× | 117.8 |
| `T_causal_sup_noscrat` | 167,948 | −0.043% | 29,892,224 | 0.785× | 76.2 |

#### Table 6A.2: Primary Predicted-State Accuracy (teacher forcing disabled at evaluation; mean ± SD)

| Arm | T6_fam | T6_unseen | T10_fam | T10_unseen |
|---|---|---|---|---|
| `T_ws_sup_tf` | 1.0000 ± 0.0000 | 0.6277 ± 0.0808 | 1.0000 ± 0.0000 | 0.6223 ± 0.0917 |
| `T_ws_sup_notf` | 0.9998 ± 0.0003 | 0.3905 ± 0.0811 | 0.9838 ± 0.0122 | 0.3804 ± 0.0867 |
| `T_causal_cot_matched` | 0.6423 ± 0.3093 | 0.6402 ± 0.2994 | 0.5118 ± 0.2064 | 0.5092 ± 0.2084 |
| `T_causal_sup_noscrat` | 0.4733 ± 0.2132 | 0.2648 ± 0.0427 | 0.4056 ± 0.1611 | 0.2559 ± 0.0299 |

Full-episode success (T6_fam / T6_unseen / T10_fam / T10_unseen): `ws_tf` 1.0000 / 0.4566 / 1.0000 / 0.4500; `ws_notf` 0.9988 / 0.1078 / 0.9070 / 0.0781; `cot_matched` 0.3703 / 0.3676 / 0.0180 / 0.0223; `noscrat` 0.1129 / 0.0035 / 0.0152 / 0.0000. 4-field state exact accuracy: `ws_tf` 1.0000 / 0.4528 / 1.0000 / 0.4497; `ws_notf` 0.9938 / 0.0702 / 0.9024 / 0.0697; `cot_matched` 0.8313 / 0.7934 / 0.6968 / 0.6690; `noscrat` 0.6638 / 0.2028 / 0.5346 / 0.1394. CoT outcomes are bimodal across seeds (high SD); this is reported, not filtered.

#### Table 6A.3: Diagnostic Only — Oracle State Replay vs Predicted State (paired, same 512 episodes/cell)

Oracle replay substitutes true state tokens. It is **not** a primary outcome; every verdict below uses predicted-state evaluation only.

| Cell | `ws_tf` pred → oracle, gap [95% CI] (seeds) | `cot_matched` pred → oracle, gap [95% CI] (seeds) |
|---|---|---|
| T6_fam | 1.0000 → 1.0000, +0.0000 [0.0000, 0.0000] (0/5) | 0.6423 → 0.6476, +0.0052 [0.0013, 0.0095] (3/5) |
| T6_unseen | 0.6277 → 0.9996, +0.3720 [0.3584, 0.3858] (5/5) | 0.6402 → 0.6558, +0.0156 [0.0105, 0.0210] (4/5) |
| T10_fam | 1.0000 → 1.0000, +0.0000 [0.0000, 0.0000] (0/5) | 0.5118 → 0.5306, +0.0188 [0.0149, 0.0230] (5/5) |
| T10_unseen | 0.6223 → 1.0000, +0.3777 [0.3636, 0.3913] (5/5) | 0.5092 → 0.5375, +0.0283 [0.0235, 0.0331] (4/5) |

Descriptive reading: `ws_tf`'s unseen-pair deficit lies in state estimation, not in its executive/policy dynamics. CoT's ceiling is not explained by exposure bias (gaps ≤ 0.028).

#### Table 6A.4: Primary Contrasts (Δ [95% CI], B = 2,000 bootstrap, Holm-adjusted; seeds favoring first arm; PASS requires 5/5 seeds and Holm p < 0.05)

| Cell | cot − noscrat | ws_tf − cot | ws_notf − cot | ws_tf − ws_notf |
|---|---|---|---|---|
| T6_fam | +0.1691 [0.1585, 0.1795], Holm p = 0.0020, 3/5 | +0.3577 [0.3508, 0.3649], Holm p = 0.0020, 4/5 | +0.3574 [0.3505, 0.3648], Holm p = 0.0020, 4/5 | +0.0002 [0.0000, 0.0005], Holm p = 0.0450, 2/5 |
| T6_unseen | +0.3754 [0.3648, 0.3868], Holm p = 0.0020, 5/5 (PASS) | -0.0125 [-0.0286, 0.0033], Holm p = 1.0000, 3/5 | -0.2497 [-0.2633, -0.2365], Holm p = 1.0000, 2/5 | +0.2372 [0.2189, 0.2558], Holm p = 0.0020, 5/5 (PASS) |
| T10_fam | +0.1061 [0.0979, 0.1146], Holm p = 0.0020, 3/5 | +0.4882 [0.4822, 0.4939], Holm p = 0.0020, 5/5 (PASS) | +0.4720 [0.4659, 0.4780], Holm p = 0.0020, 5/5 (PASS) | +0.0162 [0.0141, 0.0184], Holm p = 0.0020, 5/5 (PASS) |
| T10_unseen | +0.2534 [0.2449, 0.2619], Holm p = 0.0020, 5/5 (PASS) | +0.1131 [0.0982, 0.1278], Holm p = 0.0020, 3/5 | -0.1289 [-0.1415, -0.1163], Holm p = 1.0000, 2/5 | +0.2419 [0.2241, 0.2587], Holm p = 0.0020, 5/5 (PASS) |

Secondary contrasts (raw p = 0.0005, 5/5 seeds each), `ws_tf − noscrat` / `ws_notf − noscrat`: T6_fam +0.5267 / +0.5265; T6_unseen +0.3629 / +0.1257; T10_fam +0.5944 / +0.5782; T10_unseen +0.3664 / +0.1245.

#### Table 6A.5: Workspace Manipulation Checks

| Check | `T_ws_sup_tf` | `T_ws_sup_notf` |
|---|---|---|
| MC1 zero-bypass | PASS (max_std 0.0, 5/5) | PASS (max_std 0.0, 5/5) |
| MC2 recurrence t=3 | PASS (zero 0.7387, shuf 0.7250, 5/5) | PASS (zero 0.7359, shuf 0.7259, 5/5) |
| MC3a zero top-down | PASS (0.2209 [0.2109, 0.2313], 5/5) | PASS (0.0765 [0.0711, 0.0820], 5/5) |
| MC3b mask S2 | PASS (0.7068 [0.6986, 0.7153], 5/5) | PASS (0.7339 [0.7254, 0.7422], 5/5) |
| MC4a mem swap vs sham | PASS (0.8144 vs 0.0032; Δ +0.8112 [0.7985, 0.8239], 5/5) | PASS (0.5601 vs 0.0005; Δ +0.5595 [0.5440, 0.5766], 5/5) |
| MC4b / joint (descriptive) | td_shift Δ +0.1445; joint 1.0000 | td_shift Δ +0.0514; joint 0.5928 [0.5773, 0.6096] |

Causal localization (descriptive): `cot_matched` CoT-only swap 0.6401 [0.6258, 0.6542] vs full-prefix 0.6698 vs 1-position residual 0.0902; `noscrat` 1-position 0.0945 vs full-prefix 0.3506.

### 6A.6 Preregistered Verdicts
1. **H-Scratchpad — supported on the unseen-pair cells.** With state supervision matched inside the causal Transformer, externalizing the fields as discrete CoT tokens adds +0.3754 [0.3648, 0.3868] (T6_unseen) and +0.2534 [0.2449, 0.2619] (T10_unseen), 5/5 seeds, Holm p = 0.0020. On familiar cells the gain (+0.1691, +0.1061) passes Holm but holds on only 3/5 seeds, so it does not meet the 5/5 criterion there.
2. **H-Supervision-Equalizes — supported for `ws_tf` (state targets + teacher-forced exposure); falsified for `ws_notf` (state targets only).** `ws_tf` is statistically indistinguishable from CoT on T6_unseen (−0.0125 [−0.0286, 0.0033], Holm p = 1.000, 3/5) and exceeds it on T10_unseen (+0.1131 [0.0982, 0.1278], Holm p = 0.0020, but only 3/5 seeds, so not a 5/5 pass). `ws_notf` trails CoT on both unseen cells. `ws_tf − ws_notf` is positive on 5/5 seeds in both unseen cells, isolating teacher-forced exposure as the component that closes the v3.1 deficit. Paper wording: "matched", not "superior", on unseen pairs.
3. **H-Workspace-Horizon — supported on T10_fam** (`ws_tf` and `ws_notf` vs CoT, 5/5, Holm p = 0.0020) and vs `noscrat` on both familiar cells (5/5). Vs CoT on T6_fam it holds on 4/5 seeds (CoT seed 501 ties at 1.0000), so it is not a 5/5 pass there.
4. **Manipulation checks.** Both workspace arms pass MC1, MC2, MC3a/b and MC4a at the same time (5/5). The v3.1 MC3a-vs-MC4a dissociation (§6.5 item 4) was therefore design-specific, as that caveat stated.

### 6A.7 Scope Caveats and Boundaries
- **Compute not matched.** State targets are matched; FLOPs are not: `ws_tf` 0.397×, `ws_notf` 0.427×, `noscrat` 0.785× of CoT. The imbalance favors the causal arms, so workspace results are not explained by extra compute, but no strictly FLOPs-matched control has been run.
- **Teacher-forced exposure vs autonomous rollout.** `ws_tf` sees ground-truth state fields during training; all primary results are autonomous predicted-state rollouts. Oracle replay (Table 6A.3) is diagnostic only.
- **Seed instability.** CoT outcomes are bimodal (SD up to 0.31); five seeds limit how precisely CoT contrasts can be interpreted.
- **Synthetic task scope.** All results come from the synthetic many-specialist environment at ~168k parameters; nothing here transfers to pretrained LLMs without a further test.
- **Functional indicators only.** Subjective experience: undetermined; current experiments test functional indicators only.

---

## 7. Artifact & Checksum Provenance

| Artifact | SHA-256 |
|---|---|
| `results/many_specialist_pilot/splits_frozen.json` (protected) | `c045e373423e5ee674dbc56c7467e2615bc1306cbffbb5beebf4d504db05d77e` |
| `docs/C8_OPTION_A_H12_PREREG_FROZEN.md` (protected) | `395137e0db3155d5773faefe74562a4eac2073856db6aeaee68a4caf6f5b8ea1` |
| `docs/COMPREHENSIVE_3PILLAR_STUDY_PREREG.md` | `9f998805a1a710098a5e14f8b214c2d5fe073175dd296540a713354bf98a2a8b` |
| `results/comprehensive_study/pillar1_ledger.json` | `87d71f153f800921f577568466deef876584ec6048220dc36e2cc02f2be1b42a` |
| `results/c8_option_a_h12/summary.json` | `b43c20ee73b8374fc39d4dd80e15d0e6bbb5638a6b45b2e1062aa61a4706098b` |
| `scripts/run_v2_1_workspace_native.py` | `5c572733368cbe9884c854d06781228a169cd5ff3a07345c36ce2a2a3100ae0e` |
| `results/v2_1_workspace_native/summary.json` | `8d634e71a0ed8746999ba93b11d7205c15be89979c84d132957f917c0c75a784` |
| `docs/V3_TRANSFORMER_BRIDGE_PREREG.md` (frozen, unedited) | `ae73da020a11c29ceda680f07c7fb0b5aec29bf35eed3e2d3e3707c8e3984a6d` |
| `scripts/run_v3_transformer_bridge.py` (executed, unedited) | `5b0e9240d51ef0ca60381db1e5ee84e47319eec3a6059541dd86b96daed8152d` |
| `results/v3_transformer_bridge/summary.json` | `4f99f7dfd342dc7cd17423636591ce7e122ce252445ce37669972919b71d4674` |
| `docs/V3_1_FOLLOWUP_PREREG.md` (frozen, unedited) | `d8a8d30fead556115e98886577a5f4f759afbd321e964ce2e2a6a994b02a63eb` |
| `scripts/run_v3_1_followup.py` (executed, unedited) | `937782a8e11f410a513054a50ac507b9f40583f432544ba9be1e2f5abffce002` |
| `results/v3_1_followup/summary.json` | `6c8cfc03d683b65d70c151ac7142acba4c2c049ccbed49c00dc384e4cb38e3aa` |
| `results/v3_1_followup/smoke_summary.json` | `785d6cbf5141cd067cf762bbfcf716857712e5c74e3aab2f60ac3e473b14ff8a` |
| `docs/V3_2_MATCHED_SUPERVISION_PREREG.md` | `879cc6ede993fcedc202fef588962c8ad69e3bd3dd4fb749428e3bb2b0637b57` |
| `scripts/run_v3_2_matched_supervision.py` | `210d839bad031b41293e364db7a1d36aba74190e625ffe3639c59ba25464025a` |
| `results/v3_2_matched_supervision/summary.json` | `51c086c77311067de01db2407fb92f479853da60ed46d38a2d98f232e81c0ca2` |
| `results/v3_2_matched_supervision/smoke_summary.json` | `3998b9915583e2183f54a635c8bfcc8a07fecb28cb278af29ada60b37ede1c3a` |
