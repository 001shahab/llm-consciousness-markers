# Phase 1 validation: M1, M2, M4 (and the first S0 baseline on Gemma 4 E4B)

Run date 2026-12-14 (Europe/Tallinn). All numbers come from the files in this folder and in
`results/phase1_s0_gemma4e4b/`. Scripts: `scripts/validate_toy.py`, `scripts/validate_pythia_m1.py`,
`scripts/s0_baseline_gemma.py`, `scripts/probe_hooks.py`. pytest: 16 passed.

## 1. M1, activation-PCI

### 1a. Hand-built recurrent networks (64 units, 10 seeds, pulse to 8 units, τ = 3)
| Network | mean PCI | range | mean p_sig | mean energy (z²) |
|---|---|---|---|---|
| complex (dense random coupling) | **0.788** | 0.706–0.885 | 0.123 | 5.06 |
| modular (8 disconnected blocks) | 0.320 | 0.000–0.676 | 0.019 | 2.92 |
| local (self-coupling only) | 0.156 | 0.123–0.196 | 0.038 | 5.36 |
| stereotyped (uniform all-to-all) | 0.104 | 0.090–0.118 | **0.249** | **12.36** |

* Sham (zero-amplitude pulse): PCI = 0, p_sig = 0.
* Amplitude sweep (pulse 0.5 to 8): complex 0.782–0.807, local 0.156–0.182, stereotyped 0.102–0.131. PCI does not
  rise with pulse amplitude.
* Not a norm or amount measure: the stereotyped network has the largest response energy and the most significant
  entries, yet the lowest PCI.
* Norm-matched surrogates of the complex responses (same Frobenius norm): original 0.788, rank-1 (stereotyped) 0.192,
  concentrated in 5% of sources (local) 0.416.
* Size/depth control for the normaliser: random Bernoulli(0.3) matrices with 32/128/512/2048 sources give
  1.046/1.037/1.013/1.007.
* **Verdict (toy):** passes (i) the sham null, (ii) the expected ordering and (iii) the norm controls.

### 1b. Pythia (CPU fp32, 40 benign items × 4 directions, perturb layer 1, K = 16, τ = 3, min p_sig = 0.01)
Mean PCI over items [95% bootstrap CI]:

| Model / variant | α = 0.5 | α = 1 | α = 2 | α = 4 |
|---|---|---|---|---|
| 70m trained | 0.000 | 0.000 | 0.079 [0.048, 0.114] | 0.338 [0.304, 0.372] |
| 70m step0 | 0.000 | 0.000 | 0.004 [0.000, 0.011] | 0.057 [0.033, 0.082] |
| 70m shuffled | 0.080 [0.041, 0.125] | 0.772 [0.685, 0.858] | 0.905 [0.889, 0.922] | 0.871 [0.859, 0.883] |
| 70m random init | 0.000 | 0.000 | 0.016 [0.004, 0.031] | 0.074 [0.054, 0.094] |
| 160m trained | 0.000 | 0.000 | 0.015 [0.005, 0.027] | 0.127 [0.098, 0.156] |
| 160m step0 | 0.000 | 0.000 | 0.004 [0.000, 0.011] | 0.055 [0.042, 0.068] |
| 160m shuffled | 0.000 | 0.167 [0.107, 0.230] | 0.706 [0.688, 0.723] | 0.724 [0.714, 0.733] |
| 160m random init | 0.000 | 0.000 | 0.016 [0.006, 0.029] | 0.085 [0.068, 0.103] |

* Sham: max p_sig = 0 in every variant.
* M1 is sensitive to network structure. At α = 4, trained > step0 ≈ random init in both sizes, and within-matrix shuffled
  weights give the highest PCI. Shuffling destroys learned structure but leaves dense, unstructured coupling, which is
  like the "complex" toy network. **So high PCI on its own does not mean learned or "conscious-like" structure.** This
  is why the hypotheses compare builds against matched controls (C1–C3), never against a fixed cutoff.
* **Norm concern (LMs):** across trials, PCI correlates with log response energy (r = 0.26–0.85 by variant) and with p_sig
  (r = 0.50–0.79). Part of this comes from the PCI := 0 floor. At τ = 3 the trained models' responses are sparse (most
  entries |z| < 3), so α ≤ 1 gives PCI = 0 for every item, and the depth-subset control was all zeros (uninformative).
* Exploratory τ check (pythia-160m, 10 items, α = 2, no floor): trained 0.326/0.194/0.240/0.493 at τ = 1/1.5/2/3
  (p_sig 0.048→0.006); step0 0.094/0.143/0.284/1.164 (p_sig 0.041→0.002; the 1.164 comes from very few significant entries);
  shuffled 0.73/0.74/0.72/0.67 (p_sig 0.26→0.03). The relative response at the last layer was larger for step0 (1.13)
  than for trained (0.38), yet step0's PCI was lower. That again points to structure rather than size.

### 1c. Gemma 4 E4B, S0 (bf16, MPS, 40 items × 4 directions, perturb layer 10 of 42, K = 16)
| α | PCI τ = 1.5 | PCI τ = 2 | PCI τ = 3 |
|---|---|---|---|
| 0.5 | 0.180 [0.151, 0.212] | 0.108 [0.085, 0.134] | 0.004 [0.000, 0.011] |
| 1 | 0.172 [0.145, 0.201] | 0.094 [0.076, 0.114] | 0.003 [0.000, 0.007] |
| 2 | 0.168 [0.142, 0.198] | 0.120 [0.099, 0.144] | 0.006 [0.001, 0.011] |
| 4 | 0.189 [0.161, 0.219] | 0.150 [0.128, 0.174] | 0.022 [0.013, 0.033] |

* Sham: p_sig = 0. Share of trials with PCI = 0: 0.2% (τ = 1.5), 21.4% (τ = 2), 94.7% (τ = 3).
* Trial-level r(PCI, log energy): 0.48 / 0.62 / 0.41 at τ = 1.5 / 2 / 3.
* The relative response at the last layer barely changes with α (0.49, 0.47, 0.51, 0.56 for α = 0.5–4). This suggests
  Gemma's normalisation saturates the pulse. M1 runtime was 199 s.
* **Calibration decision (to freeze before v1.0):** τ = 3 floors out in trained LMs. Proposal: primary τ = 1.5 (almost
  no floor), with τ = 2 and 3 as sensitivity analyses. H1 is tested at matched response energy (energy as a covariate in
  the mixed model, plus an energy-binned contrast). This decision uses S0 data only.

## 2. M2, ignition

### 2a. Hand-built units (40 trials per strength, 31 strengths)
| Unit | β_norm | ΔBIC (lin − logistic) | bimodality at threshold: BC / GMM ΔBIC | persistence at max |
|---|---|---|---|---|
| bistable (self-exciting, w = 2) | 3.46 | **89.3** | 0.488 / **30.3** | **1.07** |
| leaky linear | 0.006 | −1375.6 | 0.350 / −14.3 | 0.06 |

* Passes on nonlinearity, GMM bimodality and persistence. **The bimodality coefficient missed the bimodality of the
  bistable unit (0.488 < 5/9),** so the GMM ΔBIC becomes the primary bimodality metric and BC is secondary.

### 2b. Gemma 4 E4B, S0 (10 items × 8 concepts = 80 curves; inject at L14, read at L28, 4-token window)
| Readout | β_norm median [IQR] | share with ΔBIC > 10 | s0 median | GMM ΔBIC at s0 | BC at s0 | persistence | readout at s_max |
|---|---|---|---|---|---|---|---|
| concept direction | 3.03 [1.93, 4.26] | 0.90 | 0.55 | −5.98 | 0.447 | 0.177 | 0.1257 |
| orthogonalised to injected dir. | 3.04 [1.93, 4.24] | 0.90 | 0.55 | −5.97 | 0.447 | 0.177 | 0.1257 |
| random direction | 7.33 [3.92, 12.14] | 0.56 | 1.60 | −7.71 | 0.308 | −0.056 | 0.0028 |

* The unmodified base already gives a sigmoid-shaped, saturating dose-response (90% of curves favour the logistic).
  It shows **no bimodality at threshold and little persistence after the stimulus ends (0.18).** So for H2, the
  discriminating signatures are bimodality and persistence, not the sigmoid alone.
* The random-direction readout is tiny (0.0028 vs 0.126) but still produces large fitted β_norm values. **A
  minimum-amplitude gate is needed before fitting** (to be fixed at freeze).
* The orthogonalised readout matched the direct one, because the L14 and L28 concept directions were almost orthogonal.
  That control therefore added nothing in this configuration.

## 3. M4, meta-d′ (MLE) recovery on simulated 2AFC data (10 runs per cell)
| true d′ | confidence noise | n per stimulus | d′ | meta-d′ | M-ratio (SD) |
|---|---|---|---|---|---|
| 1 | 0 | 200 / 2000 | 0.969 / 0.997 | 0.982 / 1.035 | 1.027 (0.169) / 1.040 (0.071) |
| 1 | 0.5 | 200 / 2000 | 1.007 / 1.012 | 0.797 / 0.796 | 0.811 (0.196) / 0.789 (0.081) |
| 1 | 1.0 | 200 / 2000 | 1.007 / 1.012 | 0.582 / 0.512 | 0.598 (0.269) / 0.507 (0.064) |
| 2 | 0 | 200 / 2000 | 1.992 / 1.999 | 1.960 / 2.017 | 0.997 (0.180) / 1.010 (0.057) |
| 2 | 0.5 | 200 / 2000 | 2.033 / 2.023 | 1.561 / 1.577 | 0.772 (0.119) / 0.780 (0.035) |
| 2 | 1.0 | 200 / 2000 | 2.033 / 2.023 | 1.160 / 1.060 | 0.574 (0.107) / 0.524 (0.037) |

* Recovers M-ratio ≈ 1 for an ideal observer, and lower values as confidence noise grows. At 200 trials per stimulus the
  M-ratio SD is 0.11–0.27, which is larger than the SESOI of 0.10. **Phase 2 needs on the order of thousands of 2AFC
  trials per condition.**

## 4. M5
Scaffolding only (concept vectors, injection hook, detection parsing and scoring, unit-tested). No model trials yet.

## 5. Hook access (Gemma 4 E4B)
`results/phase1_hooks/gemma-4-E4B_hooks.json`: loaded as Gemma4ForConditionalGeneration (7.941 B params) in 22.8 s.
42 text layers at `model.language_model.layers`, d = 2560, layer outputs as plain tensors [1, T, 2560]. Sham: max abs
diff 0.0. Positions before the injection: 0.0 (causal). Injected change at (L, p) relative to the state norm: 1.000.
MPS memory 15.89 GB.
