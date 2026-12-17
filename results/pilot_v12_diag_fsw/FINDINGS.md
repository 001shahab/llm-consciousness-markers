# F_sw diagnostic findings (v12-draft @ a2c39d5 + untracked scripts/diag_fsw_v12.py), 2026-12-17 13:41-13:51 EET
Controls (EXPECTATIONS.md, written 13:42:38 EET before any run): all C1-C6 as expected (controls.json).
P1 re-evaluation reproduced every P1 F_sw value exactly (p1_diag.json). P1 results/checkpoints unchanged (sha256 check).
Finding: switching is lost at (a) the workspace input. u = inp(top-k candidate mix of rms(h14)):
  rms(h14) across C-text positions: constant component = 59% of variance (cos to mean 0.77).
  trained u: constant component = 94.6-98.9% of variance (cos to mean 0.976-0.995); |u| median 5.8-9.8 vs theta 0.30;
  per-unit residual sd 1.0-1.5; only 13-49% of units ever change sign of (u - theta); |u - theta| < 0.5 in <= 1.4% of entries.
  Test-time removal of carry (C11 switch) or of A (C10 path, w = tanh(u - theta)) leaves F_sw <= 0.044 -> not the latch.
  w saturated (|w| > 0.95 in >= 99.4%), |w| < 0.05 in <= 7e-5 -> sign() readout is not near zero (not (b)); real-valued
  cos(w(x), w(x')) mean 0.97-0.997, so the continuous state barely differs either.
  Within-sequence sign changes: mean 0.2-1.1% of units per step (consequence of (a)).
  Untrained S1' (seed 90): u tiny (|u| median 0.12) vs recurrent hold a*lam = 1.76 -> F_sw 0 by the frozen latch.
  ignition params unmoved from init in all runs (a ~ 1.97-2.01, theta ~ 0.30, lam ~ 0.88). No trend with f.



## Offset attribution (read-only, 2026-12-17 14:01-14:02 EET)

Script: untracked scripts/diag_offset_v12.py. Output: results/pilot_v12_diag_fsw/offset_attribution.json. Log: run4_offset.log.
Calibration C-text only. Fit = wikitext_val_200x128.npy[100:150], eval = [150:200], positions 1..127.

### Where normalisation sits (build_v12.py @ a2c39d5)
- SystemV12 hook, l.446-452: the workspace reads the hidden state entering layer L_r+1 (the layer-14 output) via b.compute(hs).
- _compute_ws l.305-306: x = x.float(); xn = rms(x). rms (build.py l.22-23) = x * rsqrt(mean(x^2) + 1e-6), per position.
- l.309: C = cand(xn), cand bias=False (l.190). l.310-313: saliency, top-k selection, softmax. l.314: u = inp(mixture), inp has a bias (l.192).
- l.345: pre = z @ A.T + ut - theta. u is the pre-threshold input.
- Broadcast normalisation (broadcast_add, l.86-100) acts only on the write AFTER w is computed (l.353+), so it does not enter u.
- u is affine in m, the candidate mixture, but not in rms(h14), because of top-k and softmax. So the decomposition uses h := m.

### Decomposition on the eval set: u = W(m - mu) + W mu + b
| run | \|\|W mu\|\| | \|\|b\|\| | \|\|W mu + b\|\| | mean \|\|W(m-mu)\|\| | cos(W mu, b) | 2<W mu, b> | median spread ratio |
|---|---|---|---|---|---|---|---|
| f0 s90 | 191.1 | 1.61 | 191.3 | 21.0 | 0.100 | 61.6 | 0.147 |
| f0 s91 | 164.6 | 1.67 | 165.0 | 27.8 | 0.189 | 103.7 | 0.223 |
| f.0703 s90 | 259.0 | 1.64 | 259.4 | 24.6 | 0.211 | 178.8 | 0.111 |
| f.0703 s91 | 156.3 | 1.64 | 156.5 | 29.0 | 0.102 | 52.4 | 0.231 |
| f.1054 s90 | 214.6 | 1.62 | 214.8 | 27.4 | 0.100 | 69.5 | 0.143 |
| f.1054 s91 | 208.2 | 1.63 | 208.3 | 39.4 | 0.066 | 44.9 | 0.188 |
| f.1406 s90 | 200.5 | 1.61 | 200.7 | 30.9 | 0.135 | 87.3 | 0.171 |
| f.1406 s91 | 177.7 | 1.64 | 177.8 | 34.2 | 0.091 | 53.0 | 0.199 |
| untrained s90 | 2.53 | 1.59 | 2.96 | 2.91 | -0.018 | -0.14 | 0.427 |

- The spread ratio is, per unit, std(W(m-mu)) / |W mu + b - theta|. Only 0-3.3% of units reach 1 in the trained runs; 9.4% do in the untrained run.
- The across-position variance share of u carried by W(m-mu) is 1.0 in every run, by construction: the other terms are constant.
- Constant energy share on the eval set, trained runs: u 0.946-0.988, m 0.932-0.984, rms(h14) 0.594.
  Untrained: u 0.504, m 0.452, rms(h14) 0.594.
- So the offset is the projected mean W mu, not the bias b. The mean is already in the mixture m: the candidate stage raises the constant share from about 0.59 to 0.93-0.98 during training.

### What-if, test time only. A model trained without the intervention; suggestive only, not pass/fail.
F_sw on the eval set (basin_switch unchanged), with the trained theta:
| run | as trained | u -> W(m-mu) + b | u -> W(m-mu) |
|---|---|---|---|
| f0 s90 | 0.0063 | 0.9877 | 0.9876 |
| f0 s91 | 0.0063 | 0.9828 | 0.9835 |
| f.0703 s90 | 0.0000 | 0.9885 | 0.9885 |
| f.0703 s91 | 0.0217 | 0.9833 | 0.9844 |
| f.1054 s90 | 0.0000 | 0.9893 | 0.9888 |
| f.1054 s91 | 0.0002 | 0.9858 | 0.9857 |
| f.1406 s90 | 0.0063 | 0.9882 | 0.9877 |
| f.1406 s91 | 0.0000 | 0.9879 | 0.9883 |
| untrained s90 | 0.0000 | 0.0000 | 0.0000 |

- F_noise stays 0 in every case.
- Mean H_t rises from 0.001-0.016 to 0.32-0.40 in the trained runs.
- The share of |w| > 0.95 falls from about 0.995 to 0.77-0.82.
- The untrained run stays at 0, which fits the frozen-latch explanation.



## Document separation and frozen-checkpoint centring comparison (read-only, 2026-12-17 14:30-14:42 EET)

### A. Document separation (scripts/diag_docsep_v12.py, document_separation.json)
- data.py chunks() builds the file paragraph by paragraph. It keeps paragraphs of at least 200 characters that are not headings and
  pass the BLOCK filter, and cuts each into 127-token pieces. No document IDs are stored, but they can be recovered by rebuilding.
- The rebuild from the cached WikiText-103 parquet files is identical to both data/wikitext_val_200x128.npy and the train file.
- Fit [100:150]: 43 paragraphs from articles 10-15. Evaluation [150:200]: 42 paragraphs from articles 16-18 and 20-23.
  The two halves share no paragraph and no article.
- Boundary: chunk 149 belongs to article 15 ("= Capel Lligwy =") and chunk 150 to article 16
  ("= 2011-12 Michigan Wolverines men's basketball team ="). Chunk 149 does not continue into chunk 150.
- n-gram overlap between the halves: 5-grams, 30 shared (Jaccard 0.0026), and 46% of chunks contain at least one.
  8-grams and 13-grams: none shared.
- Training stream (wikitext_train_6000x128.npy, 4,975 paragraphs): no identical paragraph text and no shared article title with
  either half. n-grams found in training: 8-grams 2.9% (fit) and 1.4% (eval); 13-grams 0.9% and 0.09%.

### B. Frozen-checkpoint centring (scripts/diag_centring_v12.py, centring_frozen.json)
- EXPECTATIONS_centring.md was written at 14:31:41 EET, before the run.
- mu was fitted on [100:150] as in offset_attribution. Evaluation was on [150:200]. Centring was applied as u = inp(m - mu) in the
  full-model forward pass. All figures below are on the same [150:200] items. The bootstrap used 10,000 resamples, seed 20261217.
  The gate margin is log(1.02) = 0.0198.

| checkpoint | F_sw off / on | F_noise off / on | dNLL off [CI] | dNLL on [CI] | gate off / on | C-OOD d off / on | rho28 | sat off / on |
|---|---|---|---|---|---|---|---|---|
| f0 s90 | 0.0063 / 0.9877 | 0 / 0 | 0.060 [0.028, 0.094] | 1.565 [1.380, 1.765] | F / F | 0.739 / 1.273 | 0.109 | 1.000 / 0.770 |
| f0 s91 | 0.0063 / 0.9828 | 0 / 0 | 0.053 [0.021, 0.086] | 2.205 [1.857, 2.573] | F / F | 0.722 / 1.496 | 0.109 | 0.998 / 0.803 |
| .0703 s90 | 0.0000 / 0.9885 | 0 / 0 | 0.135 [0.098, 0.174] | 2.483 [2.181, 2.804] | F / F | 0.813 / 2.230 | 0.125 | 0.998 / 0.796 |
| .0703 s91 | 0.0217 / 0.9833 | 0 / 0 | 0.124 [0.089, 0.162] | 2.290 [2.022, 2.572] | F / F | 0.807 / 1.752 | 0.124 | 0.994 / 0.794 |
| .1054 s90 | 0.0000 / 0.9893 | 0 / 0 | 0.438 [0.383, 0.496] | 4.394 [4.134, 4.663] | F / F | 1.326 / 4.537 | 0.182 | 0.999 / 0.785 |
| .1054 s91 | 0.0002 / 0.9858 | 0 / 0 | 0.442 [0.386, 0.501] | 5.693 [5.039, 6.375] | F / F | 1.480 / 3.878 | 0.183 | 0.995 / 0.820 |
| .1406 s90 | 0.0063 / 0.9882 | 0 / 0 | 0.879 [0.798, 0.965] | 6.268 [5.858, 6.722] | F / F | 1.885 / 5.716 | 0.238 | 0.997 / 0.797 |
| .1406 s91 | 0.0000 / 0.9879 | 0 / 0 | 0.960 [0.871, 1.052] | 6.165 [5.673, 6.681] | F / F | 2.203 / 5.210 | 0.239 | 0.996 / 0.796 |
| untrained s90 | 0.0000 / 0.0000 | 0 / 0 | 4.361 [4.194, 4.542] | 4.682 [4.513, 4.863] | F / F | 4.799 / 4.892 | 0.141 | 0.948 / 0.962 |

- Every gate failure has its CI entirely above the margin.
- The centring-off C-OOD deltas match the P1 record exactly.
- Against the expectations: E1, E2, E3 and E5 held.
  - With centring on, all 8 trained checkpoints pass engagement (F_sw 0.983-0.989).
  - None passes the capability gate: dNLL is 1.57-6.27, against 0.05-0.96 with centring off.
  - The untrained build stays at F_sw 0.
- This is a test-time intervention on models trained without centring. It is descriptive and selects no floor.
  The original P1 FAIL stays on record.

