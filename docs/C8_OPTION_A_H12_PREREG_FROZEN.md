# C8 Control — Option A (Prospective H12 Test, Fresh Seeds 10–14): Pre-Registration (FROZEN)

> Status: **FROZEN**
> Frozen at: **2026-12-18 23:58 EET (Europe/Tallinn, UTC+2)**
> Approved by: Shahab Anbarjafari (PI)
> Git HEAD at freeze: `55294906fdfdc372cfb4ba8ebe41f986a7345ba8`
> Scope: Prospective H12 test resolving the "pending C8 control" status of the frozen v1.0 H6 pass. Leaves `docs/C8_CONTROL_PREREG_DRAFT.md`, `docs/FREEZE_v1.0_PASSES.md`, `v1.0-passes-frozen`, and all frozen v1.0/v1.1/v1.2 files completely untouched. No C8 code has been written or executed prior to freezing this document.

**Subjective experience: undetermined; current experiments test functional indicators only.**
**Workspace-indicator markers: v1.0 passed 2 of 8 (H6 preliminary until the C8 control runs, H8 capability preservation), S5 passed 0 of 4 (MC1 failed), v1.2 has no marker passes; P1 and P1b are both recorded as failed pilots.**

## 1. Scientific Question & Frozen Baseline

In v1.0 (`docs/FREEZE_v1.0_PASSES.md`, tag `v1.0-passes-frozen`), H6 passed on WikiText-103 validation chunks `[0, 100)` (`Sfull = 0.420948` vs `C1 = 0.369502`, difference `+0.051446`, 95% bootstrap CI `[0.030077, 0.072533]`, seeds `{0, 1, 2}`), but was recorded as **preliminary until the C8 control runs** because the effect tracked the S2 recurrence module rather than the workspace or monitor, and no same-site feedforward adapter at layer 12 had been tested.

Option A executes the prospective **H12** test specified in `docs/PROTOCOL_v1.2_DRAFT.md` (§4.1) and `docs/C8_CONTROL_PREREG_DRAFT.md` (§3, Option A) on **fresh seeds `{10, 11, 12, 13, 14}`** and **fresh held-out text** (`data/heldout_v12/heldout_confirmatory_wikitext103_test_100x128.npy`).

## 2. Architectures, Parameter & Compute Parity

All builds wrap the frozen `google/gemma-4-E4B` base model (`bf16`, Apple Silicon `mps`), using `src/lcm/architectures/build_v12.py` unchanged:

| System | Role | Trainable Params | Forward Passes | Layer-12 Write Source |
|---|---|---:|---:|---|
| `S2` | Top-down recurrence (target) | `1,313,536` (`fb1: d->256`, `fb2: 256->d`) | 2 (pass 1 to `L_hi=20`, pass 2 full) | `fb2(GELU(fb1(RMS(h_20^(1)))))` added at `L_lo=12` |
| `C8` | Same-site feedforward control | `1,313,536` (identical `fb1/fb2` shapes) | 1 (single pass) | `kappa_s * fb2(GELU(fb1(RMS(h_12))))` added at `L_lo=12` |
| `C9` | Norm-matched random feedback | `1,313,536` (untrained; `fb2.weight` rescaled to trained `S2` norm via `make_c9`, seed `2000+s`) | 2 | Untrained `FB(RMS(h_20^(1)))` added at `L_lo=12` |
| `LES-R` (`S2LESR`) | Test-time recurrence lesion | `1,313,536` (trained `S2` with `rec_off=True`) | 1 | None (pass-2 feedback zeroed; functionally identical to `S0`) |
| `S0` | Frozen base reference | `0` | 1 | None |

Base model weights remain frozen throughout. Wall-clock training and evaluation times and parameter counts are logged per seed.

## 3. Data Splits & Strict Separation

- **Training:** `data/wikitext_train_6000x128.npy` (`6,000 x 128` tokens), per-seed chunk permutation `np.random.default_rng(1000 + seed).permutation(6000)`.
- **Calibration only (`C-text`):** `data/wikitext_val_200x128.npy[100:200]` (`100 x 128` tokens). Used exclusively for:
  1. Training-failure check (`mean_NLL > 1.05 * S0_ctext_mean_NLL`),
  2. Recurrence engagement check (`r_S2 >= rho_min12`),
  3. C8 strength-matching ratio `r_C8 / r_S2` and test-time scaling constant `kappa_s = r_S2 / r_C8`,
  4. Calibration capability gate (`mean(NLL_sys - NLL_S0) <= log(1.02)`).
  `kappa_s` is **never** tuned on `Phi_WMS` or on fresh held-out text.
- **Confirmatory evaluation (fresh held-out text):** `data/heldout_v12/heldout_confirmatory_wikitext103_test_100x128.npy` (`100 x 128` tokens, `npy_sha256 = ecb32c9eb55ad1e33a673236a341919b963896b4853cfb5eaa1168f2070a10d1`).
- **Not used:** v1.0 held-out validation chunks `[0, 100)`, confirmatory stimuli, and confirmatory OOD are not used.

## 4. Training Recipe (Matching `scripts/train_v12.py` & v1.0)

- Fresh seeds: `{10, 11, 12, 13, 14}` for both `S2` and `C8` (`10` training runs total).
- Optimizer: `AdamW(lr=1e-3, weight_decay=0.0)`, gradient clipping `max_norm=1.0`.
- Batch: `BS = 2`, `ACCUM = 2` (effective batch `4` chunks = `512` tokens/step), `STEPS = 1000` optimizer steps, next-token cross-entropy loss.
- Seeding: `torch.manual_seed(seed + 100 * attempt)`, `np.random.seed(seed)`, matching `train_v12.py`.
- Training-failure rule (v1.2 §6): if `mean C-text NLL > 1.05 * S0_ctext_mean_NLL`, retrain once (`attempt = 1`, same seed) and report both attempts.
- Checkpoints saved to `results/c8_option_a_h12/checkpoints/<kind>_s<seed>_final.pt`.

## 5. Manipulation Checks & Strength Matching (Decided Before Reading H12)

1. **Recurrence engagement (`S2`):** On `C-text`, `r_S2 = median_{t in 1..127}(||fb_add|| / ||h_12||)`. Engaged iff `r_S2 >= rho_min12`, where `rho_min12 = 0.044351989030838014` (frozen in `results/pilot_v12/P0_s0_calibration.json`).
2. **C8 strength match (Calibration Plan §5b):** On `C-text`, `r_C8 = median_{t in 1..127}(||fb_add|| / ||h_12||)`.
   - Matched iff `0.90 <= r_C8 / r_S2 <= 1.10` (`kappa_s = 1.0`).
   - Otherwise, test-time scaling `kappa_s = r_S2 / r_C8` is applied to C8's entire added vector (bias included) to form `C8_matched`. Both `C8_unscaled` (`kappa = 1.0`) and `C8_matched` are evaluated and reported.
   - Verify after scaling that `C8_matched` achieves `0.90 <= r_C8_matched / r_S2 <= 1.10` on `C-text`.
3. **Capability gate (`H8 / §5b`):** For each build (`S2`, `C8_unscaled`, `C8_matched`, `C9`, `LES-R`), per-chunk mean NLL difference vs `S0` must satisfy `mean(NLL_sys - NLL_S0) <= log(1.02) = 0.01980263` on `C-text` (and reported on fresh held-out text). If `C8_matched` fails the capability gate on `C-text` or fresh held-out text, `C8` is recorded as **not strength-matchable**.
4. **LES-R sanity check:** Verify `LES-R` matches `S0` NLL and `Phi_WMS` to numerical tolerance (`max |diff| < 1e-5`).

## 6. Primary Metric, Family of Contrasts & Statistical Analysis

- **Metric (`Phi_WMS`):** Identical to v1.0 (`PROTOCOL.md` l.100–102) and `scripts/run_battery_v12.py`:
  - Capture residual stream states at layers `{14, 21, 28, 35}` on the `100` fresh held-out chunks.
  - Project each layer's states with `proj = random_channels(d, 8, seed=99)` (`32` dimensions total = `4` parts of `8`).
  - `Phi_WMS = I(X_t; X_{t+1}) - sum_{k=0..3} I(X^k_t; X^k_{t+1})`, Gaussian MI with `C = cov(A) + 1e-6 * I` and eigenvalues clipped at `1e-12`. Not IIT Phi.
- **Primary H12 Contrast Family (3 one-sided contrasts, `S2 > control`):**
  1. `S2 vs C8_matched` (primary adapter-placement control; `S2 vs C8_unscaled` also reported as sensitivity)
  2. `S2 vs C9` (trained recurrent content vs norm-matched random feedback)
  3. `S2 vs LES-R` (intact recurrence vs lesioned recurrence)
- **Bootstrap & Multiple Testing:**
  - Paired chunk bootstrap over the `100` fresh held-out chunks (`B = 2000` resamples, fixed seed `20261218`). On each resample, compute seed-averaged `Phi_WMS` for each system across seeds `{10..14}` and take the difference `d_b = mean_s Phi_WMS(S2_s, pk_b) - mean_s Phi_WMS(ctrl_s, pk_b)`.
  - Report point estimate, two-sided 95% bootstrap CI `[q_0.025, q_0.975]`, one-sided finite-sample p-value `p_one_sided = (1 + sum(d_b <= 0)) / (B + 1)` (and raw `mean(d_b <= 0)`), and Holm-Bonferroni adjusted `p_holm` across the 3-contrast H12 family (`alpha = 0.05`).
  - Report per-seed `Phi_WMS`, per-seed paired differences, and per-seed 95% bootstrap CIs for every seed `10..14`.

## 7. Competing Predictions, Falsifiers & Pre-Registered Decision Rule for H6

The frozen v1.0 H6 numbers (`Sfull = 0.420948`, `C1 = 0.369502`, `+0.051446`, `95% CI [0.030077, 0.072533]`) are **never** altered. Only the status label ("preliminary until the C8 control runs") is updated by logged record according to the following exhaustive rule:

1. **Hypothesis A — Recurrence drives `Phi_WMS` (H12 PASS):**
   - *Prediction:* `S2` engages (`r_S2 >= rho_min12` in 5/5 seeds), `C8` is strength-matchable (5/5 seeds), and all three contrasts (`S2 > C8_matched`, `S2 > C9`, `S2 > LES-R`) are Holm-significant (`p_holm < 0.05`, 95% CI strictly `> 0`) with `S2 > control` in all `5/5` seeds.
   - *Verdict for H6:* H6 **stays a pass**; logged status updated to **"C8 control run (Option A / H12 passed): adapter-placement explanation not supported"**.
2. **Hypothesis B — Layer-12 adapter placement drives `Phi_WMS` (H12 FAIL in placement direction):**
   - *Prediction:* Manipulation checks pass, and `S2` is significantly below `C8_matched` (95% CI of `S2 - C8_matched` strictly `< 0`, or `C8_matched > S2` in 5/5 seeds with one-sided `p < 0.05` in the placement direction).
   - *Verdict for H6:* H6 is **downgraded** by logged record to **"recorded pass against C1, but explained by adapter placement at layer 12"**.
3. **Inconclusive / Mixed / Manipulation-Check Failure (Falsifier of clean resolution):**
   - *Conditions:*
     - `S2 - C8_matched` 95% CI includes `0` (nonsignificance is strictly inconclusive and does **not** prove equivalence or placement); OR
     - `S2 > C8_matched` passes, but `S2 > C9` or `S2 > LES-R` fails or is mixed across seeds; OR
     - Sign is mixed across seeds (`< 5/5` same direction); OR
     - `S2` fails engagement (`r_S2 < rho_min12`), `C8` is not strength-matchable (fails capability gate), or an implementation check fails.
   - *Verdict for H6:* H6 **stays preliminary** (inconclusive; exact breakdown reported).

No outcome is a consciousness signature. `Phi_WMS` is a functional integration proxy only.
