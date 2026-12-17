# C8 control for the v1.0 H6 pass: pre-registration (DRAFT, NOT FROZEN, NOT RUN)

> Status: **DRAFT, NOT FROZEN, NOT RUN.** Nothing in this file has been run. No C8 build has been trained or evaluated for it.
> Drafted 2026-12-17, about 20:45 EET (Europe/Tallinn), on branch v12-draft at 8d13bda, at Shahab Anbarjafari's (PI) delegation.
> Revised 2026-12-17, about 21:05 EET, to incorporate Dot's review (21:00); still draft, unfrozen, not run.
> It changes no existing document, script, result or manifest. The frozen v1.0/v1.1 files and docs/FREEZE_v1.0_PASSES.md
> (tag v1.0-passes-frozen, commit 4d88759) are not edited. The frozen H6 numbers stay exactly as recorded.
> Items marked **OPEN** are not defined by the repository and need Dot's review and Shahab's decision. Nothing marked OPEN is decided here.
> **Subjective experience: undetermined; current experiments test functional indicators only.**

## 1. What the repository says about C8 and H6

**The frozen H6 result** (docs/FREEZE_v1.0_PASSES.md, H6 section):
- Pass rule (PROTOCOL.md l.122): "H6 (M6): Phi_WMS of S-full > C1 (bootstrap over chunks)."
- Phi_WMS = I(X_t; X_{t+1}) - sum over parts of I(X^k_t; X^k_{t+1}), Gaussian estimator, on projected held-out states of layers
  14, 21, 28 and 35 (PROTOCOL.md l.100-102). Not IIT Phi.
- Sfull 0.420948 vs C1 0.369502; difference +0.051446, bootstrap 95% CI [0.030077, 0.072533]. Seeds {0, 1, 2}, seed-averaged per item;
  100 held-out WikiText-103 validation chunks (data/wikitext_val_200x128.npy, first 100).
- Frozen status: **pass, pending C8 control; preliminary until the C8 control runs.**

**Why H6 is pending C8** (same freeze record): the H6 effect tracks the S2 recurrence component rather than the workspace or the
monitor/self-model; C4 (severed broadcast) also exceeds C1; LES and C5 equal Sfull. "The v1.2 draft (docs/PROTOCOL_v1.2_DRAFT.md
l.133-134) defines H12 against C8 to test whether the v1.0 H6 result reflects adapter placement. C8 has not been run."

**The existing definition of C8** (docs/PROTOCOL_v1.2_DRAFT.md section 4.1, l.117-134; docs/CALIBRATION_PILOT_v1.2.md section 5b;
src/lcm/architectures/build_v12.py):
- **C8, same-site feedforward adapter.** Parameter-matched to S2 (same fb1/fb2 shapes, 1,313,536 parameters), writes to the
  layer-12 output (L_lo = 12), but reads RMS(h_12) of the same single pass, so it has no top-down information. It separates
  recurrence from "an extra adapter at layer 12".
- **Strength match (5b):** per seed, r = median over positions 1..127 of ||added write|| / ||h_12|| on calibration text (C-text).
  Matched iff 0.90 <= r_C8 / r_S2 <= 1.10. Otherwise C8's added vector (bias included) is scaled at test time by
  kappa = r_S2 / r_C8, computed from C-text only, never from Phi_WMS. Unscaled and scaled C8 are both reported. C8 is "not
  strength-matchable" if the scaled C8 fails the capability gate (per-chunk NLL within log(1.02) of S0 on C-text).
- **H12 (v1.2 primary):** Phi_WMS S2 > C8, S2 > C9 and S2 > LES-R on **fresh held-out text**, all three Holm-significant, same
  direction in every seed; fresh seeds {10..14} for S2 and C8. **Failure:** "S2 not above C8. That would mean the v1.0 H6 result
  reflects adapter placement, not recurrence."

**Gap.** The repository defines C8 and says H6 is pending a C8 control, but it does **not** define a separate C8 control for the
frozen v1.0 H6 result: no contrast (Sfull vs C8, or S2 vs C8), no data, no seeds and no decision rule are specified for it.
H12 is the only C8 test in the repository, and it is specified on fresh held-out text with fresh seeds, which is outside the
"calibration / existing data only" constraint for this draft. **This draft therefore does not invent the control.** It restates
the existing definitions and lists options, all OPEN.

## 2. Data constraint

- Allowed: calibration data only, C-text = data/wikitext_val_200x128.npy[100:200], and C-OOD = data/ood_v12/ood_calibration_pg308.npy.
- The H6 evaluation data are validation chunks [0,100), the v1.0 battery held-out. Re-using them would be a re-analysis of the
  v1.0 held-out set. **OPEN:** whether the existing H6 eval chunks may be used for this control (the task allows "existing H6 eval
  data only, as already specified", but no repository text specifies them for a C8 control).
- Not allowed: the confirmatory stimulus set, the confirmatory OOD set, the v1.2 held-out (WikiText-103 test split).

## 3. Options (none chosen; Dot's review assessment added)

**Option A: H12 as the C8 control (as written in the v1.2 draft).**
- Contrast S2 > C8 (with S2 > C9 and S2 > LES-R), fresh seeds {10..14}, fresh held-out text.
- Needs new training of S2 and C8 and the v1.2 held-out data. Not runnable under the calibration-only constraint, and it is a
  v1.2 confirmatory hypothesis rather than a check of the frozen v1.0 numbers.
- OPEN: whether H6's "pending C8" status is resolved only by H12.
- **Dot's review (2026-12-17 21:00): Option A is the stronger prospective test** when it is eligible (fresh held-out text, fresh seeds, run as written).

**Option B: calibration-only C8 check with newly trained builds.**
- Train C8 (and S2, if not reused) with v1.2 pilot settings on calibration data; evaluate Phi_WMS on C-text [100,200) or on a
  pre-declared part of it. Seeds: OPEN (v1.2 pilot seeds {90, 91}, or v1.0 seeds {0, 1, 2}).
- Compare Phi_WMS of the recurrence build against C8, with the 5b strength match.
- **Dot's review (2026-12-17 21:00): Option B is at most an engineering pilot.** It cannot confirm or downgrade H6. Whatever its
  result, H6 stays preliminary.
- Limitation: different seeds, training length and evaluation text from v1.0, so it speaks to the mechanism, not to the frozen H6 numbers directly.

**Option C: re-analysis on the existing H6 evaluation chunks.**
- Train C8 with the v1.0 recipe and seeds {0, 1, 2} (train_build.py defaults, 1000 steps), evaluate Phi_WMS on validation [0,100)
  with the v1.0 M6 code, and compare with the frozen Sfull (and v1.0 S2, checkpoints present in checkpoints/gemma/).
- Uses the v1.0 held-out chunks; see section 2. OPEN.
- It re-uses data already seen in the v1.0 H6 analysis, so it is not prospective.

## 4. Analysis (common to any option, from existing definitions)

- Phi_WMS computed exactly as in v1.0 (PROTOCOL.md l.100-102), seeds averaged per chunk.
- Bootstrap over chunks, 95% CI, as in the v1.0 H6 test; one-sided direction as in H6.
- C8 strength match per seed as in calibration plan 5b (10% tolerance, kappa from C-text only); C8 reported unscaled and scaled.
- Reproduction check: the frozen Sfull and C1 Phi_WMS values are recomputed from the stored v1.0 states where the option uses
  the H6 chunks, and must match 0.420948 and 0.369502. A mismatch is reported as an implementation failure, not interpreted.

**Assessment after Dot's review (2026-12-17 21:00).** Option A (H12 as written, prospective on fresh held-out text with fresh
seeds) is the stronger prospective test when eligible. Option B (calibration-only check) is at most an engineering pilot and
cannot confirm or downgrade H6. H6 stays preliminary until a valid prospective C8 test runs. No option is chosen here, and
nothing runs without Shahab's go-ahead.

## 5. Predictions and outcomes for H6 (frozen numbers unchanged in every case)

The frozen H6 values (Sfull 0.420948, C1 0.369502, +0.051446, CI [0.030077, 0.072533]) are never changed. Only the label
"preliminary until the C8 control runs" can change, and only by a logged record, never by editing the freeze record.

| Outcome of the C8 control | Reading for H6 (proposal, OPEN) |
|---|---|
| The recurrence build has higher Phi_WMS than strength-matched C8 (CI above 0, same direction in every seed), in a valid prospective test (Option A when eligible) | Consistent with recurrence, not adapter placement, driving the H6 effect. H6 **stays a pass**; it may be recorded as "C8 control run: placement explanation not supported". Whether this counts as "confirmed" is OPEN, because C8 tests placement, and the H6 contrast itself (Sfull > C1) is unchanged. |
| The recurrence build is significantly **below** C8, or the pre-declared directional test fails in the placement direction, in a valid prospective test | The H6 effect is consistent with adapter placement at layer 12. H6 is **downgraded**: still a recorded pass against C1, but reported as "explained by adapter placement" (v1.2 draft l.133-134 wording). Only a valid prospective test can downgrade H6; Option B cannot. |
| The S2-C8 contrast is **nonsignificant** (CI includes 0) | **Inconclusive.** A nonsignificant S2-C8 contrast does **not** establish the placement explanation: absence of a significant difference is not proof of equivalence and not proof that placement explains H6. H6 **stays preliminary**. An equivalence reading would need a pre-justified margin fixed before any data. |
| C8 not strength-matchable, or implementation check fails | Inconclusive. H6 **stays preliminary**. |
| Mixed across seeds | Reported as mixed. Proposal: H6 stays preliminary. OPEN. |
| Option B (calibration-only engineering pilot), any result | Engineering information only. Cannot confirm or downgrade H6. H6 **stays preliminary**. |

In every case, H6 stays preliminary until a valid prospective C8 test runs.

No outcome is a consciousness signature. H6 is a functional integration proxy.

## 6. Compute estimate (rough)

- v1.0 S2 training, 1000 steps: 2372-4190 s per seed (results/phase3_train/gemma/S2_s*_summary.json). C8 is single-pass, so likely
  not slower, but its cost is not logged (calibration plan l.409).
- Option C, 3 C8 seeds: about 2-3.5 h training, plus evaluation.
- Option B, 2 pilot seeds at 300 steps: well under 1 h, untested for C8.
- Option A: part of the v1.2 confirmatory battery; not estimated here.

## 7. Open items for Dot

**Settled by Dot's review (2026-12-17 21:00):** Option A is the stronger prospective test when eligible; Option B is at most an
engineering pilot; H6 stays preliminary until a valid prospective C8 test runs; a nonsignificant S2-C8 contrast is inconclusive and
does not establish the placement explanation.

**Remaining:**

1. Which option (A, B or C) is "the C8 control" that H6 is pending on (Dot: A is the stronger prospective test when eligible).
2. Contrast: S2 vs C8 (as H12) or Sfull vs C8.
3. Data: C-text calibration chunks, or the existing H6 eval chunks [0,100).
4. Seeds and training recipe for C8.
5. Decision rule: what exactly moves H6 from "preliminary" to "confirmed", "stays", or "downgraded".

Subjective experience: undetermined; current experiments test functional indicators only.
