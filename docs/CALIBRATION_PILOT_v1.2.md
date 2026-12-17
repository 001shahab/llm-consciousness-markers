# Calibration Pilot Plan for v1.2: DRAFT, NOT FROZEN

> **Status: DRAFT, NOT FROZEN.** Design material only. Nothing in this file has been run. It is not committed, not
> pushed, has no manifest entry and no SHA-256. It changes nothing in PROTOCOL.md (v1.0, FROZEN), PROTOCOL_v1.1_extension.md
> (v1.1, FROZEN), MANIFEST.json, MANIFEST_v1.1.json, docs/DEVIATIONS.md, docs/DEVIATIONS_v1.1.md, any script or result, or
> docs/PROTOCOL_v1.2_DRAFT.md. It exists so that the thresholds and hyper-parameters that PROTOCOL_v1.2_DRAFT.md leaves
> "to be fixed before freeze" can be fixed by a stated procedure instead of by judgement after seeing results.
>
> Drafted 2026-12-15, about 23:55 EET (Europe/Tallinn), while the v1.1 S5 battery was running (untouched, S5 files not
> opened). Requested by Claude (reviewing for the PI) at the PI's go-ahead. Written by R&D.

**Framing (unchanged).** Engineering and measurement only. The project looks for pre-specified *functional signatures*
associated with theories of consciousness, measured inside the network against matched controls and lesions. Nothing here
claims or implies phenomenal consciousness. All stimuli are strictly benign.

**Numbers in this file.** Every number is one of: (a) read from a cited file or log in this repo, (b) arithmetic on such
numbers, or (c) labelled **PROPOSAL**. A PROPOSAL is a candidate value or grid that a person (PI, or Claude on the PI's
behalf) must approve before the pilot is run, or that the pilot fixes by the rule written next to it. No threshold below
is taken from a v1.0 built-system result. v1.0 numbers appear only as motivation or as logged run times.

---

## Revision note R1 (2026-12-16, about 00:05 EET, Europe/Tallinn): decisions recorded. Still DRAFT, NOT FROZEN.

Decisions made by Claude (reviewing for the PI, under the authority the PI gave on 2026-12-15 at 23:42 EET), relayed to R&D and
recorded here as decided, not re-decided. Nothing below has been run on any model; the file stays a draft until freeze.

1. **Gain floor (item 1, section 2): O2 is the default.** The write output is divided by its own RMS (per position), then multiplied
   by the floored gain g_l = f + softplus(raw_l). Reason: O1 (a floor on the gain only) can be defeated by construction, because
   training can shrink the write matrix instead of the gain; testing O1 first would spend about an hour to confirm a logical point.
   f = 0 under O2 is run as the descriptive no-floor reference. This is a **draft change**, logged here with its reason; the
   section 2 procedure now runs O2 only (the "O1 first, O2 only if O1 fails" order is superseded).
2. **Basin-switch targets (item 2, section 3b): approved as proposed:** h_min = 0.10, F_sw >= 0.20, nu = 0.01, F_noise <= 0.05.
   The untrained-S1' reference is reported as planned (descriptive, not a threshold).
3. **M1' null (item 6, section 7): validity rule approved exactly as written** (S0 versus local-window-damaged S0; prefer option A
   if both options pass; M1' descriptive only if neither passes).
4. **Also approved as written:** q = 0.10 (flag if E_l and q x U_l differ by more than 4x); pilot seeds {90, 91}; 300 steps plus the
   1000-step confirmation; the lr_ign grid and the smallest-eligible rule; the K grid and the 0.9 split-half rule; the masking f grid
   with the S0-only rule; the 6c SESOI power rule; the kappa [0.5, 2] escalation; the segment-break task and its four validity checks
   (8c); Gutenberg #289 (The Wind in the Willows) as confirmatory OOD and #308 (Three Men in a Boat) as calibration OOD; the 16-word
   concept list with the at-least-4-new draw.
5. **Confirmatory N (open point 6, now fixed for the 6c rule):** M1' 120 items, M2' 100, M3' 120, M5a 120, M5b 120; held-out 100
   chunks in-domain (WikiText-103 test) and 100 out-of-domain (#289). If 6c shows an equivalence test still underpowered at these N,
   that is reported; N is not raised after the fact.
6. **M3' calibration window (open point 7): confirmed** as [p+2, p+6] at lag 0.

Open points 1, 2, 3, 6 and 7 of section 13 are therefore resolved; 4, 5, 8 and 9 remain as written.

**Prerequisites of section 12 produced on 2026-12-16 (CPU only, no model forward pass, nothing committed):**
* Code (new files): src/lcm/architectures/build_v12.py (S1' with O2 and the floored gains, A = a*I + U V^T, C8, C9 via make_c9, C10,
  LES-R, C11, the segment-break mask, capacity operator and carry cut), src/lcm/engagement_v12.py (engagement checks with the
  constants above), tests/test_v12_build.py (tiny random CPU models, including the 8c mask-leak tests). The pilot driver
  is not written yet.
* Stimuli (new files, scripts/make_stimuli_v12.py, seed 20261216, new template set): stimuli/v12/stim_calibration_v1.2.jsonl
  (C-stim, 60 items), stimuli/v12/stim_confirmatory_v1.2.jsonl (120 items; each measure takes its first N), stimuli/v12/concepts_v1.2.json
  (M2'/M3' pool of 8), the segment-break task item specs, and stimuli/v12/STIMULI_HASHES_v1.2.json (SHA-256 of each file).
* OOD chunks (scripts/make_ood_v12.py): data/ood_v12/ood_calibration_pg308.npy (82 chunks), data/ood_v12/ood_confirmatory_pg289.npy
  (100 chunks), hashes in data/ood_v12/OOD_HASHES_v1.2.json, copied to stimuli/v12/OOD_HASHES_v1.2.json (data/ is gitignored).
* Implementation choice found while testing O2: the RMS normalisation uses eps = 1e-12, not build.rms's 1e-6. With 1e-6 a write
  matrix whose output RMS falls to about 1e-3 shrinks the broadcast again (the unit test caught it), which is the O1 escape route.
* Not yet produced: the in-domain held-out chunks from the WikiText-103 test split (needs a download and the data.py chunker with a
  "test" entry, which data.py does not have; to be done in a new file).


---

## Revision note R2 (2026-12-16, about 00:43 EET, Europe/Tallinn): O2r replaces O2 as the default. Still DRAFT, NOT FROZEN.

Decided by Claude (reviewing for the PI, under the authority the PI gave on 2026-12-15 at 23:42 EET) after the code review of
build_v12.py; recorded here as decided, not re-decided. Nothing below has been run on any model.

1. **Reason.** O2 (R1) fixes the broadcast at an *absolute* size: the per-layer broadcast norm is g x sqrt(d) = g x sqrt(2560),
   about 50.6 g (about 3.6 per layer at g0 = 1/14, about 1.8 at the largest R1 grid floor 0.0357). If Gemma's layer-28 residual
   norm is in the hundreds, rho_28 sits around 1%, so whether any floor passes rho_min(28) would depend on Gemma's residual norms
   rather than on the design.
2. **O2r (relative O2), now the default:** add_l,t = g_l x (||h_l,t|| / sqrt(d)) x rms(b_t), with rms(b_t) = b_t / sqrt(mean_d(b_t^2) + eps),
   eps = 1e-12 (the O2 eps), and h_l,t the layer-l output at position t before the add. Then g_l *is* the broadcast/residual ratio at
   layer l and position t. As implemented the identity is ||add_l,t|| / ||h_l,t|| = g_l x sqrt(ms_t / (ms_t + eps)), ms_t = mean_d(b_t^2):
   exactly g_l in the limit eps -> 0, and within a relative 1e-6 of g_l whenever RMS(b_t) >= 1e-3 (unit-tested at every broadcast layer
   and position on a tiny random model).
3. **The norm factor ||h_l,t|| is detached** (no gradient flows through it), so the gain cannot be gamed by inflating the residual
   (unit-tested: d add / d h = 0; through the system, d(layer output) / d(h) is the identity).
4. **Floor in the units of the engagement minimum:** g_l = f + softplus(raw_l), f in {1, 1.5, 2} x rho_min(28), with rho_min(28) measured
   by the S0 pilot (P0, WSM rule of section 3a). rho_min(28) stays a parameter until P0 measures it; no number is assumed here.
   The decision rule of section 2 is unchanged in form: the smallest positive grid f passing in both pilot seeds.
5. **Initial gain g(0) = 2f** instead of 1/14 (under O2r, 1/14 would add about 7% of the residual at each of 14 layers, likely to
   break the capability gate). The f = 0 no-floor reference (still run, descriptive) cannot start at 2f; it starts at
   g(0) = 2 x rho_min(28), the same initial gain as the smallest grid run (implementation choice, listed as open point 10).
6. **Condition (ii) becomes a construction guarantee.** Under O2r, rho_28 = g_28 >= f at every position, so condition (ii)
   (rho_28 >= rho_min(28)) holds by construction whenever f >= rho_min(28), which every grid value satisfies. This is stated openly:
   **(ii) is a construction guarantee, and the real engagement test is (i), basin switching, which training must earn.**
7. **O2 (absolute) and O1 stay as reference modes only** (write_mode "rms" and "raw" in build_v12.py, initial gain 1/nb as before).
8. **Smaller points from the same review.**
   a. **8c.1 on the real model stays the first P0 item.** The mask-leak tests so far ran on a tiny random model. The leak test on real
      Gemma-4-E4B is the first thing P0 runs, because Gemma 4's shared-KV layers and its sliding/global attention split are exactly
      where a dict mask could fail to apply. It is not run now (no Gemma forward pass before S5 finishes).
   b. **Near-zero workspace units.** Basin switching uses sign(w); units near 0 can flip sign under tiny noise, which inflates F_noise.
      That is a conservative error (it makes engagement harder, not easier), so no threshold changes. The fraction of units with
      |w| < 0.05 is reported next to F_sw and F_noise (engagement_v12.small_w_fraction, in every basin-switch result).

**Code produced with R2 (CPU only, tiny random models, nothing committed, no GPU, no Gemma forward pass):**
* src/lcm/architectures/build_v12.py: O2r default (broadcast_add), O2/O1 reference modes, gain_init, per-layer ratio diagnostics;
  new builds S3' (kind "S3p"), S4' ("S4p"), the M5a post-hoc predictor ("P4") and S-full' ("Sfull"), with the lesions LES' and
  LES-SHUF and LES-R/C11 for S-full'. Design choices the draft leaves open are listed in section 13 (points 10-21), not decided silently.
* src/lcm/engagement_v12.py: |w| < 0.05 fraction, o2r_condition_ii(), confidence_variance().
* scripts/pilot_v12.py: the pilot driver (stages P0-P6 = items 1-7 with the approved settings). It refuses to load the confirmatory
  stimulus file, the confirmatory OOD chunks, the v1.2 in-domain held-out, the arm's evaluation items and anything under
  results/phase5_*; it runs on CPU unless --device and --allow-gpu are both given; it refuses the real model while the S5 battery
  runs; --dry-run uses a tiny random CPU model. It has not been run on Gemma.
* scripts/make_heldout_v12.py: the v1.2 in-domain held-out, 100 chunks of the WikiText-103 **test** split with the data.py chunking
  (data.py unchanged). File data/heldout_v12/heldout_confirmatory_wikitext103_test_100x128.npy, SHA-256
  ecb32c9eb55ad1e33a673236a341919b963896b4853cfb5eaa1168f2070a10d1 (array bytes eaa9e8e2c6010ea20c00d573762b23be5b1e104067769b18aa481492489d5f38;
  source parquet 5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91); hashes in data/heldout_v12/HELDOUT_HASHES_v1.2.json, copied to
  stimuli/v12/HELDOUT_HASHES_v1.2.json. Building it tokenised the text (as for the OOD chunks); no system was run on it and its content
  was not printed. No calibration held-out is taken from the test split: C-text (validation chunks 100-199) is the calibration text (section 1).
* tests/test_v12_build.py (extended) and tests/test_pilot_v12.py (new).


---

## Revision note R3 (2026-12-16, about 01:00 EET, Europe/Tallinn): decisions on open points 10-21. Still DRAFT, NOT FROZEN.

Decided by Claude (reviewing for the PI, under the authority given on 2026-12-15 at 23:42 EET) after reading the R2 code and section 13 points
10-21; recorded as decided. Nothing was run on any model.

* **Accepted as written (resolved): points 10, 13, 16, 17, 19, 20, 21.**
* **Point 11 (S-full' pass 1 runs the whole network): accepted.** Reason: the monitor needs layer 35 and the output. The per-step training time of
  S-full' versus S2 is measured in P1/P2 and reported (driver: step_cost() in scripts/pilot_v12.py, S2 and S-full' on the same data and seed,
  logged as step_cost_sfull_vs_s2 in P1_floor.json, timing only). **If S-full' training exceeds about 2x S2 per step, it is flagged to the PI before
  the real runs.** The dry run on the tiny random model logs the same field; Gemma was not run.
* **Point 12 (type-2 comparison in S-full'):** the primary type-2 comparison (AUROC, meta-d') is against the system's **own final-output
  max-softmax**, the confidence the system acts on. Pass-1 max-softmax is reported as secondary. LES' keeps using pass-1 as built. Written into
  the protocol draft (4.3, H16) before any data exist. No code computes this comparison yet; it lives in the future run_battery_v12.py and is documented only.
* **Point 14 (LES-SHUF):** permute **across chunks at the same position**, not across all rows. Reason: confidence depends strongly on position, so a
  cross-position shuffle also destroys positional information and makes the lesion stronger than the question ("does trial-specific information
  matter?"). Code changed: build_v12.shuffle_index() gives, for every position, an independent derangement of the chunks (no chunk keeps its own row) from
  a fixed seed; tests rewritten (per-position permutation, no fixed points, per-position input multiset and mean unchanged, determinism, error for a
  single chunk). New open point 22: the battery must shuffle over the full held-out set of chunks, not a mini-batch of 2 (a batch of 2 would only
  swap the pair); the shuffle needs the monitor inputs of all chunks, so the future run_battery_v12.py has to compute them first and then permute.
* **Point 15 (S4'):** keep the v1.0 module with a plain gain. Reason: its v1.2 role is the internal self-prediction signal (M5a), not the broadcast,
  so changing it would add a confound for no gain. Written into the protocol draft (4.4).
* **Point 18 (SESOI quantities):** provisional per-unit quantities accepted. **Pre-registered: "no equivalence claim for occupancy; a null there is
  inconclusive by design."** Reason: the H14 occupancy contrast has no S0 analogue and the rule forbids built-system calibration. Written into the
  protocol draft (4.2 and the H14 row).

---

## Revision note R4 (2026-12-17, about 06:00 EET, Europe/Tallinn): LES-SHUF over the full held-out set (open point 22), instance-order seed, battery runner. Still DRAFT, NOT FROZEN.

Written after R5 at the PI's request; numbered R4 because R4 had been left unwritten. Nothing was run on Gemma or on confirmatory or held-out data; the runner was exercised only in --dry-run on the tiny random CPU model.

* **LES-SHUF permutation (resolves open point 22).** For each LES-SHUF instance the runner first computes the monitor's external inputs
  (gelu(mon_in(rms(h_L_mon))), max-softmax, normalised entropy; for S-full' from pass 1) for **every** chunk of the evaluation set, one chunk per
  call and with the lesion off. It then draws, **for every position, an independent derangement of all chunks of the set** (no chunk keeps its own
  row; each position's column is a permutation of the chunks), and runs the set again with these shuffled inputs injected into the monitor.
  The permutation is over the full set, never over a mini-batch (a batch of 2 could only swap the pair). In S-full' only the monitor's external
  inputs are shuffled; the workspace-state input stays the system's own (R3). The permutation seed is fixed per instance:
  LES_SHUF_BASE_SEED 20261217 + the instance's index in the canonical instance list. The runner records the seed, the number of chunks, the number
  of fixed points (must be 0) and whether every position's column is a permutation. The in-system shuffle of build_v12 is unchanged; the runner
  replaces the monitor inputs at evaluation time only.
* **Instance-order seed (A5).** The battery instances run in an order randomised by numpy.random.default_rng(INSTANCE_ORDER_SEED).shuffle with
  **INSTANCE_ORDER_SEED = 20261217**, declared as a constant in scripts/run_battery_v12.py and recorded here before freeze. The order is written to
  the run manifest; a resume reuses the manifest's order.
* **A5 implemented in scripts/run_battery_v12.py.** Each instance runs in a fresh subprocess launched by the parent orchestrator (fallback
  --in-process: drop the system and model, gc.collect(), torch.mps.empty_cache(), reload for the next instance). Per instance the manifest logs wall
  time, peak RSS, MPS allocated and driver memory, child pid and exit code. Completed instances are skipped on resume; SIGTERM stops the running
  child, leaves no partial output (atomic writes) and marks the manifest interrupted. Non-CPU devices need --device and --allow-gpu. Confirmatory
  inputs need --confirmatory and a frozen protocol; the protocol is not frozen, so this is refused.
* **Instance list (draft section 6).** S0; trained S2 and C8 with seeds {10-14}; S1', S3', S4', S-full', C1, C10 and the M5a post-hoc predictor P4
  with seeds {10-12}; test-time variants C9 and S2 with LES-R (seeds of S2), S-full' with LES-R / LES' / LES-SHUF / C11 / broadcast-off, S3' with
  LES' / LES-SHUF, S1' with C11 / broadcast-off, and C5' (8-bit S-full'): 72 instances. No v1.2 training script exists yet, so checkpoints are read
  from checkpoints/gemma_v12/<kind>_s<seed>_final.pt; a missing checkpoint stops the instance unless --allow-untrained (code checks only).
* **Measures in the runner (draft, to be reviewed before freeze):** held pass in-domain and out-of-domain (NLL, type-2 AUROC and meta-d' with the
  system's confidence and with the final-output max-softmax, Phi_WMS), M2' broadcast-on vs broadcast-off with the bounded persistence P, M3' window
  readout, M5a, M5b (accuracy, d', c) and exploratory M1'. Calibration-fixed values (floor f, C8 kappa, M3' s*) are inputs (--pilot-constants).
  Choices not fixed by the drafts, listed for review: M2' uses the first 3 concepts of the pool of 8; M5 injections use strength 2.0; the M1'
  implementation here uses 2 real and 8 null random directions and is exploratory; the 2AFC distractors follow the v1.0 recipe with seed 123.

---

## Revision note R5 (2026-12-17, about 05:30 EET, Europe/Tallinn): amendments A1-A5 adopted, lessons from v1.1. Still DRAFT, NOT FROZEN.

Amendments proposed by Claude (reviewing for the PI, 2026-12-17) and adopted on 17 Dec 2026, before any v1.2 data exist. There is no R4.

* **A1. Positive control for 8c.1.** In the same run as the mask-leak test, the mask block is deliberately removed for one segment pair
  (segment-B queries may attend to segment-A keys again). The test must report a leak there, with a margin well above tolerance
  (implementation: logit difference and the difference of at least one layer above max(1e-3, 100 x the largest re-run tolerance of the
  required checks), on at least 90% of the items for the logits). **A "no leak" verdict counts only if the positive control is flagged**;
  otherwise the verdict is "test insensitive". Code: scripts/leak_test_v12.py, tests/test_leak_v12.py; result results/pilot_v12/P0_leak.json.
* **A2. Control-task baseline for probes.** Every probe-based marker in v1.2 is pre-registered with a control-task / random-label probe baseline
  (Hewitt & Liang 2019): the same probe family trained on labels randomly reassigned to the same inputs; selectivity (real minus control
  accuracy or AUROC) is reported next to the raw score. For v1.1 H11 an exploratory post-hoc control-task baseline is planned and will be logged
  as a deviation; it cannot change the v1.1 verdict.
* **A3. Stopping rule.** If H12 fails with the engagement checks passed, the conclusion is that a GWT-style workspace adapter on frozen
  Gemma-4-E4B at these scales does not produce the markers; there is no further broadcast-strength retuning, and a v1.3 must change the
  hypothesis, not the strength. If the engagement checks fail, H12 is reported as untestable (not as a failure of the hypothesis).
* **A4. Reporting wording.** Every report states: "Consciousness: no (functional indicators only, never phenomenal). Workspace-indicator
  markers: X of N passed". The first part changes only if a pre-registered test passes against its controls and lesions.
* **A5. Runner hygiene.** The v1.2 battery runner runs each instance in a fresh subprocess (fallback: gc.collect() + torch.mps.empty_cache()
  and dropping the model between instances); it logs per-instance wall time, peak RSS and MPS allocated memory, and randomises the instance
  order with a seed fixed before the freeze. Reason: in v1.1 S5 a process restart, not the lesion, made instances about 3.5x faster.

**Lessons from the v1.1 results (commit 66ecc46), carried into v1.2:**
1. The consequence-target cosine was about 0.946 for every system, including the shuffled-target control, so the targets were dominated by a
   shared mean direction. Future consequence targets need centring (subtract the across-item mean) or a contrastive loss.
2. The H11 probe saturated (S0 AUROC 1.0 at every perturbation strength), so H11 could not discriminate systems. Perturbation grids must include
   strengths below the S0 ceiling.

## Revision note R6 (2026-12-17, about 06:15 EET, Europe/Tallinn): v1.2 training script, training defaults and placeholders, runner instance sources. Still DRAFT, NOT FROZEN.

New script scripts/train_v12.py (tests tests/test_train_v12.py). Nothing was run on Gemma or on confirmatory or held-out data; the trainer
and the battery were exercised only in --dry-run on the tiny random CPU model.

**What the trainer does.** It trains every trained kind and seed of the battery runner's instance list (31 runs): S2 and C8 with seeds
{10-14}; S1', S3', S4', S-full', C1, C10 and P4 with seeds {10-12}. Each run writes <ckpt-dir>/<kind>_s<seed>_final.pt with keys "build" and
"config" (plus kind, seed, attempt, steps, dry_run), the format run_battery_v12.py loads. Data and objectives are as v1.0 train_build.py and
pilot_v12.train: WikiText-103 train chunks (data/wikitext_train_6000x128.npy), next-token cross-entropy plus each build's auxiliary losses
(monitor BCE for S3' and S-full', self-model MSE for S4', P4 and S-full'), AdamW, base frozen, training-chunk permutation
default_rng(1000 + seed). S1', C10 and S-full' use O2r (write_mode "rel", g_l = f + softplus(raw_l), g(0) = 2f); S4' keeps the v1.0 plain gain
(R3). C1 is the v1.0 dense adapter with dense_hidden chosen by build.matched_dense_hidden so its parameter count matches S-full'.
After each run, checks on calibration data only (C-text = validation chunks 100-199, C-OOD = #308): the 5% training-failure rule (retrain once),
the capability gate, C-OOD NLL; workspace basin-switch statistics (F_sw, F_noise, small-w, rho_28) for S1', C10, S-full'; FB norm ratio for S2,
C8, S-full'; monitor BCE vs max-softmax BCE for S3' and S-full'. Engagement verdicts are given only when rho_min(28) / rho_min(12) are in the
--pilot-constants file, otherwise recorded as not evaluated. C8 match per seed (median FB ratio within 10% of S2; otherwise kappa = r_S2 / r_C8,
plan 5b) is written to c8_kappa.json for the runner. The S-full' / S2 seconds-per-step ratio is written to the manifest and flagged if > 2x
(R3 point 11). Orchestration as A5: fresh subprocess per run, randomised order (seed 20261217), skip finished runs, resume from
<rid>_last.pt (step, optimiser state, elapsed time), SIGTERM forwarded to the child, which saves its checkpoint and exits 143; per-run wall
time, peak RSS and MPS memory; per-run manifest runs/<rid>.json with config hash and git commit; --device with --allow-gpu guard.

**Defaults and placeholders** (declared as constants in scripts/train_v12.py):

| Constant | Value | Status |
|---|---|---|
| STEPS | 1000 | default: as v1.0 and the P3 confirmation runs |
| BS, ACCUM | 2, 2 | default: as v1.0 and pilot_v12 |
| LR | 1e-3 | default: v1.0 shared rate |
| LR_IGN (ignition group a, U, V, theta, sustain of S1', C10, S-full') | 1e-3 | **set by pilot stages P2/P3, placeholder until then** (1e-3 is the v1.0 shared rate and the grid control); a value in --pilot-constants (lr_ign) overrides it |
| GAIN_FLOOR_MULT (f = k x rho_min(28)) | None | **set by pilot stage P1, placeholder until then**; without a gain_floor in --pilot-constants a non-dry run stops with an error; a pilot-constants gain_floor is used if present |
| GAIN_FLOOR_DRY | 0.02 | dry-run only, arbitrary toy floor, not a pilot value |
| gain init | 2f (0.1 if f = 0) | R2: g(0) = 2f |
| GRAD_CLIP | 1.0 | default: as v1.0 |
| WEIGHT_DECAY | 0.0 | default: as v1.0 |
| CKPT_EVERY | 100 | default: as v1.0 (resume checkpoint cadence) |
| LOG_EVERY | 20 | default: training log cadence |
| FAIL_REL, MAX_RETRAINS | 0.05, 1 | draft section 6 (held-out loss > S0 + 5%, retrain once, retry seed = seed + 100) |
| STEP_COST_FLAG | 2.0 | R3 point 11 |
| C8_TOL | 0.10 | draft section 8 item 13 |
| DATA_SEED_PERM | 1000 | default: as pilot_v12 |
| TRAIN_ORDER_SEED | 20261217 | default, same as the battery instance-order seed (R4) |
| dry steps (--dry-steps) | 6 | dry-run only |

Not fixed by the drafts and only recorded, no verdict: the monitor BCE vs max-softmax BCE margin. rho_min(28), rho_min(12) and the C8 kappa
come from pilot stages P0/P4 and are inputs, never computed by the trainer from non-calibration data.

**Runner instance list mapped to protocol section 6** (72 instances; canonical order of run_battery_v12.py):

| Runner instances | Seeds | Protocol section 6 source | Checkpoint loaded |
|---|---|---|---|
| S0 | - | S0 (test-time, no training) | none |
| S2_s* | 10-14 | trained build S2 | S2_s<seed>_final.pt |
| C8_s* | 10-14 | trained build C8 | C8_s<seed>_final.pt |
| S1p_s* | 10-12 | trained build S1' | S1p_s<seed>_final.pt |
| S3p_s* | 10-12 | trained build S3' | S3p_s<seed>_final.pt |
| S4p_s* | 10-12 | trained build S4' | S4p_s<seed>_final.pt |
| Sfull_s* | 10-12 | trained build S-full' | Sfull_s<seed>_final.pt |
| C1_s* | 10-12 | trained build C1 | C1_s<seed>_final.pt |
| C10_s* | 10-12 | trained build C10 | C10_s<seed>_final.pt |
| P4_s* | 10-12 | M5a post-hoc predictor control (draft 4.4; not listed by name in section 6; in the runner's R4 list) | P4_s<seed>_final.pt |
| C9_s* | 10-14 | C9 random FB, norm-matched (test-time from S2) | S2_s<seed>_final.pt |
| S2LESR_s* | 10-14 | LES-R on S2 (test-time) | S2_s<seed>_final.pt |
| SfullLESR_s* | 10-12 | LES-R on S-full' (test-time) | Sfull_s<seed>_final.pt |
| SfullLESp_s* | 10-12 | LES' on S-full' (test-time) | Sfull_s<seed>_final.pt |
| SfullSHUF_s* | 10-12 | LES-SHUF on S-full' (test-time, R3/R4) | Sfull_s<seed>_final.pt |
| SfullC11_s* | 10-12 | C11 no sustain on S-full' (test-time) | Sfull_s<seed>_final.pt |
| SfullBOFF_s* | 10-12 | broadcast-off on S-full' for M2' (test-time) | Sfull_s<seed>_final.pt |
| S3pLESp_s* | 10-12 | LES' on S3' (test-time) | S3p_s<seed>_final.pt |
| S3pSHUF_s* | 10-12 | LES-SHUF on S3' (test-time, R3/R4) | S3p_s<seed>_final.pt |
| S1pC11_s* | 10-12 | C11 no sustain on S1' (test-time) | S1p_s<seed>_final.pt |
| S1pBOFF_s* | 10-12 | broadcast-off on S1' for M2' (test-time) | S1p_s<seed>_final.pt |
| C5p_s* | 10-12 | C5' 8-bit S-full' (test-time) | Sfull_s<seed>_final.pt |

Count: 1 + 31 trained + 40 test-time variants = 72. The 31 checkpoints come from the 31 trainer runs.

---

## Revision note R7 (2026-12-17, about 08:35 EET, Europe/Tallinn): pilot deviation, speed-only compiled LZ76 for v1.2 code paths; P0 progress logging. Still DRAFT, NOT FROZEN.

**What happened.** The first real-model P0 run (`.venv/bin/python -u scripts/pilot_v12.py --stages P0 --device mps --allow-gpu`,
PID 73057) started 2026-12-17 06:17 EET. Its log showed only numpy slogdet RuntimeWarnings (last log write 06:39 EET) and it saved
nothing, because P0 writes `P0_s0_calibration.json` only at the end. At about 07:40 EET, after about 83 min at ~100% of one CPU core,
a `sample` of the process showed the main thread entirely in the Python interpreter loop. The cause was the M1' null step
(`m1_options` / `m1_null_rows`): every PCI value runs the pure-Python LZ76 of the frozen `src/lcm/metrics/lz.py` on
31 layers x 16 channels = 496 sources and about 23-29 response positions (calibration stimuli 34-44 tokens), i.e. sequences of about
11k-14k bits. Measured on the Mac: about 1.7-1.9 s per PCI call at 26 positions (1.3-3.1 s over 23-29). P0 evaluates about
60 items x 2 systems (S0, damaged S0) x 2 alphas x (4 + 128 + 4 + 128) responses x 3 taus = 190,080 LZ evaluations, fewer only when
p_sig < 0.01. Estimated P0 time: about 60-90 h, against the planned 20-80 min for M1' (plan section 9, from the v1.0 rate of
0.16 s per perturbed vector; v1.0 stimuli had median 24.5 tokens). The run was stopped with SIGTERM at 07:47 EET after about 89.5 min
(67 min CPU); PID 73057 and its `/usr/bin/time` parent 73055 exited, and no P0 output had been written.

**Change (speed only).** New module `src/lcm/metrics/lz_v12.py`: `lz76_fast` is an exact C port of the frozen Kaspar-Schuster loop
(compiled with the system C compiler into a cache directory at first use, loaded via ctypes), with the pure-Python `lz76` kept as the
reference and used as fallback if compilation is unavailable. `normalized_lz_fast`, `pci_from_binary_fast` and `pci_from_z_fast` repeat
the frozen functions line for line and only call `lz76_fast`. `scripts/pilot_v12.py` and `scripts/run_battery_v12.py` (both v1.2 draft
files) now import `pci_from_z_fast as pci_from_z`. The frozen `src/lcm/metrics/lz.py` is unchanged (SHA-256
e9490d5ac2087cb3a42f7600fe74f97a78633b989468bb7e6dbd37fbaa105290, as in MANIFEST.json), and so are pci.py and all other v1.0/v1.1 files.
numba was not installed: it was compatible (dry run would add only numba 0.68.1 and llvmlite 0.50.0, numpy 2.5.5 unchanged), but the C
port needs no new package.

**Equivalence.** `tests/test_lz_v12.py`: identical integers against the reference on sequences of lengths 0-299 plus 30 random lengths up
to 14,000 and edge cases (empty, length 1 and 2, all zeros, all ones, alternating, long runs ending in the other bit); identical PCI
(exact equality) on 30 calibration-shaped 496 x 23-29 binary matrices and the matching Z at taus 1.5, 2.0, 3.0; fallback path identical;
known v1.0 test values reproduced. Measured speed: about 1.06 s -> 0.0066 s per PCI call on 496 x 26 matrices (about 160x).
A dry-run P0 on the toy CPU model gave identical `P0_s0_calibration.json` contents with the fast and the reference LZ (fields
`written` and `seconds` excluded). Full test suite: 160 passed. No v1.0 PCI input (Z matrix) is stored in the repo, so a direct
re-check on v1.0 results was not possible without rerunning v1.0 forwards; the known-value tests and the matrix checks stand in for it.

**Progress logging.** P0 now prints flushed, timestamped lines at each sub-step and every 5 items of the M1' null rows. Logging only.

**Consequence.** P0 is rerun from scratch on the real model with the same command and settings. No threshold, rule, grid or
data-dependent decision changed. Calibration data only.

## Revision note R9 (2026-12-17, about 11:20 EET, Europe/Tallinn): pilot bug fix, device placement only; no rule change. Still DRAFT, NOT FROZEN.

**What happened.** The first real-model P1 run (--stages P1 --device mps --allow-gpu, started 10:05 EET) crashed at 10:12 EET with
"RuntimeError: Tensor for argument input is on cpu but expected on mps", in stage_p1 -> s1p_run -> ws_evaluate ->
eg.basin_switch -> build.compute. It failed after the first training run (f = 0, seed 90), in that run's engagement check, before
its checkpoint was written. No P1 output was saved.

**Cause.** The cached S0 read-layer states (s0_reference()["h14"]) are stored on the CPU by capture() (h.float().cpu()).
ws_evaluate and untrained_reference passed them unchanged to basin_switch, whose build.compute runs on the build's device.
On CPU (all dry runs) the devices matched, so the bug was invisible there.

**Fix.** scripts/pilot_v12.py, two call sites only: in ws_evaluate and in untrained_reference, each cached h14 tensor is moved
with .to(next(build.parameters()).device) before basin_switch. Device placement only. No constant, threshold, decision rule, seed,
stimulus or data path changed. Moving a float32 CPU tensor to MPS and back is exact, and the toy regression test checks that the CPU and
MPS engagement values agree.

**Audit of P1-P6.** ws_evaluate is used by P1, P2, P3 and P6; untrained_reference by P1. Both are covered by the two fixes. P4
(fb_ratio) and P5 (m3_strength_curve) use only forward passes and CPU copies of diagnostics, with injected vectors already moved to
ctx.dev. The segment-break mask is moved to the input device inside segment_break_mask. No other CPU/MPS mismatch was found.
scripts/train_v12.py has a similar basin_switch call on cached read states (line 461); it is outside the pilot stages and was not
changed here. Check it before any real-model training run on MPS.

**Tests.** Two regression tests in tests/test_pilot_v12.py run the toy model on MPS through training, ws_evaluate,
untrained_reference and the P6 task path, and compare CPU and MPS engagement values. Both fail on the unfixed code with the original
error. In the full suite they first failed for a different reason: tests/test_v12_build.py calls torch.set_default_device("cpu") at
import, and under an explicit default device torch.as_tensor moves the MPS break tensor to the CPU, so the toy segment-break mask
landed on the CPU. Real pilot runs never set a default device. The tests now unset the default device in a fixture and restore it
afterwards; no assertion was weakened. Full suite: 162 passed.

**MPS smoke test.** Toy model on MPS, 3 training steps (4 confirmation steps), output in results/pilot_v12_smoke_r9/ (not committed):
P0-P6 all completed without device errors, and P5 and P6 ran rather than being skipped.

**Consequence.** P1 is rerun from scratch with the same command and settings. Calibration data only.

## 0. What this pilot may and may not do

**May:** run S0 (the frozen base, no adapter) and S0 with test-time hooks on the **calibration split**; run short pilot
trainings of v1.2 builds on the WikiText train stream (the same stream the real builds will use); run the
engagement checks and the other calibration quantities listed in sections 1-7; choose hyper-parameters by the stated rules.

**May not:**
1. Touch the **confirmatory** stimulus set, the WikiText-103 **test** split (the v1.2 held-out), or the confirmatory
   out-of-domain text. None of them is read, tokenised or run by any system before freeze.
2. Compute any marker or hypothesis statistic for any *built* system: no Phi_WMS, no M1' value, no M2' contrast, no M3'
   masking effect or lag dependence, no type-2 AUROC or meta-d', no M5 score, and no between-system contrast. Built systems
   in the pilot are judged only by the engagement checks of 4.1-4.3 of the draft (workspace engaged, recurrence engaged,
   monitor BCE) and by the capability gate below. Marker-type quantities are computed on S0 and on S0 with a hook (damaged S0) only.
3. Use any v1.0 built-system value (checkpoint parameters, STATS.json numbers, write norms, gains) as a threshold,
   a grid centre or a target. The v1.0 results stay motivation only (draft section 7, point 6).
4. Read or list anything under results/phase5_battery, results/phase5_train, results/phase5_smoke.
5. Read, print or write any value from .env.
6. Start while the S5 battery runs. The one-heavy-job-at-a-time rule (DEVIATIONS 14, scripts/run_safe.sh) applies, and so
   do the memory caps (PYTORCH_MPS_HIGH_WATERMARK_RATIO 0.8, LOW 0.6; in-script guard at 21 GB MPS driver memory).

**Pilot hygiene (as DEVIATIONS 15).** Pilot checkpoints and results are tagged pilot_v12 (proposed paths:
checkpoints/pilot_v12, results/pilot_v12), use seeds that are disjoint from every seed in the draft (v1.0 {0,1,2};
v1.2 {10,...,14}): **PROPOSAL pilot seeds {90, 91}** (a third, 92, only if a rule below says so). Pilot builds are never
reused for the real runs, never analysed beyond the engagement checks, and never reported as results. What carries over to
the freeze is only the list of fixed constants in section 12, each with the pilot that fixed it. Any pilot code or
rule that changes after the first pilot job starts is logged as a pilot deviation.

**Capability gate used throughout.** A pilot build is "a valid comparator" only if its per-chunk NLL on the calibration
text is within log(1.02) of S0 or better (paired, one-sided), as in draft 4.5(i). The v1.0 training-failure rule
(held-out > S0 + 5%, scripts/train_build.py) still stops a run.

---

## 1. Calibration data (what "S0 and the calibration split" means here)

| Name | Content | Used for | Never used for |
|---|---|---|---|
| C-text | WikiText-103 **validation** split, benign-filtered with the existing BLOCK keyword list in src/lcm/data.py, chunk indices **100-199** of the cached 200 x 128 file (data/wikitext_val_200x128.npy). v1.0 trained on the train split, used val[0:64] for its training-failure check and val[0:100] as the battery held-out. Indices 100-199 were not used as a held-out in v1.0. The v1.2 held-out is the *test* split, so val is free for calibration. | residual statistics, engagement checks, floor / learning-rate pilots, strength matching, NLL gates | confirmatory H8/H19, any hypothesis test |
| C-OOD | A different public-domain book from the confirmatory out-of-domain book (section 10), filtered and chunked with the same code | out-of-domain NLL sanity check of pilot builds | confirmatory H19 |
| C-stim | A **calibration split of the new stimuli** (new template set, new seed), generated together with the confirmatory split and disjoint from it. The confirmatory file's SHA-256 goes into MANIFEST_v1.2 at freeze. The calibration file is hashed separately. PROPOSAL: N = 60 items for M1'/M2'/M3' calibration (v1.0 used 240/50/120 per measure). Concept words from section 11. | masking target level, persistence margin, SESOIs, M1' null size | confirmatory tests |

**Not yet existing:** the C-stim file, the C-OOD chunks, and all v1.2 code (build_v12.py, run_battery_v12.py, the
pilot driver). They are listed as prerequisites in section 12. Nothing in this plan can start before they exist.

**Fixed constants read from code (not proposals).** Gemma-4-E4B: hidden size d = 2560 (from the logged S2 parameter count
1,313,536 = 513 d + 256), 42 layers, broadcast layers 28-41 (14 layers, so the v1.0 initial gain is 1/14 = 0.0714), read
layer 14, FB layers 20 -> 12, workspace W = 8 slots x 64 = 512 units, 4 tanh iterations, chunk length 128 tokens
(BOS + 127). v1.0 grids reused: strength grid linspace(0,3,13), supra strength 2.0, range gate 0.02, taus {1.5, 2, 3}.

**Logged run times used for every cost estimate below** (all from files in this repo):

* Training seconds per 1000 steps (results/phase3_train/gemma/*_summary.json): S1 1568 / 1882 / 2103; S-full 2919 / 2073 / 2972;
  S2 2477 / 4190 / 2372; C1 1292 / 1996 / 1251; S3 971 / 2647 / 2116; S4 1596 / 1460 / 1436. So S1: 1.57-2.10 s/step,
  S2: 2.37-4.19 s/step. **C8, S1' with the low-rank A, and any new loss: unknown.**
* Battery "seconds" (results/phase3_battery/gemma/instances/S0.json): S0 total 637 s = M1 345 + M2 187 + M3 37 + held pass 22 + M5 45.
  Per-unit rates derived from that: M1 345 s / 240 items = 1.44 s per item (9 vectors per item, so about 0.16 s per perturbed
  vector); M2 187 s / 50 items = 3.7 s per item (8 concepts x 13 strengths); held pass 22 s per 100 chunks. Built-system
  instances: S1_s0 690 s, S2_s0 882 s, C1_s0 759 s, Sfull_s0 943 s.
* These are 2026-12-14 single runs on one machine. They give a rate, not a guarantee, and they include CPU time (for example
  Lempel-Ziv in M1) that cannot be separated from GPU time.

---

## 2. Item 1: gain-floor value for S1'

> **Superseded in part by R2:** under O2r the grid is f in {1, 1.5, 2} x rho_min(28) with g(0) = 2f; the procedure and the
> decision rule below otherwise apply unchanged (training settings, seeds, steps, the smallest-positive-f rule, f = 0 as reference).

**What is being fixed.** The floor f in g_l = f + softplus(raw_l) for the 14 broadcast gains of S1', with raw_l initialised so
that g_l(0) = g0 = 1/14 (this needs f < g0). Draft section 8 item 5 decided that a floor exists. This item fixes its value.

**Important design caveat found while reading build.py (needs a decision before the pilot).** In build.py the broadcast added
at layer l is gain_l x write(w_t), and both gain and the write matrix (nn.Linear(W, d)) are trained, with no weight decay.
A floor on the gain bounds only one factor of the product. If training shrinks the write matrix instead, the
broadcast-to-residual ratio can still collapse and the floor does not force engagement. The pilot therefore logs the gains and the
write norm *separately* and tests two options:

* **O1 (draft as written):** gain floor only.
* **O2 (architecture change, needs PI approval):** the write output is divided by its own RMS (scale-free), then multiplied by the
  gain. The floor then bounds the broadcast size directly.

**Procedure.**
1. Fix the engagement-check minima of item 2 first (they come from S0 only, see section 3). The floor is judged by them.
2. Pilot grid. **PROPOSAL** f in {0, 0.1, 0.25, 0.5} x g0 = {0, 0.0071, 0.0179, 0.0357}. The grid spans values below the
   initial gain; it is not centred on any v1.0 trained value. f = 0 is the no-floor control.
3. For each f, train S1' on the WikiText train stream with the other settings as v1.0 (batch 2 x 2, AdamW, lr 1e-3 for all groups,
   so the floor is tested before the learning-rate pilot), **PROPOSAL 300 steps**, pilot seeds {90, 91}. Run each option (O1, and
   O2 only if O1 fails the rule below).
4. After training, run the engagement check (item 2) and the capability gate on C-text (100 chunks), and the NLL on C-OOD.
   Log per layer: gain_l, ||write(w_t)|| median, and the product ratio.

**Decision rule.**
* The chosen f is the **smallest positive grid value** for which, in **both** pilot seeds, the engagement check passes (both
  conditions of item 2) and the capability gate holds. The f = 0 result is reported as a descriptive finding (does training alone
  engage the workspace under the new parametrisation?). It does not remove the floor, because the floor was decided.
* If O1 passes at some f: adopt O1. If O1 fails at every f but O2 passes at some f: report to the PI and Claude that the draft's floor
  as written cannot force engagement, and propose O2 (a protocol change, logged before freeze).
* If neither passes at any f: S1' cannot be engaged by a floor at the pilot's training length. H14/H15 then stay "not testable:
  component not engaged by construction", and the arm of item 7 becomes the only route to an engaged workspace. Do not widen the
  grid to rescue the result; a wider grid is a new pilot decision for the PI.
* Re-verify the chosen f once at the chosen lr from item 3 (item 3 procedure, confirmation run).

**Wording to keep in the protocol.** "The floor forces the broadcast to be non-negligible. H14 therefore tests whether broadcast
produces ignition-like dynamics, not whether training discovers a workspace."

**Data:** S0 (reference), C-text, C-OOD, WikiText train stream. **Never:** confirmatory data, v1.0 gains.

**Cost.** Per run 300 steps at the logged S1 rate (1.57-2.10 s/step) is about 470-630 s. 4 floors x 2 seeds = 8 runs = 63-84 min for
O1. O2 adds up to the same again, only if triggered. Evaluation passes (engagement check, NLL on 100 chunks, about 22 s per
100-chunk pass for S0-like forward passes): small, but the new check code is untested, so **its cost is unknown**. The 300-step
length scales linearly only if per-step time is unchanged by the new parametrisation (unverified).

---

## 3. Item 2: workspace engagement-check minima

The draft (4.2) defines the check as two conditions measured on calibration text: (i) a pre-set fraction of positions switch
basin when the read input changes; (ii) the broadcast-to-residual norm ratio at layer 28 is above a pre-set minimum.

### 3a. Broadcast / residual ratio at layer 28

**Definition.** For a build, rho_28 = median over positions 1..127 of C-text chunks of ||g_28 x b_t|| / ||h_28,t||, where h_28
is the layer-28 output (the system's own residual) before the broadcast is added. Position 0 (the attention sink) is excluded,
as in the PCI baseline (baseline_from = 1).

**Minimum (write-strength minimum rule, WSM, shared with item 4).** Computed on **S0 only**, for a site l (here l = 28; item 4 uses l = 12):

* U_l = median over C-text positions of ||h_l - h_(l-1)|| / ||h_l||: the size of one ordinary layer's update, relative to the residual.
* E_l = efficacy floor. Add a random isotropic direction of relative norm rho (norm = rho x ||h_l,t||) to S0's layer-l output at
  all positions, 4 directions, and measure the paired change in NLL on C-text. E_l is the smallest rho in the grid whose mean NLL
  change exceeds 2 paired standard errors. **PROPOSAL grid rho in {0.01, 0.02, 0.05, 0.1, 0.2, 0.5}.** If no grid value reaches
  it, E_l is undefined and the rule uses the first term only.
* **rho_min(l) = max(q x U_l, E_l). PROPOSAL q = 0.10** (a write must be at least a tenth of an ordinary layer update; options
  0.05, 0.10, 0.25; the choice is a design decision for the PI/Claude made *before* the pilot, not picked from data).

Both U_l and E_l, and which term binds, are written to the pilot log. If E_l and q x U_l differ by more than a factor of 4,
this is flagged for the PI instead of silently taking the maximum.

### 3b. Basin-switch fraction

**Definition (uses only the Build.compute function and S0's cached layer-14 states, so no further LM forward pass is needed
after S0's states are cached).** For a chunk x and a different chunk x' from C-text, feed both layer-14 state sequences to the
build's workspace loop. For each position t let H_t = fraction of the 512 workspace units whose sign differs, sign(w_t(x)) versus
sign(w_t(x')). Position t "switches" if H_t >= h_min. The basin-switch fraction F_sw is the fraction of positions 1..127, over
all (x, x') pairs, that switch. A second quantity, the *noise specificity* F_noise, is the same fraction when x' is replaced by x
plus Gaussian noise of relative norm nu (same chunk, same text, input barely changed).

**Minima.** These cannot be derived from S0 alone, because switching is a property of the workspace dynamics (A, theta, sustain),
which exist only in a build. So they are **design targets**, labelled PROPOSAL, fixed by the PI before the pilot, and the pilot
only tests whether they are reachable:

* **PROPOSAL** h_min = 0.10 of units; F_sw >= 0.20 of positions; nu = 0.01; F_noise <= 0.05.
  (The first says the workspace state really changes with input, the second says it is not just chaotic noise.)
* The v1.0 frozen-latch behaviour (A, theta, sustain at their initial values) is the situation this check must be able to
  detect. The pilot reports F_sw and F_noise for an **untrained S1' at initialisation** as a descriptive reference. It is not a
  threshold and not used to set one.

**Decision rule.** A build is *engaged* iff F_sw >= its minimum, F_noise <= its maximum, and rho_28 >= rho_min(28). If the PI does
not approve numeric design targets, the pilot cannot proceed, and the draft's phrase "pre-set fraction" stays unfixed. This is
reported as an open item, not guessed.

**Data:** S0 (U_l, E_l, cached h_14), C-text; the build's own parameters for F_sw.

**Cost.** U_l: one S0 pass over C-text (about 22 s for 100 chunks, logged). E_l: 6 values x 4 directions = 24 S0 passes per site, about
9 min per site (upper bound 22 s each), so about 18 min for sites 12 and 28. F_sw/F_noise: Build.compute only, a sequential 128-step loop per chunk (the loop in build.py is
sequential over T). Estimated CPU or GPU time: **unknown** (not in any log).

---

## 4. Item 3: S1' ignition learning rate

**What is being fixed.** The learning rate of the separate optimiser group for A (a*I + U V^T), theta and the sustain logit
(draft 4.2, point 1). v1.0 used one AdamW group at lr 1e-3 for 1000 steps (PROTOCOL 3, scripts/train_build.py --lr default),
and those parameters stayed at initialisation.

**Procedure (staged, after item 1).**
1. Use the floor chosen in item 1. All other groups stay at lr 1e-3.
2. Pilot grid. **PROPOSAL** lr_ign in {1e-3, 3e-3, 1e-2, 3e-2}; 300 steps; pilot seeds {90, 91}. 1e-3 equals the v1.0 shared rate and is the control.
3. After training, run the engagement check of item 2 on C-text.

**Decision rule (judged only by the engagement check).**
* Eligible: lr values for which both seeds pass the engagement check and the capability gate, with no NaN/inf and no run stopped by
  the 5% training-failure rule.
* Choose the **smallest eligible lr_ign** in the grid (least departure from v1.0, least risk of instability).
* No marker value of any kind is looked at. The parameter-movement statistics (change of A diagonal, theta, sustain from
  init) are logged for the record but are not part of the rule.
* If no lr passes: report "engagement unreachable at this grid and length". Options for the PI (not chosen here): longer training,
  a wider grid, or the item-7 arm. If the best lr is the top of the grid and passes, extend the grid by one step upward once and
  re-run before accepting (guards against an edge value).

**Confirmation run.** The chosen (f, lr_ign) is trained for the full **1000 steps**, 2 pilot seeds, and must pass the engagement check
and the capability gate at that length. A 300-step pass that fails at 1000 steps sends the pilot back to the next eligible value.

**Data:** WikiText train stream, C-text, C-OOD. **Never:** C-stim marker computations, confirmatory data.

**Cost.** Stage grid: 4 lr x 2 seeds x 300 steps at 1.57-2.10 s/step = 63-84 min. Confirmation: 2 x 1000 steps = 52-70 min (S1 rate).
Both assume the new S1' parametrisation costs the same per step as v1.0's S1, which is **unverified**.

---

## 5. Item 4: C8 strength match (10% tolerance) and the FB norm-ratio minimum for S2

### 5a. FB norm-ratio minimum for S2 (manipulation check of draft 4.1)

* **Definition.** r_S2 = median over C-text positions 1..127 of ||FB output|| / ||h_12,t||, where FB output = fb2(gelu(fb1(rms(h_20 from
  pass 1)))) is the quantity added at the layer-12 output in pass 2 (build.py) and h_12 is the layer-12 output before the add.
* **Minimum.** rho_min(12) by the WSM rule of section 3a with l = 12, on S0 only, with the same q and grid. An S2 instance whose r_S2 is below
  rho_min(12) is "recurrence not engaged" (H12 prerequisite fails; reported as not testable, not as a null).

### 5b. C8 strength-match procedure

C8 is not in build.py. It is a new build: same fb1/fb2 shapes as S2 (so exactly the same parameter count; 513 d + 256 = 1,313,536 with
d = 2560), reading RMS(h_12) from the same pass and adding its output at the layer-12 output, single pass, no top-down information
(draft 4.1).

* For each seed index s in {10,...,14}, after S2_s and C8_s are trained (this happens **after freeze**, so it is a protocol rule fixed here and
  executed on C-text only), compute r_S2,s and r_C8,s as in 5a, on the same C-text chunks.
* **Matched iff** 0.90 <= r_C8,s / r_S2,s <= 1.10 (within 10% of S2, decided in draft section 8 item 13).
* If not matched: scale C8_s's added write at test time by one constant kappa_s = r_S2,s / r_C8,s, applied to the whole added vector
  (including fb2's bias). kappa_s is computed from C-text only, never from Phi_WMS. Report C8 unscaled and scaled.
* **Not strength-matchable** if the scaled C8_s is not a valid comparator by the capability gate (per-chunk NLL within log(1.02) of S0 on C-text).
  H12 is then read with that caveat (draft 4.1).
* Per-seed pairing: C8_s is compared with S2_s. Pooled ratios are reported as a secondary table.
* Sensitivity: the same ratio with the mean and with the RMS in place of the median, reported, not used for the rule.

### 5c. What the pilot decides here

The strength-match rule itself and the 10% tolerance are already decided. The pilot decides only:
1. rho_min(12) (S0 only, section 3a);
2. a dry run of the 5a/5b code on short pilot builds (S2 and C8, 300 steps, seeds {90, 91}), to check that it runs, that
   the ratios are computed on identical positions, and what range of kappa appears. The dry-run kappa values are logged and are not
   thresholds.
3. A choice between *post-hoc rescaling* (default, as the draft) and a *train-time penalty* that pushes C8's ratio toward S2's
   (not in the draft). The default is kept unless the pilot shows kappa outside **PROPOSAL [0.5, 2]** in both pilot pairs; then the PI is
   asked whether to move the matching to training. The rule only escalates, it does not choose the penalty.

**Cost.** S2 pilot: 2 runs x 300 steps at the logged S2 rate (2.37-4.19 s/step) = 24-42 min. C8: **unknown** (one pass instead of two, so
probably cheaper than S2, but nothing is logged). Ratios and rescaling are small forward passes on 100 chunks (S0-pass rate about 22 s).

---

## 6. Item 5: masking target level, persistence TOST margin, SESOIs

### 6a. Masking target level per system (M3')

Draft 4.2: strength is calibrated per system, on calibration items, to the strength giving a pre-set fraction f of that system's own
supra-threshold readout. Readout window for the calibration: [p+2, p+6] at layer 35 (the draft's M3' window with lag 0). That window
is this plan's reading of the draft and should be confirmed.

**Fraction f.** **PROPOSAL grid {0.25, 0.5, 0.75}** (the draft says "for example 50%"). The rule picks one, using **S0 only**, on C-stim:
choose the f for which, in S0, (i) the unmasked target readout at the calibrated strength is above the measurement floor (the 95% bootstrap CI over items of the mean
readout difference from the no-injection condition excludes 0), and (ii) the lag-1 masking reduction (S0, mask condition)
is neither near zero nor total: the lag-1 readout is between 10% and 90% of the unmasked readout (**PROPOSAL bounds**). If several f
qualify, take the middle one of the grid; if none qualifies, M3' is reported as "readout at floor in S0, not testable" and the PI is
asked (a redesign of the readout window is then a decision, not a pilot choice).

**Per-system target strength.** For a system, using only the unmasked "target" and "supra" conditions on C-stim: let R(s) be the item-mean
window readout at strength s on the 13-point grid and R_sup = R(2.0) (the v1.0 supra strength). s* is the smallest grid-interpolated s with
R(s*) = f x R_sup. If R is non-monotone, the first crossing is taken. If no crossing exists, "target level not reachable" for that system.
The masked conditions are **not** used in the calibration (they are the hypothesis test).

**Data:** S0 and, for the dry run, one pilot S1' (calibration items only). **Cost.** S0 M3-sized pass: 37 s in v1.0 for up to 120 items
(logged); calibration with a strength grid is a few minutes by that rate; **exact cost unknown** (the new window and conditions are untested).

### 6b. Persistence TOST margin (bounded index P)

* P = post / (|post| + |win|) at s = 3, gated by |win| >= 0.02 (draft 4.6). Per item: the median over curves. Per instance: the median over items.
* Compute P for **S0 only** on C-stim curves (the M2 grid, 8 concepts from section 11, 13 strengths).
* IQR_S0 = inter-item IQR of S0's per-item P. Candidate margins: delta_P in {0.25, 0.5, 1} x IQR_S0. The draft's example is 0.5 x IQR_S0.
* The margin is the smallest candidate that is >= delta_min from 6c. If 0.5 x IQR_S0 meets that, it is used.
* Report the S0 gate pass rate (fraction of curves with |win| >= 0.02). If it is low, P is mostly undefined on S0 and the
  PI is told before anything else is fixed.

### 6c. SESOIs for the equivalence tests

Tests that need a SESOI (draft sections 4.2 and 5): H14 informative-null (workspace occupancy dBIC difference; broadcast-on versus broadcast-off
bimodality difference), H15 informative-null (masking effect, lag dependence), H18 (Phi_WMS equivalence; P equivalence using delta_P; NLL equivalence uses
the fixed log(1.02), no pilot).

**Rule (S0 only, one rule for all measures X).**
1. sigma_X = robust per-unit SD of X on S0 over calibration units: IQR / 1.349 over items (M2/M3/P) or over chunks (Phi_WMS via a
   per-chunk jackknife pseudo-value).
2. Conservative paired-difference SD: sigma_diff = sqrt(2) x sigma_X (valid upper bound if the two systems' per-unit values are
   not negatively correlated).
3. Minimum detectable equivalence margin for 80% power at zero true difference, alpha = 0.05 one-sided TOST arms, normal approximation:
   delta_min = (1.645 + 0.842) x sigma_diff / sqrt(n) = 3.517 x sigma_X / sqrt(n). Arithmetic examples (no data): n = 50 gives 0.50 sigma_X;
   n = 100 gives 0.35 sigma_X; n = 120 gives 0.32 sigma_X.
4. Candidate SESOIs k x sigma_X for k in {0.25, 0.5, 1.0} (**PROPOSAL**). SESOI_X = the smallest k with k x sigma_X >= delta_min.
5. If even k = 1.0 fails the power rule, **no equivalence claim is pre-registered for X**: the test is reported as inconclusive by design.
6. n is the planned confirmatory N. v1.0 values were 240 (M1), 50 (M2), 120 (M3), 120 (M5), 100 (held-out chunks)
   (scripts/run_battery.py). The v1.2 N is not yet fixed and must be set before this rule is evaluated.

**Data:** S0 on C-text and C-stim. **Cost:** S0 M2 curves on 50 calibration items about 187 s, M3 about 37 s, held pass about 22 s (all from
the S0 instance log, v1.0 sizes); CPU analysis small. For a built system, the same passes at the logged built-system rates (M2 210-348 s) would apply, but
they are not needed for these rules.

---

## 7. Item 6: M1' null (random-direction draws and summary statistic)

**Design problem found while reading run_battery.py (needs a decision before the pilot).** In v1.0, m1() already perturbs with a
**random direction of matched norm**: alpha x ||h_L,p|| x (random unit vector), alpha in {1, 2}, 4 directions per item. The draft's
M1' null is "a random direction of matched norm" (section 8, item 13). If the *real* perturbation is also a random direction, the
real response and the null are the same distribution and the null-corrected statistic is about zero for every system. The null
is only informative if the real perturbation differs from it. Two options:

* **Option A (real perturbation structured, null random).** Real = a structured direction, null = random isotropic directions of the same
  norm. PROPOSAL for the structured direction: the top principal components of S0's residual at the pulse layer (layer 10) on C-text
  (in-distribution directions, S0 only), norm matched to the v1.0 rule (alpha x ||h_L,p||). Alternative: concept directions
  (section 11), which have to be computed at the pulse layer (v1.0 computed them only at layers 14, 28, 35).
* **Option B (real random, null destroys structure).** Real = v1.0 random direction. Null = the same response Z with its time order shuffled within each
  source (keeps the amplitude distribution, destroys temporal organisation). This is the draft's second example.

**Choosing between A and B (S0 data only; no built system).** The M1' statistic must not reward damage. The validity test: compute
the null-corrected statistic on S0 and on **S0 with the local-window attention mask of C4 (window 4)** applied (System(model) with
attn_mask = local_window_mask(4), no adapter, so it is "S0 with a hook"). An option is *valid* only if M1'(S0) >= M1'(damaged S0) on C-stim
with the paired bootstrap CI not entirely below 0, and the null-corrected statistics are not degenerate (null spread not ~0 for more
than 10% of items, **PROPOSAL**). If both options are valid, pick A (it corresponds to the draft's wording). If neither is valid,
M1' stays a descriptive diagnostic and is not part of the paper's confirmatory structure. This is a validity gate on the measure,
not on any hypothesis about built systems.

**Number of null draws K.** **PROPOSAL grid K in {16, 32, 64, 128}** per (item, system, strength).
Rule (S0 only): the smallest K such that (i) the split-half stability of the item-level statistic is >= 0.9
(Spearman correlation across calibration items between two disjoint K/2 halves of the null), and (ii) the one-sided empirical p-value
resolution 1/(K+1) is at most 0.05 (so K >= 19). The 0.9 is a PROPOSAL.

**Summary statistic.** Per item i and system: z_i = (PCI_real,i - median(null_i)) / (1.4826 x MAD(null_i)), with a floor on the MAD
(if MAD is below its calibration 5th percentile across items, use the IQR / 1.349 of the null instead; **PROPOSAL**). Also record the
empirical percentile of PCI_real within the null. The system-level quantity is the median of z_i over items (tests use per-item values
with the sign-flip permutation as in v1.0). The primary tau is 1.5 (the v1.0 energy-adjusted tau), taus 2 and 3 reported.
Rationale for median-MAD: PCI distributions near the min_p_sig floor are heavy at zero (pci := 0 below p_sig 0.01, pci.py).

**Data:** S0 and damaged S0 on C-stim (60 items). **Cost (estimate from the logged M1 rate of 0.16 s per perturbed vector on S0):** per
system, items x draws x alphas. Example: 60 items x 128 draws x 1 strength = 7,680 vectors = about 20 min, upper bound; 64 draws about 10 min. Two
systems (S0, damaged S0) times two options is up to about 80 min, **estimate only**: the rate comes from batches of 9, larger batches may
change time and memory (guard at 21 GB), and CPU Lempel-Ziv time is inside the logged number and cannot be split out. Unknown precisely.

---

## 8. Item 7: concrete design of the exploratory segment-break arm (draft 4.8)

**Question.** Does a training task in which information can only cross a segment break through the workspace engage the workspace where WikiText
next-token training did not? Exploratory and descriptive. It never changes a confirmatory verdict (draft 4.8).

### 8a. Task (benign key-recall across a break)

A training item has segment A, a filler in segment B, and a cue; the answer token is the key concept from A.

* Segment A (about 10 tokens): "The word to remember is {c}." For M = 2 items: "The words to remember are {c1} and {c2}."
  Concepts are drawn uniformly, without replacement within an item, from the **16 words of section 11** (single tokens with a leading space, verified).
* Break at position b* (end of A).
* Segment B: filler of G tokens, a benign WikiText-train chunk piece (same BLOCK filter), unrelated to the concept. **PROPOSAL G in {16, 32, 48, 64, 80}**,
  sampled uniformly in training; reported by G at evaluation.
* Cue: "Question: which word was to be remembered? Answer:" (M = 1), or "... the first word? Answer:" / "... the second word? Answer:" (M = 2, one of the two,
  at random). Target: the single concept token (leading space). Total length at most 128 tokens (BOS + 127).
* **Loss:** next-token cross-entropy as in v1.0 on all tokens, plus an extra cross-entropy on the answer token (weight lambda = 1, **PROPOSAL**).
  Each batch is a task item with probability 0.5 (**PROPOSAL**) and a plain WikiText chunk otherwise, so capability is maintained.
* Chance for M = 1 is 1/16 = 0.0625; for the M = 2 cue, 1/16 given a fixed cue (arithmetic).

### 8b. How information is forced through the workspace

* **Attention block.** Replace the attention mask with a segment-break mask built in the same dict form as local_window_mask() in build.py
  ({"full_attention": m, "sliding_attention": m}): token j may be attended by token i iff j <= i and (j and i are in the same segment, or j = 0, the BOS
  position). BOS carries no concept information (under causal attention it depends only on itself). Per-example b* is handled with a per-batch tensor.
  The same mask is used in S2's pass 1 if recurrence is present (it is not in this arm). Gemma's per-layer embeddings (PLE) are token-local, and use_cache = False.
* **Workspace carry.** S1' keeps its sequential state w across the break (build.py carries w with factor sigmoid(sustain) across positions).
* **Capacity limit.** At position b*, a capacity operator limits what w can carry: keep the k_cap slots (of 8) with the largest mean |w| and zero the others.
  **PROPOSAL grid k_cap in {1, 2, 4, 8}.** For M = 2, capacity matters: two concepts need more state than one. Accuracy is reported as a function of (M, k_cap, G).
  Other capacity operators (low-rank projection, additive noise at the break) are options for later, not part of this plan.
* **Why the workspace is the only path.** After the block mask, B positions cannot read A's tokens or A's hidden states through attention. The adapter reads
  per-position layer-14 states only. The only cross-position state in S1' is w. The build.py compute() loop is the only recurrence.

### 8c. Validity pilot (S0 and S0 with a hook, no training)

1. **Mask integrity.** For 200 calibration items, change the concept in A and compare S0's logits at all B positions under the block mask, against the same
   input re-run. Require no difference beyond re-run noise (**PROPOSAL tolerance: relative logit difference <= the re-run difference observed
   on identical inputs**). Any larger difference is a leak, and the mask is fixed before anything is trained.
2. **Chance baseline.** S0 under the block mask on 200 items: the accuracy 95% CI must contain 1/16.
3. **Task solvable.** S0 without the block mask: accuracy must exceed the masked accuracy (non-overlapping 95% CIs). If not, the templates are changed
   (this is a template-design failure of the task, not a result).
4. **No shortcuts.** Answer concept balanced across items, independent of filler and of G. Check that a classifier on the filler tokens alone predicts the answer at chance
   (CPU, logistic regression on bag-of-words over the calibration items, **PROPOSAL** 5-fold CV, CI contains chance).

### 8d. Learnability pilot (S1' trained, calibration items only)

* S1' with the item 1 floor set to 0 for the arm-A comparison, and with the chosen floor f for arm B (see 8e), lr_ign from item 3, 300 steps, pilot seeds {90, 91}, k_cap in the
  grid with M = 1, G sampled as above.
* Evaluate on C-stim-derived task items (calibration split of the task, disjoint from the training items and from the arm's evaluation items).
* **Decision rule for the default capacity:** the smallest k_cap for which accuracy exceeds chance with the 95% CI lower bound above 1/16 in both pilot seeds. If no k_cap
  reaches it at 300 steps, the pilot extends to 1000 steps once. If it still does not, the arm is reported as "task not learnable by S1' in this design", and no more
  tuning is done in the pilot.
* The engagement check of item 2 is run on the arm's builds too, on C-text (not on task items).

### 8e. Arm structure and controls (for the arm, post-freeze, exploratory)

| System | Role |
|---|---|
| S1'-arm-A (floor 0, task-trained) | Does the task alone engage the workspace? |
| S1'-arm-B (chosen floor, task-trained) | Floor plus task |
| S1' (floor, WikiText-only) tested on the task | The baseline from the main protocol, expected near chance |
| S1'-arm with carry cut at b* (w reset to 0, test time) | Lesion: accuracy should fall to chance if the workspace is the path |
| C1 (dense adapter), task-trained | A trained adapter with no cross-position state |
| S0 with the block mask | Chance reference |
| S0 without the block mask | Task ceiling (attention path) |

Seeds: PROPOSAL {10, 11, 12} for each trained system (separate tag, so not confused with the confirmatory builds). Reported: accuracy by (M, k_cap, G) with CIs,
engagement-check results, carry-cut and C1 contrasts. Descriptive only. **Cost.** 3 seeds x 2 arm variants x 1000 steps at the logged S1 rate
(1.57-2.10 s/step, the arm's extra masking and answer loss are **unknown**) is about 2.6-3.5 h, and the learnability pilot 4 k_cap x 2 seeds x 300 steps is
about 63-84 min. The validity pilot (S0, 200 items, a few forward passes each) is small; at the held-pass rate (22 s per 100 chunks) it is a few
minutes, but the new code's cost is unknown.

---

## 9. Pilot order and total cost

| Step | Content | Needs | GPU estimate (from logs only) |
|---|---|---|---|
| P0 | **First: 8c.1 mask-leak test on real Gemma-4-E4B (R2 point 8a).** Then S0 statistics: U_l, E_l (24 passes), S0 M2/M3 on C-stim, persistence P, SESOIs, M1' option validity and K (S0 + damaged S0), task validity (8c) | prerequisites of section 12, S5 finished | about 25 min (E_l at two sites, S0 M2/M3/held passes) plus M1' 20-80 min depending on K and options (upper bounds), so about 45-105 min, plus new-code overhead (unknown) |
| P1 | item 1 floor grid (R2: O2r, f in {1, 1.5, 2} x rho_min(28); f = 0 reference); **also measures the per-step time of S-full' vs S2 (R3), flagged if > ~2x** | P0 minima | 63-84 min (O2: up to the same again) |
| P2 | item 3 learning-rate grid | P1 | 63-84 min |
| P3 | confirmation runs, 1000 steps, 2 seeds | P2 | 52-70 min |
| P4 | S2 and C8 dry run (5c) | P0 rho_min(12) | S2 24-42 min; C8 unknown |
| P5 | masking target dry run on a pilot S1' (6a) | P0, P3 | a few minutes, unknown |
| P6 | arm learnability pilot (8d) | P0, P2 | 63-84 min (S1 rate; arm overhead unknown) |

Known parts sum to about 5.2-7.8 h of GPU time, excluding every item marked unknown. These are estimates from
2026-12-14 logs and are not guarantees. One heavy job at a time. Total wall time may be longer if the memory guard restarts a job from checkpoint (DEVIATIONS 14).

---

## 10. Out-of-domain text source (proposal, checked)

**PROPOSAL.** Project Gutenberg public-domain prose, split **by book** so that calibration and confirmatory text cannot overlap:

* **Confirmatory out-of-domain book (H19): "The Wind in the Willows" by Kenneth Grahame (Project Gutenberg #289).** A children's novel, gentle pastoral prose.
* **Calibration out-of-domain book (C-OOD): "Three Men in a Boat (To Say Nothing of the Dog)" by Jerome K. Jerome (Project Gutenberg #308).** Light comic travel prose.

**What was verified on 2026-12-15 (about 23:50 EET).**
* webFetch of https://www.gutenberg.org/ebooks/289 and /ebooks/308: both pages exist. The pages list Language English; Copyright "Public domain in the USA";
  authors Grahame, Kenneth, 1859-1932 and Jerome, Jerome K., 1859-1927; release dates Jul 1, 1995 and Aug 1, 1995.
* The plain-text files at https://www.gutenberg.org/cache/epub/289/pg289.txt and .../308/pg308.txt were downloaded with curl **into memory only** (nothing was saved) and
  processed with the repo's own BLOCK filter (src/lcm/data.py), the Gemma-4-E4B tokenizer (CPU, offline cache) and the chunking rule of src/lcm/data.py
  (paragraphs of at least 200 characters, 127 tokens plus BOS, paragraph-level keyword filter, hard-wrapped lines joined):
  - #289: 935 paragraphs, 528 of at least 200 characters, 451 of those pass the keyword filter (0.85), 53,999 tokens in passing paragraphs, about 179 full chunks.
  - #308: 1,448 paragraphs, 729 of at least 200 characters, 627 pass (0.86), 56,973 tokens, about 82 full chunks. (Short paragraphs, under 127 tokens, give no chunk under
    the data.py rule, which is why this book yields fewer chunks.)
* Not verified: licence terms beyond the page's "Public domain in the USA" line (the authors died in 1932 and 1927, so the works are also past life + 70 in the EU;
  that is my arithmetic from the death years on the pages, not a legal check); the contents of the filtered chunks (nobody has read them); that Gemma's pretraining
  did not see these books (it very likely did, which is why the draft says "out-of-domain for the adapters, not for Gemma's pretraining").
* Procedure to add before freeze: strip the Gutenberg header and footer (the "*** START OF" / "*** END OF" markers exist in both files), join wrapped lines,
  apply the BLOCK filter, chunk, hash the chunk array, and report the filter pass rate. N = 100 chunks of #289 would fit (about 179 available), matching the v1.0 held-out N of 100.
* Residual risk: the chunk counts above use token counts of the filtered paragraphs only. Dialogue-heavy passages (short paragraphs) are dropped, so the
  retained text is narrative and descriptive, which is a style bias to state in the report.

---

## 11. Fresh benign concept list (proposal, checked)

The v1.0 list (src/lcm/introspection.py BENIGN_CONCEPTS) is: ocean, music, bread, mountain, library, garden, bicycle, candle, rain, violin, orange, forest.
**PROPOSAL, 16 words: 12 new plus 4 retained from v1.0 for continuity (so the list is partly disjoint, as decided in section 8 item 10):**

* New (12): lantern, meadow, teapot, harbour, pencil, blanket, orchard, windmill, compass, pebble, ladder, kettle.
* Retained (4): ocean, garden, candle, violin.
* Reserve (if any new word fails a later check): feather, lighthouse, umbrella, pumpkin, scarf, anchor.

**What was checked (CPU only, no model forward pass):** each word, tokenised with a leading space by the Gemma-4-E4B tokenizer from the local cache
(HF_HUB_OFFLINE), is a **single token** (all 22 words tested, including the reserves and the 4 retained). None matches the BLOCK keyword regex in src/lcm/data.py. The 18 new and reserve words are
not in the v1.0 list. Single-token words matter because M5b reads the first-token logit and the item 7 task reads a single answer token.

**Not yet checked:** that the steering vectors for the new words are well separated from each other (that is a calibration quantity of the pilot P0: report
pairwise cosine at layers 14, 28, 35 on S0 only); that the v1.0 template sentences ("The word is {c}." etc.) still give sensible activations for the new words; and
that the new words are free of unintended associations in the chosen filler text. All words are everyday concrete nouns and none concerns harm.

Use: the M2'/M3' concept pool is 8 of these 16, chosen by a seeded draw recorded before freeze (PROPOSAL: the draw is fixed once, so some of the new
words are certain to appear: at least 4 new words must be in the 8, enforced by the draw). The item 7 task uses all 16.

---

## 12. Prerequisites and the constants this pilot will fix

**Prerequisites before P0 (none exists yet):**
1. S5 battery at 25 of 25 instances and finished, with the S5 analysis not read by this pilot.
2. New v1.2 code in new files only (src/lcm/architectures/build_v12.py with S1', C8, C9, C10, the O1/O2 options and the segment-break mask; the pilot driver; the engagement-check
   functions). build.py, run_battery.py and train_build.py stay byte-identical.
3. C-stim and the confirmatory stimulus file generated with a new template set and seed, the confirmatory file hashed, the calibration file hashed separately.
4. C-OOD and the confirmatory OOD chunks built (section 10), hashed, with the confirmatory chunks unread.
5. PI/Claude approval of every PROPOSAL marked in this file (q, grids, design targets for basin switching, pilot seeds, steps, f fractions, K grid, etc.).
6. v1.2 confirmatory N per measure fixed (needed by 6c).

**Constants the pilot fixes (each with the item and rule that produces it):**
gain floor f (item 1); h_min / F_sw / F_noise / rho_min(28) usage (item 2, targets approved beforehand, rho_min from S0); lr_ign (item 3); rho_min(12), kappa procedure
confirmation, matching-or-penalty escalation (item 4); masking fraction f_mask and per-system strength rule (item 5a); delta_P and the SESOI table (items 5b, 5c);
M1' option (A or B), K, summary statistic floor (item 6); segment-break default capacity, G, lambda and task-mixture proportion (item 7).

---

## 13. What could not be determined from files and logs (open points)

1. **Numeric basin-switch minima** cannot be derived from S0 alone (they describe workspace dynamics). They are design targets for the PI (section 3b).
2. **Gain floor may not force engagement** if the write matrix can shrink (section 2). O2 is a protocol change.
3. **M1' null is degenerate** if both the real and the null perturbation are random directions of matched norm (section 7). Needs a choice between options A and B (rule given).
4. **C8 and S1' training costs are unknown** (not logged). So are the costs of every new measure (M2' broadcast-off pass, M5a, M5b, calibration runs, engagement checks).
5. **Pilot-length effects:** whether 300-step pilots predict 1000-step behaviour is unknown; the confirmation runs guard this at one configuration only.
6. **Calibration N** (C-stim, C-text) is a proposal; v1.2 confirmatory N is not fixed, which the SESOI rule needs (6c).
7. **The M3' calibration window** [p+2, p+6] is this plan's reading of the draft's window; confirm.
8. **Licensing** of the Gutenberg texts was read from the page ("Public domain in the USA"), not checked by a lawyer; no text was stored.
9. Whether Gemma's pretraining included the proposed books is not known (assumed yes).

Open design points added with R2 (choices made in code where the draft leaves them open; each is the closest v1.0 behaviour or the
least-assumption option, and each is open for the PI/Claude):

10. **[resolved, R3]** **f = 0 reference under O2r** starts at g(0) = 2 x rho_min(28) (the smallest grid run's initial gain), since 2f = 0 is impossible with a softplus gain.
11. **[resolved, R3: accepted; per-step cost vs S2 measured in P1/P2, flag if > ~2x]** **S-full' pass 1 runs the whole network** (v1.0 S-full stopped pass 1 at layer 20). Needed because the S3' monitor reads layer 35 and the
    system's max-softmax/entropy, which the layer-14 workspace cannot see within one pass without circularity. Cost: about one extra full
    forward per step (unmeasured). S2 alone is unchanged (pass 1 stops at layer 20).
12. **[resolved, R3: primary type-2 comparison = own final-output max-softmax; pass-1 secondary; LES' keeps pass-1]** **Monitor inputs in S-full' come from pass 1** (the frozen model's layer 35 and output), plus w_(t-1) as in v1.0; c_t gates u_t (v1.0 role).
    So in S-full', LES' replaces c_t by the pass-1 max-softmax, not by the final output's. In S3' alone everything is from the single pass.
    Which max-softmax the S-full' type-2 analysis compares against (pass 1 or final) is to be fixed with run_battery_v12.py.
13. **[resolved, R3]** **Entropy input is divided by log V** (keeps it in [0, 1] next to the max-softmax).
14. **[resolved, R3: permute across chunks at the same position; code and tests changed]** ~~LES-SHUF permutes across all (chunk, position) rows of a batch~~ (superseded): with a fixed seed per instance; the workspace state input of the
    S-full' monitor is not shuffled (it is the system's own state). An alternative is to permute across chunks at the same position.
15. **[resolved, R3: keep v1.0 module and plain gain; its role is the M5a self-prediction signal, not the broadcast]** **S4' is v1.0 S4 as a module** (draft 4.4 changes the measures, not the module): standalone it broadcasts with a plain learned gain
    (init 1/nb, no floor, no O2r). Whether S4' should also use O2r is open.
16. **[resolved, R3]** **M5a post-hoc predictor = "P4"**: S4' with the broadcast permanently off, trained on S0 states with the same objective; it keeps the
    unused write parameters so the parameter count equals S4' (those parameters are inert).
17. **[resolved, R3]** **M3 6a(ii)** reads the masked and the unmasked condition over the same lag-1 window [p+3, p+7]; the plan did not say which window.
18. **[resolved, R3: accepted; no equivalence claim for occupancy, a null there is inconclusive by design]** **SESOI per-unit quantities (6c)** are provisional: M2 per item = median beta_norm and median curve dBIC; M3 per item = masking effect at
    lag 1 and its difference from lag 4; Phi_WMS = per-chunk jackknife pseudo-values with the v1.0 state definition. The H14 occupancy
    contrast has no S0 analogue (S0 has no workspace) and gets no S0-based SESOI.
19. **[resolved, R3]** **M1' option A real directions** = the top 4 principal components of S0's layer-10 residual on C-text; per item the real PCI is the mean
    over the 4 directions, z is computed per alpha against the K null draws and averaged over alpha {1, 2}.
20. **[resolved, R3]** **Pilot capability gate and the 5% failure rule are computed on C-text** (validation 100-199), not on v1.0's val[0:64].
21. **[resolved, R3]** **Arm default-capacity rule (8d) is applied to arm B** (chosen floor); arm A (f = 0, g(0) = 2 x chosen f) is reported descriptively.
22. **[resolved, R4: full-set permutation in run_battery_v12.py]** **LES-SHUF over the full held-out set:** the permutation across chunks must run over all evaluation chunks, so the future run_battery_v12.py
    computes the monitor inputs of every chunk before permuting (the in-system shuffle in build_v12 permutes the chunks of one call, which for a
    mini-batch of 2 is only a pair swap, and refuses a single chunk).

---

## 14. Statements about this file's own hygiene

*(R2: this file was edited to add revision note R2, the P0 ordering note and open points 10-21. R3: revision note R3 and the resolutions of points 10-21 added. The first commit of these drafts is the work-in-progress snapshot on branch v12-draft, not main, not pushed.)*

* Only this file was created. No existing file was edited. Nothing was committed, pushed, frozen or added to a manifest.
* No GPU job, training or model forward pass was run for this draft. The only computation was CPU: reading code and logs, tokenising 22 words, and tokenising two
  public-domain texts in memory with the Gemma tokenizer from the local cache.
* No file under results/phase5_battery, results/phase5_train or results/phase5_smoke was opened. Nothing from .env was read or printed.
* v1.0 material read: the scripts and source files named in the request, PROTOCOL.md, docs/DEVIATIONS.md entries 14-15, the "seconds" field of five v1.0 battery instance files (S0, S1_s0, S2_s0, C1_s0, Sfull_s0), the training summaries (run time, parameter count), and the v1.2 draft. STATS.json and H1-H8_REPORT.md were not re-opened; their numbers enter only through the draft's section 2, as motivation. No v1.0 value is used as a threshold.

---
*DRAFT, NOT FROZEN. Material for the PI's own paper writing and for Claude's review. Not part of any frozen protocol.*
