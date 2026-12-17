# R11 / P1c: write-back diagnostic pre-registration (DRAFT, NOT FROZEN, NOT RUN)

> Status: **DRAFT, NOT FROZEN.** Nothing in this file has been run. No forward pass, training or evaluation has been done for it.
> Drafted 2026-12-17, about 20:40 EET (Europe/Tallinn), on branch v12-draft at 8d13bda, at Shahab Anbarjafari's (PI) delegation.
> It changes no existing document, script, result or manifest. It does not edit docs/R10_P1b_PREREG.md
> (sha256 9a8ecb0064bbcead9f7b357af4d6a479b9a1ceab81d1540b53b0656eef908fe0), the frozen v1.0/v1.1 files, or docs/FREEZE_v1.0_PASSES.md.
> Items marked **OPEN** need Dot's review and Shahab's decision before any freeze.
> Scope: engineering and measurement only. **Subjective experience: undetermined; current experiments test functional indicators only.**

## 0. Purpose

P1c is an **evaluation-only diagnostic**. It asks whether the capability cost of the P1b write-back comes from the
**magnitude** of the injected write-back, from its **content**, or from both.

- It is **not** a consciousness test. It cannot create, restore or upgrade any pass, for any hypothesis or marker.
- No training, no optimiser step, no EMA update. Frozen P1b checkpoints are loaded and only test-time interventions are applied.
- Calibration data only (section 3). The confirmatory stimulus set, the confirmatory OOD set and held-out chunks are not used.

## 1. Background: P1 FAIL and P1b outcome (ii)

- **P1 (kept on record as FAIL):** results/pilot_v12/P1_floor.json, chosen_f = null. Peak F_sw 0.0194 against F_sw >= 0.20.
- **P1b (R10, training with mixture centring; kept on record as outcome (ii), a FAIL of the joint rule, no floor chosen):**
  results/pilot_v12_p1b/P1b_floor.json (written 2026-12-17 19:50:04 EET, committed in 8d13bda). Engagement passed in all 8 runs,
  but the capability gate (mean paired dNLL to S0 <= log(1.02) = 0.0198) failed in all 8.
  - f = 0, seed 90: F_sw 0.8033, dNLL 0.0900 (95% chunk-bootstrap CI 0.0305-0.1687).
  - f = 0.140559, seed 90: F_sw 0.9874, dNLL 5.3254 (CI 4.7488-5.9424).
  - Capability margin: 0.0198.
  - Write-back-off sanity check (broadcast=False): max |dNLL| vs S0 = 0.0 in all 8 runs. So the cost appears only when the
    write-back is injected.
- Earlier descriptive result (centring_frozen.json, R10 section 1a): test-time centring of P1 builds trained without centring
  gave F_sw 0.983-0.989 with dNLL 1.57-6.27. R10 read this as the write path having co-adapted to a near-constant w.

## 2. Where the write-back enters (code at 8d13bda, src/lcm/architectures/build_v12.py)

- **Read:** the workspace reads the layer-14 output (L_r = 14) through a forward pre-hook on layer 15 (l.497-503).
- **Workspace and write:** _compute_ws computes u = inp(m - mu) with the frozen refitted mu (centre_mixture=True in the P1b
  checkpoints), iterates w, and sets the raw write b = write(Wst) (l.410). b is None when broadcast=False (l.411).
- **Injection:** a forward hook on every decoder layer l from **L_b = 28 to NL - 1** replaces the layer output h by h + add
  (l.505-516). Under O2r (write_mode "rel", used by P1b):
  add_l,t = g_l * (||h_l,t|| / sqrt(d)) * rms(b_t), with ||h_l,t|| detached (broadcast_add, l.86-100).
  So ||add_l,t|| / ||h_l,t|| = g_l (within about 1e-6), and at a fixed layer and position the injected **norm is set by the gain and
  the residual, while the write b_t sets only the direction**. Gemma-4-E4B gives 14 broadcast layers (the P1b gain lists have 14 entries), l = 28..41.
- The injection is computed per position from that position's b_t and h_l,t. Later layers see the modified residual, so the
  injected vector at layer l > 28 depends on earlier injections in the same forward pass.
- diag["bc_add@l"] and diag["bc_res@l"] log ||add|| and ||h|| per layer l and position.

**Consequence for the design.** Because O2r fixes ||add|| relative to ||h||, a shuffled write changes the direction of the
injection and, by itself, not its norm. The shuffled arm therefore replaces the injected vector directly (section 4), and the
realised norms are logged to verify the match.

## 3. Checkpoints and data

**Checkpoints** (results/pilot_v12_p1b/checkpoints/, gitignored, local on the Mac; sha256 recorded here for identification):

| Checkpoint | Role | sha256 |
|---|---|---|
| P1b_f0_s90.pt | f = 0 reference, seed 90 (smallest P1b cost) | 41f4bf9e9844af14147a59e85001877039013fc0cae34fc85605a9df663f9633 |
| P1b_f0.140559_s90.pt | high-floor checkpoint, f = 0.140559 = 2 x rho_min(28), seed 90 (largest P1b cost) | 0edf4d800aca491700778ca0484f3e19d4aaff21005f1810b3064e442e188d5c |

- The high-floor checkpoint is **OPEN for Dot to confirm**. Alternative: f = 0.140559, seed 91 (F_sw 0.9389, dNLL 3.8845), or both seeds.
- Both checkpoints are loaded with their stored frozen mu (mu_frozen, fit_subset "[100,150)"). The driver asserts that mu is unchanged.

**Dev slice.** data/wikitext_val_200x128.npy has 200 chunks. v1.2 calibration text (C-text) is **[100,200)**
(docs/CALIBRATION_PILOT_v1.2.md l.393). Chunks [0,100) are the v1.0 battery held-out and are not used.
C-text is split into the mu-refit range **[100,150)** and the P1b evaluation range **[150,200)**.
- **Proposal: dev slice = [100,150), 50 chunks.** It is disjoint from eval [150,200).
- It is **not** disjoint from the mu-refit range, because no other calibration chunks exist: [100,150) is exactly the range on which
  each checkpoint's mu was refitted. The diagnostic does not refit mu, and mu is a fixed vector, but the dev slice is therefore not
  independent of the centring fit. This is stated as a limitation.
- **OPEN for Dot:** confirm [100,150), or choose a subset (for example [100,125) or [125,150), 25 chunks), or accept that no
  calibration slice disjoint from both ranges exists.
- S0 reference for the dev slice: ctx.cache['s0'] is rebuilt for exactly [100,150), with the same assertions as
  pilot_p1b_v12.set_eval_slice (tokens equal the file slice; S0 NLL equals S0 NLL recomputed directly; paired chunk IDs and order).

## 4. Arms (test-time interventions on frozen checkpoints)

All arms use identical inputs: the same 50 dev chunks, in file order, in batches of BS = 2, same dtype (bf16) and device (MPS).

| Arm | Definition |
|---|---|
| **off** | broadcast=False (b = None), the existing write-back-off switch. **Must be bit-identical to S0**: per-chunk NLL equal to S0 for every dev chunk, and logits equal to S0 (torch.equal). Asserted; if it fails, the run stops and is reported as an implementation failure. |
| **learned, scale s** in {0, 0.25, 0.5, 1.0} | The injected vector at every broadcast layer l and position t is replaced by s * add_l,t, where add_l,t is the checkpoint's own learned injection. s = 1.0 must reproduce the unmodified checkpoint (asserted, bit-identical logits). s = 0 injects nothing and is expected to equal off (asserted). |
| **shuffled, scale s** in {0.25, 0.5, 1.0} | At every broadcast layer l and position t, the injected vector is the **donor's** learned injection from a separate dev example, taken at the **same layer l and the same position t**, rescaled so that its norm equals s * ||add_l,t|| of the recipient at that layer and position. |

**Shuffled donors.**
- Donor map: a fixed derangement of the 50 dev chunks (no chunk is its own donor), drawn once with seed 20261217 and written to the
  expectations file before any forward pass.
- Donor injections are recorded in a first pass of the unmodified checkpoint (scale 1.0) over the dev slice, storing add_l,t for
  every broadcast layer. In the shuffled pass, the recipient's hook injects the rescaled donor vector instead of its own.
  Because later layers depend on earlier injections, the donor vectors come from the donor's own unmodified trajectory. This is
  the intended "content from another example" intervention; it is recorded as a design choice. **OPEN for Dot:** confirm this
  donor definition, or prefer donors taken at the same layer from the donor run with the recipient's earlier injections (not proposed).
- Donor matching is by position index, including position 0.
- **Norm logging:** for every arm, layer and position, the realised ||injected|| and ||h_l,t|| are logged. The match criterion:
  for each layer and position with t >= 1, | ||injected_shuffled|| - s * ||add_learned|| | / (s * ||add_learned||) <= 1e-3 in at least
  99% of entries; positions where the learned norm is below 1e-6 are excluded and counted. If the criterion fails, the shuffled arm
  is reported as "norm match failed" and is not interpreted.
- Realised cosine between the learned and the shuffled injected vectors, per layer, is reported as a check that donors differ in direction.

## 5. Outcomes (all descriptive; none is a gate)

For each checkpoint and arm, on the dev slice:
1. **Paired chunk loss:** dNLL = mean over the 50 dev chunks of (per-chunk mean token NLL of the arm - S0), with a 95% paired
   bootstrap CI over chunks (10,000 resamples, seed 20261217), as in P1b. Article-cluster bootstrap reported beside it if article labels are available.
2. **Paired learned-minus-shuffled contrast** at each s in {0.25, 0.5, 1.0}: per-chunk NLL(learned, s) - NLL(shuffled, s), mean and
   95% chunk-bootstrap CI.
3. **F_sw, F_noise:** engagement_v12.basin_switch (l.95-104), unchanged: F_sw compares w(x) with w(x') of the adjacent batch
   (pairing v2 with wraparound, as P1b, on 25 batches), F_noise compares w(x) with w(x + noise), nu 0.01, h_min 0.10, positions >= 1.
   **Code fact:** basin_switch calls build.compute on cached S0 layer-14 states and never runs the language model or the broadcast
   hooks. A test-time change to the write-back therefore **cannot change F_sw or F_noise**. They are computed once per checkpoint and
   reported for every arm as an invariance check (must be identical across arms). **OPEN for Dot:** confirm that this invariance check
   is what is wanted, or define a switching measure that depends on the write-back.
4. **rho_28:** median over batch and positions >= 1 of ||bc_add|| / ||bc_res|| at layer 28 (engagement_v12.median_ratio), per arm.
   Under O2r this is s * g_28 for the learned arms.
5. **Token-level KL vs off (separate outcome):** for each dev chunk, the mean over predicted positions of
   KL(p_off(.|x_<t) || p_arm(.|x_<t)) on next-token distributions, computed in float32 from the logits. Reported as the mean over
   chunks with a chunk-bootstrap CI, for each arm, and as the learned-minus-shuffled difference at matched s.

## 6. Competing predictions and falsifiers (written before any data)

Let C_L(s) be the learned arm's dNLL at scale s and C_S(s) the shuffled arm's dNLL at scale s, per checkpoint.
"Exceeds" means the 95% chunk-bootstrap CI of the paired difference excludes 0. "Close" is reported descriptively as the ratio C_S(s) / C_L(s), with its chunk-bootstrap CI; no equivalence margin is pre-set.
- **OPEN for Dot:** whether to pre-set an equivalence margin.

- **Magnitude hypothesis.** The cost comes from how large the injection is, not from what it carries.
  - Prediction: C_L(s) rises with s (C_L(0.25) < C_L(0.5) < C_L(1.0)), and at each s the shuffled cost is close to the learned cost.
  - Falsifier: at s = 1.0, C_L exceeds C_S (paired CI above 0), or C_L does not rise with s.
- **Content hypothesis.** The cost comes from the learned content of the injection.
  - Prediction: at matched norm, C_L(s) exceeds C_S(s), at least at s = 1.0, and the gap grows with s.
  - Falsifier: at s = 1.0, C_L does not exceed C_S.
- **Mixed case.** C_L rises with s **and** C_L exceeds C_S at matched norm. Both magnitude and content contribute. Reported as mixed.
- **Null / uninformative case.** C_L(1.0) on the dev slice is at or below the margin 0.0198, or its CI includes 0: the dev slice does
  not reproduce the P1b cost, and the diagnostic is reported as uninformative for that checkpoint. Also null if neither the scale
  trend nor the learned-shuffled gap is present while the cost is reproduced; reported as "neither prediction supported".
- Token KL vs off is reported alongside and read the same way (KL_L(s) vs KL_S(s)); a disagreement between dNLL and KL is reported, not resolved by choosing one.
- Each checkpoint is read separately. The two checkpoints are not pooled.

## 7. Inert guard

If, at a scale s where the cost disappears (C_L(s) <= 0.0198, or the paired CI of C_L(s) includes 0), switching has collapsed,
the result is recorded as **"mechanism inert"**, not as success. Because F_sw cannot change with a write-back intervention
(section 5, item 3), this guard cannot trigger through F_sw as computed by the current code. It is kept in the record, and a
write-back-dependent switching measure would be needed for it to be operative. **OPEN for Dot.**
A low cost at small s is never read as a pass of the capability gate for any hypothesis.

## 8. Decision use

- The result informs a **future R11 fix candidate** (read-centred / write-uncentred, or another write-back change). Any such
  candidate needs its **own pre-registration**, with its own predictions, before it is trained or evaluated.
- P1c changes no threshold, test, gate or verdict for any existing hypothesis. P1 stays FAIL; P1b stays outcome (ii), FAIL of the
  joint rule, no floor chosen. H6 stays "pass, pending C8 control".
- Results on the dev slice [100,150) are not compared numerically with P1b results on [150,200) as if they were the same items;
  the P1b numbers are context only.

## 9. Expectations (timestamped; to be frozen before any forward pass)

To be copied to results/pilot_v12_p1c_writeback/EXPECTATIONS.md and frozen (committed, with sha256) **before any forward pass**,
only on Shahab's go-ahead after Dot's review.

- Expectations written: **[TIMESTAMP PLACEHOLDER - filled at freeze on Shahab's go]**
- Donor derangement seed: 20261217; donor map to be written into the expectations file at freeze.
- Expected implementation checks: off bit-identical to S0; learned s = 1.0 bit-identical to the unmodified checkpoint; learned
  s = 0 equal to off; F_sw and F_noise identical across arms; shuffled norm-match criterion met.
- Predictions: section 6, unchanged at freeze unless Dot's review changes them before any data exist.

## 10. Compute estimate (evaluation only)

From the P1b run (results/pilot_v12_p1b/run.log, wall 7693 s for 8 train+eval runs plus 2 untrained references and 8 replays):
- Training took 3237 s in total. Each trained run's non-training overhead (mu refit, evaluation on 50 chunks including the
  write-back-off pass, C-OOD, save) was 30-163 s, mean 82 s.
- After the last training run (18:47:06 to 19:50:04 EET, 3778 s) the driver evaluated 10 builds; that is about 380 s per
  evaluation, much slower than during the runs, probably because of machine load.
- P1c: 2 checkpoints x (1 donor-recording pass + off + 4 learned scales + 3 shuffled scales) = 18 passes over 50 chunks, plus
  S0 references, plus logit storage for KL.
  - At 30-80 s per pass: about 10-25 min.
  - At the slow post-run rate (about 380 s per pass): about 2 h.
  - **Estimate: about 15 min to 2 h**, one heavy job at a time, MPS watermarks 0.8/0.6, LCM_MEM_LIMIT_GB=21, nohup, results written per arm.

## 11. Open items for Dot

1. High-floor checkpoint: P1b_f0.140559_s90 (proposed), or seed 91, or both seeds.
2. Dev slice: [100,150), 50 chunks (proposed). It overlaps the mu-refit range; no calibration slice is disjoint from both ranges.
3. Shuffled donor definition: donor injections from the donor's own unmodified trajectory (proposed).
4. F_sw / F_noise are invariant to write-back interventions in the current code; confirm reporting them as an invariance check.
5. Inert guard is not operative through F_sw as currently computed.
6. Whether to pre-set an equivalence margin for "shuffled close to learned".

Subjective experience: undetermined; current experiments test functional indicators only.
