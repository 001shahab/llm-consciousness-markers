# R11 / P1c: write-back diagnostic pre-registration (DRAFT, NOT FROZEN, NOT RUN)

> Status: **DRAFT, NOT FROZEN, NOT RUN.** Nothing in this file has been run. No forward pass, training or evaluation has been done for it.
> Drafted 2026-12-17, about 20:40 EET (Europe/Tallinn), on branch v12-draft at 8d13bda, at Shahab Anbarjafari's (PI) delegation.
> Revised 2026-12-17, about 21:05 EET, to incorporate Dot's review (21:00); still draft, unfrozen, not run.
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

## 2. Where the write-back enters (code at ad0613c, src/lcm/architectures/build_v12.py; unchanged since 8d13bda)

- **Read:** the workspace reads the layer-14 output (L_r = 14) through a forward pre-hook on layer 15 (l.497-503).
- **Workspace and write:** _compute_ws computes u = inp(m - mu) with the frozen refitted mu (centre_mixture=True in the P1b
  checkpoints), iterates w, and sets the raw write b = write(Wst) (l.410). b is None when broadcast=False (l.411).
- **Injection:** a forward hook on every decoder layer l from **L_b = 28 to NL - 1** replaces the layer output h by h + add
  (l.505-516). Under O2r (write_mode "rel", used by P1b), the exact formula in code (broadcast_add, l.86-100) is:

  **add_l,t = g_l * (||h_l,t|| / sqrt(d)) * b_t / sqrt(mean(b_t^2) + eps)**

  where ||h_l,t|| is detached, mean(b_t^2) is the mean over the d coordinates of b_t, and eps = O2_EPS = 1e-12 (l.64).
  In code: bn = b * rsqrt(b.pow(2).mean(-1, keepdim=True) + eps) (l.94); scale = h.detach().float().norm(dim=-1, keepdim=True) /
  sqrt(h.shape[-1]) (l.98); return g * scale * bn (l.99). add is computed in float32 and **cast to the working dtype of h (bf16)
  before it is added**: the hook returns h + add.to(h.dtype) (l.515).
  So ||add_l,t|| / ||h_l,t|| = g_l (within about 1e-6), and at a fixed layer and position the injected **norm is set by the gain and
  the residual, while the write b_t sets only the direction**. Gemma-4-E4B gives 14 broadcast layers (the P1b gain lists have 14 entries), l = 28..41.
- The injection is computed per position from that position's b_t and h_l,t. Later layers see the modified residual, so the
  injected vector at layer l > 28 depends on earlier injections in the same forward pass. In particular, the residual h_l,t at a
  later layer in a scaled run (scale s) is not the same as in the scale-1 run, so the injection at scale s is **not** s times the
  scale-1 injection.
- **Realised post-cast delta.** The tensor actually added to the residual stream is the post-cast delta
  delta_l,t = (h_l,t + add_l,t.to(h.dtype)) - h_l,t, evaluated in float32 from the bf16 values. All norm matching and all norm and
  cosine logging in this diagnostic use these realised post-cast deltas, not the float32 add before the cast.
- diag["bc_add@l"] and diag["bc_res@l"] log ||add|| (before the cast) and ||h|| per layer l and position; they are logged as
  auxiliary values only.

**Consequence for the design.** Because O2r fixes ||add|| relative to ||h||, a shuffled write changes the direction of the
injection and, by itself, not its norm. The shuffled arm therefore replaces the injected vector directly (section 4), and the
realised post-cast norms are logged to verify the match.

## 3. Checkpoints and data

**Checkpoints** (results/pilot_v12_p1b/checkpoints/, gitignored, local on the Mac; sha256 recorded here for identification):

| Checkpoint | Role | sha256 |
|---|---|---|
| P1b_f0_s90.pt | f = 0 reference, seed 90 (smallest P1b cost) | 41f4bf9e9844af14147a59e85001877039013fc0cae34fc85605a9df663f9633 |
| P1b_f0.140559_s90.pt | high-floor checkpoint, f = 0.140559 = 2 x rho_min(28), seed 90 (largest P1b cost) | 0edf4d800aca491700778ca0484f3e19d4aaff21005f1810b3064e442e188d5c |

- **Settled (Dot, 2026-12-17 21:00 review):** both seed-90 checkpoints above are kept. Seed 91 is not used.
- Both checkpoints are loaded with their stored frozen mu (mu_frozen, fit_subset "[100,150)"). The driver asserts that mu is unchanged.

**Dev slice.** data/wikitext_val_200x128.npy has 200 chunks. v1.2 calibration text (C-text) is **[100,200)**
(docs/CALIBRATION_PILOT_v1.2.md l.393). Chunks [0,100) are the v1.0 battery held-out and are not used.
C-text is split into the mu-refit range **[100,150)** and the P1b evaluation range **[150,200)**.
- **Settled (Dot, 2026-12-17 21:00 review): dev slice = [100,150), 50 chunks.** It is disjoint from eval [150,200).
- It is **not** disjoint from the mu-refit range, because no other calibration chunks exist: [100,150) is exactly the range on which
  each checkpoint's mu was refitted. The diagnostic does not refit mu, and mu is a fixed vector, but the dev slice is therefore not
  independent of the centring fit.
- All P1c results are therefore labelled **descriptive**, on a dev slice **reused for mu fitting**. They are not confirmatory and
  are not a held-out test of anything.
- S0 reference for the dev slice: ctx.cache['s0'] is rebuilt for exactly [100,150), with the same assertions as
  pilot_p1b_v12.set_eval_slice (tokens equal the file slice; S0 NLL equals S0 NLL recomputed directly; paired chunk IDs and order).

## 4. Arms (test-time interventions on frozen checkpoints)

All arms use identical inputs: the same 50 dev chunks, in file order, in batches of BS = 2, same dtype (bf16) and device (MPS).

| Arm | Definition |
|---|---|
| **off** | broadcast=False (b = None), the existing write-back-off switch. **Must be bit-identical to S0**: per-chunk NLL equal to S0 for every dev chunk, and logits equal to S0 (torch.equal). Asserted; if it fails, the run stops and is reported as an implementation failure. |
| **learned, scale s** in {0, 0.25, 0.5, 1.0} | The injected vector at every broadcast layer l and position t is replaced by s * add_l,t, where add_l,t is the checkpoint's own learned injection computed in that forward pass (so it reflects the residual modified by earlier scaled injections). s = 1.0 must reproduce the unmodified checkpoint (asserted, bit-identical logits). s = 0 injects nothing and is expected to equal off (asserted). The realised post-cast delta delta_L(s, l, t) is recorded for every l and t. |
| **shuffled, scale s** in {0.25, 0.5, 1.0} | At every broadcast layer l and position t, the injected vector has the **donor's** direction (donor learned injection from a separate dev example, same layer l, same position t), rescaled so that the **realised post-cast norm of the shuffled injection equals the recipient's realised post-cast learned norm at the same scale s, the same layer l and the same token t**, i.e. \|\|delta_S(s, l, t)\|\| = \|\|delta_L(s, l, t)\|\|. It is **not** matched to s times the recipient's scale-1 norm, because later h depends on earlier injections (section 2). |

**Shuffled donors.**
- Donor map: a fixed derangement of the 50 dev chunks (no chunk is its own donor), drawn once with seed 20261217 and written to the
  expectations file before any forward pass.
- Donor directions are recorded in a first pass of the unmodified checkpoint (scale 1.0) over the dev slice, storing the realised
  post-cast delta for every broadcast layer. In the shuffled pass, the recipient's hook injects the rescaled donor vector instead of
  its own. Because later layers depend on earlier injections, the donor vectors come from the donor's own unmodified trajectory. This is
  the intended "content from another example" intervention; it is recorded as a design choice.
- Donor matching is by position index, including position 0.
- **Norm matching on realised post-cast deltas:** the target for the shuffled injection at (s, l, t) is the recipient's realised
  post-cast learned norm \|\|delta_L(s, l, t)\|\|, recorded in the learned arm at that same s. The shuffled vector is formed in float32
  along the donor direction and cast to bf16 exactly as the hook does (add.to(h.dtype)); its realised post-cast norm is then measured.
  Because of bf16 rounding, the pre-cast scale factor is chosen (or adjusted by the smallest representable steps) so that the
  post-cast norm is as close as possible to the target; the realised post-cast norm is what is checked.
- **Norm logging and match criterion:** for every arm, layer and position, the realised post-cast \|\|delta\|\| and \|\|h_l,t\|\| are logged.
  For each s, layer and position with t >= 1, | \|\|delta_S(s, l, t)\|\| - \|\|delta_L(s, l, t)\|\| | / \|\|delta_L(s, l, t)\|\| <= 1e-3 in at least
  99% of entries; positions where the learned norm is below 1e-6 are excluded and counted. If the criterion fails, the shuffled arm
  is reported as "norm match failed" and is not interpreted.
- **Coverage (logged):** coverage = fraction of (layer, position) entries that are valid, non-degenerate donor/recipient pairs
  (donor and recipient learned post-cast norms both >= 1e-6, donor direction defined), reported per layer, per scale and overall.
  Entries excluded from coverage are counted with the reason.
- **Donor-vs-learned cosine (logged):** the cosine between the recipient's realised post-cast learned delta and the realised
  post-cast shuffled (donor) delta, per (layer, position), reported as a distribution with quantiles (min, 5%, 25%, median, 75%, 95%, max)
  per layer and overall, for each scale and checkpoint.
- **Informativeness check:** if the donor and learned directions are near-parallel (cosine near 1) for most entries, the shuffled arm
  carries almost the same direction as the learned arm, and a null learned-minus-shuffled difference is **uninformative**: it cannot be
  read as evidence that direction/content does not matter. The cosine distribution is therefore reported before any interpretation, and
  a null result is labelled "uninformative (near-parallel donors)" when the donors are near-parallel (see section 6).

## 5. Outcomes (all descriptive; none is a gate)

For each checkpoint and arm, on the dev slice [100,150) (descriptive; reused for mu fitting):
1. **Paired chunk loss:** dNLL = mean over the 50 dev chunks of (per-chunk mean token NLL of the arm - S0), with a 95% paired
   bootstrap CI over chunks (10,000 resamples, seed 20261217), as in P1b. Article-cluster bootstrap reported beside it if article labels are available.
2. **Primary paired comparison: scale 1.0.** Per-chunk D(1.0) = NLL(learned, 1.0) - NLL(shuffled, 1.0), with its mean and 95%
   chunk-bootstrap CI, per checkpoint. **Secondary / descriptive:** the same learned-minus-shuffled contrast at s = 0.25 and s = 0.5,
   and the dose-response curves of C_L(s) and C_S(s) across scales. Secondary contrasts are descriptive and are not used to overturn
   the primary comparison.
3. **F_sw, F_noise (single checkpoint sanity check only):** engagement_v12.basin_switch (l.95-104), unchanged: F_sw compares w(x) with
   w(x') of the adjacent batch (pairing v2 with wraparound, as P1b, on 25 batches), F_noise compares w(x) with w(x + noise), nu 0.01,
   h_min 0.10, positions >= 1. **Code fact (confirmed by Dot, 2026-12-17 21:00 review):** basin_switch calls build.compute on cached S0
   layer-14 states (h14_x, h14_xp), which are upstream of the layer-28 write, and never runs the language model or the broadcast
   hooks. A test-time change to the write-back therefore **cannot change F_sw or F_noise**. They are computed **once per checkpoint**
   and reported as a **checkpoint sanity check** (the loaded checkpoint reproduces its recorded P1b F_sw / F_noise). They are not an
   outcome of the write-back intervention and not a guard. **No new switching metric is added** for this loss diagnostic.
4. **rho_28:** median over batch and positions >= 1 of ||bc_add|| / ||bc_res|| at layer 28 (engagement_v12.median_ratio), per arm,
   plus the same ratio on realised post-cast deltas.
5. **Token-level KL vs off (separate outcome):** for each dev chunk, the mean over predicted positions of
   KL(p_off(.|x_<t) || p_arm(.|x_<t)) on next-token distributions, computed in float32 from the logits. Reported as the mean over
   chunks with a chunk-bootstrap CI, for each arm, and as the learned-minus-shuffled difference at matched s (primary at s = 1.0).
   **Token KL vs off measures how much the output distribution changes; it cannot by itself establish that the write-back retains
   useful content.** Testing retained useful content would require a **separate pre-registered downstream task with a targeted
   swap/sham** intervention, which is not part of P1c.

## 6. Competing predictions and falsifiers (written before any data)

Let C_L(s) be the learned arm's dNLL at scale s and C_S(s) the shuffled arm's dNLL at scale s, per checkpoint, and
D(s) = C_L(s) - C_S(s) the mean paired learned-minus-shuffled difference. The **primary comparison is at s = 1.0**; s = 0.25 and
s = 0.5 are secondary and descriptive.
- **Direction/content matters (either sign).** If the 95% chunk-bootstrap CI of D(1.0) excludes 0, direction/content matters:
  - **D(1.0) > 0** (learned > shuffled): the learned direction is **more disruptive** than a shuffled direction of the same realised norm.
  - **D(1.0) < 0** (learned < shuffled): the learned direction is **less disruptive / more aligned** with the model than a shuffled
    direction of the same realised norm.
- **Inconclusive, not equivalence.** If the 95% CI of D(1.0) **crosses zero, the result is inconclusive**. It is **not** evidence of
  equivalence between learned and shuffled. No equivalence claim is made in this diagnostic unless an **absolute dNLL band** is
  pre-justified in writing before freeze. A ratio such as C_S(s) / C_L(s) near 1 (or a difference ratio near 0) is not used as an
  equivalence criterion, because ratios are unstable when the costs are small.
- **Magnitude hypothesis.** The cost comes from how large the injection is, not from what it carries.
  - Prediction: C_L(s) rises with s (C_L(0.25) < C_L(0.5) < C_L(1.0)), and the primary contrast D(1.0) is inconclusive with donors
    that are not near-parallel.
  - Falsifier: the primary CI of D(1.0) excludes 0 (either sign), or C_L does not rise with s.
- **Content hypothesis.** The cost depends on the direction/content of the injection.
  - Prediction: the primary CI of D(1.0) excludes 0 (either sign is informative; the sign is reported).
  - Falsifier: the primary CI of D(1.0) crosses 0, provided the informativeness check passes (donors not near-parallel).
- **Mixed case.** C_L rises with s **and** the primary CI of D(1.0) excludes 0. Both magnitude and direction/content contribute.
  Reported as mixed.
- **Null / uninformative cases.**
  - C_L(1.0) on the dev slice is at or below the margin 0.0198, or its CI includes 0: the dev slice does not reproduce the P1b cost,
    and the diagnostic is reported as uninformative for that checkpoint.
  - The primary CI of D(1.0) crosses 0 and donors are near-parallel by the logged cosine distribution: reported as
    "uninformative (near-parallel donors)", not as support for the magnitude hypothesis.
  - The primary CI of D(1.0) crosses 0, donors are not near-parallel, and C_L does not rise with s: reported as
    "neither prediction supported".
  - Norm match failed or coverage low: reported as an implementation/validity failure, not interpreted.
- Token KL vs off is reported alongside and read the same way (primary learned-minus-shuffled KL contrast at s = 1.0, either sign,
  CI crossing zero inconclusive); a disagreement between dNLL and KL is reported, not resolved by choosing one. KL is not read as
  evidence about retained useful content (section 5, item 5).
- Each checkpoint is read separately. The two checkpoints are not pooled.

## 7. Low-cost results

A low cost at small s is never read as a pass of the capability gate for any hypothesis, and never as success of the write-back.
F_sw and F_noise serve only as the single checkpoint sanity check of section 5, item 3, and are not used as an inert guard.

## 8. Decision use

- The result informs a **future R11 fix candidate** (read-centred / write-uncentred, or another write-back change). Any such
  candidate needs its **own pre-registration**, with its own predictions, before it is trained or evaluated.
- P1c changes no threshold, test, gate or verdict for any existing hypothesis. P1 stays FAIL; P1b stays outcome (ii), FAIL of the
  joint rule, no floor chosen. H6 stays "pass, pending C8 control".
- Results on the dev slice [100,150) are descriptive (reused for mu fitting) and are not compared numerically with P1b results on
  [150,200) as if they were the same items; the P1b numbers are context only.

## 9. Expectations (timestamped; to be frozen before any forward pass)

To be copied to results/pilot_v12_p1c_writeback/EXPECTATIONS.md and frozen (committed, with sha256) **before any forward pass**,
only on Shahab's go-ahead after Dot's review.

- Expectations written: **[TIMESTAMP PLACEHOLDER - filled at freeze on Shahab's go]**
- Donor derangement seed: 20261217; donor map to be written into the expectations file at freeze.
- Expected implementation checks: off bit-identical to S0; learned s = 1.0 bit-identical to the unmodified checkpoint; learned
  s = 0 equal to off; checkpoint sanity check F_sw / F_noise reproduces the recorded P1b values; shuffled norm-match criterion met on
  realised post-cast deltas against the recipient's realised learned norm at the same scale, layer and token; coverage and
  donor-vs-learned cosine distributions logged.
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

## 11. Open items before freeze

**Settled by Dot's review (2026-12-17 21:00):**
- Checkpoints: P1b_f0_s90 and P1b_f0.140559_s90 (both seed 90).
- Dev slice: [100,150), labelled descriptive and reused for mu fitting.
- F_sw / F_noise: a single checkpoint sanity check only, not an inert guard. No new switching metric for this loss diagnostic.
- Shuffled norm match: to the recipient's realised learned norm at the same scale, layer and token, on realised post-cast deltas,
  with coverage and donor-vs-learned cosines logged.
- Primary comparison: scale 1.0; either sign shows direction matters; a CI crossing zero is inconclusive, not equivalence.

**Remaining:**
1. Equivalence: whether to add a pre-justified **absolute dNLL band** before freeze, or to leave the diagnostic strictly
   directional / inconclusive (the current default: no equivalence claim).
2. Shahab's approval to freeze and to run.

Subjective experience: undetermined; current experiments test functional indicators only.
