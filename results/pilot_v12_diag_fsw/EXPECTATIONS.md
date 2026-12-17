# F_sw diagnostic: pre-registered expectations for the synthetic controls

Written BEFORE any diagnostic code was run. Scope approved by Shahab Anbarjafari (PI) 2026-12-17 13:40 EET.
Repo revision: v12-draft @ a2c39d5 (tracked files unchanged; this file and scripts/diag_fsw_v12.py are new and untracked).

## Metric under test (unchanged)
docs/CALIBRATION_PILOT_v1.2.md section 3b (lines 494-523): H_t = fraction of the 512 workspace units whose sign differs,
sign(w_t(x)) vs sign(w_t(x')); position t switches if H_t >= h_min = 0.10; F_sw = fraction of positions 1..127, over all
pairs, that switch. F_noise = same with x' = x + Gaussian noise of relative norm nu = 0.01.
Implementation: src/lcm/engagement_v12.py hamming_sign (l.72-74), switch_fraction (l.77-79), small_w_fraction (l.82-84),
relative_noise (l.87-91), basin_switch (l.94-104); constants H_MIN=0.10, F_SW_MIN=0.20, NU=0.01, F_NOISE_MAX=0.05,
BASELINE_FROM=1 (position 0 excluded), SMALL_W=0.05.

## Input format
switch_fraction(w1, w2) takes workspace-state tensors [B, T, W]. Controls use B = 2, T = 128, W = 512 (as S1').
basin_switch(build, h_x, h_xp) is also run end to end with a stub "build" whose compute(h) sets wstates = h (identity),
so the same function path as P1 (including relative_noise and position-0 exclusion) is exercised.
Base regime A: per-unit signs s_A random +-1 (fixed seed), magnitudes uniform in [0.5, 1.0], constant over t.

## Controls and expected outputs (derived from the definition above)
C1 known switching: w1 = regime A at all t. w2 = regime A for t < 64, regime B for t >= 64, where B = A with exactly 256 of
   512 unit signs flipped (fixed set). Both get matched small noise N(0, 0.01^2) per unit.
   Expected: H_t = 0 for t in 1..63, H_t = 0.5 exactly for t in 64..127. Switching positions = 64 of 127.
   EXPECTED F_sw = 64/127 = 0.50394 (>= 0.20, passes). Noise sd 0.01 << min |w| 0.5 so no noise-induced flips.
C2 no switching: w1 = regime A, w2 = regime A, each with independent N(0, 0.01^2) noise per unit.
   EXPECTED H_t = 0 at all t, F_sw = 0.0 (fails the 0.20 minimum, as it should).
C3 threshold boundary: as C1 but regime B flips 51 units (H = 51/512 = 0.0996 < 0.10) -> EXPECTED F_sw = 0.0;
   with 52 units (H = 0.1016 >= 0.10) -> EXPECTED F_sw = 64/127 = 0.50394.
C4 position-0 exclusion: w2 differs from w1 (256 flips) ONLY at t = 0 -> EXPECTED F_sw = 0.0.
C5 end-to-end basin_switch with identity stub build:
   (i) h_x = C1 w1, h_xp = C1 w2 -> EXPECTED F_sw = 0.50394; F_noise = 0.0 (relative noise nu = 0.01: per-unit sd about
   0.01 * RMS(w) ~ 0.008 << min |w| 0.5); frac_small_w = 0.0 (no |w| < 0.05).
   (ii) h_x = C2 w1, h_xp = C2 w2 -> EXPECTED F_sw = 0.0, F_noise = 0.0.
C6 near-zero units (checks the reported small-w caveat, not a criterion): regime A but magnitudes uniform in [0, 0.02];
   x' = x + independent N(0, 0.01^2). Sign flips are then frequent: EXPECTED H_t well above 0.10 at most positions and
   F_sw close to 1.0, frac_small_w = 1.0. (Shows sign() is fragile when |w| is near zero.)

Tolerance: C1-C5 must match exactly (deterministic up to the 50-sigma noise margin). C6 is qualitative (F_sw > 0.9).
Decision: if any of C1-C5 differs from the expected value, STOP: the metric/implementation is suspect and P1 checkpoints
are not inspected.

