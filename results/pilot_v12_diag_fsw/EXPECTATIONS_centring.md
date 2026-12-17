# Frozen-checkpoint centring comparison: expectations and decision-relevant thresholds

Written BEFORE the comparison was run. Read-only check agreed with Dot under Shahab's delegation, 2026-12-17.
Revision: v12-draft @ a2c39d5 plus untracked diagnostic scripts.

## Definitions (unchanged)
- F_sw, F_noise: docs/CALIBRATION_PILOT_v1.2.md section 3b; src/lcm/engagement_v12.py basin_switch (l.94-104), unchanged.
  Engagement needs F_sw >= 0.20 (h_min 0.10), F_noise <= 0.05 (nu 0.01), and rho_28 >= rho_min(28) = 0.07028.
- Capability gate: engagement_v12.capability_gate (l.135-137). Mean over chunks of (NLL_build - NLL_S0) <= log(1.02) = 0.019803.
  Reported with a 95% paired bootstrap CI over chunks: 10,000 resamples, seed 20261217.
- Items: evaluation subset data/wikitext_val_200x128.npy[150:200] (50 chunks) for F_sw, F_noise, rho28 and the gate.
  mu = mean of the candidate mixture m over [100:150], positions 1..127, as in offset_attribution.json.
  C-OOD: data/ood_v12/ood_calibration_pg308.npy, reported as NLL(build) - NLL(S0).
- Centring: a forward hook on build.inp subtracts mu from its input, so u = inp(m - mu) in the real full-model forward pass,
  and the broadcast affects the logits.

## Expected values
E1 Centring OFF replay on [150:200]: F_sw near the P1 values, all < 0.05. Capability gate fails for all 8 checkpoints,
   as in P1 on 100 chunks. This is descriptive only.
E2 Centring ON, trained checkpoints: F_sw close to the test-time what-if in offset_attribution.json (0.983-0.989 on the same
   eval items), expected >= 0.90 and >= 0.20. F_noise <= 0.05.
E3 Centring ON, untrained seed-90 build: F_sw stays near 0 (< 0.05), as in the what-if.
E4 Capability under centring ON: no prior measurement. No directional prediction. The gate threshold applies as stated.
E5 rho28: under O2r it is the gain, so it should be nearly unchanged by centring unless centring makes the write b ~ 0.

## Interpretation rules (fixed in advance)
- "Engagement reproduced" requires F_sw >= 0.20 and F_noise <= 0.05 and rho28 >= rho_min(28).
- "Capability preserved" requires mean paired dNLL <= log(1.02).
  - If the mean is above the margin but the 95% CI includes it, report "fails; CI includes the margin", not a pass.
  - If the mean is below the margin but the CI extends above it, report "passes on the point estimate; CI does not exclude a miss".
  - A miss within noise is NOT equivalence.
- All results are a test-time intervention on models trained without centring. They are descriptive and select no floor.

