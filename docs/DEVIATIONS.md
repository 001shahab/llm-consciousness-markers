# Deviations and implementation decisions (log)

Entries before the v1.0 freeze are calibration decisions taken on validation systems only (toy networks, Pythia, S0).
None of them was informed by any built system (S1–S4 do not exist yet).

1. **2026-12-14: Framing.** Per the PI, the study is constructive: build theory-derived modules and show the
   functional signatures. Hypotheses are directional and are reported whichever way they come out. No claim about
   phenomenal consciousness. The earlier draft's CIS/ConsBench content is not used.
2. **2026-12-14: Residual-stream capture.** In transformers 5.27.1 with Gemma 4, `output_hidden_states` did not match our
   hook capture (max abs difference 114.9 in the hook probe). The perturbation was visible downstream but not in the
   HF-recorded state of the perturbed layer, so HF records the pre-hook output. All measures therefore use
   `hooks.layer_outputs` (our own hooks, registered after the perturbation hook).
3. **2026-12-14: Toy-network settings for M1 validation** (drive SD 0.02, coupling gain g = 0.95, 8 pulsed units,
   amplitude 2, τ = 3) were picked after a short exploratory grid (logged in this session). At larger drive noise or
   with chaotic gain, responses fell below threshold for every network class, which made the comparison
   uninformative.
4. **2026-12-14: Minimum-response rule for M1.** If fewer than 1% of the entries are significant, PCI := 0 ("no
   response"). Added after toy exploration showed that entropy-normalised LZ is unstable and inflated (> 1) when only a
   handful of entries are significant.
5. **2026-12-14: Gemma 4 loading.** `AutoModelForCausalLM` returns `Gemma4ForConditionalGeneration` (7.94 B params
   including vision/audio towers, about 15.9 GB in bf16 on MPS). Only the text decoder (`model.language_model.layers`, 42 layers) is
   hooked.


## Pre-freeze calibration and implementation decisions (Phase 2, before v1.0 freeze)

All entries below were decided before any built system was trained for analysis. The only built-system data seen were
the engineering smoke runs in entry 15 (4 training steps, quarter-size battery), which check that code runs.

6. **2026-12-14: M1 thresholds.** Primary τ = 1.5; τ = 2 and τ = 3 are sensitivity analyses. Reason: on Gemma S0, τ = 3
   floors the measure (94.7% of PCI values are 0), while τ = 1.5 gives a non-degenerate range (S0 about 0.17–0.19).
7. **2026-12-14: H1 has no fixed cutoff.** H1 is judged at matched response energy (residual of one pooled OLS of PCI on
   log10 energy) and against explicit matched controls (S0, C1, C2 untrained, C3 shuffled). Reason: on Pythia the
   weight-shuffled model scored the highest PCI, so a raw PCI level or the clinical PCI* cutoff (Casarotto et al. 2016)
   cannot be read as an indicator in LLMs.
8. **2026-12-14: Bimodality measure.** 1-D GMM ΔBIC (1 vs 2 components) is the primary bimodality statistic for M2; the
   bimodality coefficient is secondary. Reason: on the bistable toy network GMM ΔBIC detected bimodality (30.3) where BC
   did not.
9. **2026-12-14: M2 readout gate.** Curves whose window-readout range is < 0.02 are not fitted. 0.02 ≈ geometric mean of
   the Phase-1 random-direction readout (0.0028) and concept readout (0.1257) on S0.
10. **2026-12-14: H2 criterion.** H2 is judged on bimodality and persistence, not sigmoid shape. Reason: S0 already gives
    steep logistic fits (median β_norm 3.03, 90% of curves with ΔBIC > 10), so sigmoid shape does not separate systems.
11. **2026-12-14: Implementation choices fixed in PROTOCOL v1.0.** S2 uses one extra pass (n = 1) for compute reasons;
    4-bit quantisation is dropped from C5 (8-bit only); M5 uses Yes/No logits rather than sampled text; layer roles
    scale with depth (L_r = round(NL/3), L_b = round(2NL/3), L_lo = round(2NL/7), L_hi = round(10NL/21)); C4 restricts
    attention via Gemma 4's dict attention mask (a full-causal dict mask reproduced the default logits exactly, max diff
    0.0; the 4-position window changed them); LES clamps the S3 confidence to its training EMA mean. Benign stimuli
    were expanded to 240 items (stimuli/benign_v2.jsonl).
12. **2026-12-14: M4 degenerate-confidence rule.** If confidence takes a single value (LES by construction), the type-2
    ROC is the chance diagonal and the meta-d′ MLE is unidentifiable (the smoke run returned a meaningless meta-d′ of
    5.04 and M-ratio of 1.46 for LES). Rule: meta-d′ := 0 and M-ratio := 0 in that case; the type-2 AUROC is reported
    for all systems.
13. **2026-12-14: H8 as non-inferiority.** H8 ("no capability cost") is tested as one-sided non-inferiority (NLL not
    worse than S0 by more than log 1.02) instead of two-sided TOST, which stays as a secondary result. Reason: the
    smoke run showed that WikiText-trained adapters lower in-domain held-out NLL, and an improvement is not a
    capability cost. Caveat written into the protocol: held-out text is in-domain.
14. **2026-12-14: Memory safety (engineering incident).** At 12:28 (Europe/Tallinn) the Mac had a kernel panic
    (watchdog timeout) during the first feasibility run (batch 4 training, no MPS memory caps). Mitigations, which do not
    change any measure: PYTORCH_MPS_HIGH_WATERMARK_RATIO = 0.8 and LOW = 0.6; an in-script guard that stops at 21 GB MPS
    driver memory; scripts/run_safe.sh refuses to start a second heavy job; batch 2 with 2-step gradient
    accumulation (effective batch 4); resumable checkpoints every 100 steps; per-instance resumable battery.
15. **2026-12-14: Engineering smoke runs (tag smoke, not analysed or reported).** Feasibility (S-full B2×T128 0.29 s/step
    at 19.75 GB driver memory), 4-step training of S-full, C1 and S2, and a quarter-size battery of S0, S-full, C1, S2,
    C2, C3, C4, LES and C5 (seed 0). They were used only to debug code (entries 12 and 13 came from this) and to
    estimate run time. Their files are under checkpoints/smoke, results/phase3_train/smoke and results/smoke_battery.

## Post-freeze deviations (v1.0)

16. **2026-12-14: Orchestration only.** Added scripts/pipeline.sh, which runs train_build.py, run_battery.py and
    analyze_battery.py one after another with the same memory caps as run_safe.sh. analyze_battery.py also prints
    progress timestamps. No measure, statistic or setting changed. Observed training speed is about 1.67 s per optimiser step
    (S1), so about 28 min per run, slower than the feasibility estimate.
