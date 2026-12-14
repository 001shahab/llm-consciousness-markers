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
