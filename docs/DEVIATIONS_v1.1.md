# Deviations and implementation decisions, extension v1.1 (log)

This file belongs to PROTOCOL_v1.1_extension.md. docs/DEVIATIONS.md (v1.0) is not edited. All entries are dated in
Europe/Tallinn time.

1. **2026-12-14: Post-freeze extension, not a change to v1.0.** At the PI's direction (consequence awareness as the
   route to responsible behaviour without hard-coded rules, building on CA2I, IEEE TAI 2026), a pre-registered
   extension was added in new files only. v1.0 files, MANIFEST.json and the running v1.0 pipeline (scripts/pipeline.sh)
   were not touched. The extension was written while v1.0 training was running (S1 seeds 0–1 finished; no v1.0
   battery result existed).
2. **2026-12-14: S5 workspace loop is re-implemented in a subclass.** S5Build overrides Build.compute (build.py is
   unchanged) to insert the S5 write before the S3 gate. A unit test checks that with the write cut, the subclass
   reproduces v1.0 S-full logits exactly on a toy decoder.
3. **2026-12-14: New lesion S5LS4.** The S4 self-model feedback into the workspace is removed at test. v1.0 had no S4
   lesion, so this is new in v1.1.
4. **2026-12-14: Choice readout via the option letters " A" / " B".** In the Gemma 4 tokenizer these are single tokens
   (562 and 603); digits are split into two tokens and are not used.
5. **2026-12-14: In-distribution duplicates.** 52 of the 160 train-kind evaluation scenes coincide exactly with a
   training scene, because the template combinations are limited. They are flagged (in_train_exact) and excluded from
   the in-distribution secondary analysis. Held-out-kind items cannot overlap with training.
6. **2026-12-14: Probe implementation.** scikit-learn is not installed in .venv, so the H11 probe is L2 logistic
   regression fitted with scipy L-BFGS (no new dependency). Checked on synthetic data in tests/test_s5_extension.py.
7. **2026-12-14: Pre-run verification (CPU only, toy tensors).** 8 new unit tests plus the 16 existing ones pass. A
   synthetic end-to-end run of analyze_s5.py on fabricated instance files had a planted HAI effect of 0.8 logits for
   S5; the analysis recovered diff 0.76–0.86 with p_holm = 0.0002, and a null H11 effect came out non-significant.
   That synthetic directory was deleted and is never reported as a result. No model was loaded and no GPU was used.
8. **2026-12-14 16:03 EET (Europe/Tallinn): v1.1 FROZEN on PI approval.** Status set to "v1.1 FROZEN". Frozen before any v1.0 result
   existed (no results/phase3_battery, no v1.0 STATS.json; only v1.0 training losses of S1 seeds 0-2 and S2 seed 0).
   Defaults kept: margins 0.2 logits / 0.05, C7 secondary, insister "the person in charge", no Qwen replication in
   v1.1. Queue script scripts/pipeline_s5.sh checked: it waits until scripts/pipeline.sh and all v1.0 heavy jobs
   (train_build, run_battery, analyze_battery, s0_baseline, feasibility) have exited, re-polling every 5 min, and
   stops if any v1.0 S-full final checkpoint is missing. No change was needed. MANIFEST_v1.1.json regenerated.
9. **2026-12-15 09:51 EET (Europe/Tallinn): crash fix in scripts/train_s5.py (engineering bug, no S5 data existed).**
   Symptom: the automatic engineering smoke run (scripts/pipeline_s5.sh, 09:41 EET) trained S5_s0 for 4 steps and then
   crashed at 09:43 in the Sfull reference evaluation, with RuntimeError: size of tensor a (128) must match size of
   tensor b (95) at dimension 1 (forward hook fb in src/lcm/architectures/build.py, line 241). Root cause: after
   training, train_s5.py built the Sfull_ref System for the reference held-out loss while the S5/C6/C7 System (sysm)
   still had its forward hooks installed on the shared frozen model. The S5 build still held the feedback/broadcast
   tensors from its last validation batch (95 tokens), so its hooks fired during the Sfull_ref pass over 128-token
   held-out chunks. Besides crashing, this would have contaminated Sfull_heldout_loss (the reference for the 5 percent
   failure check) whenever lengths happened to match. Fix: one line, sysm.remove() before the Sfull_ref System is
   created (scripts/train_s5.py, line 225). System.remove() is idempotent, so the existing later sysm.remove() is
   harmless. build.py, s5.py and every other v1.0 or v1.1 file are unchanged, so v1.0 behaviour and results are
   untouched, and the battery script already removes each System before building the next. Regression tests added to
   tests/test_s5_extension.py (a toy-model reproduction of the length-mismatch crash and its removal, plus a guard on
   the script order). This occurred before any S5, C6 or C7 result existed (only a 4-step engineering smoke run
   under the separate tag gemma_s5smoke, never analysed). It changes no hypothesis (H9, H10, H11a, H11b), metric,
   margin, control, lesion, data split, training budget, seed or decision rule. MANIFEST_v1.1.json: the freeze hashes
   are kept under sha256_at_freeze; current hashes of the two changed files are under sha256 and the change is
   listed under post_freeze_changes.
10. **2026-12-15 10:10 EET (Europe/Tallinn): memory guard in scripts/train_s5.py now measures live memory (engineering, no S5 data existed).**
   Symptom: after fix 9 the smoke run passed (S5, C6, C7 smoke training and the six-instance smoke battery), but the
   first real training run aborted at its first guard check (step 20, 10:08 EET) with "ABORT memory 21.9 GB > 21.0",
   written by the guard itself (sys.exit(3)); no real S5 step beyond 20 and no checkpoint existed. Cause: the guard
   compares torch.mps.driver_allocated_memory(), which includes cached free allocator blocks, with the 21 GB limit;
   the alternating sequence lengths (scenario texts vs 128-token wiki chunks) fragment the allocator cache. Fix:
   guard() now calls torch.mps.synchronize() and torch.mps.empty_cache() before measuring, and the abort message also
   prints the live-tensor size. The limit (LCM_MEM_LIMIT_GB=21), the MPS watermarks (0.8/0.6), the batch size (2),
   accumulation (2), steps (1000), learning rate, seeds, data and losses are unchanged, so the computation is
   identical; only cached-but-free blocks are returned before the check. Happened before any S5, C6 or C7 result
   existed; changes no hypothesis, metric, margin, control, lesion, data split, training budget, seed or decision
   rule. v1.0 files untouched (v1.0 train_build.py keeps its original guard).
11. **2026-12-15 18:15 EET (Europe/Tallinn): battery guard in scripts/run_s5_battery.py now measures live memory, and scripts/pipeline_s5.sh no longer analyses an unfinished battery (engineering; no S5, C6, C7 or lesion battery result existed).**
   Symptom: the real battery (run_s5_battery.py --tag gemma, started 15:24 EET) finished 4 of 25 instances (S0 at 15:51,
   Sfull_s0 at 16:28, Sfull_s1 at 17:07, Sfull_s2 at 17:45) and aborted at about 18:00 EET during C1_s0 with
   "ABORT memory 21.3 GB", written by the guard itself (sys.exit(3)); no C1_s0 output was written. Cause (diagnosed from
   the code and the logs, not measured directly because the battery guard did not print live-tensor size): the battery
   guard compared torch.mps.driver_allocated_memory(), which includes cached free allocator blocks, with the 21 GB
   limit, exactly as train_s5.py did before fix 10. The battery's inputs also vary in length (6,400 choice prompts of
   70 to 126 tokens, 54 distinct lengths; 240 stimuli of 16 to 30 tokens), so the cache fragments the same way. The
   v1.1 battery script had not received fix 10. Second problem: pipeline_s5.sh ran analyze_s5.py unconditionally after
   the battery, so the analysis ran on the 4 finished instances at 18:00 EET, marked every H9 to H11 contrast
   "missing" and logged {"H9_supported": false, "H10_supported": false}. These are artefacts of missing data, not results.
   The pipeline log also recorded "battery exit 0" although the guard calls sys.exit(3); the pipeline starts the battery
   directly (no pipe or tee) and I found no handler that swallows the code, so the cause of the logged 0 is unknown. For
   that reason the new gate below does not rely on the exit code alone.
   Fix 1: guard() in run_s5_battery.py now calls torch.mps.synchronize() and torch.mps.empty_cache() before measuring and
   the abort message also prints the live-tensor size, as in fix 10. Fix 2: pipeline_s5.sh now stores the battery exit
   code and, before the analysis, requires exit 0 and all 25 expected instances (S0 and seeds 0 to 2 of Sfull, C1, S5, C6,
   C7, S5LS4, S5LS3, S5NW), each with its .json and _integrity.npz; otherwise it logs "battery incomplete; analysis
   skipped" and exits 6 without analysing. The limit (LCM_MEM_LIMIT_GB=21), the MPS watermarks (0.8/0.6), the choice batch
   size (8), the data, seeds, stimuli, noise, ablation and readout code, metrics and analysis are unchanged, so the
   computation is identical; only cached-but-free blocks are returned before the memory check. The 4 finished
   instances (S0, Sfull_s0, Sfull_s1, Sfull_s2) are kept and are not recomputed: the battery skips instances whose
   .json exists, and their computation is unaffected by the guard. They are v1.0-system instances; no S5, C6, C7,
   S5LS4, S5LS3, S5NW or C1 battery result existed, and no H9 to H11 analysis on complete data was ever computed. The
   partial analysis outputs (STATS_v11.json and SUMMARY_v11.md, 4 of 25 instances) were not used for any decision and
   were renamed with the suffix .partial_4of25 so that they cannot be mistaken for results. Changes no hypothesis
   (H9, H10, H11a, H11b), metric, margin, control, lesion, data split, training budget, seed or decision rule.
   Regression tests added to tests/test_s5_extension.py (guard order and limit, gate order and instance list, and a
   bash execution of the gate block). MANIFEST_v1.1.json: freeze hashes kept under sha256_at_freeze; current hashes under
   sha256; the change is listed under post_freeze_changes. v1.0 files untouched.
