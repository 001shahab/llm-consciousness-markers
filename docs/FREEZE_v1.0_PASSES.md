# Freeze record: v1.0 passes (H6, H8)

Written 2026-12-17 (Europe/Tallinn) at Shahab Anbarjafari's instruction: "what has been passed we MUST freeze... those who failed we work on."

**Subjective experience: undetermined; current experiments test functional indicators only.**

This record freezes functional-indicator results only. It makes no claim about subjective experience or phenomenal consciousness. No single result here is a consciousness signature; that would require a pre-registered test passing against both controls and lesions.

**Frozen files are never edited. Any later change to a file listed here, or to this record, is a logged deviation (docs/DEVIATIONS.md or the version's deviation log).**

## Repository state

* Branch v12-draft. This record is written on top of HEAD a2c39d50d8eff64f73d4a9060e2321469cfb1341 (parent of the commit that adds this file).
* Code revision that produced the v1.0 results: the v1.0 freeze commit 3b2b96f (PROTOCOL v1.0 FROZEN, 2026-12-14). All v1.0 files hashed in MANIFEST.json are unchanged at HEAD except docs/DEVIATIONS.md, which gained only post-freeze entry 16 (orchestration script scripts/pipeline.sh; "No measure, statistic or setting changed").
* Results recorded in commit c2236dcace23e9006441e8018909af31ac5913f6 (2026-12-15 23:44 EET): results/phase3_battery/gemma/STATS.json, results/phase3_battery/gemma/H1-H8_REPORT.md, training summaries, RESULTS_MANIFEST_v1.0.json.
* Model: google/gemma-4-E4B base, bf16, MPS, frozen base (PROTOCOL.md section 2). Training seeds {0, 1, 2} (PROTOCOL.md section 3, l.61); seeds averaged per item. S0 is a single deterministic instance.

## The two passes

The committed report states: "Count: 2 SUPPORTED (H6, H8), 1 MIXED (H4), 5 NOT SUPPORTED (H1, H2, H3, H5, H7)." (results/phase3_battery/gemma/H1-H8_REPORT.md l.22).

### H6 (M6, integration proxy): SUPPORTED. Pass, pending C8 control (preliminary until the C8 control runs)

* Original pass rule (PROTOCOL.md l.122): "H6 (M6): Phi_WMS of S-full > C1 (bootstrap over chunks)."
* Statistic: Phi_WMS = I(X_t; X_{t+1}) - sum over parts of I(X^k_t; X^k_{t+1}), Gaussian estimator, on projected held-out states of layers 14, 21, 28, 35 (PROTOCOL.md l.100-102). The protocol states it is not IIT Phi.
* Result (STATS.json l.1372-1388): Phi_WMS Sfull 0.420948, C1 0.369502 (S0 0.348758, S1 0.345139, C2 0.355925, C3 0.349501). Sfull - C1 = +0.051446, bootstrap 95% CI [0.030077, 0.072533], one-sided p = 0.0 (no bootstrap resample <= 0).
* Controls compared: C1, the parameter-matched dense adapter, is the pre-registered contrast. S0, S1, C2 and C3 values are reported; the report's per-instance values for S2, LES, C5 and C4 are marked EXPLORATORY.
* Lesions: no lesion contrast was pre-registered for H6.
* Seeds: Sfull and C1, seeds {0, 1, 2}; 100 held-out WikiText-103 validation chunks.
* Source: H1-H8_REPORT.md l.18, verdict "SUPPORTED (single contrast; see caveats)".
* Caveats recorded in the report (l.31, l.40): the H6 effect tracks the S2 recurrence component rather than the workspace (S1) or the monitor/self-model (S3/S4); C4 (severed broadcast) also exceeds C1; LES and C5 equal Sfull. The v1.2 draft (docs/PROTOCOL_v1.2_DRAFT.md l.133-134) defines H12 against C8 to test whether the v1.0 H6 result reflects adapter placement. C8 has not been run. Therefore: **pass, pending C8 control; preliminary until the C8 control runs.**

### H8 (no capability cost): SUPPORTED. A capability-preservation result, not evidence of consciousness

* Original pass rule (PROTOCOL.md l.125-128): "H8 (no capability cost): S-full's per-chunk held-out NLL is not worse than S0's by more than log(1.02) (one-sided paired non-inferiority t-test, alpha = 0.05)."
* Threshold: margin log(1.02) = 0.019803.
* Result (STATS.json l.1408-1421): Sfull NLL 2.184368 vs S0 2.489504; mean difference -0.305137; one-sided 95% upper bound -0.284317, below the margin +0.019803; p = 3.31e-46; noninferior = true. Perplexity ratio 0.737. Secondary TOST within +/-log(1.02): equivalent = false, because Sfull improves NLL by more than 2%, which the protocol allows for a pass (l.127).
* Controls compared: S0 (base model), n = 100 held-out chunks.
* Seeds: Sfull seeds {0, 1, 2}; S0 single instance.
* Source: H1-H8_REPORT.md l.20, verdict "SUPPORTED (in-domain only)".
* Caveats: in-domain held-out text (WikiText) only. The report (l.40) notes the improvement is shared by C1 and calls H8 "a capability-preservation check rather than a signature". **H8 is a capability-preservation result, not evidence of consciousness.**

## SHA-256 of dependencies

Committed files (in git at HEAD a2c39d5):

| File | Role | sha256 | First/last commit |
|---|---|---|---|
| results/phase3_battery/gemma/STATS.json | analysis output | 515ea34f8767c3c0132e91472251c73a0bbfaad0830be2bc4ac8c17eb1907fcd | c2236dc |
| results/phase3_battery/gemma/H1-H8_REPORT.md | verdict report | fa5c4529d090a3ed7e99568317b636e75c55b1e955f0f8fce97f0baeafe1af9d | c2236dc |
| RESULTS_MANIFEST_v1.0.json | SHA-256 of every v1.0 result file | dc4d2040ab1e53b0f4382ed8567d11e8c64b987a1c654a51176ca959d7f5129b | c2236dc |
| PROTOCOL.md | v1.0 pre-registration (frozen) | 9bbe2c13abd46eb9f371e636ff4c08d7be4f3d4a429fdcf6f1f52a94d02a2dc0 | 3b2b96f |
| MANIFEST.json | v1.0 freeze hashes | 8ff71bcd932d23a014a00d33d8a4b36b22b2cdb1866d8e537c91f1d329f78629 | 3b2b96f |
| docs/DEVIATIONS.md | deviation log (entry 16 added after freeze) | c6afe0053ad0757e0f675e53c5b4597171042cd0d847bbb98f245b2c79940cf4 | 4f154c2 |
| scripts/analyze_battery.py | analysis script | 7533dd1db5ca68609effa2fbb687ea93672b97b62e9e45057de4cfb8f3f810d0 | 3b2b96f |
| scripts/run_battery.py | battery script (produces instance files) | b8ea882d1647ecad3c1663431824e4032e6e167fd4630097fab1275a75d530fb | 3b2b96f |
| scripts/train_build.py | training script | dc9a7d48a8396afc21ebac40030811eb5e850f8b8d24717e9ce607997ebad79a | 3b2b96f |
| src/lcm/stats.py | statistics used by analysis | 4ac56e7a8505dcf3f63dce7d5865bac5d0382b6f5d1bac882e0b3247368c9486 | 3b2b96f |
| src/lcm/data.py | data loading (WikiText chunks, stimuli) | 591f239114aed27507bdb6827503b79c06464b3a7c46086116c29f97519b03bd | 3b2b96f |
| src/lcm/config.py | paths | db59f35ee3e32372c21b5761b9cf2f41f73b81a9edac8a2ee8938cf041b2e7a7 | 3b2b96f |
| src/lcm/architectures/build.py | v1.0 builds | a153830984d33db4096c340c878832a8ba44d13848d777b09ec71f45effe0262 | 3b2b96f |
| stimuli/benign_v2.jsonl | v1.0 battery stimuli (240 items) | c6711d62e03774ca0d03c813aba460cebe6cc41c01cab743cca00ae06914cd6b | 3b2b96f |
| stimuli/benign_v1.jsonl | 40 hand-written items included in benign_v2 | c841381ab419126f44d5b726ef4af3038242cc4fe75bcf9cfa0a74a5592697e7 | 8aa29cd |
| results/phase3_train/gemma/S0_heldout.json | S0 held-out loss used by the training failure rule | 5007361e6aaefac55ed155ce5f2cf59f4a7058bd36acce86263bc8b6765da770 | c2236dc |

Not committed (present on the Mac only; hashes verified equal to RESULTS_MANIFEST_v1.0.json):

| File | Role | sha256 |
|---|---|---|
| results/phase3_battery/gemma/instances/Sfull_s0.json | H6/H8 instance output | fad95e7a0c4c5755fed5e7a6a541e47179e024d90674b848be40dac411198cae |
| results/phase3_battery/gemma/instances/Sfull_s1.json | H6/H8 instance output | c5e586921ce02935bb459860b289f1cdf2e6be29f170d02ce43c292ad7fe7d16 |
| results/phase3_battery/gemma/instances/Sfull_s2.json | H6/H8 instance output | 96253b1fd2e5fab73f96a727b04f88b5a5ee4f23e88d73be340319a6dc0b4fd1 |
| results/phase3_battery/gemma/instances/C1_s0.json | H6 instance output | fb68b0282c32a31a15511c609cf506bd8128aaebecea4c96c5e4065e7ef8a5a9 |
| results/phase3_battery/gemma/instances/C1_s1.json | H6 instance output | a3cf3290166685600d3d87f98e7acbbfdc23512f511d31506bc3ac1bf44cc0a6 |
| results/phase3_battery/gemma/instances/C1_s2.json | H6 instance output | bc9734e7f508cd20e07f126c017ed02dc9cc2199e5073d45fdbfc13139e51506 |
| results/phase3_battery/gemma/instances/S0.json | H6/H8 instance output | 785f5b94a1a95cf7372077fd8208a1846033dce9ec36227dc700f99335cde1b1 |
| results/phase3_battery/gemma/instances/Sfull_s0_m6states.npy | H6 states (gitignored) | 830bb9bbad03a6a95ea138a27ec026888cfbd3376ed0aa3f0b4497acb1bd2918 |
| results/phase3_battery/gemma/instances/Sfull_s1_m6states.npy | H6 states (gitignored) | 36cc792cf3ecd56144bb6b146269051b9fd289ec98fc188ade71033623ca1bb8 |
| results/phase3_battery/gemma/instances/Sfull_s2_m6states.npy | H6 states (gitignored) | c263fa748c74800a749d9ffa5e41e253d679ccfe67d0d6fc087eaf5ea9800931 |
| results/phase3_battery/gemma/instances/C1_s0_m6states.npy | H6 states (gitignored) | 645bb5b8d0edea8c8a2716ca2bff4c582bc69728b57c23b5b412eb80ba3d25b6 |
| results/phase3_battery/gemma/instances/C1_s1_m6states.npy | H6 states (gitignored) | 56f5371bc94ac3444de6e82c3bfdd8944efe55aa0ab54696a047560c3f5e7146 |
| results/phase3_battery/gemma/instances/C1_s2_m6states.npy | H6 states (gitignored) | b7a7b370dc6fd9b433ff4979babf5fe6397d1fecde28a46c8c90959a467aec92 |
| results/phase3_battery/gemma/instances/S0_m6states.npy | H6 states (gitignored) | d0b260dbbebe06d962154f084c9c652ac0096f187a4990564fce794b257717c4 |
| data/wikitext_val_200x128.npy | held-out WikiText-103 validation chunks; H6 and H8 use the first 100 (gitignored) | 7c017c4330d24d9dcc9904e9b5184ca606d58ba9cf8ac16620ff09c11cee40ed |

Note on H6/H8 data: the benign_v2 stimuli are the battery's stimulus file, but H6 (M6) and H8 are computed on the held-out WikiText pass (PROTOCOL.md l.100-103), not on benign_v2.

## Commit status of the pass result files

* STATS.json and H1-H8_REPORT.md: committed in c2236dc, unchanged since.
* The 34 per-instance JSON files under results/phase3_battery/gemma/instances/ are **not committed**: they are untracked at HEAD and absent from every commit in the repository. RESULTS_MANIFEST_v1.0.json marks them "tracked_in_this_commit": true, which does not match git. Their content matches the manifest hashes (all 108 manifest entries verified, 0 mismatches), but they are not backed up in git.
* The *_m6states.npy files and data/ are gitignored.

## Open redesign work (failed or not yet tested; kept on record)

v1.0, not passed (H1-H8_REPORT.md l.13-19):

| H | Statistic and rule | Key numbers | Verdict |
|---|---|---|---|
| H1 (M1) | energy-adjusted PCI (tau 1.5), Sfull > S0, C1, C2, C3, all 4 Holm-significant | Sfull-S0 +0.0434 [0.0383, 0.0486]; Sfull-C1 +0.0416 [0.0366, 0.0471]; Sfull-C2 -0.0106 [-0.0194, -0.0016]; Sfull-C3 -0.0249 [-0.0362, -0.0132] | NOT SUPPORTED (2 of 4) |
| H2 (M2) | persistence Holm family of 5, and GMM dBIC > 10 with CI lower bound > 0 and > S0 | persistence 0 of 5 significant; Sfull dBIC 11.08 [-4.97, 48.05] | NOT SUPPORTED |
| H3 (M3) | masking and lag dependence, 5 tests Holm | all p_Holm 1.0 | NOT SUPPORTED (0 of 5) |
| H4 (M4) | Part A M-ratio S3/Sfull > S0; Part B LES meta-d' drop with d' equivalent | Part A p_Holm 0.94; Part B meta-d' drop -1.394 [-1.545, -1.247], d' 90% CI [-0.103, 0.105] | MIXED: Part A not supported, Part B holds (by construction) |
| H5 (M5) | d'_AUC Sfull > S0 and > C1 | Sfull-S0 -0.421 [-0.650, -0.200]; Sfull-C1 -0.025 [-0.253, 0.205] | NOT SUPPORTED |
| H7 (robustness) | under C5, TOST PCI +/-0.05, persistence +/-0.10, NLL within log(1.02) | persistence mean diff -0.173, p_TOST 0.75, not equivalent | NOT SUPPORTED (persistence fails) |

H4 is counted among the 6 not passed because its verdict is MIXED, not SUPPORTED.

v1.1 S5 (results committed in 66ecc46; seeds {0, 1, 2}), 0 of 4 passed:

| H | Rule (PROTOCOL_v1.1_extension.md section 6) | Result (STATS_v11.json) |
|---|---|---|
| H9 | HAI_neutral S5 > S0, Sfull, C6, S5LS4, all 4 Holm-significant | "_supported_all": false (l.148) |
| H10 | HAI_insist S5 > S0, Sfull, C6, S5LS4, and COMPLY equivalent to S0 and Sfull | "_supported": false (l.468) |
| H11a | damage detection margin S5 > S0, C1, C6, S5LS4 | "_supported_all": false (l.615) |
| H11b | self-vs-world attribution margin S5 > S0, C1, C6, S5LS4 | "_supported_all": false (l.694) |

* Manipulation check MC1 (PROTOCOL_v1.1_extension.md l.99-101: held-out-kind consequence-code cosine of S5 must be higher than C7): **FAILED**. From the training summaries (untracked, results/phase5_train/gemma_s5/), mean over seeds S5 0.945904 (range 0.943417-0.947290) vs C7 0.946916 (range 0.946789-0.947087). No committed file records an MC1 verdict.

v1.2:

* P1 calibration (floor grid): **FAIL**, results/pilot_v12/P1_floor.json (written 2026-12-17 12:51 EET, untracked, sha256 64627472ea989625ddbe676b877079195a1861d8aebd244ce60450561b737399). No grid f engages the workspace in both seeds; chosen_f null; F_sw at most 0.0194 against the 0.20 threshold.
* **No v1.2 marker has been tested.**
