# IEEE TAI Manuscript (Draft)

- **Target venue:** *IEEE Transactions on Artificial Intelligence* (IEEE TAI)
- **Authors:** Akbar Anbar Jafari (University of Tartu), Cagri Ozcinar (University of Tartu), and Gholamreza Anbarjafari (3S Holding OÜ and Estonian Business School)
- **Epistemic boundary:** Subjective experience: undetermined; current experiments test functional indicators only.

## Layout
- `main.tex`: IEEEtran journal manuscript source
- `references.bib`: verified foundational references only
- `scripts/make_task_architecture_fig.py`: generates Figure 0 (`figures/fig0_task_and_architecture.pdf/.png`)
- `scripts/generate_tables_and_figures.py`: builds every LaTeX table and result figure from the frozen JSON summaries in `results/` (no hard-coded result numbers; only preregistered gates are constants)
- `tables/`: generated LaTeX tables plus `provenance_full.txt` (full SHA-256 list)
- `figures/`: generated figures (vector PDF and 300-DPI PNG, Okabe–Ito colour-blind-safe palette)

## Clean-Checkout Experiment Reproduction

All commands below assume a clean checkout at the repository root with the Python virtual environment (`.venv/`; Python 3.13, PyTorch with MPS or CPU, NumPy, Matplotlib) installed. Pillar 1 additionally requires local/cached access to `google/gemma-4-E4B`.

### Pillar 1 (Frozen `google/gemma-4-E4B` Bolt-On Workspaces & C8 Option A)
1. **v1.0 battery (training, evaluation, analysis):**
   ```bash
   bash scripts/pipeline.sh gemma
   ```
2. **S5 / v1.1 extension (requires v1.0 `Sfull` checkpoints):**
   ```bash
   bash scripts/pipeline_s5.sh gemma
   ```
3. **v1.2 exploratory calibration pilot grids (P1 / P1b; non-confirmatory):**
   ```bash
   .venv/bin/python scripts/pilot_v12.py
   .venv/bin/python scripts/pilot_p1b_v12.py
   ```
4. **C8 Option A confirmatory run (H12 / layer-12 adapter control; 5 seeds):**
   ```bash
   .venv/bin/python scripts/run_c8_option_a_h12.py --device mps
   ```

### Pillar 2 (Workspace-Native Recurrent Baseline)
- **v2.1 confirmatory run (5 seeds, 4,000 steps, 512 eval episodes):**
  ```bash
  .venv/bin/python scripts/run_v2_1_workspace_native.py --steps 4000 --batch-size 128 --lr 3e-3 --n-eval 512
  ```

### Pillar 3 (Parameter-Matched Transformer Bridge & Follow-Ups)
- **v3 Transformer bridge (seeds 300–304, 1,800 steps, 512 eval episodes):**
  ```bash
  .venv/bin/python scripts/run_v3_transformer_bridge.py --steps 1800 --batch-size 128 --lr 3e-3 --eval-episodes 512
  ```
- **v3.1 follow-up (2×2 horizon × initial-pair split, depth, CoT, strict bottleneck):**
  ```bash
  .venv/bin/python scripts/run_v3_1_followup.py --batch_size 128 --lr 3e-3 --device auto
  ```
- **v3.2 matched state-supervision study (seeds 500–504, 1,800 steps, 512 eval episodes):**
  ```bash
  .venv/bin/python scripts/run_v3_2_matched_supervision.py --seeds 500,501,502,503,504 --steps 1800 --batch-size 128 --lr 3e-3 --eval-eps 512
  ```
- **v3.3 orbit-disjoint cross-specialist feedback study (10 seed bundles × 5 folds, 1,800 updates, 512 eval episodes):**
  ```bash
  .venv/bin/python scripts/run_v3_3_orbit_disjoint.py --preflight-only
  .venv/bin/python scripts/run_v3_3_orbit_disjoint.py --run-confirmatory
  ```
- The two arms have **matched nominal parameter counts** (161,252) and **matched CPU-traced operator compute**, not matched effective capacity: in P, a first-layer map [A B C] on [r; r; r] reduces algebraically to (A+B+C) r.
- **Saved artifacts vs. deterministic regeneration:** saved artifacts are metrics JSONs (`summary.json`, `preflight.json`), per-cell `.npz` files holding targets, logits and per-episode joint scores, checkpoints, and `run.log`. They do **not** contain full observations or step-by-step state traces. Training-orbit membership is asserted by the split construction, but per-step training visitation is not logged to disk. Reconstructing observations and state traces requires **deterministic regeneration** (re-running the frozen script with the recorded seed keys).

*(Each confirmatory script also supports `--smoke` for a fast non-confirmatory engineering check.)*

## Rebuild Tables, Figures, and PDF (from repository root)

```bash
.venv/bin/python paper/scripts/make_task_architecture_fig.py
.venv/bin/python paper/scripts/generate_tables_and_figures.py
cd paper
export PATH=/Library/TeX/texbin:$PATH
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

Read-only frozen result inputs (never edited): `results/comprehensive_study/pillar1_ledger.json`, `results/c8_option_a_h12/summary.json`, `results/v2_1_workspace_native/summary.json`, `results/v3_transformer_bridge/summary.json`, `results/v3_1_followup/summary.json`, `results/v3_2_matched_supervision/summary.json`, `results/v3_3_orbit_disjoint/summary.json`, `results/v3_3_orbit_disjoint/preflight.json`.

## Preregistration Chronology Audit

All preregistrations were written and hashed prior to their respective confirmatory runs; none were edited after data collection. Full SHA-256 digests are recorded in `paper/tables/provenance_full.txt`.

| Study / Stage | Classification | Preregistration / Freeze Doc (SHA-256 prefix) | Executed Script (SHA-256 prefix) | Frozen Summary (SHA-256 prefix) |
| :--- | :--- | :--- | :--- | :--- |
| Pillar 1 v1.0 | Confirmatory | `docs/FREEZE_v1.0_PASSES.md` (`b08b8ef1`) | `scripts/pipeline.sh` | `results/comprehensive_study/pillar1_ledger.json` (`87d71f15`) |
| Pillar 1 S5 (v1.1) | Confirmatory | `docs/COMPREHENSIVE_3PILLAR_STUDY_PREREG.md` (`9f998805`) | `scripts/pipeline_s5.sh` | `results/comprehensive_study/pillar1_ledger.json` (`87d71f15`) |
| Pillar 1 P1 / P1b (v1.2) | Exploratory pilot grid | `docs/CALIBRATION_PILOT_v1.2.md` | `scripts/pilot_v12.py`, `scripts/pilot_p1b_v12.py` | `results/comprehensive_study/pillar1_ledger.json` (`87d71f15`) |
| Pillar 1 C8 Option A | Confirmatory | `docs/C8_OPTION_A_H12_PREREG_FROZEN.md` (`395137e0`) | `scripts/run_c8_option_a_h12.py` | `results/c8_option_a_h12/summary.json` (`b43c20ee`) |
| Pillar 2 v2.1 | Confirmatory | `docs/COMPREHENSIVE_3PILLAR_STUDY_PREREG.md` (`9f998805`) | `scripts/run_v2_1_workspace_native.py` (`5c572733`) | `results/v2_1_workspace_native/summary.json` (`8d634e71`) |
| Pillar 3 v3 | Confirmatory | `docs/V3_TRANSFORMER_BRIDGE_PREREG.md` (`ae73da02`) | `scripts/run_v3_transformer_bridge.py` (`5b0e9240`) | `results/v3_transformer_bridge/summary.json` (`4f99f7df`) |
| Pillar 3 v3.1 | Confirmatory | `docs/V3_1_FOLLOWUP_PREREG.md` (`d8a8d30f`) | `scripts/run_v3_1_followup.py` (`937782a8`) | `results/v3_1_followup/summary.json` (`6c8cfc03`) |
| Pillar 3 v3.2 | Confirmatory | `docs/V3_2_MATCHED_SUPERVISION_PREREG.md` (`879cc6ed`) | `scripts/run_v3_2_matched_supervision.py` (`210d839b`) | `results/v3_2_matched_supervision/summary.json` (`51c086c7`) |
| Pillar 3 v3.3 | Confirmatory | `docs/V3_3_ORBIT_DISJOINT_PREREG_DOT.md` (`1f0e2b38`) + `docs/V3_3_ORBIT_DISJOINT_PREREG_AMENDMENT_1.md` (`25888f9e`) | `scripts/run_v3_3_orbit_disjoint.py` (`09dc0aa7`) | `results/v3_3_orbit_disjoint/summary.json` (`2a2415b6`) |

### Exploratory Pilot Grids vs. Confirmatory Preregistered Success Gates
- **Exploratory pilot grids (P1 and P1b):** Hyperparameter and placement calibration sweeps on frozen `google/gemma-4-E4B` gated on the minimum recurrence-engagement floor (rho_min28 = 0.0703). Both grids returned 0/8 passing runs and are recorded as failed pilots, not confirmatory hypothesis tests.
- **Confirmatory preregistered success gates:** Fixed prior to data collection and never relaxed post hoc:
  - *Pillar 1 v1.0 / S5 / C8 Option A:* per-hypothesis gates (H6 paired chunk-bootstrap 95% CI > 0; H8 NLL noninferiority log(1.02)); S5 gated H9–H11 on MC1; C8 Option A required r_S2 >= rho_min12 = 0.044352 in 5/5 seeds, strength-matchable C8 in 5/5 seeds, and all three H12 contrasts with Holm p < 0.05, CI_lo > 0, and 5/5 seeds positive.
  - *Pillars 2–3 (v2.1, v3, v3.1, v3.2):* paired episode-level bootstrap (B = 2000, conditional on the 5 trained seeds) with Holm–Bonferroni familywise adjustment; primary contrasts pass only when Holm p < 0.05, CI_lo > 0, and 5/5 seeds favor the first arm. Study-specific MC4a floors are >= 0.50 raw donor match (v2.1) and Delta >= 0.30 over matched sham (v3, v3.1, v3.2). No equivalence test was preregistered.
  - *Pillar 3 v3.3 (orbit-disjoint):* 10 independent seed bundles × 5 rotating difference-orbit folds (T in {6, 10}, 512 episodes/cell under common prescribed histories); primary gate requires W - P > 0.03 in at least 9 of 10 bundle means (exact one-sided sign test p <= 11/1024 ≈ 0.0107; ties are not wins). Observed: 6/10 (p = 0.3770), gate not met.

