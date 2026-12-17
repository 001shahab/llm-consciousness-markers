# Interoceptive Workspace Prototype — R1 Current-Cue Reader Generalization Pre-Registration (FROZEN)

> **Status: FROZEN (R1 synthetic current-cue reader comparison ONLY).** Approved by Shahab Anbarjafari (00:34 EET) and scoped by Dot (`t163u`).
> **Frozen at:** 2026-12-18 00:39:22 EET (Europe/Tallinn)
> **Scope:** Bounded synthetic `current_cue` reader comparison ONLY. Memory (`m`) and monitor (`q`) are held completely out of R1 so any performance difference localizes strictly to the reader architecture. No Gemma port, no H6/C8, no R2/R3 launch, no modification of any Stage 1, P1c/A1, R10, or v1.0/v1.1 frozen files.
>
> **Subjective experience: undetermined; current experiments test functional indicators only.**

---

## 1. Interpretive Rule & Localization

R1 diagnoses the Stage 1 held-out rule-generalization failure of `R_C` (`0.573` held-out vs `1.000` seen) on `current_cue` inputs alone before changing memory or monitoring. Any pass in R1 is strictly a **reader compositional-generalization result** in a synthetic task — never evidence of memory, self-monitoring, or subjective experience.

---

## 2. Task & Pure `current_cue` Isolation

- **Cue & query domain:** $K = 4$, cue $c \in \{0, 1, 2, 3\}$, query $x \in \{0, 1, 2, 3\}$.
- **Rule family:** 16 Latin-square modular-arithmetic rules $y = (a \cdot c + b \cdot x + d) \bmod 4$ with $a \in \{1, 3\}$, $b \in \{1, 3\}$, $d \in \{0, 1, 2, 3\}$. Exact chance $= 0.25$.
- **Pure `current_cue` input:** Each trial presents strictly the 16-dimensional factorized input vector
  $$u = [c_{\text{onehot}}(4),\; x_{\text{onehot}}(4),\; a_{\text{onehot}}(2),\; b_{\text{onehot}}(2),\; d_{\text{onehot}}(4)] \in \mathbb{R}^{16}.$$
- **No memory, no monitor:** Memory state $m$, workspace $w$, broadcast $b$, and reliability monitor $q$ are completely absent from R1.
- **No inference cheating:** Neither learned reader receives full 16-way rule IDs, rule-ID lookup tables, or oracle answers at inference.

---

## 3. Systems Compared (Parity-Matched)

| System | Role | Architecture | Trainable Params |
|---|---|---|---|
| `mlp_orig` | Baseline (Stage 1 `R_C` MLP) | `Linear(16, 128) -> GELU -> Linear(128, 128) -> GELU -> Linear(128, 4)` | `19,204` |
| `factorized_reader` | Learned factorized candidate | Separate factor encoders `enc_c([c_oh, a_oh]): 6->64->64`, `enc_x([x_oh, b_oh]): 6->64->64`, `enc_d(d_oh): 4->64->64` (each 2-layer GELU MLP); shared symmetric learned composition operator `compose(u, v) = MLP([u+v, u*v]): 128->28->64` applied as `z_cx = compose(z_c, z_x)`, `z_cxd = compose(z_cx, z_d)`; `head: Linear(64, 4)`. **Zero hard-coded modular arithmetic.** | `19,424` (`+220`, `+1.15%`) |
| `oracle_wiring` | Label/wiring check ONLY | Exact `(a * c + b * x + d) % 4`. **Explicitly NOT a learned generalization baseline.** | `0` |

**Resource parity:** Both learned readers use identical training budgets: float32 CPU PyTorch (`torch.use_deterministic_algorithms(True)`, 4 threads), `AdamW(lr=3e-3, weight_decay=1e-2)`, batch size `128`, fixed `2,400` gradient steps per `(fold, seed)`, cross-entropy loss, **no early stopping**, and **no test-fold or dev-fold model selection**. The `+1.15%` parameter difference (`+220` params) is explicitly logged in preflight and results.

---

## 4. Fresh Preregistered Combination Folds & Leakage Prevention

- **Stage-1 inspected rules (STRICTLY development-only, NEVER in any locked train or test fold):**
  $$R_{\text{dev}} = \{(1,1,0),\; (1,3,1),\; (3,1,2),\; (3,3,3)\}.$$
- **Fresh 3-fold Latin-square partition of the remaining 12 rules** (each fold trains on 8 rules and tests on 4 fresh held-out rules; disjoint from $R_{\text{dev}}$):
  - **Fold 0 test:** $\{(1,1,1),\; (1,3,2),\; (3,1,3),\; (3,3,0)\}$ (train: remaining 8 of the 12)
  - **Fold 1 test:** $\{(1,1,2),\; (1,3,3),\; (3,1,0),\; (3,3,1)\}$ (train: remaining 8 of the 12)
  - **Fold 2 test:** $\{(1,1,3),\; (1,3,0),\; (3,1,1),\; (3,3,2)\}$ (train: remaining 8 of the 12)
- **Full component support guaranteed in every fold's training set:** In every fold, each $a \in \{1,3\}$ appears 4 times, each $b \in \{1,3\}$ appears 4 times, each $(a,b)$ pair appears 2 times, and each $d \in \{0,1,2,3\}$ appears 2 times.
- **Fresh seeds:** `SEEDS = [100, 101, 102, 103, 104]` ($3 \text{ folds} \times 5 \text{ seeds} = 15$ paired evaluations). Preflight/smoke seed: `999`.
- **Exact exhaustive evaluation:** Accuracy on each split (seen: $8 \times 16 = 128$ combinations; held-out test: $4 \times 16 = 64$ combinations; dev: $4 \times 16 = 64$ combinations) is evaluated exhaustively over all $(c, x)$ pairs for exact zero-variance measurement. Dev accuracy is reported separately and never mixed into locked test metrics.

---

## 5. Predeclared Pass/Fail Criteria & Falsifier

1. **R1.0 — Oracle wiring check:** `oracle_wiring == 1.000` on every rule, every $(c, x)$ pair, and every fold, plus 100% preflight pass (balance, fold hygiene, component support, input isolation, parameter parity, smoke test).
2. **R1.1 — Practical accuracy floor (`factorized_reader`):**
   - Overall mean held-out accuracy $\ge 0.90$ across all 15 `(fold, seed)` cells,
   - Every individual fold's mean held-out accuracy $\ge 0.85$ (3/3 folds),
   - Overall mean seen-rule accuracy $\ge 0.95$ across all 15 `(fold, seed)` cells.
3. **R1.2 — Paired improvement rule (`factorized_reader - mlp_orig` on held-out accuracy, paired across all 15 `(fold, seed)` cells):**
   - Mean paired gain $\Delta \ge +0.15$,
   - 95% paired bootstrap CI (2,000 resamples, fixed seed) strictly $> 0.0$,
   - `factorized_reader > mlp_orig` on at least $12 / 15$ ($80\%$) of `(fold, seed)` pairs,
   - Positive mean $\Delta > 0$ on every individual fold (3/3 folds).
4. **Falsifier:** R1 FAILS if any of R1.0, R1.1, or R1.2 is not met, or if any preflight/leakage violation occurs. All per-fold, per-seed results and all failures are reported unconditionally.
