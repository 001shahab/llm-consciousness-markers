# Interoceptive Workspace Prototype — R2b Consequence-Aware Monitor Pre-Registration (FROZEN)

> **Status: FROZEN (R2b synthetic consequence-aware monitor comparison ONLY).** Requested by Dot (`t169u`) as a bounded follow-up to R2, with fresh seeds and zero changes to R2.
> **Frozen at:** 2026-12-18 01:23:57 EET (Europe/Tallinn)
> **Scope:** Bounded synthetic CPU comparison testing whether a trace-aware monitor allocates retries sensitively to **answer consequences** rather than merely detecting cue changes, using balanced consequential and inconsequential actual cue swaps, a fixed deterministic modular-arithmetic reader fixture held bit-identical across all arms, an explicit cue-mismatch baseline (`B_mismatch`), an arithmetic oracle ceiling (`Oracle_ceiling`), equal query/rule inputs to all learned arms, and one shared pooled retry budget. No Gemma port, no larger-model run, no R3, no git commit or push, and no modification of any R2, R1, Stage 1, P1c/A1, R10, or v1.0/v1.1 frozen files.
>
> **Subjective experience: undetermined; current experiments test functional indicators only.**

---

## 1. Interpretive Rule & Motivation

R2 established that a trace-aware monitor detects silent cue swaps under identical present states when all rules have odd $a \in \{1, 3\}$ (zero answer collisions), where any cue change implies an answer change. R2b removes that shortcut by introducing **actual cue swaps that preserve the correct answer** (`T_swap_inconseq`, with $a = 2, \Delta c = 2$) alongside balanced **consequential cue swaps** sharing the same rule factor $a = 2$ (`T_swap_conseq_a2`, $\Delta c \in \{1, 3\}$) and the same shift magnitude $\Delta c = 2$ (`T_swap_conseq_odd`, $a \in \{1, 3\}$). Any pass in R2b is strictly evidence of functional consequence-sensitive history use under a fixed reader fixture in a synthetic task — never evidence of learned reader generalization or subjective experience.

---

## 2. Fixed Reader Fixture (Not a Learned Result) & Invariants

- **Cue & query domain:** $K = 4$, cue $c \in \{0, 1, 2, 3\}$, query $x \in \{0, 1, 2, 3\}$.
- **Extended 24-rule modular-arithmetic family:** $y = (a \cdot c + b \cdot x + d) \bmod 4$ with $a \in \{1, 2, 3\}$, $b \in \{1, 3\}$, $d \in \{0, 1, 2, 3\}$.
  - When $a = 2$ and $\Delta c = (c_{\text{target}} - c_{\text{orig}}) \bmod 4 = 2$: $a \cdot \Delta c = 4 \equiv 0 \pmod 4 \implies y_{\text{no\_retry}} = y_{\text{true}}$ (100% answer-preserving actual cue swap).
  - When $a = 2$ and $\Delta c \in \{1, 3\}$: $a \cdot \Delta c \equiv 2 \not\equiv 0 \pmod 4 \implies y_{\text{no\_retry}} \neq y_{\text{true}}$ (100% consequential swap).
  - When $a \in \{1, 3\}$ and $\Delta c = 2$: $a \cdot \Delta c \equiv 2 \not\equiv 0 \pmod 4 \implies y_{\text{no\_retry}} \neq y_{\text{true}}$ (100% consequential swap).
- **Fixed orthonormal cue prototypes:** $P = [p_0, p_1, p_2, p_3] \in \mathbb{R}^{4 \times 32}$ ($P P^\top = I_4$), generated once from fixed seed `20261219` (float32, CPU) and held identical across all seeds and arms. Because $P$ is orthonormal, $\|p_i - p_j\|_2 = \sqrt{2}$ for every $i \neq j$, so all three swap strata (`T_swap_inconseq`, `T_swap_conseq_a2`, `T_swap_conseq_odd`) have identical geometric transition distance in $U_{\text{cue}}$ regardless of $\Delta c \in \{1, 2, 3\}$ (verified explicitly in `--preflight`).
- **Deterministic decoding & `A1` output uncertainty:**
  - Prototype projections $s_k = \langle w_{\text{post}}, p_k \rangle$, cue probabilities $p_{\text{cue}}(k \mid w_{\text{post}}) = \text{softmax}(s / \tau)_k$ ($\tau = 0.25$), decoded cue $\hat{c} = \arg\max_k s_k$, output $y_{\text{no\_retry}} = (a \cdot \hat{c} + b \cdot x + d) \bmod 4$.
  - Output distribution $p_{\text{out}}(y) = \sum_{k : (a k + b x + d) \bmod 4 = y} p_{\text{cue}}(k \mid w_{\text{post}})$, and `A1` risk score $r_{A1} = 1 - \max_y p_{\text{out}}(y)$.
- **Identical retry-outcome invariant:** Given item $i$ and retry action $r_i \in \{0, 1\}$, every arm receives the exact same deterministic outcome: $y_{\text{no\_retry}}[i]$ when $r_i = 0$, and $y_{\text{retry}}[i] = y_{\text{true}}[i]$ (the same fixed fixture evaluated on restored $c_{\text{orig}}[i]$) when $r_i = 1$.

---

## 3. Balanced Trial Construction, Marginals & Seeds

- **State dynamics:** $w_{\text{prev}} = p_{c_{\text{orig}}} + \varepsilon_{\text{prev}}$ ($\sigma_{\text{prev}} = 0.08$); for natural trials $w_{\text{post}} = \alpha w_{\text{prev}} + (1 - \alpha) p_{c_{\text{target}}} + \varepsilon_{\text{post}}$ ($\alpha = 0.5, \sigma_{\text{post}} = 0.08$).
- **Locked test mixture per seed ($N = 2{,}000$, 5 fresh test seeds `[300, 301, 302, 303, 304]`, disjoint train seeds `[10300..10304]`, dev smoke seed `998` with dev train seed `10998`):**
  1. **`T_nat` (800 trials, 40%, no swap, retry unneeded):** 400 with $a = 2$ (`T_nat_a2`) and 400 with $a \in \{1, 3\}$ (200 $a=1$, 200 $a=3$; `T_nat_odd`), balanced across $(c, x, b, d)$.
  2. **`T_swap_inconseq` (400 trials, 20%, actual cue swap, $y_{\text{no\_retry}} = y_{\text{true}}$, retry unneeded):** 400 with $a = 2, \Delta c = 2$, exact balance across $c_{\text{orig}} \in \{0,1,2,3\}$ (100 each), $c_{\text{target}}$ (100 each), $x$ (100 each), $b$ (200 each), $d$ (100 each), and $w_{\text{post}}$ generated from the exact same present-state distribution as `T_nat_a2`.
  3. **`T_swap_conseq_a2` (400 trials, 20%, actual cue swap, $y_{\text{no\_retry}} \neq y_{\text{true}}$, retry needed):** 400 with $a = 2, \Delta c \in \{1, 3\}$ (200 $\Delta c = +1$, 200 $\Delta c = +3$, 50 of each per $c_{\text{target}}$), **paired 1:1 on bit-identical $(w_{\text{post}}, x, a, b, d)$ with `T_nat_a2`** ($\max |\Delta w_{\text{post}}| = 0.0$).
  4. **`T_swap_conseq_odd` (400 trials, 20%, actual cue swap, $y_{\text{no\_retry}} \neq y_{\text{true}}$, retry needed):** 400 with $a \in \{1, 3\}$ (200 $a=1$, 200 $a=3$), $\Delta c = 2$, **paired 1:1 on bit-identical $(w_{\text{post}}, x, a, b, d)$ with `T_nat_odd`** ($\max |\Delta w_{\text{post}}| = 0.0$).
- **Anti-shortcut marginal balance:**
  - Among swaps with $a = 2$: 400 inconsequential vs 400 consequential (50/50) — blocks any "$a=2 \Rightarrow$ don't retry" shortcut.
  - Among swaps with $\Delta c = 2$: 400 inconsequential vs 400 consequential (50/50) — blocks any "$\Delta c = 2 \Rightarrow$ don't retry" shortcut.
  - Across all 4 strata: exact uniform marginals on $c_{\text{orig}}, c_{\text{target}}, x, b, d$, and identical Euclidean swap distance $\|w_{\text{post}} - w_{\text{prev}}\|_2 \approx \sqrt{2}$ across all 3 swap strata.

---

## 4. Equal Query Inputs, Shared Budget & Arms

- **Shared pooled retry budget:** Primary $B = 0.40$ (exact `800` retries out of `2,000`, matching the exact 800 consequential swaps), primary retry cost $c = 0.20$. Secondary predeclared sensitivity budgets: $B = 0.25$ (`500` retries) and $B = 0.50$ (`1,000` retries), reported separately. Deterministic seed-fixed uniform tie-breaking.
- **Equal query/rule inputs to all learned arms:** Both `M_present` and `M_trace` receive the exact same 13-dim query/rule encoding $[x_{\text{oh}}(4), a_{\text{oh}}(3), b_{\text{oh}}(2), d_{\text{oh}}(4)]$:
  - `M_present` (49-dim input): $[w_{\text{post}}(32), P^\top w_{\text{post}}(4), \text{query\_rule}(13)] \to 128 \to 128 \to 1$ (`23,041` trainable params).
  - `M_trace` (117-dim input): $[w_{\text{post}}(32), w_{\text{prev}}(32), w_{\text{post}} - w_{\text{prev}}(32), P^\top w_{\text{post}}(4), P^\top w_{\text{prev}}(4), \text{query\_rule}(13)] \to 108 \to 96 \to 1$ (`23,305` trainable params; `+1.15%` vs `M_present`, within `< 5%` parity).
- **Training budget (identical for `M_present` and `M_trace`):** `N_train = 6,000` (same 40/20/20/20 mixture from disjoint train seed), `BCEWithLogitsLoss` targeting $1[y_{\text{no\_retry}} \neq y_{\text{true}}]$, `AdamW(lr=3e-3, wd=1e-2)`, `batch_size = 128`, `steps = 2,000`, no early stopping, zero test peeking.
- **All 9 evaluated arms:**
  1. `A0`: no-retry baseline (0 retries; exact `0.6000` acc).
  2. `A1`: output-confidence-only comparator ($1 - \max_y p_{\text{out}}(y)$).
  3. `A2`: pooled budget-matched random retry.
  4. `B_mismatch`: strong explicit cue-mismatch baseline ($\|P^\top(w_{\text{post}} - w_{\text{prev}})\|_2$).
  5. `Oracle_ceiling`: fixed arithmetic oracle ceiling ($1[y(c_{\text{orig}}) \neq y(c_{\text{target}})]$; upper bound only, not a learned arm).
  6. `M_present`: required negative control (present state + equal query/rule, no `w_prev`).
  7. `M_trace`: candidate consequence-aware trace monitor.
  8. `M_trace_reset`: causal ablation with $w_{\text{prev}} = 0$ (diff and projections recomputed).
  9. `M_trace_shuffle`: causal ablation with $w_{\text{prev}}$ permuted across the batch (diff and projections recomputed).

---

## 5. Predeclared Concrete Pass/Fail Gates (Frozen Before Evaluation)

All primary gates are evaluated at the primary shared pooled budget $B = 0.40$ across the 5 locked test seeds `[300..304]`:

- **Gate R2b.0 (Preflight & Present-Only Negative Control):**
  1. All 8 preflight checks pass 100% (bit-identical $(w_{\text{post}}, \text{query})$ across all 800 `(T_nat, T_swap_conseq)` pairs with $\max |\Delta| = 0.0$; 100% of `T_swap_inconseq` have $c_{\text{orig}} \neq c_{\text{target}}$ and $y_{\text{no\_retry}} = y_{\text{true}}$; 100% of `T_swap_conseq` have $y_{\text{no\_retry}} \neq y_{\text{true}}$; exact marginal balance on $a, \Delta c, c_{\text{orig}}, c_{\text{target}}, x, b, d$; matched $\|w_{\text{post}} - w_{\text{prev}}\|_2$ across all 3 swap strata; exact budget equality `800` across all retry arms; `retry_outcome_mismatches == 0`; `Oracle_ceiling == 1.0000` acc and `0.0000` unneeded; parameter parity `< 5%`).
  2. **`M_present` negative control:** On identical-present `(T_nat, T_swap_conseq)` pairs, `M_present` pair AUROC $\in [0.45, 0.55]$ and $|\text{req}_{\text{conseq}} - \text{req}_{\text{nat}}| \le 0.05$ on `5/5` seeds.
- **Gate R2b.1 (Primary Benefit-Sensitive Allocation at $B = 0.40$):**
  1. `M_trace` achieves final accuracy $\ge 0.95$, unnecessary-retry rate on `T_swap_inconseq` $\le 0.10$, and unnecessary-retry rate on `T_nat` $\le 0.05$.
  2. `M_trace` strictly beats **`B_mismatch`, `A1`, `A2`, and `M_present`** on BOTH **final accuracy** AND **pooled unnecessary-retry rate** (95% paired bootstrap CI strictly $> 0$, `5/5` seeds).
  3. `M_trace` strictly beats **`B_mismatch`, `A1`, and `A2`** on **fewer retries on `T_swap_inconseq`** (95% paired bootstrap CI strictly $> 0$, `5/5` seeds), specifically reducing `T_swap_inconseq` retry rate by $\ge 0.40$ vs `B_mismatch` and gaining $\ge +0.08$ final accuracy vs `B_mismatch`. (Note: `M_present` may boycott $a = 2$ entirely due to its lower rule-level base rate $1/3$ vs $1/2$, getting 0 retries on `T_swap_inconseq` only by getting 0 recall on `T_swap_conseq_a2` and 0.50 unneeded on `T_nat`; `M_trace - M_present` on `T_swap_inconseq` is still reported transparently.)
- **Gate R2b.2 (Causal Trace Specificity):**
  1. Both `M_trace_reset` and `M_trace_shuffle` collapse `M_trace`'s identical-present pair AUROC `(T_nat, T_swap_conseq)` into $[0.45, 0.55]$ and $|\text{req}_{\text{conseq}} - \text{req}_{\text{nat}}| \le 0.05$ on `5/5` seeds.
  2. Both ablations reduce final accuracy by $\ge 0.15$ relative to `M_trace` (`5/5` seeds), eliminating `M_trace`'s trace-driven gain (final accuracy $\le 0.81$, at or below the `M_present` rule-marginal ceiling and below `B_mismatch`).
