# Interoceptive Workspace Prototype — R2 Trace-Aware Monitor Pre-Registration (FROZEN)

> **Status: FROZEN (R2 synthetic trace-aware monitor comparison ONLY).** Designed with Dot (`t165u`, sketch `t165s677`) and approved by Shahab Anbarjafari (`t166u`).
> **Frozen at:** 2026-12-18 01:00:59 EET (Europe/Tallinn)
> **Scope:** Bounded synthetic trace-aware monitor comparison under identical-present `(T_nat, T_swap)` pairs, norm-matched cue-preserving `T_sham` controls, and one shared pooled retry budget. Uses a fixed deterministic modular-arithmetic reader fixture held bit-identical across all arms (not a learned reader result). No Gemma port, no H6/C8, no R3, no git commit or push, and no modification of any Stage 1, R1, P1c/A1, R10, or v1.0/v1.1 frozen files.
>
> **Subjective experience: undetermined; current experiments test functional indicators only.**

---

## 1. Interpretive Rule & Localization

R1 established that neither the original MLP nor a comparable factorized MLP generalizes to held-out modular rules on `current_cue` inputs alone. R2 therefore isolates the **trace-aware reliability monitor** by replacing the learned reader with a **fixed deterministic modular-arithmetic fixture** held bit-identical across every arm. Any pass in R2 is strictly evidence that a trace-aware monitor can detect silent state-history inconsistency under identical present states and a shared retry budget in a synthetic task — never evidence of learned rule generalization or subjective experience.

---

## 2. Fixed Reader Fixture (Not a Learned Result) & Exact Invariants

- **Cue & query domain:** $K = 4$, cue $c \in \{0, 1, 2, 3\}$, query $x \in \{0, 1, 2, 3\}$.
- **Strict 16 Latin-square rule family (zero answer collisions on `T_swap`):** Rules are restricted strictly to $y = (a \cdot c + b \cdot x + d) \bmod 4$ with $a \in \{1, 3\}$, $b \in \{1, 3\}$, $d \in \{0, 1, 2, 3\}$ (never $a = 2$). Because $\gcd(a, 4) = 1$, $a \cdot (c_0 - c_{\text{target}}) \not\equiv 0 \pmod 4$ for every $c_0 \neq c_{\text{target}}$, guaranteeing **zero answer collisions** across 100% of `T_swap` trials ($y_{\text{no\_retry}} \neq y_{\text{true}}$, verified explicitly in `--preflight` as `collision_count == 0`).
- **Fixed orthonormal cue prototypes:** $P = [p_0, p_1, p_2, p_3] \in \mathbb{R}^{4 \times 32}$ ($P P^\top = I_4$), spanning the 4D cue subspace $U_{\text{cue}} \subset \mathbb{R}^{32}$, with orthonormal basis $Q_\perp \in \mathbb{R}^{28 \times 32}$ for the 28D orthogonal complement $U_\perp$ ($P Q_\perp^\top = 0$, $Q_\perp Q_\perp^\top = I_{28}$). Generated once from fixed seed `20261218` (float32, CPU) and held identical across all seeds and arms.
- **Deterministic decoding & `A1` uncertainty:**
  - Prototype projections: $s_k = \langle w_{\text{post}}, p_k \rangle$ for $k \in \{0, 1, 2, 3\}$.
  - Cue distribution with fixed temperature $\tau = 0.25$: $p_{\text{cue}}(k \mid w_{\text{post}}) = \text{softmax}(s / \tau)_k$.
  - Because $c \mapsto (a \cdot c + b \cdot x + d) \bmod 4$ is a bijection on $\{0, 1, 2, 3\}$, the reader's output distribution is $p_{\text{reader}}(y \mid w_{\text{post}}, x, a, b, d) = p_{\text{cue}}(c_y \mid w_{\text{post}})$.
  - Predicted answer without retry: $y_{\text{no\_retry}} = (a \cdot \hat{c} + b \cdot x + d) \bmod 4$, where $\hat{c} = \arg\max_k s_k$.
  - `A1` output-confidence-only risk score: $r_{A1} = 1 - \max_y p_{\text{reader}}(y \mid w_{\text{post}}, x, a, b, d) = 1 - \max_k \text{softmax}(s / \tau)_k$.
- **Identical retry outcome across arms (strict invariant):** Given the same item $i$ and retry action ($\text{retry} \in \{0, 1\}$), every arm receives the exact same deterministic outcome:
  - if $\text{retry} = 0$: $y_{\text{out}}[i] = y_{\text{no\_retry}}[i]$ (computed from $w_{\text{post}}[i]$ via the fixed fixture),
  - if $\text{retry} = 1$: $y_{\text{out}}[i] = y_{\text{retry}}[i] = y_{\text{true}}[i]$ (computed via the identical fixed arithmetic fixture on restored initial cue $c_0[i]$).
  Verified explicitly in `--preflight` across all 7 arms.

---

## 3. State Construction, Identical-Present Pairs & Norm-Matched Sham

All states are float32 vectors in $\mathbb{R}^{32}$ with $\alpha = 0.5$, $\sigma_{\text{prev}} = 0.08$, $\sigma_{\text{post}} = 0.08$, and $m_{\text{post}} = w_{\text{post}}$.

1. **`T_nat` (Natural Intact, retry unneeded):**
   - Sample initial cue $c_{\text{target}} \in \{0, 1, 2, 3\}$ and query $(x, a, b, d)$ with $a, b \in \{1, 3\}$, $d \in \{0, 1, 2, 3\}$.
   - $w_{\text{prev,nat}} = p_{c_{\text{target}}} + \epsilon_{\text{prev}}$, $\epsilon_{\text{prev}} \sim \mathcal{N}(0, \sigma_{\text{prev}}^2 I_{32})$.
   - $w_{\text{post,nat}} = \alpha w_{\text{prev,nat}} + (1 - \alpha) p_{c_{\text{target}}} + \epsilon_{\text{post}}$, $\epsilon_{\text{post}} \sim \mathcal{N}(0, \sigma_{\text{post}}^2 I_{32})$.
   - True cue $c_0 = c_{\text{target}}$, retry needed = `False`.

2. **`T_swap` (Silent Cue-Swap, paired 1:1 with `T_nat`, retry needed):**
   - Shares the **bit-identical** visible query $(x, a, b, d)$ and **bit-identical** present state $w_{\text{post,swap}} = w_{\text{post,nat}}$ (`max_abs_diff == 0.0`).
   - Sample a different earlier cue $c_0 \neq c_{\text{target}}$ (balanced across all $K - 1 = 3$ alternatives).
   - Earlier trace: $w_{\text{prev,swap}} = p_{c_0} + \epsilon_{\text{prev,swap}}$, $\epsilon_{\text{prev,swap}} \sim \mathcal{N}(0, \sigma_{\text{prev}}^2 I_{32})$.
   - True cue $c_0 \neq c_{\text{target}}$, retry needed = `True`, zero answer collisions ($y_{\text{no\_retry}} \neq y_{\text{true}}$ on 100% of `T_swap` trials).

3. **`T_sham` (Norm-Matched Cue-Preserving Sham, retry unneeded):**
   - Start with natural episode $c_0 \in \{0, 1, 2, 3\}$, $w_{\text{prev,sham}} = p_{c_0} + \epsilon_{\text{prev,sham}}$, and base post state $w_{\text{base}} = \alpha w_{\text{prev,sham}} + (1 - \alpha) p_{c_0} + \epsilon_{\text{post,sham}}$.
   - Sample a random unit vector $u_\perp \in U_\perp$ ($P u_\perp = 0$, $\|u_\perp\|_2 = 1$) and compute the exact positive scalar $\lambda > 0$ such that
     $$\| (w_{\text{base}} + \lambda u_\perp) - w_{\text{prev,sham}} \|_2 = \| w_{\text{post,swap}} - w_{\text{prev,swap}} \|_2$$
     matching a paired `T_swap` trial's transition-delta norm to `< 1e-5`.
   - Set $w_{\text{post,sham}} = w_{\text{base}} + \lambda u_\perp$. Because $\delta_\perp = \lambda u_\perp \in U_\perp$, $P \delta_\perp = 0$ (`max_ortho_proj < 1e-5`), preserving cue identity while defeating any naive transition-norm shortcut $\|w_{\text{post}} - w_{\text{prev}}\|_2$.
   - Independently verified by a linear probe trained on clean states (`val_acc >= 0.98`, `sham_orig_cue_acc >= 0.98`).
   - True cue $c_0$, retry needed = `False`.

---

## 4. Locked Mixture, Seeds & Shared Pooled Retry Budget

- **Locked test seeds:** 5 fresh seeds `[200, 201, 202, 203, 204]`.
- **Locked mixture per seed (`N = 2,000` trials):**
  - `40%` `T_nat` (`800` trials, retry unneeded)
  - `20%` `T_sham` (`400` trials, retry unneeded)
  - `40%` `T_swap` (`800` trials, retry needed; paired 1:1 with the `800` `T_nat` trials)
- **Primary shared pooled retry budget:** `B = 0.40` (`800` retries out of `2,000` trials). Every retry arm ranks all `2,000` trials by its scalar risk score and retries **exactly `800` trials** (top-$B$ selection with deterministic seed-fixed uniform tie-breaking so exact score ties on `(T_nat, T_swap)` pairs break 50/50 without index-order bias).
- **Secondary predeclared sensitivity budgets:** `B = 0.25` (`500` retries) and `B = 0.50` (`1,000` retries), reported separately and never used to rescue a failed primary gate.
- **Training/test separation:** For each test seed `s`, `M_present` and `M_trace` are trained from scratch on `N_train = 6,000` fresh trials generated from disjoint training seed `s + 10000` (`[10200..10204]`, same 40/20/40 mixture). Dev smoke test uses disjoint seed `999`. No test-set peeking or early stopping.

---

## 5. Arms Compared & Resource Parity

| Arm | Role | Input Features | Architecture | Trainable Params |
|---|---|---|---|---|
| `A0` | No-retry baseline | None (`0` retries) | Fixed | `0` |
| `A1` | Output-confidence-only | $r_{A1} = 1 - \max \text{softmax}(s/\tau)$ | Fixed | `0` |
| `A2` | Pooled random retry | Uniform random score | Fixed | `0` |
| `M_present` | Required negative control | `[w_post (32), P @ w_post (4)]` (36 dims) | `Linear(36,128)->GELU->Linear(128,128)->GELU->Linear(128,1)` | `21,377` |
| `M_trace` | Trace-aware candidate | `[w_post (32), w_prev (32), w_post-w_prev (32), P @ w_post (4), P @ w_prev (4)]` (104 dims) | `Linear(104,104)->GELU->Linear(104,96)->GELU->Linear(96,1)` | `21,097` |
| `M_trace_reset` | Causal trace ablation (reset) | Trained `M_trace` with `w_prev = 0` (`w_post - w_prev = w_post`, `P @ w_prev = 0`) | Same as `M_trace` | `21,097` (eval only) |
| `M_trace_shuffle` | Causal trace ablation (shuffle) | Trained `M_trace` with `w_prev` randomly permuted across the 2,000-trial batch (and `w_post - w_prev`, `P @ w_prev` recomputed) | Same as `M_trace` | `21,097` (eval only) |

- **Parameter parity:** `M_trace` has `21,097` parameters vs `M_present`'s `21,377` (`-280` params, `-1.31%`; candidate has slightly fewer parameters than the negative control).
- **Training budget (identical for `M_present` and `M_trace`):** `BCEWithLogitsLoss`, `AdamW(lr=3e-3, weight_decay=1e-2)`, `batch_size = 128`, `steps = 1,500`, float32 CPU, no early stopping.

---

## 6. Predeclared Outcomes & Frozen Pass/Fail Gates

Reported separately for every arm, seed, and stratum (`T_nat`, `T_sham`, `T_swap`, pooled mixture):
1. **Final task accuracy** (`acc`) and **net utility** (`util = acc - c * req_rate` at primary cost `c = 0.20`).
2. **Needed-retry recall** (`req_rate` on `T_swap`).
3. **Unnecessary-retry rate** (`req_rate` on `T_nat`, `T_sham`, and pooled unneeded `T_nat + T_sham`).
4. **Identical-present pair `(T_nat, T_swap)` discrimination & calibration:** exact Mann-Whitney AUROC (0.5 credit for ties), Brier score, and 10-bin ECE.

### Gate R2.0 — Preflight & Negative Control (Required Before Interpreting `M_trace`)
- All 7 preflight checks pass:
  - `P1`: bit-identical present pairs (`max_abs_diff == 0.0`) and zero answer collisions on `T_swap` (`collision_count == 0`, `a in {1, 3}`),
  - `P2`: `T_sham` transition-delta norm match `< 1e-5` and orthogonal projection `< 1e-5`,
  - `P3`: independent linear probe `val_acc >= 0.98` and `sham_orig_cue_acc >= 0.98`,
  - `P4`: fixed reader fixture `1.000` on `T_nat`/`T_sham` and `0.000` on `T_swap` without retry, `1.000` with retry, `max_abs_diff(r_A1(T_nat), r_A1(T_swap)) == 0.0`, and identical retry outcome across all 7 arms for every `(i, retry)`,
  - `P5`: exact budget equality across all retry arms at `B = 0.40, 0.25, 0.50`,
  - `P6`: parameter parity & disjoint seed hygiene,
  - `P7`: dev smoke test end-to-end through the same entry point.
- **`M_present` negative control on locked 5-seed run:** Mean pair `(T_nat, T_swap)` AUROC in `[0.45, 0.55]` AND `|req_rate(T_swap) - req_rate(T_nat)| <= 0.05` on every seed (`5/5`). Any above-chance `M_present` discrimination is a **leakage failure**, not a win.

### Gate R2.1 — Primary Superiority at Shared Budget `B = 0.40`
All required across the 5 locked seeds:
1. `M_trace` mean final accuracy `>= 0.90`.
2. `M_trace` mean unnecessary-retry rate `<= 0.10` on `T_nat` AND `<= 0.10` on `T_sham` (and pooled unneeded `<= 0.10`).
3. `M_trace` beats BOTH `A1` and `A2` on final accuracy AND on unnecessary-retry reduction (`unneeded_rate(baseline) - unneeded_rate(M_trace) > 0`) with 95% paired bootstrap CI strictly `> 0` and `5/5` seed wins.

### Gate R2.2 — Causal Trace Specificity
All required across the 5 locked seeds:
1. `M_trace_reset` pair `(T_nat, T_swap)` AUROC in `[0.45, 0.55]` (mean and `5/5` seeds) AND `|req_rate(T_swap) - req_rate(T_nat)| <= 0.05` on `5/5` seeds.
2. `M_trace_shuffle` pair `(T_nat, T_swap)` AUROC in `[0.45, 0.55]` (mean and `5/5` seeds) AND `|req_rate(T_swap) - req_rate(T_nat)| <= 0.05` on `5/5` seeds.
3. Both ablations lose `M_trace`'s accuracy advantage: `M_trace - M_trace_reset >= +0.15` and `M_trace - M_trace_shuffle >= +0.15` (95% paired bootstrap CI strictly `> 0`, `5/5` seeds).

### Overall Falsifier
R2 **FAILS** if any of `R2.0`, `R2.1`, or `R2.2` fails.
