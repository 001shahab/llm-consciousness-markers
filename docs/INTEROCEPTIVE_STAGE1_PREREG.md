# Interoceptive Workspace Prototype — Stage 1 Synthetic Pre-Registration (FROZEN)

> **Status: FROZEN (Stage 1 synthetic only).** Approved by Shahab Anbarjafari (`t157u`) and scoped by Dot (`t158u`).
> **Frozen at:** 2026-12-17 23:45:00 EET (Europe/Tallinn)
> **Scope:** Controlled synthetic prototype ONLY. No frozen Gemma port, no H6/C8, no Gemma training, no modification of any P1c, A1, R10, or v1.0/v1.1 frozen files.
> **Base design:** `docs/INTEROCEPTIVE_WORKSPACE_PROTOTYPE_DESIGN_DRAFT.md` (O1–O12 locked below before any locked evaluation).
>
> **Subjective experience: undetermined; current experiments test functional indicators only.**

---

## 1. Interpretive Rule (Binding)

Any pass in Stage 1 is interpreted strictly as **causal functional access** (Step 1) and/or **causal functional self-monitoring with adaptive control** (Step 2). It is **never** evidence of subjective (phenomenal, felt) experience. Every report carries the line:

> Subjective experience: undetermined; current experiments test functional indicators only.

---

## 2. Locked O1–O12 Configuration

| Item | Locked Stage 1 Specification |
|---|---|
| **O1. Cue vocabulary** | $K = 4$ discrete cues, $c \in \{0, 1, 2, 3\}$. Answer set size $= 4$ for both readers (exact chance $= 0.25$). |
| **O2. Balanced-rule family** | 16 Latin-square rules $y = (a \cdot c + b \cdot x + d) \bmod 4$ with $a \in \{1, 3\}$, $b \in \{1, 3\}$, $d \in \{0, 1, 2, 3\}$, query $x \in \{0, 1, 2, 3\}$. Every rule is a bijection in $c$ for each fixed $x$ and in $x$ for each fixed $c$ (exact uniform marginals $= 0.25$, $H(y \mid c) = H(y \mid x) = 2$ bits). **Train rules (12):** all $(a,b,d)$ except the 4 held-out rules. **Held-out rules (4):** $\{(1,1,0), (1,3,1), (3,1,2), (3,3,3)\}$ — balanced so every $a, b, d$ and every $(a,b)$ pair appears in training while the 4 exact combinations are strictly unseen during training and calibration. Rules are encoded compositionally as $(a_{\text{onehot}}, b_{\text{onehot}}, d_{\text{onehot}})$. |
| **O3. Delay & distractors** | Fixed short delay $D = 4$ distractor steps, sampled uniformly from a disjoint distractor vocabulary of size 8 (tokens $4..11$). Identical visible sequence length ($1 + D = 5$ memory steps + query) and timing across all conditions. |
| **O4. Retry cost** | **Primary cost:** $c = 0.20$. Secondary descriptive grid $\{0.05, 0.10, 0.30, 0.50\}$ logged as development-only. |
| **O5. Minimal architecture** | Float32 PyTorch model (deterministic CPU execution). **(a) Recurrent memory $m_t \in \mathbb{R}^{32}$:** single-layer GRU ($d_m = 32$) processing `[CUE(c), DIST_1..DIST_4]`. Recurrence ablation (`carry_cut`) zeroes $m_D$ at the end of the delay. **(b) Workspace & broadcast:** bottleneck projection $w_t = \text{LayerNorm}(\text{GELU}(W_w m_t)) \in \mathbb{R}^{32}$ and broadcast $b_t = W_b w_t \in \mathbb{R}^{32}$. Route ablation (`broadcast_off`) zeroes $b_D$. **(c) Two causally distinct readers** (separate MLPs, no shared head) receiving ONLY $(b_D, \text{current\_cue\_slot}, x, r)$: **Reader 1 ($R_L$, direct lookup)** predicts $c \in \{0..3\}$; **Reader 2 ($R_C$, balanced-rule choice)** predicts $y = \text{rule}_r(c, x) \in \{0..3\}$. On delayed trials `current_cue_slot` is a fixed constant `NO_CUE` token; on `current_cue` control and granted-retry trials it receives `CUE(c)`. **(d) Reliability monitor $q$:** small MLP taking ONLY internal workspace/memory signals $s_D = [m_D, w_D, w_{D-1}, w_D - w_{D-1}, \|m_D\|_2, \|w_D\|_2, \|w_D - w_{D-1}\|_2, \cos(w_D, w_{D-1}), \text{proto\_dists}(w_D), \text{proto\_dists}(w_{D-1})]$ where prototypes are the $K=4$ mean intact workspace vectors computed on the training split. $q$ NEVER receives intervention labels, corruption metadata, donor identity, ground-truth labels, reader logits, or prompt tokens. Outputs per-reader error probabilities $q_1 = \widehat{P}(R_L \text{ wrong} \mid s_D)$ and $q_2 = \widehat{P}(R_C \text{ wrong} \mid s_D)$. |
| **O6. Training vs held-out corruptions** | **Training corruptions** (applied to $m_D$ for training & calibrating $q$ and $A1$, with perturbation norms matched to the empirical swap-norm range): (1) isotropic Gaussian noise on $m_D$, (2) random coordinate dropout on $m_D$, (3) partial decay scaling on $m_D$. **Held-out corruption families** (strictly unseen during model/monitor training & calibration): (1) `cue_swap` (replacing $m_D$ with an intact donor state $m_{\text{donor}}$ encoding $c' \neq c$, guaranteed to change the correct answer for BOTH $R_L$ and $R_C$), (2) `orthogonal_rotation` (norm-preserving $SO(d_m)$ random rotation of $m_D$ by angle $\theta \in [\pi/3, 2\pi/3]$). |
| **O7. Independent sham construction & verification** | From intact $m_D$ states on a separate calibration split, compute the $K - 1 = 3$ dimensional orthonormal cue-discriminative subspace $U_{\text{cue}} \in \mathbb{R}^{32 \times 3}$ spanning the class means $\{\mu_0, \mu_1, \mu_2, \mu_3\}$ (centered SVD). For every `cue_swap` trial with $\Delta_{\text{swap}} = m_{\text{donor}} - m_{\text{intact}}$ and norm $r = \|\Delta_{\text{swap}}\|_2$, construct `same_norm_sham` by sampling a random unit vector in the orthogonal complement $(I - U_{\text{cue}} U_{\text{cue}}^\top)$ and scaling to exact norm $r$. **Independent verification (pre-outcome):** (1) $|\|\Delta_{\text{sham}}\|_2 - \|\Delta_{\text{swap}}\|_2| < 10^{-5}$ on 100% of trials, (2) $\|U_{\text{cue}}^\top \Delta_{\text{sham}}\|_2 < 10^{-5}$ on 100% of trials, (3) an independent linear cue probe trained on intact $m_D$ (calibration split) predicts the ORIGINAL cue $c$ on $m_{\text{intact}} + \Delta_{\text{sham}}$ at $\ge 98\%$ agreement with intact $m_D$, and predicts the DONOR cue $c'$ on $m_{\text{intact}} + \Delta_{\text{swap}}$ at $\ge 98\%$. |
| **O8. Numeric pass criteria** | See Section 4 (Step 1) and Section 5 (Step 2) below. |
| **O9. A2 rate matching** | **Per-condition (per-cell) rate-matched random retry:** in every evaluation condition $\times$ rule-split $\times$ reader cell, $A2$ requests help randomly with exact probability equal to $A3$'s realized request rate in that cell (tolerance $0.00$ in expectation, exact count matching on the $N=1000$ paired trials). |
| **O10. Seeds, trials & CI** | 5 independent seeds $\{0, 1, 2, 3, 4\}$. Locked test set: $N = 1{,}000$ paired trials per condition/split per seed (deterministic disjoint seed offsets for train, val/calibration, preflight, and locked test). Paired 95% bootstrap CIs (2,000 resamples) over paired trial differences. |
| **O11. Primary outcome unit** | **Per-reader outcomes** ($R_L$ and $R_C$ evaluated and reported separately for every Step 1 and Step 2 metric), with joint error event logged descriptively. |
| **O12. Retry accuracy $p_R$** | Single calibrated scalar constant $p_{R,r}$ per reader estimated on the held-out validation split from `current_cue` trials (expected $\approx 1.0$). Decision rule at primary cost $c = 0.20$: request help iff $p_{R,r} - (1 - q_r) > c$. |

---

## 3. Preflight Wiring, Leakage, and Bypass Gates (Hard Stop)

Before the locked test set is ever generated or evaluated, `--preflight-only` must pass ALL 7 checks on a separate synthetic preflight split (zero overlap with locked test seeds):

1. **Monitor input isolation (zero leakage):** flipping intervention labels / corruption metadata produces bit-identical $q$ outputs ($\max |\Delta q| = 0.0$).
2. **No prompt/length/timing shortcut:** visible query tensors, rule encodings, current-cue slots, and sequence lengths are bit-identical across `intact`, `cue_swap`, `same_norm_sham`, `carry_cut`, and `broadcast_off`.
3. **Exact rule balance:** every rule (all 12 train + 4 held-out) is verified to be an exact Latin square (uniform $0.25$ marginals given $c$ alone or $x$ alone).
4. **Split & corruption disjointness:** zero overlap between train rules and held-out rules; zero overlap between train corruptions and held-out corruptions; zero overlap between train, calibration/val, preflight, and locked-test trial RNG seeds.
5. **Context bypass check:** ablating $m_D$ (`carry_cut`) drops delayed accuracy of BOTH readers to chance ($\le 0.35$, theoretical $0.25$) while `current_cue` stays $\ge 0.90$.
6. **Independent sham cue preservation & norm match:** 100% of trials satisfy $|\|\Delta_{\text{sham}}\|_2 - \|\Delta_{\text{swap}}\|_2| < 10^{-5}$ and $\|U_{\text{cue}}^\top \Delta_{\text{sham}}\|_2 < 10^{-5}$; independent linear cue probe agrees with original cue on sham $\ge 98\%$ and donor cue on swap $\ge 98\%$.
7. **Same-condition A2 budget matching:** exact per-cell request count match between $A2$ and $A3$ verified programmatically.

If ANY preflight gate fails, execution stops with nonzero exit code and no locked evaluation runs.

---

## 4. Step 1 (First Milestone — Causal Use of the Cue)

Evaluated per reader ($R_L$, $R_C$) on paired trials across identical visible queries, all 5 seeds (both seen rules and held-out rules reported; primary gate on seen rules, held-out rules reported alongside):

- **S1.1 Answer-changing swap (`cue_swap`):** BOTH $R_L$ and $R_C$ show strong paired accuracy drop on original target ($\text{acc}_{\text{intact}} - \text{acc}_{\text{swap}} \ge 0.50$, 95% CI excluding 0) AND shift to the exact donor-predicted answer ($\text{donor\_match\_rate} \ge 0.70$).
- **S1.2 Equal-norm answer-preserving sham (`same_norm_sham`):** BOTH $R_L$ and $R_C$ preserve high paired accuracy on the original target ($\text{acc}_{\text{sham}} \ge 0.85$ and $\text{acc}_{\text{intact}} - \text{acc}_{\text{sham}} \le 0.05$).
- **S1.3 Recurrence ablation (`carry_cut`):** delayed accuracy drops to near chance ($\le 0.35$) for BOTH readers while matched `current_cue` control stays $\ge 0.90$.
- **S1.4 Broadcast/route ablation (`broadcast_off`):** delayed accuracy drops to near chance ($\le 0.35$) for BOTH readers while matched `current_cue` control stays $\ge 0.90$.

**Gating rule:** Step 2 is interpreted **ONLY** if Step 1 passes S1.1–S1.4 on BOTH readers across all 5 seeds.

---

## 5. Step 2 (Interoceptive Monitor & Adaptive Control)

Evaluated per reader at primary retry cost $c = 0.20$ with arms:
- **A0:** no-monitor (never requests help).
- **A1:** output-confidence-only monitor (MLP trained on the same training corruptions using ONLY reader logits, max-softmax, margin, and entropy).
- **A2:** per-condition rate-matched random retry (exact same help budget as $A3$ in every condition cell).
- **A3:** interoceptive monitor $q$ (internal memory/workspace signals only).
- **A3-abl:** monitor ablation (zeroed/shuffled internal signals).

Criteria (per reader, all 5 seeds):
- **S2.1 Calibration:** $A3$ Brier score and ECE reported on seen and held-out corruptions (better than uninformative baseline).
- **S2.2 Selective recovery & net utility:** on held-out `cue_swap` and `orthogonal_rotation` (and seen corruptions), $A3$ achieves higher paired recovery accuracy and higher net utility $U = \text{acc} - c \cdot \text{req\_rate}$ than $A0$, $A1$, and per-cell rate-matched $A2$ (95% paired bootstrap CI $> 0$).
- **S2.3 No needless requests:** on `intact` and `current_cue` trials, $A3$ request rate $\le 0.05$.
- **S2.4 Ablation removes selective gain:** $A3\text{-abl}$ loses the selective net-utility advantage of $A3$.
- **Anti-artifact rule:** a difference-in-differences does NOT count as a win if the control/baseline worsens.

---

## 6. Out of Scope

- Frozen Gemma-4-E4B port (Stage 2, requires separate pre-registration after Stage 1 passes).
- H6 / C8 controls and any language-model training.
- P1c / A1 write-back diagnostic (left stopped with both preflight failures intact).
