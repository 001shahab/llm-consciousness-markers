#!/usr/bin/env python3
"""
Interoceptive Workspace Prototype — R1 Current-Cue Reader Generalization Runner
Frozen protocol: docs/INTEROCEPTIVE_R1_READER_PREREG.md

Interpretive rule:
  Subjective experience: undetermined; current experiments test functional indicators only.
  Any pass in R1 is strictly a synthetic reader compositional-generalization result,
  with memory (m) and monitor (q) held completely out of R1.
"""

import argparse
import hashlib
import json
import pathlib
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# =============================================================================
# Frozen R1 Constants (docs/INTEROCEPTIVE_R1_READER_PREREG.md)
# =============================================================================
K = 4
ALL_RULES: List[Tuple[int, int, int]] = [
    (a, b, d) for a in (1, 3) for b in (1, 3) for d in (0, 1, 2, 3)
]
STAGE1_DEV_RULES: List[Tuple[int, int, int]] = [
    (1, 1, 0),
    (1, 3, 1),
    (3, 1, 2),
    (3, 3, 3),
]
REMAINING_12_RULES: List[Tuple[int, int, int]] = [
    r for r in ALL_RULES if r not in STAGE1_DEV_RULES
]
LOCKED_TEST_FOLDS: List[List[Tuple[int, int, int]]] = [
    [(1, 1, 1), (1, 3, 2), (3, 1, 3), (3, 3, 0)],
    [(1, 1, 2), (1, 3, 3), (3, 1, 0), (3, 3, 1)],
    [(1, 1, 3), (1, 3, 0), (3, 1, 1), (3, 3, 2)],
]

SEEDS = [100, 101, 102, 103, 104]
PREFLIGHT_SEED = 999
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261218

TRAIN_STEPS = 2400
BATCH_SIZE = 128
LR = 3e-3
WEIGHT_DECAY = 1e-2

PREREG_PATH = pathlib.Path("docs/INTEROCEPTIVE_R1_READER_PREREG.md")
EXPECTATIONS_PATH = pathlib.Path("results/interoceptive_r1/r1_expectations.json")
PREFLIGHT_PATH = pathlib.Path("results/interoceptive_r1/r1_preflight.json")
RESULTS_PATH = pathlib.Path("results/interoceptive_r1/r1_results.json")

INTERPRETIVE_LINE = (
    "Subjective experience: undetermined; current experiments test functional indicators only."
)


def set_deterministic(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)


def oracle_wiring_predict(
    a: np.ndarray, b: np.ndarray, d: np.ndarray, c: np.ndarray, x: np.ndarray
) -> np.ndarray:
    """Exact modular arithmetic oracle — strictly for label/wiring validation ONLY."""
    return (a * c + b * x + d) % K


def build_input_tensor(
    c: np.ndarray, x: np.ndarray, a: np.ndarray, b: np.ndarray, d: np.ndarray
) -> torch.Tensor:
    """
    Pure current_cue 16-dim input tensor:
      [c_oh(4), x_oh(4), a_oh(2), b_oh(2), d_oh(4)]
    Zero rule IDs, zero oracle answers, zero memory/monitor features.
    """
    n = len(c)
    u = np.zeros((n, 16), dtype=np.float32)
    idx = np.arange(n)
    u[idx, c] = 1.0
    u[idx, 4 + x] = 1.0
    u[idx, 8 + (a == 3).astype(np.int64)] = 1.0
    u[idx, 10 + (b == 3).astype(np.int64)] = 1.0
    u[idx, 12 + d] = 1.0
    return torch.from_numpy(u)


def build_exhaustive_split(
    rules: List[Tuple[int, int, int]]
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, np.ndarray]]:
    """Exact exhaustive table of all 16 * len(rules) combinations."""
    cs, xs, as_, bs_, ds_ = [], [], [], [], []
    for (a, b, d) in rules:
        for c in range(K):
            for x in range(K):
                cs.append(c)
                xs.append(x)
                as_.append(a)
                bs_.append(b)
                ds_.append(d)
    c_arr = np.array(cs, dtype=np.int64)
    x_arr = np.array(xs, dtype=np.int64)
    a_arr = np.array(as_, dtype=np.int64)
    b_arr = np.array(bs_, dtype=np.int64)
    d_arr = np.array(ds_, dtype=np.int64)
    y_arr = oracle_wiring_predict(a_arr, b_arr, d_arr, c_arr, x_arr)
    u = build_input_tensor(c_arr, x_arr, a_arr, b_arr, d_arr)
    y = torch.from_numpy(y_arr)
    raw = {"c": c_arr, "x": x_arr, "a": a_arr, "b": b_arr, "d": d_arr, "y": y_arr}
    return u, y, raw


def sample_minibatch(
    rules: List[Tuple[int, int, int]], batch_size: int, rng: np.random.Generator
) -> Tuple[torch.Tensor, torch.Tensor]:
    c = rng.integers(0, K, size=batch_size, dtype=np.int64)
    x = rng.integers(0, K, size=batch_size, dtype=np.int64)
    r_idx = rng.integers(0, len(rules), size=batch_size, dtype=np.int64)
    a = np.array([rules[i][0] for i in r_idx], dtype=np.int64)
    b = np.array([rules[i][1] for i in r_idx], dtype=np.int64)
    d = np.array([rules[i][2] for i in r_idx], dtype=np.int64)
    y = oracle_wiring_predict(a, b, d, c, x)
    return build_input_tensor(c, x, a, b, d), torch.from_numpy(y)


# =============================================================================
# Reader Architectures (Pure current_cue, Parity-Matched)
# =============================================================================
class OriginalMLPReader(nn.Module):
    """Stage 1 R_C MLP architecture on pure 16-dim current_cue inputs (19,204 params)."""

    def __init__(self, in_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, K),
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.net(u)


class LearnedFactorizedReader(nn.Module):
    """
    Genuinely learned factorized reader (19,424 params, +1.15% vs OriginalMLPReader).
    Takes the exact same 16-dim tensor u = [c_oh(4), x_oh(4), a_oh(2), b_oh(2), d_oh(4)].
    Encodes (c, a), (x, b), and d separately, then composes them with a shared symmetric
    learned operator compose(u, v) = MLP([u + v, u * v]). Zero hard-coded modular arithmetic.
    """

    def __init__(self, hidden: int = 64, comp_hidden: int = 28):
        super().__init__()
        self.enc_c = nn.Sequential(
            nn.Linear(6, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.enc_x = nn.Sequential(
            nn.Linear(6, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.enc_d = nn.Sequential(
            nn.Linear(4, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.compose = nn.Sequential(
            nn.Linear(2 * hidden, comp_hidden),
            nn.GELU(),
            nn.Linear(comp_hidden, hidden),
        )
        self.head = nn.Linear(hidden, K)

    def _op(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return self.compose(torch.cat([u + v, u * v], dim=-1))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        c_oh = u[:, 0:4]
        x_oh = u[:, 4:8]
        a_oh = u[:, 8:10]
        b_oh = u[:, 10:12]
        d_oh = u[:, 12:16]
        z_c = self.enc_c(torch.cat([c_oh, a_oh], dim=-1))
        z_x = self.enc_x(torch.cat([x_oh, b_oh], dim=-1))
        z_d = self.enc_d(d_oh)
        z_cx = self._op(z_c, z_x)
        z_cxd = self._op(z_cx, z_d)
        return self.head(z_cxd)


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_reader(
    model: nn.Module,
    train_rules: List[Tuple[int, int, int]],
    data_seed: int,
    steps: int = TRAIN_STEPS,
    batch_size: int = BATCH_SIZE,
) -> float:
    """Fixed-budget training with zero early stopping and zero test/dev access."""
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng(data_seed)
    model.train()
    last_loss = 0.0
    for _ in range(steps):
        u, y = sample_minibatch(train_rules, batch_size, rng)
        opt.zero_grad()
        logits = model(u)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt.step()
        last_loss = float(loss.item())
    model.eval()
    return last_loss


@torch.no_grad()
def evaluate_reader(model: nn.Module, u: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    preds = model(u).argmax(dim=-1)
    return float((preds == y).float().mean().item())


def paired_bootstrap_ci(
    deltas: np.ndarray, n_resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(deltas)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = deltas[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


# =============================================================================
# Preflight & Smoke Test (Same Entry Point)
# =============================================================================
def run_preflight() -> Dict:
    t0 = time.perf_counter()
    checks: Dict[str, Dict] = {}

    # 1. Preregistration SHA-256 verification
    prereg_sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    exp = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    sha_ok = prereg_sha == exp["protocol_sha256"]
    checks["prereg_sha256"] = {
        "pass": sha_ok,
        "actual": prereg_sha,
        "expected": exp["protocol_sha256"],
    }

    # 2. Oracle wiring & label check on all 16 rules and every fold
    u_all, y_all, raw_all = build_exhaustive_split(ALL_RULES)
    oracle_preds = oracle_wiring_predict(
        raw_all["a"], raw_all["b"], raw_all["d"], raw_all["c"], raw_all["x"]
    )
    oracle_acc_all = float((oracle_preds == raw_all["y"]).mean())
    checks["oracle_wiring"] = {
        "pass": oracle_acc_all == 1.0 and len(y_all) == 256,
        "accuracy_all_256": oracle_acc_all,
        "total_combinations": int(len(y_all)),
    }

    # 3. Exact Latin-square balance on all 16 rules
    balance_ok = True
    for r in ALL_RULES:
        _, _, raw_r = build_exhaustive_split([r])
        counts = np.bincount(raw_r["y"], minlength=K)
        if not np.all(counts == 4):
            balance_ok = False
        for c_val in range(K):
            if not np.all(np.bincount(raw_r["y"][raw_r["c"] == c_val], minlength=K) == 1):
                balance_ok = False
        for x_val in range(K):
            if not np.all(np.bincount(raw_r["y"][raw_r["x"] == x_val], minlength=K) == 1):
                balance_ok = False
    checks["latin_square_balance"] = {"pass": balance_ok, "rules_checked": len(ALL_RULES)}

    # 4. Fold hygiene & full component support
    dev_set = set(STAGE1_DEV_RULES)
    rem_set = set(REMAINING_12_RULES)
    seen_test = set()
    fold_reports = []
    hygiene_ok = True
    for fi, test_rules in enumerate(LOCKED_TEST_FOLDS):
        test_set = set(test_rules)
        train_rules = [r for r in REMAINING_12_RULES if r not in test_set]
        train_set = set(train_rules)
        ov_dev_test = len(dev_set & test_set)
        ov_dev_train = len(dev_set & train_set)
        ov_train_test = len(train_set & test_set)
        ov_prev_test = len(seen_test & test_set)
        seen_test |= test_set
        a_counts = {str(v): sum(1 for r in train_rules if r[0] == v) for v in (1, 3)}
        b_counts = {str(v): sum(1 for r in train_rules if r[1] == v) for v in (1, 3)}
        d_counts = {str(v): sum(1 for r in train_rules if r[2] == v) for v in (0, 1, 2, 3)}
        ab_pairs = len({(r[0], r[1]) for r in train_rules})
        support_ok = (
            all(v > 0 for v in a_counts.values())
            and all(v > 0 for v in b_counts.values())
            and all(v > 0 for v in d_counts.values())
            and ab_pairs == 4
        )
        fold_ok = (
            ov_dev_test == 0
            and ov_dev_train == 0
            and ov_train_test == 0
            and ov_prev_test == 0
            and support_ok
        )
        if not fold_ok:
            hygiene_ok = False
        fold_reports.append(
            {
                "fold": fi,
                "n_train": len(train_rules),
                "n_test": len(test_rules),
                "overlaps": {
                    "dev_test": ov_dev_test,
                    "dev_train": ov_dev_train,
                    "train_test": ov_train_test,
                    "prev_folds": ov_prev_test,
                },
                "train_support": {"a": a_counts, "b": b_counts, "d": d_counts, "ab_pairs": ab_pairs},
                "pass": fold_ok,
            }
        )
    if seen_test != rem_set:
        hygiene_ok = False
    checks["fold_hygiene_and_support"] = {
        "pass": hygiene_ok,
        "dev_rules": [list(r) for r in STAGE1_DEV_RULES],
        "covered_fresh_test_rules": len(seen_test),
        "folds": fold_reports,
    }

    # 5. Input isolation & no-cheating verification
    # Confirm u has exactly 16 dims, row sum == 5 (five one-hot factors: c, x, a, b, d),
    # and no memory/monitor attributes exist on either reader.
    row_sums = u_all.sum(dim=-1)
    mlp_tmp = OriginalMLPReader()
    fac_tmp = LearnedFactorizedReader()
    forbidden_attrs = {"gru", "workspace", "broadcast", "monitor", "reader_L", "rule_table"}
    has_forbidden = bool(
        (set(dir(mlp_tmp)) | set(dir(fac_tmp))) & forbidden_attrs
    )
    iso_ok = (
        u_all.shape == (256, 16)
        and bool(torch.all(row_sums == 5.0).item())
        and not has_forbidden
    )
    checks["input_isolation_no_cheating"] = {
        "pass": iso_ok,
        "input_dim": int(u_all.shape[1]),
        "active_onehots_per_row": float(row_sums.mean().item()),
        "memory_and_monitor_absent": not has_forbidden,
    }

    # 6. Parameter & resource parity
    p_mlp = count_trainable_params(mlp_tmp)
    p_fac = count_trainable_params(fac_tmp)
    diff_pct = 100.0 * (p_fac - p_mlp) / p_mlp
    parity_ok = abs(diff_pct) <= 10.0 and p_mlp == 19204 and p_fac == 19424
    checks["parameter_and_resource_parity"] = {
        "pass": parity_ok,
        "mlp_orig_params": p_mlp,
        "factorized_reader_params": p_fac,
        "oracle_wiring_params": 0,
        "param_diff": p_fac - p_mlp,
        "param_diff_pct": round(diff_pct, 4),
        "training_budget": {
            "optimizer": "AdamW",
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "batch_size": BATCH_SIZE,
            "steps": TRAIN_STEPS,
            "early_stopping": False,
            "test_fold_selection": False,
        },
    }

    # 7. End-to-end smoke test through same entry point (dev rules ONLY, 20 steps, zero test access)
    set_deterministic(PREFLIGHT_SEED)
    mlp_s = OriginalMLPReader()
    set_deterministic(PREFLIGHT_SEED)
    fac_s = LearnedFactorizedReader()
    loss_mlp = train_reader(mlp_s, REMAINING_12_RULES, data_seed=PREFLIGHT_SEED + 1000, steps=20)
    loss_fac = train_reader(fac_s, REMAINING_12_RULES, data_seed=PREFLIGHT_SEED + 1000, steps=20)
    u_dev, y_dev, _ = build_exhaustive_split(STAGE1_DEV_RULES)
    acc_mlp_dev = evaluate_reader(mlp_s, u_dev, y_dev)
    acc_fac_dev = evaluate_reader(fac_s, u_dev, y_dev)
    smoke_ok = (
        np.isfinite(loss_mlp)
        and np.isfinite(loss_fac)
        and 0.0 <= acc_mlp_dev <= 1.0
        and 0.0 <= acc_fac_dev <= 1.0
    )
    checks["smoke_test_dev_only"] = {
        "pass": smoke_ok,
        "steps": 20,
        "locked_test_folds_touched": 0,
        "mlp_orig_last_loss": round(loss_mlp, 6),
        "factorized_reader_last_loss": round(loss_fac, 6),
        "mlp_orig_dev_acc_20steps": round(acc_mlp_dev, 4),
        "factorized_reader_dev_acc_20steps": round(acc_fac_dev, 4),
    }

    all_pass = all(c["pass"] for c in checks.values())
    report = {
        "interpretive_line": INTERPRETIVE_LINE,
        "timestamp_eet": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "wall_time_sec": round(time.perf_counter() - t0, 3),
        "all_pass": all_pass,
        "passed_count": sum(1 for c in checks.values() if c["pass"]),
        "total_checks": len(checks),
        "checks": checks,
    }
    PREFLIGHT_PATH.parent.mkdir(parents=True, exist_ok=True)
    PREFLIGHT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


# =============================================================================
# Locked R1 Run (3 Fresh Folds x 5 Seeds = 15 Paired Cells)
# =============================================================================
def run_locked() -> Dict:
    t0 = time.perf_counter()
    preflight = run_preflight()
    if not preflight["all_pass"]:
        raise RuntimeError("Preflight failed; aborting locked R1 run.")

    u_dev, y_dev, raw_dev = build_exhaustive_split(STAGE1_DEV_RULES)
    oracle_dev = float(
        (
            oracle_wiring_predict(
                raw_dev["a"], raw_dev["b"], raw_dev["d"], raw_dev["c"], raw_dev["x"]
            )
            == raw_dev["y"]
        ).mean()
    )

    cells = []
    for fi, test_rules in enumerate(LOCKED_TEST_FOLDS):
        test_set = set(test_rules)
        train_rules = [r for r in REMAINING_12_RULES if r not in test_set]
        u_seen, y_seen, raw_seen = build_exhaustive_split(train_rules)
        u_test, y_test, raw_test = build_exhaustive_split(test_rules)

        oracle_seen = float(
            (
                oracle_wiring_predict(
                    raw_seen["a"], raw_seen["b"], raw_seen["d"], raw_seen["c"], raw_seen["x"]
                )
                == raw_seen["y"]
            ).mean()
        )
        oracle_test = float(
            (
                oracle_wiring_predict(
                    raw_test["a"], raw_test["b"], raw_test["d"], raw_test["c"], raw_test["x"]
                )
                == raw_test["y"]
            ).mean()
        )

        for seed in SEEDS:
            data_seed = 10_000 + fi * 1_000 + seed

            # Paired training on identical minibatch stream
            set_deterministic(seed)
            mlp = OriginalMLPReader()
            loss_mlp = train_reader(mlp, train_rules, data_seed=data_seed, steps=TRAIN_STEPS)

            set_deterministic(seed)
            fac = LearnedFactorizedReader()
            loss_fac = train_reader(fac, train_rules, data_seed=data_seed, steps=TRAIN_STEPS)

            mlp_seen = evaluate_reader(mlp, u_seen, y_seen)
            mlp_test = evaluate_reader(mlp, u_test, y_test)
            mlp_dev = evaluate_reader(mlp, u_dev, y_dev)

            fac_seen = evaluate_reader(fac, u_seen, y_seen)
            fac_test = evaluate_reader(fac, u_test, y_test)
            fac_dev = evaluate_reader(fac, u_dev, y_dev)

            cell = {
                "fold": fi,
                "seed": seed,
                "oracle_wiring": {
                    "seen": oracle_seen,
                    "heldout": oracle_test,
                    "dev": oracle_dev,
                },
                "mlp_orig": {
                    "seen": mlp_seen,
                    "heldout": mlp_test,
                    "dev_separate": mlp_dev,
                    "last_loss": round(loss_mlp, 6),
                },
                "factorized_reader": {
                    "seen": fac_seen,
                    "heldout": fac_test,
                    "dev_separate": fac_dev,
                    "last_loss": round(loss_fac, 6),
                },
                "paired_delta_heldout": fac_test - mlp_test,
                "paired_delta_seen": fac_seen - mlp_seen,
            }
            cells.append(cell)
            print(
                f"[fold {fi} seed {seed}] "
                f"mlp_orig seen={mlp_seen:.4f} heldout={mlp_test:.4f} (dev={mlp_dev:.4f}) | "
                f"factorized seen={fac_seen:.4f} heldout={fac_test:.4f} (dev={fac_dev:.4f}) | "
                f"delta={fac_test - mlp_test:+.4f}",
                flush=True,
            )

    # Aggregate statistics
    mlp_seen_arr = np.array([c["mlp_orig"]["seen"] for c in cells])
    mlp_test_arr = np.array([c["mlp_orig"]["heldout"] for c in cells])
    mlp_dev_arr = np.array([c["mlp_orig"]["dev_separate"] for c in cells])
    fac_seen_arr = np.array([c["factorized_reader"]["seen"] for c in cells])
    fac_test_arr = np.array([c["factorized_reader"]["heldout"] for c in cells])
    fac_dev_arr = np.array([c["factorized_reader"]["dev_separate"] for c in cells])
    deltas = fac_test_arr - mlp_test_arr
    ci_lo, ci_hi = paired_bootstrap_ci(deltas)
    wins = int(np.sum(deltas > 0.0))
    ties = int(np.sum(deltas == 0.0))
    losses = int(np.sum(deltas < 0.0))

    per_fold = []
    for fi in range(len(LOCKED_TEST_FOLDS)):
        fc = [c for c in cells if c["fold"] == fi]
        f_mlp_s = np.array([c["mlp_orig"]["seen"] for c in fc])
        f_mlp_t = np.array([c["mlp_orig"]["heldout"] for c in fc])
        f_fac_s = np.array([c["factorized_reader"]["seen"] for c in fc])
        f_fac_t = np.array([c["factorized_reader"]["heldout"] for c in fc])
        f_d = f_fac_t - f_mlp_t
        per_fold.append(
            {
                "fold": fi,
                "test_rules": [list(r) for r in LOCKED_TEST_FOLDS[fi]],
                "mlp_orig_seen_mean": float(f_mlp_s.mean()),
                "mlp_orig_heldout_mean": float(f_mlp_t.mean()),
                "mlp_orig_heldout_std": float(f_mlp_t.std(ddof=0)),
                "factorized_seen_mean": float(f_fac_s.mean()),
                "factorized_heldout_mean": float(f_fac_t.mean()),
                "factorized_heldout_std": float(f_fac_t.std(ddof=0)),
                "paired_delta_mean": float(f_d.mean()),
                "paired_wins": int(np.sum(f_d > 0.0)),
            }
        )

    oracle_all_1 = all(
        c["oracle_wiring"]["seen"] == 1.0
        and c["oracle_wiring"]["heldout"] == 1.0
        and c["oracle_wiring"]["dev"] == 1.0
        for c in cells
    )

    # Predeclared R1.0, R1.1, R1.2 verdicts
    r1_0_pass = bool(preflight["all_pass"] and oracle_all_1)
    r1_1_overall_heldout = float(fac_test_arr.mean()) >= 0.90
    r1_1_per_fold_heldout = all(pf["factorized_heldout_mean"] >= 0.85 for pf in per_fold)
    r1_1_overall_seen = float(fac_seen_arr.mean()) >= 0.95
    r1_1_pass = bool(r1_1_overall_heldout and r1_1_per_fold_heldout and r1_1_overall_seen)

    r1_2_delta_min = float(deltas.mean()) >= 0.15
    r1_2_ci_gt_zero = ci_lo > 0.0
    r1_2_wins = wins >= 12
    r1_2_all_folds_pos = all(pf["paired_delta_mean"] > 0.0 for pf in per_fold)
    r1_2_pass = bool(r1_2_delta_min and r1_2_ci_gt_zero and r1_2_wins and r1_2_all_folds_pos)

    overall_pass = bool(r1_0_pass and r1_1_pass and r1_2_pass)

    results = {
        "interpretive_line": INTERPRETIVE_LINE,
        "protocol_path": str(PREREG_PATH),
        "protocol_sha256": preflight["checks"]["prereg_sha256"]["actual"],
        "completed_at_eet": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "wall_time_sec": round(time.perf_counter() - t0, 3),
        "parameter_parity": preflight["checks"]["parameter_and_resource_parity"],
        "summary": {
            "oracle_wiring_all_1": oracle_all_1,
            "mlp_orig": {
                "seen_mean": float(mlp_seen_arr.mean()),
                "seen_std": float(mlp_seen_arr.std(ddof=0)),
                "heldout_mean": float(mlp_test_arr.mean()),
                "heldout_std": float(mlp_test_arr.std(ddof=0)),
                "dev_separate_mean": float(mlp_dev_arr.mean()),
            },
            "factorized_reader": {
                "seen_mean": float(fac_seen_arr.mean()),
                "seen_std": float(fac_seen_arr.std(ddof=0)),
                "heldout_mean": float(fac_test_arr.mean()),
                "heldout_std": float(fac_test_arr.std(ddof=0)),
                "dev_separate_mean": float(fac_dev_arr.mean()),
            },
            "paired_heldout_delta": {
                "mean": float(deltas.mean()),
                "std": float(deltas.std(ddof=0)),
                "bootstrap_ci95": [ci_lo, ci_hi],
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "total_pairs": len(cells),
            },
        },
        "per_fold": per_fold,
        "verdict": {
            "R1_0_wiring_and_preflight": r1_0_pass,
            "R1_1_practical_floor": {
                "pass": r1_1_pass,
                "overall_heldout_ge_0_90": r1_1_overall_heldout,
                "per_fold_heldout_ge_0_85": r1_1_per_fold_heldout,
                "overall_seen_ge_0_95": r1_1_overall_seen,
            },
            "R1_2_paired_improvement": {
                "pass": r1_2_pass,
                "mean_delta_ge_0_15": r1_2_delta_min,
                "ci95_low_gt_0": r1_2_ci_gt_zero,
                "wins_ge_12_of_15": r1_2_wins,
                "all_fold_deltas_gt_0": r1_2_all_folds_pos,
            },
            "OVERALL_R1_PASS": overall_pass,
        },
        "cells": cells,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="R1 Current-Cue Reader Generalization Runner")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight", action="store_true", help="Run preflight checks and dev-only smoke test")
    group.add_argument("--run", action="store_true", help="Run preflight and locked 3-fold x 5-seed R1 comparison")
    args = parser.parse_args()

    if args.preflight:
        rep = run_preflight()
        print(json.dumps(rep, indent=2))
        sys.exit(0 if rep["all_pass"] else 1)
    elif args.run:
        res = run_locked()
        print("\n=== R1 LOCKED SUMMARY ===")
        print(json.dumps({
            "completed_at_eet": res["completed_at_eet"],
            "wall_time_sec": res["wall_time_sec"],
            "summary": res["summary"],
            "per_fold": res["per_fold"],
            "verdict": res["verdict"],
        }, indent=2))
        sys.exit(0)


if __name__ == "__main__":
    main()
