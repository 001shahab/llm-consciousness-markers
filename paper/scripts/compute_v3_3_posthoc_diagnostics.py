#!/usr/bin/env python3
"""
Read-only post-hoc diagnostic audit of the frozen v3.3 orbit-disjoint study.

Uses the 100 saved test NPZ files in results/v3_3_orbit_disjoint/logits/ and
deterministically regenerates validation and test targets via the frozen
scripts/run_v3_3_orbit_disjoint.py generator (no retraining, no edits to results/).

Outputs:
  - paper/tables/tab_v3_3_posthoc_diagnostics.tex
  - paper/tables/v3_3_posthoc_diagnostics.json
"""
import argparse
import json
import os
import sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import run_v3_3_orbit_disjoint as v33  # noqa: E402

ACTION_LABELS = {
    0: "ACT\\_0",
    1: "ACT\\_1",
    2: "ACT\\_2",
    3: "ACT\\_3",
    4: "MIT",
}
ACTION_PLAIN = {0: "ACT_0", 1: "ACT_1", 2: "ACT_2", 3: "ACT_3", 4: "mitigate"}


def regenerate_targets(pairs, allowed_offsets, world_stream, act_stream, s, f, T, device):
    w_rng, _ = v33.make_rng(world_stream, s, f, T)
    a_rng, _ = v33.make_rng(act_stream, s, f, T)
    n_batches = v33.N_EVAL_EPISODES // v33.EVAL_BATCH_SIZE
    a_list, c_list = [], []
    for _ in range(n_batches):
        batch = v33.LGDMHCCBatch(v33.EVAL_BATCH_SIZE, T, pairs, w_rng, device)
        hist = v33.precompute_common_history(batch, a_rng, allowed_offsets, record_visitation=False)
        a_list.append(torch.stack(hist["a_stars"], dim=1).cpu().numpy())
        c_list.append(torch.stack(hist["c_stars"], dim=1).cpu().numpy())
    return np.concatenate(a_list, axis=0).astype(np.int8), np.concatenate(c_list, axis=0).astype(np.int8)


def main():
    parser = argparse.ArgumentParser(
        description="Read-only post-hoc diagnostic audit of the frozen v3.3 orbit-disjoint study."
    )
    parser.add_argument(
        "--logits-dir",
        default=os.path.join(ROOT, "results", "v3_3_orbit_disjoint", "logits"),
        help="Directory containing the 100 saved v3.3 test NPZ files.",
    )
    parser.add_argument(
        "--supplement",
        default=os.path.join(ROOT, "paper", "reproducibility", "v3_3_posthoc_score_supplement.npz"),
        help="Clean-checkout minimal score supplement NPZ (used if --logits-dir is absent or --use-supplement is set).",
    )
    parser.add_argument(
        "--use-supplement",
        action="store_true",
        help="Force reading from --supplement even when --logits-dir is present.",
    )
    args = parser.parse_args()

    device = torch.device("cpu")
    logits_dir = args.logits_dir
    use_supplement = args.use_supplement or not os.path.isdir(logits_dir)
    supp_data = None
    if use_supplement:
        if not os.path.isfile(args.supplement):
            raise FileNotFoundError(
                f"Neither logits dir ({logits_dir}) nor supplement ({args.supplement}) found."
            )
        print(f"[input mode] clean-checkout supplement: {args.supplement}")
        supp_data = np.load(args.supplement)
    else:
        print(f"[input mode] full saved NPZ directory: {logits_dir}")

    cell_W_acc = []
    cell_P_acc = []
    cell_const_val_acc = []
    cell_const_fixed_acc = []
    val_selected = []

    total_steps = 0
    exact_label_matches = 0
    fp16_W_disagree = 0
    fp16_P_disagree = 0

    support = np.zeros(20, dtype=np.int64)
    W_correct = np.zeros(20, dtype=np.int64)
    P_correct = np.zeros(20, dtype=np.int64)
    const_correct = np.zeros(20, dtype=np.int64)

    cell_W_recalls = []
    cell_P_recalls = []
    cell_const_recalls = []

    for s in range(v33.N_SEEDS):
        for f in range(1, v33.N_FOLDS + 1):
            sp = v33.get_fold_split(f)
            for T in v33.EVAL_HORIZONS:
                # 1. Deterministically regenerate validation targets & choose constant
                a_val, c_val = regenerate_targets(
                    sp["val_pairs"], sp["val_offsets"],
                    v33.STREAM_VAL_WORLD, v33.STREAM_VAL_ACT, s, f, T, device,
                )
                j_val = (a_val.astype(np.int32) * 4 + c_val.astype(np.int32)).reshape(-1)
                best_j = int(np.bincount(j_val, minlength=20).argmax())
                best_a, best_c = divmod(best_j, 4)
                val_selected.append((best_a, best_c))

                # 2. Deterministically regenerate test targets & compare with saved NPZ
                a_te_regen, c_te_regen = regenerate_targets(
                    sp["test_pairs"], sp["test_offsets"],
                    v33.STREAM_TEST_WORLD, v33.STREAM_TEST_ACT, s, f, T, device,
                )
                cell_key = f"s{s}_f{f}_T{T}"
                if use_supplement:
                    a_saved = supp_data[f"{cell_key}__a_stars"]
                    c_saved = supp_data[f"{cell_key}__c_stars"]
                    W_joint = supp_data[f"{cell_key}__W_joint"].astype(np.int8)
                    P_joint = supp_data[f"{cell_key}__P_joint"].astype(np.int8)
                else:
                    npz_path = os.path.join(logits_dir, f"{cell_key}.npz")
                    d = np.load(npz_path)
                    a_saved = d["a_stars"]
                    c_saved = d["c_stars"]
                    W_joint = d["W_joint"].astype(np.int8)
                    P_joint = d["P_joint"].astype(np.int8)

                n_steps = a_saved.size
                total_steps += n_steps
                matches = int(np.sum((a_te_regen == a_saved) & (c_te_regen == c_saved)))
                exact_label_matches += matches
                assert matches == n_steps, f"Target mismatch in s{s}_f{f}_T{T}"

                # 3. Equal-weighted cell accuracies
                const_val_mask = ((a_saved == best_a) & (c_saved == best_c)).astype(np.int8)
                const_fixed_mask = ((a_saved == 4) & (c_saved == 3)).astype(np.int8)

                cell_W_acc.append(float(W_joint.mean()))
                cell_P_acc.append(float(P_joint.mean()))
                cell_const_val_acc.append(float(const_val_mask.mean()))
                cell_const_fixed_acc.append(float(const_fixed_mask.mean()))

                # 4. fp16 logit argmax vs exact saved correctness masks
                if use_supplement:
                    fp16_W_disagree += int(np.sum(supp_data[f"{cell_key}__W_fp16_mismatch"]))
                    fp16_P_disagree += int(np.sum(supp_data[f"{cell_key}__P_fp16_mismatch"]))
                else:
                    W_fp16_ok = (
                        (d["W_act_logits"].argmax(axis=-1) == a_saved)
                        & (d["W_cons_logits"].argmax(axis=-1) == c_saved)
                    ).astype(np.int8)
                    P_fp16_ok = (
                        (d["P_act_logits"].argmax(axis=-1) == a_saved)
                        & (d["P_cons_logits"].argmax(axis=-1) == c_saved)
                    ).astype(np.int8)
                    fp16_W_disagree += int(np.sum(W_fp16_ok != W_joint))
                    fp16_P_disagree += int(np.sum(P_fp16_ok != P_joint))

                # 5. Class-wise counts from exact saved correctness masks
                j_saved = (a_saved.astype(np.int32) * 4 + c_saved.astype(np.int32)).reshape(-1)
                w_flat = W_joint.reshape(-1)
                p_flat = P_joint.reshape(-1)
                c_flat = const_val_mask.reshape(-1)

                c_w_rec, c_p_rec, c_c_rec = {}, {}, {}
                for j in range(20):
                    mask = (j_saved == j)
                    cnt = int(mask.sum())
                    if cnt > 0:
                        support[j] += cnt
                        wc = int(w_flat[mask].sum())
                        pc = int(p_flat[mask].sum())
                        cc = int(c_flat[mask].sum())
                        W_correct[j] += wc
                        P_correct[j] += pc
                        const_correct[j] += cc
                        c_w_rec[j] = wc / cnt
                        c_p_rec[j] = pc / cnt
                        c_c_rec[j] = cc / cnt
                cell_W_recalls.append(c_w_rec)
                cell_P_recalls.append(c_p_rec)
                cell_const_recalls.append(c_c_rec)

    supported_classes = [j for j in range(20) if support[j] > 0]
    assert len(supported_classes) == 10, f"Expected 10 supported classes, got {len(supported_classes)}"
    assert all(sel == (4, 3) for sel in val_selected), "Not all 100 val selections were (4, 3)"

    per_class = []
    for j in supported_classes:
        a, c = divmod(j, 4)
        sup = int(support[j])
        w_rec_cell = float(np.mean([cr[j] for cr in cell_W_recalls]))
        p_rec_cell = float(np.mean([cr[j] for cr in cell_P_recalls]))
        c_rec_cell = float(np.mean([cr[j] for cr in cell_const_recalls]))
        w_rec_pool = float(W_correct[j] / sup)
        p_rec_pool = float(P_correct[j] / sup)
        c_rec_pool = float(const_correct[j] / sup)
        per_class.append({
            "a": a,
            "c": c,
            "action_name": ACTION_PLAIN[a],
            "support": sup,
            "support_share": float(sup / total_steps),
            "W_recall_cell_mean": w_rec_cell,
            "P_recall_cell_mean": p_rec_cell,
            "const_recall_cell_mean": c_rec_cell,
            "W_error_cell_mean": 1.0 - w_rec_cell,
            "P_error_cell_mean": 1.0 - p_rec_cell,
            "const_error_cell_mean": 1.0 - c_rec_cell,
            "W_recall_pooled": w_rec_pool,
            "P_recall_pooled": p_rec_pool,
            "const_recall_pooled": c_rec_pool,
        })

    macro_W_cell = float(np.mean([r["W_recall_cell_mean"] for r in per_class]))
    macro_P_cell = float(np.mean([r["P_recall_cell_mean"] for r in per_class]))
    macro_C_cell = float(np.mean([r["const_recall_cell_mean"] for r in per_class]))

    macro_W_pooled = float(np.mean([r["W_recall_pooled"] for r in per_class]))
    macro_P_pooled = float(np.mean([r["P_recall_pooled"] for r in per_class]))
    macro_C_pooled = float(np.mean([r["const_recall_pooled"] for r in per_class]))

    summary = {
        "n_cells": len(cell_W_acc),
        "total_test_steps": total_steps,
        "exact_regenerated_label_matches": exact_label_matches,
        "val_selected_all_mitigate_3": all(sel == (4, 3) for sel in val_selected),
        "val_selected_count_mitigate_3": sum(1 for sel in val_selected if sel == (4, 3)),
        "equal_weighted_cell_mean_joint_acc": {
            "W": float(np.mean(cell_W_acc)),
            "P": float(np.mean(cell_P_acc)),
            "const_val_selected": float(np.mean(cell_const_val_acc)),
            "const_fixed_4_3": float(np.mean(cell_const_fixed_acc)),
        },
        "pooled_micro_joint_acc": {
            "W": float(W_correct.sum() / total_steps),
            "P": float(P_correct.sum() / total_steps),
            "const_val_selected": float(const_correct.sum() / total_steps),
        },
        "exploratory_macro_recall_cell_mean": {
            "W": macro_W_cell,
            "P": macro_P_cell,
            "const": macro_C_cell,
        },
        "exploratory_macro_recall_pooled": {
            "W": macro_W_pooled,
            "P": macro_P_pooled,
            "const": macro_C_pooled,
        },
        "fp16_argmax_vs_exact_mask_disagreements": {
            "W_rows": fp16_W_disagree,
            "P_rows": fp16_P_disagree,
            "total_rows": total_steps,
        },
        "per_class": per_class,
    }

    out_json = os.path.join(ROOT, "paper", "tables", "v3_3_posthoc_diagnostics.json")
    with open(out_json, "w") as fh:
        json.dump(summary, fh, indent=2)

    # Write clean IEEE LaTeX table (equal-weighted across 100 cells, matching W/P joint accuracy convention)
    lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Post-hoc v3.3 diagnostic audit (100 cells, 358,400 prescribed-history test steps): validation-selected constant baseline vs.\ shared ($W$) and private ($P$) feedback, with equal-weighted 100-cell class-wise recall and error across the 10 supported joint classes $(a^*, c^*)$ from exact saved correctness masks.}",
        r"\label{tab:v33_posthoc}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Class $(a^*,c^*)$ & Support & Share & $W$ rec. & $P$ rec. & Const. & $W$ err. & $P$ err. \\",
        r"\midrule",
    ]
    for r in per_class:
        cls_str = f"({ACTION_LABELS[r['a']]}, {r['c']})"
        lines.append(
            f"{cls_str} & {r['support']:,} & {100*r['support_share']:.2f}\\% & "
            f"{100*r['W_recall_cell_mean']:.2f}\\% & {100*r['P_recall_cell_mean']:.2f}\\% & {100*r['const_recall_cell_mean']:.2f}\\% & "
            f"{100*r['W_error_cell_mean']:.2f}\\% & {100*r['P_error_cell_mean']:.2f}\\% \\\\"
        )
    lines.extend([
        r"\midrule",
        f"Macro avg.\\ (10 classes) & 358,400 & 100.0\\% & "
        f"{100*macro_W_cell:.2f}\\% & {100*macro_P_cell:.2f}\\% & {100*macro_C_cell:.2f}\\% & "
        f"{100*(1-macro_W_cell):.2f}\\% & {100*(1-macro_P_cell):.2f}\\% \\\\",
        f"Cell-mean joint acc.\\ & 100 cells & --- & "
        f"{100*summary['equal_weighted_cell_mean_joint_acc']['W']:.2f}\\% & "
        f"{100*summary['equal_weighted_cell_mean_joint_acc']['P']:.2f}\\% & "
        f"{100*summary['equal_weighted_cell_mean_joint_acc']['const_val_selected']:.2f}\\% & "
        f"{100*(1-summary['equal_weighted_cell_mean_joint_acc']['W']):.2f}\\% & "
        f"{100*(1-summary['equal_weighted_cell_mean_joint_acc']['P']):.2f}\\% \\\\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\par\smallskip\parbox{\linewidth}{\footnotesize Post-hoc / exploratory audit on identical prescribed histories (not policy rollouts); does not alter the locked 6/10 preregistered gate. Validation-selected constant chose \texttt{(MIT, 3)} in 100/100 cells (equal-weighted cell mean 0.408889 vs.\ $W$ 0.405227 and $P$ 0.361396). Regenerated test targets matched all 358,400/358,400 saved step labels. Class recalls use exact saved correctness masks (fp16-logit argmax disagrees with exact masks on 99 $W$ and 200 $P$ rows). Pooled step-weighted macro recall across all 358,400 steps is 28.93\% ($W$), 24.68\% ($P$), and 10.00\% (constant).}",
        r"\end{table}",
    ])
    out_tex = os.path.join(ROOT, "paper", "tables", "tab_v3_3_posthoc_diagnostics.tex")
    with open(out_tex, "w") as fh:
        fh.write("\n".join(lines) + "\n")

    print("Wrote:", out_tex, "and", out_json)
    print(f"Cell-mean macro recall: W={100*macro_W_cell:.2f}%, P={100*macro_P_cell:.2f}%, const={100*macro_C_cell:.2f}%")
    print(f"Pooled macro recall:    W={100*macro_W_pooled:.2f}%, P={100*macro_P_pooled:.2f}%, const={100*macro_C_pooled:.2f}%")


if __name__ == "__main__":
    main()

