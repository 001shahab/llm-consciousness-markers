#!/usr/bin/env python3
"""Generate every LaTeX table and figure for the IEEE TAI manuscript.

All result numbers are read from frozen JSON summaries under results/.
The only constants in this file are preregistered decision thresholds
(gates), labels, and file paths. Run from the repository root:

    .venv/bin/python paper/scripts/generate_tables_and_figures.py
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
TAB = ROOT / "paper" / "tables"
FIG = ROOT / "paper" / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

_parser = argparse.ArgumentParser(description="Generate IEEE TAI manuscript tables and figures.")
_parser.add_argument(
    "--supplement-dir",
    type=Path,
    default=ROOT / "paper" / "reproducibility",
    help="Fallback directory containing clean-checkout supplement copies of untracked JSON inputs.",
)
_args, _ = _parser.parse_known_args()
SUPP = _args.supplement_dir
SUPP_FALLBACKS = {
    "results/v3_3_orbit_disjoint/preflight.json": "v3_3_preflight.json",
    "results/many_specialist_pilot/splits_frozen.json": "splits_frozen.json",
}
_USED_FALLBACKS = set()


def resolve_input(rel_from_root: str) -> Path:
    primary = ROOT / rel_from_root
    if primary.exists():
        return primary
    supp_name = SUPP_FALLBACKS.get(rel_from_root)
    if supp_name is not None:
        fallback = SUPP / supp_name
        if fallback.exists():
            if rel_from_root not in _USED_FALLBACKS:
                print(f"[supplement fallback] {rel_from_root} -> {fallback}")
                _USED_FALLBACKS.add(rel_from_root)
            return fallback
    raise FileNotFoundError(f"Missing required input: {rel_from_root} (and no supplement fallback found in {SUPP})")

# Preregistered gates (from the frozen preregistrations, not from results).
SEED_GATE = 5            # 5/5 seed-consistency gate
ALPHA = 0.05             # Holm-adjusted alpha
V3_MC4A_GATE = 0.30      # docs/V3_TRANSFORMER_BRIDGE_PREREG.md MC4a gate

CELLS = ["T6_fam", "T6_unseen", "T10_fam", "T10_unseen"]
CELL_TEX = {"T6_fam": "$T{=}6$ fam.", "T6_unseen": "$T{=}6$ unseen",
            "T10_fam": "$T{=}10$ fam.", "T10_unseen": "$T{=}10$ unseen"}

# Okabe-Ito colour-blind-safe palette
OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "figure.dpi": 150, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def load(rel):
    with open(resolve_input(f"results/{rel}")) as f:
        return json.load(f)


def sha256(path):
    h = hashlib.sha256()
    with open(resolve_input(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tt(s):
    return "\\texttt{" + s.replace("_", "\\_") + "}"


def f4(x):
    return f"{x:.4f}"


def sgn(x):
    return ("$+$" if x >= 0 else "$-$") + f"{abs(x):.4f}"


def ci(c):
    return "[" + num(c[0]) + ", " + num(c[1]) + "]"


def num(x):
    return f"{x:.4f}" if x >= 0 else "$-$" + f"{abs(x):.4f}"


def pfmt(p):
    return f"{p:.4f}"


def npos(s):
    return int(str(s).split("/")[0])


def write(name, body):
    (TAB / name).write_text(body)
    print(f"wrote paper/tables/{name} ({len(body)} bytes)")


def table(caption, label, colspec, header, rows, notes=None, wide=False):
    env = "table*" if wide else "table"
    out = [f"\\begin{{{env}}}[!t]", "\\centering", "\\scriptsize",
           f"\\caption{{{caption}}}", f"\\label{{{label}}}",
           "\\setlength{\\tabcolsep}{3pt}", "\\renewcommand{\\arraystretch}{1.12}",
           "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%", f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header + " \\\\", "\\midrule"]
    for r in rows:
        out.append(r if (r.endswith("\\\\") or r == "\\midrule") else r + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}}"]
    if notes:
        out.append("\\par\\smallskip\\parbox{\\linewidth}{\\footnotesize " + notes + "}")
    out.append(f"\\end{{{env}}}")
    return "\n".join(out) + "\n"


def pf(b):
    return "PASS" if b else "\\textbf{FAIL}"


def gate_ok(c):
    return npos(c["seeds_positive"]) >= SEED_GATE and c["p_holm"] < ALPHA and c["ci95"][0] > 0.0


ledger = load("comprehensive_study/pillar1_ledger.json")
c8 = load("c8_option_a_h12/summary.json")
v21 = load("v2_1_workspace_native/summary.json")
v3 = load("v3_transformer_bridge/summary.json")
v31 = load("v3_1_followup/summary.json")
v32 = load("v3_2_matched_supervision/summary.json")
v33 = load("v3_3_orbit_disjoint/summary.json")
v33_pre = load("v3_3_orbit_disjoint/preflight.json")

# ---------------------------------------------------------------- Table: Pillar 1
st = ledger["studies"]
v10 = st["v1_0_gemma_battery"]
vc = v10["verdict_counts"]
h6 = v10["H6_from_STATS_json"]
s5 = st["v1_1_s5_battery"]
pil = st["v1_2_pilots_P1_and_P1b"]
c8l = st["v1_2_c8_option_a_h12"]
r_s2 = [c8["per_seed"][str(s)]["recurrence_engagement"]["r_S2"] for s in c8["seeds"]]
n_eng = sum(c8["per_seed"][str(s)]["recurrence_engagement"]["engaged"] for s in c8["seeds"])
pc = c8["primary_contrasts_h12"]["S2_vs_C8_matched"]
n_pos_c8 = sum(v["diff"] > 0 for v in pc["per_seed"].values())
rows = [
    f"v1.0 battery (H1--H8) & {vc['supported']} of {vc['total']} supported (H6 \\emph{{preliminary}}, H8); "
    f"{vc['mixed']} mixed; {vc['not_supported']} not supported & H6: $\\phi_{{\\mathrm{{wms}}}}$ "
    f"{f4(h6['phi_wms']['Sfull'])} vs.\\ {f4(h6['phi_wms']['C1'])}, $\\Delta$ {sgn(h6['Sfull_vs_C1']['diff'])} "
    f"{ci(h6['Sfull_vs_C1']['ci95'])}; preliminary pending C8",
    f"v1.1 S5 battery & 0 of 4 passed (MC1 failed) & $n={s5['n_heldout_items']}$ held-out items",
    f"v1.2 pilots P1 / P1b & Failed pilots ({pil['P1']['runs_passed']}/{pil['P1']['n_runs']}; "
    f"{pil['P1b']['runs_passed']}/{pil['P1b']['n_runs']} runs passed) & No v1.2 marker passes",
    f"C8 Option A (H12) & {tt(c8['verdict']['h12_verdict'])}; "
    f"{n_eng} of {len(c8['seeds'])} seeds met the recurrence-engagement threshold & $r_{{S2}}\\in[{min(r_s2):.5f}, {max(r_s2):.5f}]$ "
    f"$<\\rho_{{\\min 12}}={c8['rho_min12']:.6f}$; S2$-$C8\\_matched {sgn(pc['diff'])} {ci(pc['ci95'])} "
    f"(\\emph{{descriptive only}}); H6 preliminary/inconclusive",
]
write("tab_pillar1_summary.tex", table(
    "Pillar 1: bolt-on workspaces on a frozen feedforward LLM (\\texttt{google/gemma-4-E4B}).",
    "tab:pillar1", "p{0.17\\linewidth}p{0.38\\linewidth}p{0.37\\linewidth}",
    "Study & Verdict & Key statistic", rows,
    notes=("H6 remains preliminary/inconclusive: in C8 Option A, 0 of 5 seeds met the preregistered recurrence-engagement "
           "threshold, so its S2$>$C8 contrast is descriptive only and is explicitly not evidence of the absence of recurrence. "
           "H8 is capability preservation, not workspace or consciousness evidence. Source: \\texttt{pillar1\\_ledger.json}, "
           "\\texttt{c8\\_option\\_a\\_h12/summary.json}."), wide=True))

# ---------------------------------------------------------------- Table: v3 bridge
arms3 = ["T_ws_native", "T_detached_cons", "T_causal_fullctx", "T_local_perm", "T_causal_step"]
rows = []
for a in arms3:
    i, o = v3["arms_id"][a]["joint_acc"], v3["arms_ood"][a]["joint_acc"]
    rows.append(f"{tt(a)} & {v3['meta']['param_counts'][a]:,} & {f4(i['mean'])} $\\pm$ {f4(i['sd'])} & "
                f"{f4(o['mean'])} $\\pm$ {f4(o['sd'])}")
rows.append("\\midrule")
rows.append("\\multicolumn{4}{l}{\\emph{Paired contrasts, \\texttt{T\\_ws\\_native} minus control: $\\Delta$ [95\\% CI], Holm $p$, seeds}} \\\\")
for a in arms3[1:]:
    k = f"T_ws_native_vs_{a}"
    ci_, co = v3["contrasts_id_joint"][k], v3["contrasts_ood_joint"][k]
    rows.append(f"vs.\\ {tt(a)} & & {sgn(ci_['mean'])} {ci(ci_['ci95'])}, {pfmt(ci_['p_holm'])}, {ci_['seeds_positive']} & "
                f"{sgn(co['mean'])} {ci(co['ci95'])}, {pfmt(co['p_holm'])}, {co['seeds_positive']}")
mc = v3["manipulation_checks"]
m4 = mc["MC4_counterfactual_swaps"]["MC4a_mem_minus_sham"]
rows.append("\\midrule")
rows.append(f"\\multicolumn{{4}}{{l}}{{MC1 {pf(mc['MC1_zero_bypass']['pass'])}; MC2 {pf(mc['MC2_recurrence_t3']['pass'])}; "
            f"MC3 {pf(mc['MC3_broadcast_and_binding']['pass'])}; MC4 {pf(mc['MC4_counterfactual_swaps']['pass'])} "
            f"(MC4a $\\Delta$ {sgn(m4['mean'])} {ci(m4['ci95'])} $<$ {V3_MC4A_GATE:.2f} gate); "
            f"MC5 {pf(mc['MC5_control_separation']['pass'])}}} \\\\")
rows.append("\\multicolumn{4}{l}{\\textbf{Preregistered verdict: H3-B falsified in this regime} (no double-dissociation claim).} \\\\")
write("tab_v3_bridge.tex", table(
    "Pillar 3 Transformer bridge (seeds " + f"{v3['meta']['seeds'][0]}--{v3['meta']['seeds'][-1]}" +
    "): per-step joint accuracy (mean $\\pm$ SD), ID ($T{=}6$, familiar initial pairs) and OOD ($T{=}10$, held-out initial pairs).",
    "tab:v3", "lccc", "Arm & Params & ID joint & OOD joint", rows,
    notes=("95\\% CIs are paired episode-level bootstrap intervals conditional on the 5 trained seeds. "
           "\\texttt{T\\_detached\\_cons} zeros only the forward consequence-to-action vector $e_c$ (consequence-loss "
           "gradients into memory are preserved); no equivalence test was run. Executed $d_{ff}$ differs from preregistration (Sec.~V)."),
    wide=True))

# ---------------------------------------------------------------- Table: v3.1
arms31 = ["T_ws_native", "T_ws_strict_bottleneck", "T_causal_fullctx_cot", "T_causal_fullctx_deep"]
m31 = v31["matrix_2x2"]
rows = []
for a in arms31:
    rows.append(f"{tt(a)} & {v31['param_counts'][a]:,} & " + " & ".join(
        f"{f4(m31[c][a]['joint_acc']['mean'])} $\\pm$ {f4(m31[c][a]['joint_acc']['sd'])}" for c in CELLS))
rows.append("\\midrule")
rows.append("\\multicolumn{6}{l}{\\emph{\\texttt{T\\_ws\\_native} minus control: $\\Delta$, Holm $p$, seeds favouring \\texttt{T\\_ws\\_native}}} \\\\")
con = v31["contrasts_T_ws_native_minus_arm"]
for a in arms31[1:]:
    rows.append(f"vs.\\ {tt(a)} & & " + " & ".join(
        f"{sgn(con[c][a]['mean'])}, {pfmt(con[c][a]['p_holm'])}, {con[c][a]['seeds_positive']}" for c in CELLS))
rows.append("\\midrule")
for a in ["T_ws_native", "T_ws_strict_bottleneck"]:
    w = v31["workspace_manipulation_checks"][a]
    m3 = w["MC3_topdown_and_binding"]
    m4 = w["MC4_counterfactuals"]
    rows.append(f"\\multicolumn{{6}}{{l}}{{{tt(a)}: MC3a {pf(m3['MC3a_pass'])} ({f4(m3['MC3a_no_td_drop']['mean'])}); "
                f"MC4a {pf(m4['pass'])} ($\\Delta$ {sgn(m4['MC4a_mem_minus_sham']['mean'])} "
                f"{ci(m4['MC4a_mem_minus_sham']['ci95'])}, {m4['MC4a_mem_minus_sham']['seeds_positive']})}} \\\\")
write("tab_v3_1_followup.tex", table(
    "v3.1 follow-up: 2$\\times$2 horizon $\\times$ initial-pair split per-step joint accuracy (mean $\\pm$ SD; fam./unseen denote $t{=}0$ initial pairs), contrasts and strict-bottleneck trade-off.",
    "tab:v31", "lccccc", "Arm & Params & " + " & ".join(CELL_TEX[c] for c in CELLS), rows,
    notes=("The CoT unseen-pair gain belongs to the full trained package (state supervision + teacher-forced exposure), "
           "not to an isolated scratchpad. Exp A1 passed 5/5 on familiar cells only. The MC3a/MC4a trade-off holds for "
           "this tested design only."), wide=True))

# ---------------------------------------------------------------- Table: v3.2 matrix
arms32 = ["T_ws_sup_tf", "T_ws_sup_notf", "T_causal_cot_matched", "T_causal_sup_noscrat"]
cp = v32["compute_and_params"]
m32 = v32["matrix_2x2_predicted_state"]
rows = []
for a in arms32:
    rows.append(f"{tt(a)} & {cp['param_counts'][a]:,} & {cp['flops_ratio_vs_T_causal_cot_matched'][a]:.3f}$\\times$ & " +
                " & ".join(f"{f4(m32[c][a]['joint_acc']['mean'])} $\\pm$ {f4(m32[c][a]['joint_acc']['sd'])}" for c in CELLS))
rows.append("\\midrule")
rows.append("\\multicolumn{7}{l}{\\emph{Primary contrasts: $\\Delta$ [95\\% CI, conditional on 5 trained seeds], Holm $p$, seeds; \\checkmark{} = 5/5, Holm $p<0.05$, and $\\mathrm{CI}_{\\mathrm{lo}}>0$}} \\\\")
CN = {"cot_minus_noscrat": "cot $-$ noscrat", "ws_tf_minus_cot": "ws\\_tf $-$ cot",
      "ws_notf_minus_cot": "ws\\_notf $-$ cot", "ws_tf_minus_ws_notf": "ws\\_tf $-$ ws\\_notf$^{\\dagger}$"}
P = v32["primary_contrasts_holm"]
for k, lab in CN.items():
    cells = []
    for c in CELLS:
        x = P[c][k]
        cells.append(f"{sgn(x['mean'])} {ci(x['ci95'])}, {pfmt(x['p_holm'])}, {x['seeds_positive']}" +
                     (" \\checkmark" if gate_ok(x) else ""))
    rows.append(f"{lab} & & & " + " & ".join(cells))
write("tab_v3_2_matrix.tex", table(
    "v3.2 matched state-supervision study: predicted-state per-step joint accuracy (teacher forcing disabled at evaluation; mean $\\pm$ SD; fam./unseen denote $t{=}0$ initial pairs), "
    "parameters, estimated single-pass FLOPs, and primary contrasts.",
    "tab:v32", "lcccccc", "Arm & Params & FLOPs$^{\\ast}$ & " + " & ".join(CELL_TEX[c] for c in CELLS), rows,
    notes=("$^{\\ast}$Theoretical single-pass forward estimates ($2\\times$MACs at $T{=}6$) relative to \\texttt{T\\_causal\\_cot\\_matched}; "
           "workspace arms have lower estimated single-pass FLOPs, while total compute was not matched. "
           "Bootstrap 95\\% CIs are conditional on the 5 trained seeds (episode sampling variability for those fixed models). "
           "Unseen-cell workspace-vs-scratchpad contrasts miss the preregistered gate (5/5 seeds, Holm $p<0.05$, $\\mathrm{CI}_{\\mathrm{lo}}>0$): "
           "they demonstrate neither equivalence nor superiority, and no equivalence test was run. $^{\\dagger}$Bundled package: "
           "state-token readback/feedback injection (\\texttt{inj\\_s1}, \\texttt{inj\\_s2}, \\texttt{inj\\_ctx}) + teacher-forced exposure, "
           "plus differing feedforward width ($d_{ff}=157$ vs.\\ $181$ for parameter parity within $\\pm0.15\\%$); it does not isolate teacher forcing."), wide=True))

# ---------------------------------------------------------------- Table: v3.2 oracle + MC
orc = v32["matrix_2x2_oracle_replay"]
eb = v32["exposure_bias_oracle_minus_predicted"]
rows = []
for c in CELLS:
    parts = []
    for a in ["T_ws_sup_tf", "T_causal_cot_matched"]:
        g = eb[c][a]
        parts.append(f"{f4(m32[c][a]['joint_acc']['mean'])} $\\to$ {f4(orc[c][a]['joint_acc']['mean'])}, "
                     f"{sgn(g['mean'])} {ci(g['ci95'])} ({g['seeds_positive']})")
    rows.append(f"{CELL_TEX[c]} & " + " & ".join(parts))
rows.append("\\midrule")
rows.append("\\multicolumn{3}{l}{\\emph{Workspace manipulation checks (both arms)}} \\\\")
W = v32["workspace_manipulation_checks"]
def mcrow(name, fn):
    return f"{name} & " + " & ".join(fn(W[a]) for a in ["T_ws_sup_tf", "T_ws_sup_notf"])
rows.append("Check & \\texttt{T\\_ws\\_sup\\_tf} & \\texttt{T\\_ws\\_sup\\_notf}")
rows.append(mcrow("MC1 zero-bypass", lambda w: f"{pf(w['MC1_zero_bypass']['pass'])} (max std {w['MC1_zero_bypass']['max_logit_std']:.1f})"))
rows.append(mcrow("MC2 recurrence $t{=}3$", lambda w: f"{pf(w['MC2_recurrence_t3']['pass'])} (zero {f4(w['MC2_recurrence_t3']['zero_post_t3_drop']['mean'])}, shuf {f4(w['MC2_recurrence_t3']['shuffle_post_t3_drop']['mean'])})"))
rows.append(mcrow("MC3a zero top-down", lambda w: f"{pf(w['MC3_topdown_and_binding']['MC3a_pass'])} ({f4(w['MC3_topdown_and_binding']['MC3a_no_td_drop']['mean'])} {ci(w['MC3_topdown_and_binding']['MC3a_no_td_drop']['ci95'])})"))
rows.append(mcrow("MC3b mask $s_2$", lambda w: f"{pf(w['MC3_topdown_and_binding']['MC3b_pass'])} ({f4(w['MC3_topdown_and_binding']['MC3b_mask_s2_drop']['mean'])})"))
rows.append(mcrow("MC4a mem.\\ swap $-$ sham", lambda w: f"{pf(w['MC4_counterfactuals']['pass'])} ({sgn(w['MC4_counterfactuals']['MC4a_mem_minus_sham']['mean'])} {ci(w['MC4_counterfactuals']['MC4a_mem_minus_sham']['ci95'])}, {w['MC4_counterfactuals']['MC4a_mem_minus_sham']['seeds_positive']})"))
write("tab_v3_2_oracle_and_mc.tex", table(
    "v3.2 \\textbf{diagnostic-only} oracle state replay vs.\\ predicted state (per-step joint accuracy, gap [95\\% CI], seeds with positive gap) and workspace manipulation checks.",
    "tab:v32oracle", "lcc", "Cell & \\texttt{T\\_ws\\_sup\\_tf} pred.\\ $\\to$ oracle & \\texttt{T\\_causal\\_cot\\_matched} pred.\\ $\\to$ oracle", rows,
    notes="Oracle replay substitutes true state tokens; it is diagnostic only, measures sensitivity to supplied ground-truth state, and supports no verdict. 95\\% CIs are conditional on the 5 trained seeds.", wide=True))

# ---------------------------------------------------------------- Table: v3.3 orbit-disjoint
pi33 = v33["primary_inference"]
br33 = v33["bundle_results"]
po33 = v33["per_offset_diagnostics"]
ds33 = v33["donor_swap_t3_summary"]
ct33 = v33_pre["compute_and_timing_audit"]

rows = []
for b in br33:
    mark = " \\checkmark" if b["exceeds_0_03"] else ""
    rows.append(
        f"{b['seed_bundle']} & {f4(b['W_joint_acc'])} & {f4(b['P_joint_acc'])} & "
        f"{sgn(b['diff_W_minus_P'])}{mark} & "
        f"{f4(b['W_act_acc'])} / {f4(b['P_act_acc'])} & "
        f"{f4(b['W_cons_acc'])} / {f4(b['P_cons_acc'])} & "
        f"{f4(b['W_full_ep'])} / {f4(b['P_full_ep'])} & "
        f"{f4(b['auto_W_joint_acc'])} / {f4(b['auto_P_joint_acc'])}"
    )

diffs33 = np.array([b["diff_W_minus_P"] for b in br33], dtype=float)
d_mean33 = float(diffs33.mean())
d_sd33 = float(diffs33.std(ddof=1))
t_crit_9 = 2.2621571627409915
ci33 = [d_mean33 - t_crit_9 * d_sd33 / np.sqrt(len(diffs33)),
        d_mean33 + t_crit_9 * d_sd33 / np.sqrt(len(diffs33))]

rows.append("\\midrule")
rows.append(
    f"Mean & {f4(pi33['W_mean_across_bundles'])} & {f4(pi33['P_mean_across_bundles'])} & "
    f"{sgn(d_mean33)} & "
    f"{f4(float(np.mean([b['W_act_acc'] for b in br33])))} / {f4(float(np.mean([b['P_act_acc'] for b in br33])))} & "
    f"{f4(float(np.mean([b['W_cons_acc'] for b in br33])))} / {f4(float(np.mean([b['P_cons_acc'] for b in br33])))} & "
    f"{f4(float(np.mean([b['W_full_ep'] for b in br33])))} / {f4(float(np.mean([b['P_full_ep'] for b in br33])))} & "
    f"{f4(float(np.mean([b['auto_W_joint_acc'] for b in br33])))} / {f4(float(np.mean([b['auto_P_joint_acc'] for b in br33])))}"
)
rows.append(
    f"\\multicolumn{{8}}{{l}}{{Primary ($W{{-}}P$ across 10 bundles): median {sgn(pi33['diff_median'])}, "
    f"mean {sgn(d_mean33)} (descriptive 95\\% $t$-interval for the mean {ci(ci33)}, not the preregistered sign test), range [{sgn(pi33['diff_min'])}, {sgn(pi33['diff_max'])}]; "
    f"\\textbf{{{pi33['n_bundles_strictly_gt_0_03']}/{pi33['n_bundles']} strictly $>$ 0.03, sign-test $p={pi33['exact_one_sided_sign_test_p']:.4f}$ (FAIL; gate $\\ge 9/10$)}}}} \\\\"
)
rows.append("\\midrule")
po_t6 = ", ".join(f"$d{{=}}{d}$: {sgn(po33[str(d)]['T6']['diff_mean'])} ({po33[str(d)]['T6']['n_gt_0_03']}/10)" for d in range(1, 6))
po_t10 = ", ".join(f"$d{{=}}{d}$: {sgn(po33[str(d)]['T10']['diff_mean'])} ({po33[str(d)]['T10']['n_gt_0_03']}/10)" for d in range(1, 6))
rows.append(f"\\multicolumn{{8}}{{l}}{{Per-offset mean $W{{-}}P$ (count $>0.03$) at $T{{=}}6$: {po_t6}}} \\\\")
rows.append(f"\\multicolumn{{8}}{{l}}{{Per-offset mean $W{{-}}P$ (count $>0.03$) at $T{{=}}10$: {po_t10}}} \\\\")
rows.append("\\midrule")
rows.append(
    f"\\multicolumn{{8}}{{l}}{{Donor swap ($t{{=}}3$, model-prediction match): "
    f"$W$ match {f4(ds33['W']['swap_donor_match_joint'])} (recip loss {f4(ds33['W']['swap_recip_loss_joint'])} vs.\\ sham {f4(ds33['W']['sham_recip_loss_joint'])}, {ds33['W']['n_eligible']:,}/{ds33['W']['n_total']:,} elig.); "
    f"$P$ match {f4(ds33['P']['swap_donor_match_joint'])} (recip loss {f4(ds33['P']['swap_recip_loss_joint'])} vs.\\ sham {f4(ds33['P']['sham_recip_loss_joint'])}, {ds33['P']['n_eligible']:,}/{ds33['P']['n_total']:,} elig.)}} \\\\"
)
rows.append(
    f"\\multicolumn{{8}}{{l}}{{Exact observation-only reference: {v33['obs_only_reference_min_test_acc']:.4f} across all 50 test cells; "
    f"nominal params {ct33['params_W']:,} vs.\\ {ct33['params_P']:,} (0.00\\% diff); CPU-traced operator compute 0.00\\% diff (MPS timing {ct33['timing']['ms_per_paired_update_W_plus_P']:.2f}\\,ms/pair).}} \\\\"
)

write("tab_v3_3_orbit_disjoint.tex", table(
    "v3.3 orbit-disjoint cross-specialist feedback study (10 seed bundles $\\times$ 5 rotating difference-orbit folds, $T\\in\\{6,10\\}$, 512 episodes/cell): shared ($W$) vs.\\ private ($P$) feedback.",
    "tab:v33", "lccccccc",
    "Bundle & $W$ joint & $P$ joint & $W{-}P$ & Act ($W/P$) & Label ($W/P$) & Full-ep ($W/P$) & Auto ($W/P$)",
    rows,
    notes=("\\checkmark{} denotes bundle $W{-}P > 0.03$. Primary gate requires $\\ge 9/10$ bundles strictly $>0.03$ (exact one-sided sign test $p\\le 11/1024\\approx 0.0107$); "
           "6/10 fails the gate (below-gate is neither confirmation of a shared-feedback gain nor proof of equivalence or harm). "
           "Compute audit uses CPU-traced operator counts (MPS backward is not counted by \\texttt{FlopCounterMode}) with MPS timing. "
           "Donor swaps measure match to donor model predictions on fixed current input, not simulator-verified counterfactual answers. "
           "Parity is in nominal parameter counts and CPU-traced operator compute, not effective capacity ($[A\\;B\\;C][r_m;r_m;r_m]=(A+B+C)r_m$ in $P$). Autonomous rollouts (Auto) have divergent prefixes across arms. Interim seed 0/1 fold scores appeared in a 01:00 EET progress log; frozen configuration, sample, and decision rule were unchanged."),
    wide=True))

# ---------------------------------------------------------------- Table: provenance
ART = [
    ("results/many_specialist_pilot/splits_frozen.json", "Frozen splits (protected)"),
    ("docs/FREEZE_v1.0_PASSES.md", "v1.0 freeze record"),
    ("docs/C8_OPTION_A_H12_PREREG_FROZEN.md", "C8 prereg (frozen)"),
    ("docs/COMPREHENSIVE_3PILLAR_STUDY_PREREG.md", "Pillars 1--2 prereg"),
    ("results/comprehensive_study/pillar1_ledger.json", "Pillar 1 ledger"),
    ("results/c8_option_a_h12/summary.json", "C8 results"),
    ("scripts/run_v2_1_workspace_native.py", "Pillar 2 script"),
    ("results/v2_1_workspace_native/summary.json", "Pillar 2 results"),
    ("docs/V3_TRANSFORMER_BRIDGE_PREREG.md", "v3 prereg (frozen)"),
    ("scripts/run_v3_transformer_bridge.py", "v3 script (executed)"),
    ("results/v3_transformer_bridge/summary.json", "v3 results"),
    ("docs/V3_1_FOLLOWUP_PREREG.md", "v3.1 prereg (frozen)"),
    ("scripts/run_v3_1_followup.py", "v3.1 script (executed)"),
    ("results/v3_1_followup/summary.json", "v3.1 results"),
    ("docs/V3_2_MATCHED_SUPERVISION_PREREG.md", "v3.2 prereg"),
    ("scripts/run_v3_2_matched_supervision.py", "v3.2 script (executed)"),
    ("results/v3_2_matched_supervision/summary.json", "v3.2 results"),
    ("docs/V3_3_ORBIT_DISJOINT_PREREG_DOT.md", "v3.3 prereg (frozen)"),
    ("docs/V3_3_ORBIT_DISJOINT_PREREG_AMENDMENT_1.md", "v3.3 Amendment 1 (frozen)"),
    ("scripts/run_v3_3_orbit_disjoint.py", "v3.3 script (executed)"),
    ("results/v3_3_orbit_disjoint/summary.json", "v3.3 results"),
]
rows = []
for p, lab in ART:
    resolve_input(p)
    h = sha256(p)
    rows.append(f"{lab} & \\texttt{{\\detokenize{{{p}}}}} & \\texttt{{{h[:16]}\\ldots{{}}{h[-8:]}}}")
write("tab_artifact_provenance.tex", table(
    "Artifact provenance: SHA-256 of preregistrations, executed scripts and result summaries (computed at build time; full hashes in \\texttt{paper/tables/provenance\\_full.txt}).",
    "tab:prov", "llc", "Artifact & Path & SHA-256 (prefix\\ldots suffix)", rows, wide=True))
(TAB / "provenance_full.txt").write_text("".join(f"{sha256(p)}  {p}\n" for p, _ in ART))

# ---------------------------------------------------------------- Figures
LAB32 = {"T_ws_sup_tf": "ws_sup_tf", "T_ws_sup_notf": "ws_sup_notf",
         "T_causal_cot_matched": "causal_cot_matched", "T_causal_sup_noscrat": "causal_sup_noscrat"}
CELL_PLAIN = {"T6_fam": "T=6\nfamiliar", "T6_unseen": "T=6\nunseen", "T10_fam": "T=10\nfamiliar", "T10_unseen": "T=10\nunseen"}


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"wrote paper/figures/{name}.pdf/.png")


# Fig 1
fig, ax = plt.subplots(figsize=(7.0, 2.6))
x = np.arange(len(CELLS))
wbar = 0.2
rng = np.random.default_rng(0)  # jitter only (visual), no data
for j, a in enumerate(arms32):
    means = [m32[c][a]["joint_acc"]["mean"] for c in CELLS]
    sds = [m32[c][a]["joint_acc"]["sd"] for c in CELLS]
    pos = x + (j - 1.5) * wbar
    ax.bar(pos, means, wbar * 0.9, yerr=sds, capsize=2, color=OI[j], alpha=0.55,
           edgecolor=OI[j], linewidth=0.8, error_kw={"elinewidth": 0.8}, label=LAB32[a])
    for k, c in enumerate(CELLS):
        ps = m32[c][a]["joint_acc"]["per_seed"]
        ax.scatter(pos[k] + rng.uniform(-0.05, 0.05, len(ps)), ps, s=7, color=OI[j],
                   edgecolor="black", linewidth=0.3, zorder=3)
ax.set_xticks(x, [CELL_PLAIN[c] for c in CELLS])
ax.set_ylabel("Predicted-state per-step joint acc.")
ax.set_ylim(0, 1.08)
ax.set_title("v3.2: predicted-state accuracy (mean $\\pm$ SD; dots = seeds " +
             f"{v32['config']['seeds'][0]}–{v32['config']['seeds'][-1]})")
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
ax.grid(axis="y", linewidth=0.3, alpha=0.5)
save(fig, "fig1_v3_2_matrix")

# Fig 2
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
for ax, a, col in zip(axes, ["T_ws_sup_tf", "T_causal_cot_matched"], [OI[0], OI[2]]):
    pm = [m32[c][a]["joint_acc"]["mean"] for c in CELLS]
    om = [orc[c][a]["joint_acc"]["mean"] for c in CELLS]
    ax.bar(x - 0.18, pm, 0.34, color=col, alpha=0.85, label="predicted state (primary)")
    ax.bar(x + 0.18, om, 0.34, color="white", edgecolor=col, hatch="///", linewidth=0.8,
           label="oracle replay (diagnostic)")
    for k, c in enumerate(CELLS):
        g = eb[c][a]
        ax.text(x[k] + 0.18, om[k] + 0.02, f"+{g['mean']:.3f}\n[{g['ci95'][0]:.3f},{g['ci95'][1]:.3f}]",
                ha="center", va="bottom", fontsize=5.2)
    ax.set_xticks(x, [CELL_PLAIN[c] for c in CELLS])
    ax.set_title(LAB32[a])
    ax.set_ylim(0, 1.3)
    ax.grid(axis="y", linewidth=0.3, alpha=0.5)
axes[0].set_ylabel("Per-step joint accuracy")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.12))
fig.suptitle("DIAGNOSTIC ONLY — sensitivity to supplied ground-truth state (no verdict uses oracle replay)",
             fontsize=8, color=OI[3], y=1.02)
save(fig, "fig2_v3_2_oracle_diagnostic")

# Fig 3
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw={"width_ratios": [1.6, 1]})
keys = list(CN)
labs = {"cot_minus_noscrat": "cot − noscrat", "ws_tf_minus_cot": "ws_tf − cot",
        "ws_notf_minus_cot": "ws_notf − cot", "ws_tf_minus_ws_notf": "ws_tf − ws_notf (package)"}
ypos = []
yl = []
yy = 0
for ci_, c in enumerate(CELLS):
    for j, k in enumerate(keys):
        d = P[c][k]
        ok = gate_ok(d)
        lo, hi = d["ci95"]
        ax1.errorbar(d["mean"], yy, xerr=[[d["mean"] - lo], [hi - d["mean"]]], fmt="o" if ok else "s",
                     color=OI[j], mfc=OI[j] if ok else "white", ms=3.5, capsize=1.5, elinewidth=0.8)
        ax1.text(max(hi, d["mean"]) + 0.02, yy, f"{d['seeds_positive']} {'pass' if ok else 'miss'}",
                 va="center", fontsize=5.2, color="black" if ok else OI[3])
        ypos.append(yy)
        yl.append(f"{c}: {labs[k]}")
        yy -= 1
    yy -= 0.6
ax1.axvline(0, color="grey", linewidth=0.6)
ax1.set_yticks(ypos, yl, fontsize=5.4)
ax1.set_xlabel("Δ joint accuracy [95% CI, conditional on 5 seeds]")
ax1.set_title("Primary contrasts (filled = 5/5 seeds, Holm p<0.05 & CI_lo>0;\nopen = misses full preregistered gate)")
ax1.set_xlim(-0.35, 0.75)
mcs = [("MC2 zero", lambda w: w["MC2_recurrence_t3"]["zero_post_t3_drop"]),
       ("MC2 shuffle", lambda w: w["MC2_recurrence_t3"]["shuffle_post_t3_drop"]),
       ("MC3a no top-down", lambda w: w["MC3_topdown_and_binding"]["MC3a_no_td_drop"]),
       ("MC3b mask s2", lambda w: w["MC3_topdown_and_binding"]["MC3b_mask_s2_drop"]),
       ("MC4a swap − sham", lambda w: w["MC4_counterfactuals"]["MC4a_mem_minus_sham"])]
xx = np.arange(len(mcs))
for j, a in enumerate(["T_ws_sup_tf", "T_ws_sup_notf"]):
    vals = [fn(W[a]) for _, fn in mcs]
    m = np.array([v["mean"] for v in vals])
    lo = m - np.array([v["ci95"][0] for v in vals])
    hi = np.array([v["ci95"][1] for v in vals]) - m
    ax2.bar(xx + (j - 0.5) * 0.36, m, 0.34, yerr=[lo, hi], capsize=1.5, color=OI[j], alpha=0.8, label=LAB32[a])
ax2.set_xticks(xx, [n for n, _ in mcs], rotation=35, ha="right")
ax2.set_ylabel("Effect (drop / Δ) [95% CI]")
mc1 = all(W[a]["MC1_zero_bypass"]["pass"] for a in W)
ax2.set_title("Workspace MCs (MC1 zero-bypass: " + ("pass" if mc1 else "FAIL") + ", both arms)")
ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=2)
ax2.grid(axis="y", linewidth=0.3, alpha=0.5)
fig.tight_layout()
save(fig, "fig3_v3_2_mc_and_contrasts")
print("done")

