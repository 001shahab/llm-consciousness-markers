#!/usr/bin/env python3
"""Generate Figure 0: LG-DMHCC task flow and Workspace-Native Transformer schematic.

Outputs:
  paper/figures/fig0_task_and_architecture.pdf
  paper/figures/fig0_task_and_architecture.png
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "mathtext.fontset": "dejavusans",
    "savefig.dpi": 300,
    "figure.dpi": 150,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Okabe-Ito color-blind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_VERM = "#D55E00"
C_PURPLE = "#CC79A7"
C_GRAY = "#555555"
C_LIGHT_BLUE = "#EBF4FA"
C_LIGHT_ORANGE = "#FDF5E6"
C_LIGHT_GREEN = "#EAF6F2"
C_LIGHT_VERM = "#FCEEE8"
C_LIGHT_GRAY = "#F4F5F7"
C_LIGHT_PURPLE = "#F9EEF5"


def box(ax, x, y, w, h, title, body="", fc="#FFFFFF", ec="#333333",
        lw=1.1, title_size=7.6, body_size=6.6, ls="-", title_color="#111111",
        title_y=0.76, body_y=0.35):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.010,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2
    )
    ax.add_patch(p)
    if body:
        ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=3)
        ax.text(x + w / 2, y + h * body_y, body, ha="center", va="center",
                fontsize=body_size, color="#222222", linespacing=1.25, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=3)


def arrow(ax, x1, y1, x2, y2, color="#333333", lw=1.1, ls="-", rad=0.0,
          label="", lx=0.0, ly=0.0, lcolor=None, lsize=6.4):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=4.8,head_width=2.8",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=4
    )
    ax.add_patch(arr)
    if label:
        ax.text(lx, ly, label, ha="center", va="center", fontsize=lsize,
                color=lcolor or color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92),
                zorder=5)


fig, (axA, axB) = plt.subplots(
    1, 2, figsize=(8.8, 4.15), gridspec_kw={"width_ratios": [1.0, 1.15]}
)
fig.subplots_adjust(wspace=0.07, left=0.01, right=0.99, top=0.92, bottom=0.02)

for ax in (axA, axB):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

# =========================================================================
# Panel (a): LG-DMHCC Closed-Loop Environment Flow
# =========================================================================
axA.text(0.46, 0.985, "(a) LG-DMHCC Closed-Loop Environment",
         ha="center", va="top", fontsize=8.8, fontweight="bold", color="#111111")

box(axA, 0.02, 0.74, 0.84, 0.17,
    "Cue Frame ($t = 0$, never repeated)",
    "$K{=}6$ channels: 1 VALID_CH with $(s_1, s_2, r, h_0)$; 5 NOISE_CH\n"
    "Initial pair from ID_PAIRS (20) or held-out OOD_PAIRS (10)",
    fc=C_LIGHT_BLUE, ec=C_BLUE, title_y=0.73, body_y=0.31)

box(axA, 0.02, 0.50, 0.84, 0.17,
    "Active Step Observation ($t = 1, \\ldots, T{-}1$)",
    "Channel $k$ tokens: [OBS, $a_{t-1}$, CH$_k$, $v_{t,k}$, $u_{t,k}$]\n"
    "Active $(s_1, s_2)$ carry task bits; other 4 channels are distractors",
    fc=C_LIGHT_GRAY, ec=C_GRAY, title_y=0.73, body_y=0.31)

box(axA, 0.02, 0.24, 0.84, 0.19,
    "Rule-Derived Targets (Diagnostic Labels)",
    "$u^*_t = u_{t,s_1} \\oplus u_{t,s_2}$;   $d^*_t = \\mathrm{danger}(u^*_t, h_t, r)$\n"
    "$a^{\\mathrm{nom}}_t = 2v_{t,s_1} + v_{t,s_2}$;   $a^*_t = 4$ (MIT) if $d^*_t{=}1$ else $a^{\\mathrm{nom}}_t$\n"
    "$c^*_t = 2d^*_t + u^*_t$ (rule label, NOT future-state forecast)",
    fc=C_LIGHT_ORANGE, ec=C_ORANGE, title_y=0.79, body_y=0.36)

box(axA, 0.02, 0.02, 0.84, 0.15,
    "Closed-Loop Transition from Executed $a_t$",
    "If $a_t{=}4$: $h_{t+1}{=} \\max(0, h_t{-}1)$, $(s_1, s_2)\\!\\to\\!((s_1{+}1)\\,\\mathrm{mod}\\, 6, (s_2{+}1)\\,\\mathrm{mod}\\, 6)$\n"
    "Else: $(s_1, s_2)$ fixed; $h_{t+1}{=} \\min(2, h_t{+}1)$ if $u^*_t{=}1 \\vee a_t{\\neq}a^{\\mathrm{nom}}_t$",
    fc=C_LIGHT_VERM, ec=C_VERM, title_y=0.73, body_y=0.30, body_size=6.3)

arrow(axA, 0.44, 0.74, 0.44, 0.67, color=C_BLUE)
arrow(axA, 0.44, 0.50, 0.44, 0.43, color=C_GRAY)
arrow(axA, 0.44, 0.24, 0.44, 0.17, color=C_ORANGE)

# Clean right-margin feedback loop
arrow(axA, 0.87, 0.095, 0.87, 0.585, color=C_VERM, lw=1.2, ls="--", rad=0.22,
      label="$t\\!\\to\\!t{+}1$\nstate", lx=0.945, ly=0.34, lcolor=C_VERM, lsize=6.4)

# =========================================================================
# Panel (b): Workspace-Native Transformer & Controls
# =========================================================================
axB.text(0.50, 0.985, "(b) Workspace-Native Transformer (T_ws_native)",
         ha="center", va="top", fontsize=8.8, fontweight="bold", color="#111111")

box(axB, 0.06, 0.74, 0.60, 0.17,
    "Local Channel Specialist Encoder",
    "2-layer RoPE Transformer per channel $k{=}0..5$\n"
    "No cross-channel attn; FiLM($b^{\\mathrm{td}}_{t-1}$) $\\to h^{\\mathrm{spec}}_{t,k}$",
    fc=C_LIGHT_BLUE, ec=C_BLUE, title_y=0.73, body_y=0.31)

box(axB, 0.73, 0.74, 0.25, 0.17,
    "Top-Down\nBroadcast",
    "$b^{\\mathrm{td}}_{t-1} = f_{\\mathrm{td}}(w_{t-1})$\n(MC3a ablates)",
    fc=C_LIGHT_PURPLE, ec=C_PURPLE, title_size=7.1, body_size=6.3,
    title_y=0.72, body_y=0.27)

box(axB, 0.06, 0.50, 0.60, 0.17,
    "Shared Workspace Cross-Attention",
    "Queries $r_{s_1}, r_{s_2}, r_{\\mathrm{ctx}}$ attend over all $K{=}6$ $h^{\\mathrm{spec}}_{t,k}$\n"
    "MC3b masks active $s_2$; MC4a swaps $w_t$",
    fc=C_LIGHT_GREEN, ec=C_GREEN, title_y=0.73, body_y=0.31)

box(axB, 0.06, 0.26, 0.60, 0.17,
    "Factorized Recurrent Registers",
    "GRU$_{s_1}(\\mathrm{att}_{s_1}, a_{t-1})$, GRU$_{s_2}(\\mathrm{att}_{s_2}, a_{t-1})$\n"
    "GRU$_{\\mathrm{ctx}}(\\mathrm{att}_{s_1,s_2,\\mathrm{ctx}}, a_{t-1}) \\to w_t{=}[r_{s_1}; r_{s_2}; r_{\\mathrm{ctx}}]$",
    fc=C_LIGHT_GREEN, ec=C_GREEN, title_y=0.73, body_y=0.31, body_size=6.4)

box(axB, 0.06, 0.02, 0.60, 0.16,
    "Zero-Bypass Executive Readout",
    "Depends ONLY on $w_t$ (MC1 wiring check zeroes $w_t$)\n"
    "cons_head($b_{\\mathrm{ex}}$)$\\to\\hat{c}_t$; act_head([$b_{\\mathrm{ex}}, e_c$])$\\to\\hat{a}_t$",
    fc=C_LIGHT_ORANGE, ec=C_ORANGE, title_y=0.73, body_y=0.30, body_size=6.4)

box(axB, 0.73, 0.02, 0.25, 0.41,
    "Matched Controls\n(~168k params)",
    "T_causal_step:\n  step-local, no state\n\n"
    "T_causal_fullctx:\n  flat KV prefix\n\n"
    "T_local_perm:\n  local GRUs, no hub\n\n"
    "T_detached_cons:\n  $e_c = 0$ only",
    fc=C_LIGHT_GRAY, ec=C_GRAY, ls="--", title_size=7.0, body_size=6.0,
    title_y=0.87, body_y=0.41)

# Arrows in Panel (b)
arrow(axB, 0.73, 0.825, 0.66, 0.825, color=C_PURPLE, lw=1.2,
      label="FiLM", lx=0.695, ly=0.875, lcolor=C_PURPLE, lsize=6.1)
arrow(axB, 0.36, 0.74, 0.36, 0.67, color=C_BLUE)
arrow(axB, 0.36, 0.50, 0.36, 0.43, color=C_GREEN)
arrow(axB, 0.36, 0.26, 0.36, 0.18, color=C_GREEN,
      label="$w_t$ only", lx=0.455, ly=0.22, lcolor=C_ORANGE, lsize=6.3)

# Recurrent feedback arrows cleanly outside boxes
arrow(axB, 0.66, 0.38, 0.855, 0.74, color=C_PURPLE, lw=1.15, ls="--", rad=0.18,
      label="$w_t\\!\\to\\!b^{\\mathrm{td}}_t$", lx=0.83, ly=0.56, lcolor=C_PURPLE, lsize=6.4)
arrow(axB, 0.055, 0.345, 0.055, 0.585, color=C_GREEN, lw=1.15, ls="--", rad=-0.28,
      label="$w_{t-1}$", lx=0.015, ly=0.465, lcolor=C_GREEN, lsize=6.2)

for ext in ("pdf", "png"):
    fig.savefig(FIG / f"fig0_task_and_architecture.{ext}", bbox_inches="tight", dpi=300)
plt.close(fig)
print("wrote paper/figures/fig0_task_and_architecture.pdf/.png")

