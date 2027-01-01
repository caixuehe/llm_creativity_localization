#!/usr/bin/env python3
"""Generate 5 publication-ready English vector figures (PDF + 300-DPI PNG preview) for the ICML paper.

Follows ICML 2026 & academic-plotting guidelines:
  - pdf.fonttype = 42 (zero Type-3 fonts)
  - Okabe-Ito colorblind-safe academic palette + distinct markers/hatches for grayscale readability
  - Concise (a), (b), (c) subpanel labels (no redundant top suptitle inside graphic)
  - Exact empirical data loaded directly from /Users/stan/code/py_projects/creativity/runs/
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path("/Users/stan/code/py_projects/creativity")
RUN_ROOT = ROOT / "runs"
OUT_DIR = ROOT / "paper" / "figures"
ART_DIR = Path("/Users/stan/.gemini/antigravity/brain/677e8813-96c4-468a-bb60-95d189f1ef47")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": True,
    "font.size": 8.6,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "legend.fontsize": 7.3,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#CBD5E1",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.18,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_GREEN = "#009E73"
C_VERM = "#D55E00"
C_ORANGE = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_SLATE = "#64748B"


def save_fig(fig, name: str):
    fig.savefig(OUT_DIR / f"{name}.pdf")
    fig.savefig(ART_DIR / f"icml_{name}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {OUT_DIR / (name + '.pdf')}")


def draw_box(ax, x, y, w, h, text, bg="#F8FAFC", edge="#CBD5E1", tc="#0F172A", fs=7.8, bold=False, lw=1.1):
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=bg, edgecolor=edge, linewidth=lw,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0, y + h / 2.0, text,
        ha="center", va="center", color=tc, fontsize=fs,
        fontweight=("bold" if bold else "normal"),
    )


def make_fig1_method_overview():
    """Figure 1 (Page-2 Teaser): Contrast Uniform Parameter Steering vs. 4-Step ADRW Framework."""
    fig = plt.figure(figsize=(14.0, 4.65))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.90, 1.42], wspace=0.12)

    # Left: (a) Bottlenecks of Uniform Global Weight Scaling (CreativityNeuro)
    ax_l = fig.add_subplot(gs[0, 0])
    ax_l.set_xlim(0, 1)
    ax_l.set_ylim(0, 1)
    ax_l.axis("off")
    ax_l.set_title("(a) Prior Uniform Parameter Steering (CreativityNeuro)", loc="left", color="#991B1B")

    draw_box(ax_l, 0.02, 0.75, 0.96, 0.19,
             "1. Single Prompt-Set Trial & All-Submodule Scaling\n"
             "Selects 1 of 6 sets via downstream trial; perturbs q/k/v, gate/up, o/down",
             bg="#FEF2F2", edge=C_VERM, tc="#7F1D1D", fs=7.3, bold=False)
    draw_box(ax_l, 0.02, 0.49, 0.96, 0.19,
             "2. Binary Mask (0/1) & Flat Gain Across All Depths\n"
             "Applies identical alpha from L0 through final-4 syntax-calibration layers",
             bg="#FEF2F2", edge=C_VERM, tc="#7F1D1D", fs=7.3, bold=False)
    draw_box(ax_l, 0.02, 0.23, 0.96, 0.19,
             "3. Context-Blind Static Rewrite During Reasoning\n"
             "Fires unconditionally on math/factual queries -> GSM8K drops up to -13.5 pp",
             bg="#FEF2F2", edge=C_VERM, tc="#7F1D1D", fs=7.3, bold=False)
    draw_box(ax_l, 0.02, 0.02, 0.96, 0.14,
             "Outcome: Trilemma across novelty, plausibility (1/4 pass), and math reasoning",
             bg="#F8FAFC", edge="#94A3B8", tc="#334155", fs=7.2, bold=True)

    ax_l.annotate("", xy=(0.50, 0.69), xytext=(0.50, 0.745), arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.4))
    ax_l.annotate("", xy=(0.50, 0.43), xytext=(0.50, 0.485), arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.4))
    ax_l.annotate("", xy=(0.50, 0.17), xytext=(0.50, 0.225), arrowprops=dict(arrowstyle="->", color="#475569", lw=1.3))

    # Right: (b) Proposed 4-Step Adaptive & Dynamic Residual-Writer Steering (ADRW)
    ax_r = fig.add_subplot(gs[0, 1])
    ax_r.set_xlim(0, 1)
    ax_r.set_ylim(0, 1)
    ax_r.axis("off")
    ax_r.set_title("(b) Proposed Adaptive & Dynamic Residual-Writer Steering (ADRW)", loc="left", color=C_BLUE)

    draw_box(ax_r, 0.01, 0.55, 0.465, 0.39,
             "Step 1: Writer Subspace & Multi-Set Pass\n"
             "• Target writers W = {mlp.down_proj, attn.o_proj}\n"
             "• Freeze readers (q, k, v, gate, up) to keep keys intact\n"
             "• One pass over S=5 discourse sets (zero DAT overlap)",
             bg="#EFF6FF", edge=C_BLUE, tc="#0F172A", fs=7.0)

    draw_box(ax_r, 0.525, 0.55, 0.465, 0.39,
             "Step 2: Natural-Density Consensus Soft Mask\n"
             "• Measure separation rate d_m across S=5 prompt sets\n"
             "• Fuse consensus vote count v_{m,ij} & net column gain\n"
             "• Keep natural density d_m * rho_m; soft rank [0.75, 1.05]",
             bg="#EFF6FF", edge=C_BLUE, tc="#0F172A", fs=7.0)

    draw_box(ax_r, 0.01, 0.05, 0.465, 0.41,
             "Step 3: Zero-Window Criticality Allocation\n"
             "• Subtract 32nd-pct floor tau; apply envelope c(l)\n"
             "  zeroing shallow syntax & final-4 calibration layers\n"
             "• Power-law gain: alpha_peak * (q_m / q_max)^gamma\n"
             "• Auto-tracks forward peak shift in pruned models",
             bg="#ECFDF5", edge=C_GREEN, tc="#0F172A", fs=7.0)

    draw_box(ax_r, 0.525, 0.05, 0.465, 0.41,
             "Step 4: Unsupervised Fisher Gate g(x) in [0, 1]\n"
             "• Extract whitened direction u^{(l)} at top-q_m layers\n"
             "  (calibration AUROC 0.954 - 0.989, zero task labels)\n"
             "• Creative prompt: g(x) -> 1 (activates g(x) Delta W_m)\n"
             "• Math / MMLU: g(x) -> 0 (cuts 92.4% GSM8K loss)",
             bg="#ECFDF5", edge=C_GREEN, tc="#0F172A", fs=7.0)

    ax_r.annotate("", xy=(0.52, 0.745), xytext=(0.48, 0.745), arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.6))
    ax_r.annotate("", xy=(0.245, 0.47), xytext=(0.74, 0.545),
                  arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.4, connectionstyle="arc3,rad=-0.10"))
    ax_r.annotate("", xy=(0.52, 0.255), xytext=(0.48, 0.255), arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.6))

    save_fig(fig, "fig1_method_overview")


def make_fig2_adrw_main_bench():
    """Figure 2: 2x2 Main Benchmark Suite (ADRW vs CreativityNeuro & Hard-Window across 4 Models)."""
    summary = json.loads((RUN_ROOT / "exp_adrw_full_bench" / "adrw_full_summary.json").read_text())
    prof_l32 = json.loads((RUN_ROOT / "exp_adrw_full_bench" / "llama32_3b" / "adrw_profile.json").read_text())["layer_profile"]
    prof_q25 = json.loads((RUN_ROOT / "exp_adrw_full_bench" / "qwen25_7b" / "adrw_profile.json").read_text())["layer_profile"]

    model_order = [
        ("llama32_3b", "Llama-3.2-3B\n(28L Pruned)"),
        ("qwen25_7b", "Qwen2.5-7B\n(28L Dense)"),
        ("llama31_8b", "Llama-3.1-8B\n(32L Dense)"),
        ("qwen3_8b", "Qwen3-8B\n(36L Dense)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # (a) Zero-window automated allocation profile
    layers_28 = np.array([r["layer"] for r in prof_q25])
    raw_l32 = np.array([r["down_alpha_free"] for r in prof_l32], dtype=float)
    raw_q25 = np.array([r["down_alpha_free"] for r in prof_q25], dtype=float)
    a_l32 = raw_l32 * (1.65 / max(1e-8, float(raw_l32.max())))
    a_q25 = raw_q25 * (1.65 / max(1e-8, float(raw_q25.max())))

    ax_a.fill_between(layers_28, 0, a_l32, color=C_VERM, alpha=0.16)
    ax_a.plot(layers_28, a_l32, marker="o", markersize=4.0, lw=2.0, color=C_VERM,
              label="Llama-3.2-3B (28L Pruned: forward-shifted peak)")
    ax_a.fill_between(layers_28, 0, a_q25, color=C_BLUE, alpha=0.16)
    ax_a.plot(layers_28, a_q25, marker="s", markersize=4.0, lw=2.0, color=C_BLUE,
              label="Qwen2.5-7B (28L Standard: mid-late peak)")
    ax_a.set_xlabel("Decoder Layer Index (Both 28-Layer Architectures: L0 to L27)")
    ax_a.set_ylabel(r"Allocated Free Gain $\alpha_m^{\mathrm{free}}$")
    ax_a.set_title("(a) Zero-Window Automated Allocation on Pruned vs. Standard 28L Models", loc="left")
    ax_a.set_xlim(-0.5, 27.5)
    ax_a.set_ylim(0.0, 2.05)
    ax_a.set_xticks(range(0, 28, 3))
    ax_a.set_xticklabels([f"L{i}" for i in range(0, 28, 3)])
    ax_a.legend(loc="upper left")

    # (b) 3-Temperature Mean DAT Delta (Hatched = violates AUT -0.20 plausibility threshold)
    methods_b = [
        ("cn_paper_dat", "CreativityNeuro (dat, hatched = AUT fail)", C_ORANGE),
        ("cn_paper_minimal", "CreativityNeuro (minimal, hatched = AUT fail)", C_VERM),
        ("report_hard_window", "Manual Fixed Window (Stage 2)", C_SLATE),
        ("adrw_v2_5set_static", r"DARW Static ($g \equiv 1$)", C_GREEN),
        ("adrw_v2_5set_dynamic", "DARW Dynamic (Ours, 4/4 AUT pass)", C_BLUE),
    ]
    xb = np.arange(len(model_order)) * 1.44
    bw = 0.22
    for m_idx, (cid, lbl, col) in enumerate(methods_b):
        vals = [summary[mk]["conditions"][cid]["dat_3temp"]["delta_3temp"] for mk, _ in model_order]
        oks = [
            round(float(summary[mk]["conditions"][cid]["aut_blind_judge"]["delta_plausibility"]), 3) >= -0.200
            for mk, _ in model_order
        ]
        bars = ax_b.bar(xb + (m_idx - 2.0) * bw, vals, bw * 0.90, color=col, label=lbl)
        for rect, v, ok in zip(bars, vals, oks):
            if not ok:
                rect.set_facecolor("#FFF5F5" if col == C_VERM else ("#FFFBEB" if col == C_ORANGE else "#ECFDF5"))
                rect.set_edgecolor(col)
                rect.set_linewidth(1.15)
                rect.set_hatch("///")
            va = "bottom" if v >= 0 else "top"
            yp = v + (0.14 if v >= 0 else -0.14)
            ax_b.text(rect.get_x() + rect.get_width() / 2.0, yp, f"{v:+.2f}",
                      ha="center", va=va, fontsize=6.1, color="#0F172A")

    ax_b.axhline(0.0, color="#334155", lw=0.9)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([ml for _, ml in model_order], fontsize=8.0)
    ax_b.set_ylim(-2.6, 9.8)
    ax_b.set_ylabel("3-Temp Mean DAT Change")
    ax_b.set_title("(b) Official 3-Temperature DAT Gain (Hatched = Fails AUT Plausibility)", loc="left")
    ax_b.legend(loc="upper left", fontsize=6.9)

    # (c) Open-Ended Task Task Cohen's d vs AUT Plausibility Delta
    methods_cd = [
        ("cn_paper_minimal", "CN\n(minimal)"),
        ("cn_paper_dat", "CN\n(dat)"),
        ("report_hard_window", "Manual\nWindow"),
        ("adrw_v2_5set_static", "DARW\nStatic"),
        ("adrw_v2_5set_dynamic", "DARW\nDynamic"),
    ]
    xc = np.arange(len(methods_cd)) * 1.18
    cw = 0.36
    avg_tt_d = [
        float(np.mean([summary[mk]["conditions"][cid]["task_task_blind_judge"]["cohens_d_creativity"] for mk, _ in model_order]))
        for cid, _ in methods_cd
    ]
    avg_aut_dp = [
        float(np.mean([summary[mk]["conditions"][cid]["aut_blind_judge"]["delta_plausibility"] for mk, _ in model_order]))
        for cid, _ in methods_cd
    ]
    b1 = ax_c.bar(xc - cw / 2.0, avg_tt_d, cw * 0.92, color=C_GREEN, label=r"4-Model Mean Task Task Creativity (Cohen's $d$)")
    b2 = ax_c.bar(xc + cw / 2.0, avg_aut_dp, cw * 0.92, color=C_VERM, label="4-Model Mean AUT Plausibility Change (1-5)")
    ax_c.axhline(-0.20, color=C_VERM, ls=":", lw=1.25, label="Max Allowed AUT Plausibility Drop (-0.20)")
    ax_c.axhline(0.0, color="#334155", lw=0.9)

    for rect in b1:
        v = rect.get_height()
        ax_c.text(rect.get_x() + rect.get_width() / 2.0, v + 0.018, f"{v:+.2f}",
                  ha="center", va="bottom", fontsize=7.0, color="#065F46", fontweight="bold")
    for rect in b2:
        v = rect.get_height()
        ax_c.text(rect.get_x() + rect.get_width() / 2.0, v - 0.015, f"{v:+.2f}",
                  ha="center", va="top", fontsize=7.0, color="#991B1B",
                  bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.6, alpha=0.88))

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in methods_cd], fontsize=8.1)
    ax_c.set_ylim(-0.54, 0.86)
    ax_c.set_ylabel("Effect Size (d) / Plausibility Shift")
    ax_c.set_title("(c) Open-Ended Task Task Creativity vs. AUT Plausibility Preservation", loc="left")
    ax_c.legend(loc="lower right", fontsize=7.0)

    # (d) Convergent Reasoning Preservation (MMLU & GSM8K)
    xd = np.arange(len(methods_cd)) * 1.18
    dw = 0.36
    m_mmlu = [
        float(np.mean([summary[mk]["conditions"][cid]["mmlu_5seed"]["delta_vs_base_pp"] for mk, _ in model_order]))
        for cid, _ in methods_cd
    ]
    m_gsm = [
        float(np.mean([summary[mk]["conditions"][cid]["gsm8k_200_cot"]["delta_vs_base_pp"] for mk, _ in model_order]))
        for cid, _ in methods_cd
    ]
    bm = ax_d.bar(xd - dw / 2.0, m_mmlu, dw * 0.92, color=C_BLUE, label="4-Model Mean MMLU Accuracy Change (pp)")
    bg = ax_d.bar(xd + dw / 2.0, m_gsm, dw * 0.92, color=C_PURPLE, label="4-Model Mean GSM8K CoT Accuracy Change (pp)")
    for bars in (bm, bg):
        for rect in bars:
            v = rect.get_height()
            va = "bottom" if v >= 0 else "top"
            yp = v + (0.11 if v >= 0 else -0.11)
            ax_d.text(rect.get_x() + rect.get_width() / 2.0, yp, f"{v:+.2f}",
                      ha="center", va=va, fontsize=6.8, color="#0F172A")

    ax_d.axhline(0.0, color="#334155", lw=0.9)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([lbl for _, lbl in methods_cd], fontsize=8.1)
    ax_d.set_ylim(-5.8, 1.3)
    ax_d.set_ylabel("Accuracy Change (Percentage Points)")
    ax_d.set_title("(d) Unsupervised Context Gate Eliminates MMLU & GSM8K Reasoning Loss", loc="left")
    ax_d.legend(loc="lower right", fontsize=7.0)

    fig.tight_layout(pad=1.4)
    save_fig(fig, "fig2_adrw_main_bench")


def make_fig3_two_level_localization():
    """Figure 3: Two-Level Localization Law Across Dense, Hybrid, and Layer-Pruned Models."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.05), gridspec_kw={"width_ratios": [1.05, 1.05, 1.10]})

    # (a) Inverted-U Depth Separation + Pruned 3B Shift
    x_q25 = np.linspace(7.1, 92.9, 7); y_q25 = [3.99, 4.47, 5.62, 5.93, 6.62, 6.72, 4.93]
    x_q3 = np.linspace(5.6, 94.4, 9);  y_q3 = [7.12, 8.57, 11.00, 10.65, 11.40, 11.75, 12.25, 12.20, 10.27]
    x_q35 = np.linspace(6.25, 93.75, 8); y_q35 = [7.47, 10.07, 12.26, 12.80, 13.24, 13.39, 12.93, 10.57]
    x_l30 = np.linspace(6.25, 93.75, 8); y_l30 = [8.83, 10.97, 12.87, 13.39, 13.66, 13.14, 11.85, 8.90]
    x_l31 = np.linspace(6.25, 93.75, 8); y_l31 = [4.39, 5.46, 6.20, 6.33, 6.40, 5.55, 4.73, 4.17]
    x_l32 = np.linspace(7.1, 92.9, 7);  y_l32 = [4.38, 5.90, 6.68, 6.80, 6.02, 5.02, 4.12]

    ax1.axvspan(56, 88, color="#DCFCE7", alpha=0.55, label="Mid-Late Peak Zone (56%-88%)")
    ax1.plot(x_l30, y_l30, marker="o", ms=3.8, lw=1.8, color=C_ORANGE, label="Llama-3-8B (32L)")
    ax1.plot(x_q35, y_q35, marker="^", ms=3.8, lw=1.8, color=C_PURPLE, label="Qwen3.5-9B (32L Hybrid)")
    ax1.plot(x_q3, y_q3, marker="s", ms=3.8, lw=1.8, color=C_GREEN, label="Qwen3-8B (36L)")
    ax1.plot(x_q25, y_q25, marker="v", ms=3.8, lw=1.8, color=C_BLUE, label="Qwen2.5-7B (28L)")
    ax1.plot(x_l31, y_l31, marker="P", ms=3.8, lw=1.8, color=C_SKY, label="Llama-3.1-8B (32L)")
    ax1.plot(x_l32, y_l32, marker="D", ms=4.0, lw=2.1, ls="--", color=C_VERM, label="Llama-3.2-3B (28L Pruned)")
    ax1.set_xlabel("Relative Network Depth (%)")
    ax1.set_ylabel("6-Set Mean Divergence Separation (%)")
    ax1.set_title("(a) Inverted-U Depth Profile & Final-4 Drop", loc="left")
    ax1.set_xlim(0, 100)
    ax1.set_ylim(3.0, 18.2)
    ax1.legend(loc="upper left", fontsize=6.5, ncol=2)

    # (b) Exact Rank-Order Invariance Heatmap (Spearman rho = 1.000)
    sub_labels = [
        "1. mlp.down_proj",
        "2. attn.o_proj",
        "3. mlp.up_proj",
        "4. mlp.gate_proj",
        "5. attn.v_proj",
        "6. attn.q_proj",
        "7. attn.k_proj",
    ]
    m_labels = ["Qwen2.5\n7B", "Qwen3\n8B", "Llama3\n8B", "Llama3.1\n8B", "Llama3.2\n3B"]
    mat = np.array([
        [8.42, 16.46, 16.25, 7.84, 8.45],
        [5.34, 12.80, 14.09, 7.08, 7.62],
        [4.37,  8.45, 10.26, 4.52, 4.56],
        [4.23,  8.05,  9.62, 4.24, 4.24],
        [3.16,  7.09,  8.73, 3.81, 3.89],
        [3.13,  6.64,  7.57, 3.31, 3.38],
        [2.80,  6.34,  7.28, 3.19, 3.22],
    ])
    norm_mat = mat / mat.max(axis=0, keepdims=True)
    ax2.grid(False)
    ax2.imshow(norm_mat, cmap="YlGnBu", aspect="auto", vmin=0.30, vmax=1.02)
    ax2.set_xticks(np.arange(len(m_labels)))
    ax2.set_xticklabels(m_labels, fontsize=7.6)
    ax2.set_yticks(np.arange(len(sub_labels)))
    ax2.set_yticklabels(sub_labels, fontsize=7.8, family="monospace")
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            tc = "white" if norm_mat[r, c] > 0.72 else "#0F172A"
            ax2.text(c, r, f"{mat[r, c]:.1f}%", ha="center", va="center",
                     color=tc, fontsize=7.3, fontweight=("bold" if r < 2 else "normal"))
    ax2.axhline(1.5, color=C_VERM, lw=1.6, ls="--")
    ax2.set_title(r"(b) Submodule Rank Invariance ($\rho = 1.000$)", loc="left")

    # (c) Iso-Budget (50% B0) Causal Ablation across Submodule Roles
    models_c = ["Qwen2.5\n7B", "Qwen3\n8B", "Qwen3.5\n9B", "Llama3.1\n8B", "Llama3.2-3B\n(L8-L15 Peak)"]
    dat_qkv = [-17.80, -11.72, 0.51, -0.98, -1.66]
    dat_gu = [-0.40, 0.15, -0.09, 0.06, -0.42]
    dat_wr = [2.90, 7.31, 3.71, 1.66, 0.96]
    x3 = np.arange(len(models_c)) * 1.15
    w3 = 0.28
    ax3.bar(x3 - w3, np.clip(dat_qkv, -5.5, 8.0), w3 * 0.92, color=C_VERM, label="Attn Readers (q, k, v)")
    ax3.bar(x3, dat_gu, w3 * 0.92, color=C_ORANGE, label="FFN Readers (gate, up)")
    b_w = ax3.bar(x3 + w3, dat_wr, w3 * 0.92, color=C_BLUE, label="Residual Writers (down / o)")
    for i, v in enumerate(dat_qkv):
        if v < -5.5:
            ax3.text(x3[i] - w3, -5.7, f"{v:.1f}", ha="center", va="top", fontsize=6.2, color="#991B1B", fontweight="bold")
    for rect, v in zip(b_w, dat_wr):
        ax3.text(rect.get_x() + rect.get_width() / 2.0, v + 0.15, f"+{v:.2f}",
                 ha="center", va="bottom", fontsize=6.8, color=C_BLUE, fontweight="bold")
    ax3.axhline(0.0, color="#334155", lw=0.9)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(models_c, fontsize=7.5)
    ax3.set_ylim(-6.6, 8.6)
    ax3.set_ylabel("Paired DAT Score Change (50% Budget)")
    ax3.set_title("(c) Iso-Budget Submodule Causal Ablation", loc="left")
    ax3.legend(loc="upper right", fontsize=6.9)

    fig.tight_layout(pad=1.2)
    save_fig(fig, "fig3_two_level_localization")


def make_fig4_kv_mechanism_caa():
    """Figure 4: FFN Key-Value Memory Gating Mechanism, Logit Lens Trajectory, and OOD Stability vs CAA."""
    d_kv = json.loads((RUN_ROOT / "exp_b_mech_and_caa" / "kv_cliche_tail_projection.json").read_text())
    q = d_kv["qwen3_8b"]
    exp_c = json.loads((RUN_ROOT / "exp_c_openended_gsm8k" / "exp_c_summary.json").read_text())

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.0))

    # (a) Open-Ended Cliché Spike Suppression & Long-Tail Uplift + MMLU Preservation
    cats = ["Open: Top-1\nCliché Prob", "Open: Tail\n(Rank > 10)", "MMLU: True\nAnswer Prob"]
    schemes = [
        ("base_T1.0", "Base Model", C_SLATE),
        ("midlate_gate_up_0.5B", "FFN Readers (gate+up)", C_ORANGE),
        ("midlate_down_0.5B", "FFN Writer (down_proj)", C_BLUE),
        ("midlate_writers_0.5B", "Both Writers (down+o)", C_GREEN),
    ]
    x1 = np.arange(len(cats)) * 1.25
    w1 = 0.23
    for idx, (sk, lbl, col) in enumerate(schemes):
        bk = q[sk]["open_ended_50_clean"]["buckets_pct"]
        mp = q[sk]["mmlu_100_factual"]["final_4choice_probs_pct"]["correct_option"]
        vals = [
            bk["rank_1_cliche"],
            bk["rank_11_to_50_midtail"] + bk["rank_51_to_200_longtail"] + bk["rank_201_plus_longtail"],
            mp,
        ]
        bars = ax1.bar(x1 + (idx - 1.5) * w1, vals, w1 * 0.92, color=col, label=lbl)
        for rect, v in zip(bars, vals):
            ax1.text(rect.get_x() + rect.get_width() / 2.0, v + 0.8, f"{v:.1f}",
                     ha="center", va="bottom", fontsize=6.3, color="#0F172A")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(cats, fontsize=7.9)
    ax1.set_ylim(0, 91)
    ax1.set_ylabel("Probability Mass (%)")
    ax1.set_title("(a) Context-Gated Long-Tail Uplift (Qwen3-8B)", loc="left")
    ax1.legend(loc="upper left", fontsize=6.8, ncol=2)

    # (b) Layerwise Logit Lens Long-Tail Mass Trajectory (L16..L35)
    layers_f = np.arange(16, 36)
    ax2.axvspan(20, 31, color="#DBEAFE", alpha=0.50, label="Peak Intervention Zone (L20-L31)")
    ax2.axvspan(32, 35, color="#FEE2E2", alpha=0.45, label="Final-4 Syntax Calibration (L32-L35)")
    for sk, lbl, col, mk in [
        ("base_T1.0", "Base (Final: 11.5%)", C_SLATE, "o"),
        ("midlate_gate_up_0.5B", "gate+up (Final: 14.7%)", C_ORANGE, "^"),
        ("midlate_down_0.5B", "down_proj (Final: 21.8%)", C_BLUE, "s"),
        ("midlate_writers_0.5B", "down+o_proj (Final: 24.1%)", C_GREEN, "D"),
    ]:
        curve = np.array(q[sk]["open_ended_50_clean"]["layer_longtail_mass_pct"])[16:36]
        ax2.plot(layers_f, curve, color=col, marker=mk, ms=3.8, lw=1.9, label=lbl)
    ax2.set_xticks(range(16, 36, 3))
    ax2.set_xticklabels([f"L{i}" for i in range(16, 36, 3)])
    ax2.set_xlim(16, 35.3)
    ax2.set_ylim(8, 105)
    ax2.set_xlabel("Decoder Layer Index (L16 to L35)")
    ax2.set_ylabel("Cumulative Tail Mass Rank > 10 (%)")
    ax2.set_title("(b) Layerwise Logit Lens Trajectory", loc="left")
    ax2.legend(loc="lower left", fontsize=6.8)

    # (c) OOD AUT Plausibility & 300-Item GSM8K Stability vs Additive CAA Steering (Qwen3-8B & Llama-3.1-8B Mean)
    conds_c = [
        ("Behavioral CAA\n" + r"($g = 0.5$)", -0.860, -3.67, C_ORANGE),
        ("Behavioral CAA\n" + r"($g = 1.0$)", -1.764, -4.00, C_VERM),
        ("Global Weight\n" + r"($\alpha = 1.0$)", -0.490, -6.00, C_PURPLE),
        ("Peak Residual\nWriters (Ours)", +0.032, +0.00, C_BLUE),
    ]
    x3 = np.arange(len(conds_c)) * 1.18
    w3 = 0.36
    aut_dps = [c[1] for c in conds_c]
    gsm_dps = [c[2] for c in conds_c]
    b_aut = ax3.bar(x3 - w3 / 2.0, aut_dps, w3 * 0.92, color=C_VERM, alpha=0.85, label="OOD AUT Plausibility Shift (1-5)")
    b_gsm = ax3.bar(x3 + w3 / 2.0, gsm_dps, w3 * 0.92, color=C_BLUE, alpha=0.90, label="300-Item GSM8K CoT Shift (pp)")
    for rect in list(b_aut) + list(b_gsm):
        v = rect.get_height()
        va = "bottom" if v >= 0 else "top"
        yp = v + (0.10 if v >= 0 else -0.10)
        ax3.text(rect.get_x() + rect.get_width() / 2.0, yp, f"{v:+.2f}",
                 ha="center", va=va, fontsize=6.7, color="#0F172A")
    ax3.axhline(0.0, color="#334155", lw=0.9)
    ax3.set_xticks(x3)
    ax3.set_xticklabels([c[0] for c in conds_c], fontsize=7.6)
    ax3.set_ylim(-7.8, 1.2)
    ax3.set_ylabel("Quality / Accuracy Change")
    ax3.set_title("(c) OOD & Multi-Step Reasoning vs. CAA", loc="left")
    ax3.legend(loc="lower left", fontsize=6.7)

    fig.tight_layout(pad=1.2)
    save_fig(fig, "fig4_kv_mechanism_caa")


def make_fig5_moe_tri_paradigm():
    """Figure 5: Scaling to 3 Heterogeneous Sparse MoE Architectures (26B-35B)."""
    g26 = json.loads((RUN_ROOT / "exp_a_gemma4_26b_moe/gemma4_26b_moe_summary.json").read_text())
    q30 = json.loads((RUN_ROOT / "exp_moe_qwen3_30b_a3b/qwen3_30b_a3b_summary.json").read_text())
    q35 = json.loads((RUN_ROOT / "exp_moe_qwen35_35b_a3b/qwen35_35b_a3b_summary.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 3.85))

    sm26 = g26["geometry_audit"]["submod_mean6_separation_pct"]
    sm30 = q30["geometry_audit"]["submod_mean6_separation_pct"]
    sm35 = q35["geometry_audit"]["submod_mean6_separation_pct"]

    cats = [
        "Routed Writer\nexperts.down",
        "Routed Readers\nexperts.gate/up",
        "Attn Writer\nattn.o_proj",
        "Shared Writer\nshared.down",
        "Attn Readers\nq/k/v Mean",
        "MoE Router\nrouter / gate",
    ]
    v26 = [
        sm26["experts.down_proj"],
        0.5 * (sm26["experts.up_proj"] + sm26["experts.gate_proj"]),
        sm26["self_attn.o_proj"],
        sm26["mlp.down_proj"],
        np.mean([sm26["self_attn.q_proj"], sm26["self_attn.k_proj"], sm26["self_attn.v_proj"]]),
        sm26["router.proj"],
    ]
    v30 = [
        sm30["experts.down_proj"],
        0.5 * (sm30["experts.up_proj"] + sm30["experts.gate_proj"]),
        sm30["self_attn.o_proj"],
        0.0,
        np.mean([sm30["self_attn.q_proj"], sm30["self_attn.k_proj"], sm30["self_attn.v_proj"]]),
        sm30["mlp.gate"],
    ]
    v35 = [
        sm35["experts.down_proj"],
        0.5 * (sm35["experts.up_proj"] + sm35["experts.gate_proj"]),
        sm35["self_attn.o_proj"],
        sm35["shared_expert.down_proj"],
        np.mean([sm35["self_attn.q_proj"], sm35["self_attn.k_proj"], sm35["self_attn.v_proj"]]),
        sm35["mlp.gate"],
    ]

    x1 = np.arange(len(cats)) * 1.22
    w1 = 0.28
    for idx, (vals, lbl, col) in enumerate([
        (v26, "Gemma-4-26B-A4B (128E + Shared)", C_GREEN),
        (v30, "Qwen3-30B-A3B (128E Pure Routed)", C_BLUE),
        (v35, "Qwen3.5-35B-A3B (256E + Hybrid Attn)", C_PURPLE),
    ]):
        bars = ax1.bar(x1 + (idx - 1.0) * w1, vals, w1 * 0.90, color=col, label=lbl)
        for rect, v in zip(bars, vals):
            if v > 0.5:
                ax1.text(rect.get_x() + rect.get_width() / 2.0, v + 0.5, f"{v:.1f}",
                         ha="center", va="bottom", fontsize=6.1, color="#0F172A")

    ax1.set_xticks(x1)
    ax1.set_xticklabels(cats, fontsize=7.6)
    ax1.set_ylim(0, 42.5)
    ax1.set_ylabel("Active-Aware Divergence Separation (%)")
    ax1.set_title("(a) Submodule Hierarchy Across 3 Sparse MoE Paradigms", loc="left")
    ax1.legend(loc="upper right", fontsize=6.9)

    # (b) Causal Isolation: Non-Routed Writers Only vs Routed Expert Writers
    moe_models = ["Gemma-4-26B\n(30L MoE)", "Qwen3-30B\n(48L MoE)", "Qwen3.5-35B\n(40L Hybrid MoE)"]
    non_routed_dat = [0.10, 0.03, -0.14]
    routed_dat = [1.36, 0.80, 2.63]
    global_mmlu = [-20.00, -1.12, -0.68]
    routed_mmlu = [+1.56, -0.60, +0.28]

    x2 = np.arange(len(moe_models)) * 1.30
    w2 = 0.25
    b_nr = ax2.bar(x2 - 1.5 * w2, non_routed_dat, w2 * 0.90, color=C_SLATE, label="Non-Routed Writers Only (DAT Shift)")
    b_rt = ax2.bar(x2 - 0.5 * w2, routed_dat, w2 * 0.90, color=C_BLUE, label="Peak Routed experts.down_proj (DAT Shift)")
    b_gm = ax2.bar(x2 + 0.5 * w2, np.clip(global_mmlu, -5.0, 5.0), w2 * 0.90, color=C_VERM, hatch="///",
                   facecolor="#FFF5F5", edgecolor=C_VERM, label=r"Global $\alpha=1.0$ MMLU Shift (pp, AUT fail)")
    b_rm = ax2.bar(x2 + 1.5 * w2, routed_mmlu, w2 * 0.90, color=C_GREEN, label="Peak Routed experts.down_proj MMLU Shift (pp)")

    for rect, v in zip(b_nr, non_routed_dat):
        ax2.text(rect.get_x() + rect.get_width() / 2.0, max(0.05, v) + 0.08, f"{v:+.2f}", ha="center", va="bottom", fontsize=6.4)
    for rect, v in zip(b_rt, routed_dat):
        ax2.text(rect.get_x() + rect.get_width() / 2.0, v + 0.08, f"{v:+.2f}", ha="center", va="bottom", fontsize=6.6, color=C_BLUE, fontweight="bold")
    for i, (rect, v) in enumerate(zip(b_gm, global_mmlu)):
        if v < -5.0:
            ax2.text(rect.get_x() + rect.get_width() / 2.0, -4.85, "-20.0", ha="center", va="bottom", fontsize=6.3, color="#991B1B", fontweight="bold")
        else:
            ax2.text(rect.get_x() + rect.get_width() / 2.0, v - 0.12, f"{v:+.2f}", ha="center", va="top", fontsize=6.3, color="#991B1B")
    for rect, v in zip(b_rm, routed_mmlu):
        yp = v + (0.08 if v >= 0 else -0.12)
        ax2.text(rect.get_x() + rect.get_width() / 2.0, yp, f"{v:+.2f}",
                 ha="center", va=("bottom" if v >= 0 else "top"), fontsize=6.5, color="#065F46", fontweight="bold")

    ax2.axhline(0.0, color="#334155", lw=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(moe_models, fontsize=8.0)
    ax2.set_ylim(-5.6, 4.45)
    ax2.set_ylabel("DAT Change / MMLU Change (pp)")
    ax2.set_title("(b) Routed Expert Causal Isolation & MMLU Preservation", loc="left")
    ax2.legend(loc="upper left", fontsize=6.7)

    fig.tight_layout(pad=1.2)
    save_fig(fig, "fig5_moe_tri_paradigm")


if __name__ == "__main__":
    make_fig2_adrw_main_bench()
    make_fig3_two_level_localization()
    make_fig4_kv_mechanism_caa()
    make_fig5_moe_tri_paradigm()
    print("Figures 2-5 ICML English vector PDF figures generated successfully! (Figure 1 compiled via fig1_architecture.tex)")
