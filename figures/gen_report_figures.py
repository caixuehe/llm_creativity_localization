#!/usr/bin/env python3
"""Generate 4 publication-quality 300-DPI figures using exact code layer/module names and Arabic numerals."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

ART_DIR = Path("/Users/stan/.gemini/antigravity/brain/677e8813-96c4-468a-bb60-95d189f1ef47")
WS_FIG_DIR = Path("/Users/stan/code/py_projects/creativity/figures")
WS_FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Hiragino Sans GB", "PingFang HK", "Heiti TC", "Arial Unicode MS"],
    "axes.unicode_minus": False,
    "font.size": 10,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.4,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#E2E8F0",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.18,
    "lines.linewidth": 2.2,
    "lines.markersize": 5.5,
})


def fmt_delta(val, _pos=None):
    if abs(val) < 1e-6:
        return "0"
    return f"升{val:.1f}" if val > 0 else f"降{abs(val):.1f}"


def fmt_delta2(val, _pos=None):
    if abs(val) < 1e-6:
        return "0.0"
    return f"升{val:.1f}" if val > 0 else f"降{abs(val):.1f}"


def save_both(fig, stem: str, v2_stem: str):
    # Save both canonical stem and cache-busting v2_stem in artifact and workspace dirs
    for s in (stem, v2_stem):
        fig.savefig(ART_DIR / f"{s}.png", dpi=300)
        fig.savefig(WS_FIG_DIR / f"{s}.png", dpi=300)
    fig.savefig(WS_FIG_DIR / f"{stem}.pdf")
    plt.close(fig)


def make_fig1_depth_inverted_u():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.2))

    # Left: Qwen 3 generations
    x_q25 = np.linspace(7.1, 92.9, 7)
    y_q25 = [3.99, 4.47, 5.62, 5.93, 6.62, 6.72, 4.93]

    x_q3 = np.linspace(5.6, 94.4, 9)
    y_q3 = [7.12, 8.57, 11.00, 10.65, 11.40, 11.75, 12.25, 12.20, 10.27]

    x_q35 = np.linspace(6.25, 93.75, 8)
    y_q35 = [7.47, 10.07, 12.26, 12.80, 13.24, 13.39, 12.93, 10.57]

    ax1.axvspan(50, 89, color="#DCFCE7", alpha=0.55, label="Qwen 峰值区 (50% 至 89% 深度)")
    ax1.plot(x_q25, y_q25, marker="o", color="#2563EB", label="Qwen2.5 7B (28 层: L0 至 L27)")
    ax1.plot(x_q3, y_q3, marker="s", color="#0D9488", label="Qwen3 8B (36 层: L0 至 L35)")
    ax1.plot(x_q35, y_q35, marker="^", color="#7C3AED", label="Qwen3.5 9B (32 层: L0 至 L31)")
    ax1.scatter([x_q25[-1], x_q3[-1], x_q35[-1]], [y_q25[-1], y_q3[-1], y_q35[-1]],
                color="#DC2626", s=55, zorder=5, label="末 4 层显著回落点")
    ax1.set_title("Qwen 家族 3 代模型：中后段达峰且末 4 层显著回落")
    ax1.set_xlabel("相对网络深度 (%)")
    ax1.set_ylabel("6 套提示词平均发散分离率 (%)")
    ax1.set_xlim(0, 100)
    ax1.set_ylim(3.0, 17.8)
    ax1.legend(loc="upper left", fontsize=8.0)

    # Right: Meta Llama 3 generations
    x_l30 = np.linspace(6.25, 93.75, 8)
    y_l30 = [8.83, 10.97, 12.87, 13.39, 13.66, 13.14, 11.85, 8.90]

    x_l31 = np.linspace(6.25, 93.75, 8)
    y_l31 = [4.39, 5.46, 6.20, 6.33, 6.40, 5.55, 4.73, 4.17]

    x_l32 = np.linspace(7.1, 92.9, 7)
    y_l32 = [4.38, 5.90, 6.68, 6.80, 6.02, 5.02, 4.12]

    ax2.axvspan(28.6, 57.1, color="#DBEAFE", alpha=0.55, label="3B 前移峰值区 (g2 至 g3: L8 至 L15)")
    ax2.plot(x_l30, y_l30, marker="o", color="#EA580C", label="Llama3.0 8B (32 层: L0 至 L31)")
    ax2.plot(x_l31, y_l31, marker="s", color="#0284C7", label="Llama3.1 8B (32 层: L0 至 L31)")
    ax2.plot(x_l32, y_l32, marker="D", color="#1D4ED8", linewidth=2.5, label="Llama3.2 3B (28 层: L0 至 L27)")
    ax2.scatter([x_l30[-1], x_l31[-1], x_l32[-1]], [y_l30[-1], y_l31[-1], y_l32[-1]],
                color="#DC2626", s=55, zorder=5, label="末 4 层显著回落点")
    ax2.set_title("Llama 家族 3 代模型：中段达峰与剪枝 3B 峰值前移")
    ax2.set_xlabel("相对网络深度 (%)")
    ax2.set_ylabel("6 套提示词平均发散分离率 (%)")
    ax2.set_xlim(0, 100)
    ax2.set_ylim(3.0, 17.8)
    ax2.legend(loc="upper right", fontsize=7.9)

    fig.tight_layout(pad=1.6)
    save_both(fig, "fig_depth_inverted_u", "fig_depth_inverted_u_fm")


def make_fig2_submodule_ranking():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.15, 1.05]})

    # Left: Heatmap of 5 standard 7-submodule models with exact code names and Arabic ranks 1..7
    sub_labels = [
        "1. mlp.down_proj",
        "2. self_attn.o_proj",
        "3. mlp.up_proj",
        "4. mlp.gate_proj",
        "5. self_attn.v_proj",
        "6. self_attn.q_proj",
        "7. self_attn.k_proj",
    ]
    model_labels = ["Qwen2.5 7B", "Qwen3 8B", "Llama3.0 8B", "Llama3.1 8B", "Llama3.2 3B"]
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
    ax1.grid(False)
    ax1.imshow(norm_mat, cmap="YlGnBu", aspect="auto", vmin=0.30, vmax=1.02)
    ax1.set_xticks(np.arange(len(model_labels)))
    ax1.set_xticklabels(model_labels, fontsize=9.0)
    ax1.set_yticks(np.arange(len(sub_labels)))
    ax1.set_yticklabels(sub_labels, fontsize=9.2, family="monospace")
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            rank_txt = f"{mat[r, c]:.2f}%"
            txt_col = "white" if norm_mat[r, c] > 0.72 else "#0F172A"
            weight = "bold" if r < 2 else "normal"
            ax1.text(c, r, rank_txt, ha="center", va="center", color=txt_col, fontsize=8.8, fontweight=weight)
    ax1.axhline(1.5, color="#DC2626", linewidth=1.8, linestyle="--")
    ax1.set_title("5 款标准模型：排名 1 至 7 严格同序 (rho = 1.000)")

    # Right: Qwen3.5-9B 12 hybrid submodules with exact code names
    hyb_names = [
        "1. linear_attn.out_proj",
        "2. mlp.down_proj",
        "3. self_attn.o_proj",
        "4. mlp.up_proj",
        "5. mlp.gate_proj",
        "6. linear_attn.in_proj_qkv",
        "7. linear_attn.in_proj_z",
        "8. self_attn.q_proj",
        "9. self_attn.v_proj",
        "10. linear_attn.in_proj_a",
        "11. self_attn.k_proj",
        "12. linear_attn.in_proj_b",
    ]
    hyb_vals = [16.66, 16.38, 15.18, 9.96, 9.46, 9.11, 8.99, 8.53, 7.95, 7.11, 7.10, 6.31]
    hyb_colors = ["#7C3AED"] * 3 + ["#64748B"] * 2 + ["#94A3B8"] * 7
    y_pos = np.arange(len(hyb_names))
    bars = ax2.barh(y_pos, hyb_vals, color=hyb_colors, height=0.66, edgecolor="white")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(hyb_names, fontsize=8.5, family="monospace")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 19.6)
    ax2.set_xlabel("6 套提示词平均发散分离率 (%)")
    ax2.set_title("Qwen3.5 9B (32 层)：3 类残差写入矩阵位居前 3")
    ax2.axhline(2.5, color="#DC2626", linewidth=1.4, linestyle="--")
    for bar, v in zip(bars, hyb_vals):
        ax2.text(v + 0.25, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%",
                 va="center", fontsize=8.2, fontweight="bold" if v > 14 else "normal", color="#1E293B")

    fig.tight_layout(pad=1.6)
    save_both(fig, "fig_submodule_ranking", "fig_submodule_ranking_fm")


def make_fig3_causal_ablation():
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2))

    # ---------------- Panel (a) Top-Left: Peak-Layer Submodule Ablation on DAT ----------------
    models_4 = ["Qwen3.5 9B\n(L18 至 L27)", "Llama3.0 8B\n(L18 至 L27)", "Llama3.1 8B\n(L18 至 L27)", "Llama3.2 3B\n(L8 至 L15)"]
    routers_dat = [0.51, 0.60, -0.98, -1.66]
    readers_dat = [-0.09, 0.69, 0.06, -0.42]
    writers_dat = [3.71, 1.07, 1.66, 0.96]

    ax = axes[0, 0]
    x4 = np.arange(len(models_4))
    w = 0.25
    b1 = ax.bar(x4 - w, routers_dat, w, label="q_proj + k_proj + v_proj (不显著或大幅下降)", color="#EF4444")
    b2 = ax.bar(x4, readers_dat, w, label="mlp.gate_proj + mlp.up_proj (无显著增益)", color="#94A3B8")
    b3 = ax.bar(x4 + w, writers_dat, w, label="down_proj 与 o_proj (全部显著正向增益)", color="#059669")
    ax.axhline(0, color="#334155", linewidth=1.0)
    ax.set_xticks(x4)
    ax.set_xticklabels(models_4, fontsize=8.6)
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_delta2))
    ax.set_ylabel("DAT 配对变化 (分)")
    ax.set_ylim(-2.35, 4.65)
    ax.set_title("(a) 峰值层子模块消融 (DAT)：输入读取无增益，残差写入主导增益")
    ax.legend(loc="upper right", fontsize=7.7)

    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            lbl = f"升{v:.2f}" if v >= 0 else f"降{abs(v):.2f}"
            va = "bottom" if v >= 0 else "top"
            dy = 0.08 if v >= 0 else -0.10
            ax.text(bar.get_x() + bar.get_width() / 2, v + dy, lbl, ha="center", va=va, fontsize=7.4)

    # ---------------- Panel (b) Top-Right: Inside-MLP Split on AUT Blind-Judge Creativity ----------------
    # Exact same 50% budget inside the exact same peak-layer MLPs: gate_proj+up_proj vs down_proj (plus writers)
    gate_up_jcre = [0.050, -0.075, -0.090, -0.035]
    down_only_jcre = [0.231, 0.131, 0.080, 0.157]
    writers_jcre = [0.200, 0.171, 0.100, 0.301]

    ax = axes[0, 1]
    m1 = ax.bar(x4 - w, gate_up_jcre, w, label="仅 mlp.gate_proj + mlp.up_proj (3 款退化)", color="#94A3B8")
    m2 = ax.bar(x4, down_only_jcre, w, label="仅 mlp.down_proj (同为 50% 预算, 4 款均提升)", color="#2563EB")
    m3 = ax.bar(x4 + w, writers_jcre, w, label="两类残差写入 down_proj + o_proj", color="#059669")
    ax.axhline(0, color="#334155", linewidth=1.0)
    ax.set_xticks(x4)
    ax.set_xticklabels(models_4, fontsize=8.6)
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_delta2))
    ax.set_ylabel("AUT 双盲创造力变化 (分)")
    ax.set_ylim(-0.15, 0.41)
    ax.set_title("(b) 峰值层前馈层内部消融 (AUT 双盲创造力)：剥离读取矩阵消除负迁移")
    ax.legend(loc="upper left", fontsize=7.6)

    for bars in (m1, m2, m3):
        for bar in bars:
            v = bar.get_height()
            lbl = f"升{v:.2f}" if v >= 0 else f"降{abs(v):.2f}"
            va = "bottom" if v >= 0 else "top"
            dy = 0.008 if v >= 0 else -0.010
            ax.text(bar.get_x() + bar.get_width() / 2, v + dy, lbl, ha="center", va=va, fontsize=7.3)

    # ---------------- Panel (c) Bottom-Left: All 6 Models Peak-Layer AUT Objective Originality ----------------
    models_6 = ["Qwen2.5 7B", "Qwen3 8B", "Qwen3.5 9B", "Llama3.0 8B", "Llama3.1 8B", "Llama3.2 3B"]
    x6 = np.arange(len(models_6))
    # Change in objective embedding originality (x100 percentage points) relative to base_T1.0
    qkv_orig = [-3.89, -3.74, -0.19, -4.01, -1.07, -1.80]
    read_mix_orig = [-2.25, -2.50, -0.58, -1.05, -1.16, 1.15]
    writers_orig = [1.54, 0.28, 1.37, -0.57, 0.51, 5.86]

    ax = axes[1, 0]
    o1 = ax.bar(x6 - w, qkv_orig, w, label="仅注意力寻址 q,k,v_proj (6 款均下降)", color="#EF4444")
    o2 = ax.bar(x6, read_mix_orig, w, label="gate_proj + up_proj 或混入读取 (5 款下降)", color="#94A3B8")
    o3 = ax.bar(x6 + w, writers_orig, w, label="剥离后仅残差写入矩阵 (全部取得峰值层最优)", color="#059669")
    ax.axhline(0, color="#334155", linewidth=1.0)
    ax.set_xticks(x6)
    ax.set_xticklabels(models_6, rotation=18, fontsize=8.6)
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_delta))
    ax.set_ylabel("AUT 客观原创度变化 (百分点)")
    ax.set_ylim(-5.3, 7.6)
    ax.set_title("(c) 6 款模型峰值层消融 (AUT 客观原创度)：寻址矩阵致损，残差写入最优")
    ax.legend(loc="upper left", fontsize=7.6)

    for bar in o3:
        v = bar.get_height()
        lbl = f"升{v:.2f}" if v >= 0 else f"降{abs(v):.2f}"
        va = "bottom" if v >= 0 else "top"
        dy = 0.14 if v >= 0 else -0.18
        ax.text(bar.get_x() + bar.get_width() / 2, v + dy, lbl, ha="center", va=va, fontsize=7.1, fontweight="bold", color="#047857")

    # ---------------- Panel (d) Bottom-Right: Llama-3.2-3B Pruning Peak Shift Causal Hit ----------------
    win_labels = [
        "L24 至 L27 (末4层)\nall7 (28 矩阵)",
        "L16 至 L23 (尾段)\ndown_proj + o_proj",
        "L8 至 L15 (前移峰)\ndown_proj + o_proj",
        "L8 至 L15 (前移峰)\n8 个 down_proj",
    ]
    dat_gains = [0.10, 0.14, 0.96, 0.73]
    colors_r = ["#FCA5A5", "#CBD5E1", "#2563EB", "#059669"]
    ax = axes[1, 1]
    xr = np.arange(len(win_labels))
    br = ax.bar(xr, dat_gains, width=0.50, color=colors_r)
    ax.set_xticks(xr)
    ax.set_xticklabels(win_labels, fontsize=8.0)
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_delta2))
    ax.set_ylim(0, 1.34)
    ax.set_ylabel("DAT 配对增益 (分)")
    ax.set_title("(d) Llama3.2 3B 对准前移峰值区 L8 至 L15：DAT 与 AUT 同步提升")
    notes = ["不显著 超出阈值\nAUT原创升1.12", "偏离前移峰值区\nAUT原创升2.32", "DAT 扩大 6.7 倍\nAUT原创升5.86", "MMLU 升 1.12\nAUT原创升4.14"]
    for bar, v, nt in zip(br, dat_gains, notes):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.035, f"DAT 升{v:.2f}\n{nt}",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold" if v > 0.5 else "normal")

    fig.tight_layout(pad=1.7)
    for s in ("fig_causal_ablation_fm",):
        fig.savefig(ART_DIR / f"{s}.png", dpi=300)
        fig.savefig(WS_FIG_DIR / f"{s}.png", dpi=300)
    fig.savefig(WS_FIG_DIR / "fig_causal_ablation.pdf")
    plt.close(fig)


def make_fig4_six_model_winwin():
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2))
    models = ["Qwen2.5 7B", "Qwen3 8B", "Qwen3.5 9B", "Llama3.0 8B", "Llama3.1 8B", "Llama3.2 3B"]
    x = np.arange(len(models))
    w3 = 0.26
    w2 = 0.34

    # ---------------- Panel (a) Top-Left: DAT Paired Gain ----------------
    # Matched 0.5B global (orig_global_0.25; Q2.5 uses 1.0B orig_global_0.50 = +1.89)
    dat_glob_05b = [1.89, 0.85, 1.46, 0.96, 0.31, 0.61]
    # 0.5B peak-layer residual writers
    dat_ours_05b = [2.90, 7.31, 3.71, 1.07, 1.66, 0.96]
    # 2.0B (4x budget) orig_global_1.00 (Q2.5 collapsed to 66 valid samples; L3.2 paper tuned rho=0.05 is +2.00)
    dat_glob_20b = [0.00, 5.85, 3.19, 1.46, 0.75, 2.00]

    ax = axes[0, 0]
    b_g05 = ax.bar(x - w3, dat_glob_05b, w3, label="全网均匀 (50% 基准预算, Q2.5 为 100%)", color="#94A3B8")
    b_our = ax.bar(x, dat_ours_05b, w3, label="本文峰值层残差写入 (同为 50% 基准预算)", color="#2563EB")
    b_g20 = ax.bar(
        x + w3, dat_glob_20b, w3,
        label="原版全局 alpha = 1.0 (200% 预算, 超出合理性阈值)",
        facecolor="#FEF3C7", edgecolor="#D97706", linewidth=1.2, linestyle="--", hatch="//",
    )
    ax.axhline(0.0, color="#334155", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=18, fontsize=8.8)
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_delta))
    ax.set_ylim(0.0, 8.9)
    ax.set_ylabel("DAT 配对增益 (分)")
    ax.set_title("(a) DAT 发散联想增益：同等总修改量下 6 款均优于全局基线")
    ax.legend(loc="upper right", fontsize=7.7)

    for bar in b_g05:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.3, color="#475569")
    for bar in b_our:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1E40AF")
    for idx_b, bar in enumerate(b_g20):
        v = bar.get_height()
        if idx_b == 0:
            ax.text(bar.get_x() + bar.get_width() / 2, 0.15, "跌至\n66条", ha="center", va="bottom", fontsize=7.0, color="#B45309", fontweight="bold")
        else:
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.3, color="#B45309")

    # ---------------- Panel (b) Top-Right: AUT Blind Judge Creativity Gain ----------------
    # Matched 0.5B global (orig_global_0.25; Q2.5 uses 1.0B orig_global_0.50 = -0.047)
    aut_glob_05b = [-0.047, 0.050, 0.170, 0.121, 0.035, 0.056]
    # Matched 0.5B peak-layer residual writers
    aut_ours_05b = [0.085, 0.210, 0.231, 0.171, 0.080, 0.157]
    # 2.0B (4x budget) orig_global_1.00 (redline-breaking inflated novelty)
    aut_glob_20b = [0.125, 0.320, 0.494, 0.371, 0.130, 0.156]

    ax = axes[0, 1]
    b1 = ax.bar(x - w3, aut_glob_05b, w3, label="全网均匀 (50% 基准预算, Q2.5 为 100%)", color="#94A3B8")
    b2 = ax.bar(x, aut_ours_05b, w3, label="本文峰值层残差写入 (同为 50% 基准预算)", color="#2563EB")
    b3 = ax.bar(
        x + w3, aut_glob_20b, w3,
        label="原版全局 alpha = 1.0 (200% 预算, 合理性失真偏高)",
        facecolor="#FEE2E2", edgecolor="#DC2626", linewidth=1.2, linestyle="--", hatch="//",
    )
    ax.axhline(0.0, color="#334155", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=18, fontsize=8.8)
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_delta2))
    ax.set_ylim(-0.10, 0.73)
    ax.set_ylabel("AUT 双盲创造力变化 (分)")
    ax.set_title("(b) AUT 双盲创造力提升：同等 50% 基准预算下峰值层 6 款均占优")
    ax.legend(loc="upper right", fontsize=7.6)

    for bar in b1:
        v = bar.get_height()
        va = "bottom" if v >= 0 else "top"
        dy = 0.01 if v >= 0 else -0.012
        lbl = f"{v:.2f}" if v >= 0 else f"降{abs(v):.2f}"
        ax.text(bar.get_x() + bar.get_width() / 2, v + dy, lbl, ha="center", va=va, fontsize=7.1, color="#475569")
    for bar in b2:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1E40AF")
    for bar in b3:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7.1, color="#B91C1C")

    # ---------------- Panel (c) Bottom-Left: AUT Plausibility Safety Redline ----------------
    glob_plaus = [-0.179, -0.390, -1.000, -0.674, -0.590, -0.344]
    ours_plaus = [-0.186, -0.180,  0.010, -0.168,  0.000, -0.136]

    ax = axes[1, 0]
    ax.bar(x - w2/2, glob_plaus, w2, label="原版全局 alpha = 1.0 (5 款超出合理性下降阈值)", color="#EF4444")
    ax.bar(x + w2/2, ours_plaus, w2, label="本文峰值层残差写入 (6 款 100% 满足合理性约束)", color="#059669")
    ax.axhline(-0.20, color="#DC2626", linewidth=1.7, linestyle="--", label="物理合理性约束阈值 (降 0.20)")
    ax.axhline(0.0, color="#334155", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=18, fontsize=8.8)
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_delta2))
    ax.set_ylim(-1.35, 0.22)
    ax.set_ylabel("AUT 双盲合理性变化 (分)")
    ax.set_title("(c) AUT 物理合理性检验：消除全局统一缩放引发的合理性退化")
    ax.legend(loc="lower left", fontsize=7.8)

    # ---------------- Panel (d) Bottom-Right: 500-q 5-shot MMLU Knowledge ----------------
    glob_mmlu = [-0.72, -4.52, -2.24, -4.32, -2.76, -0.08]
    ours_mmlu = [-0.08,  0.40, -0.36,  0.24,  0.64,  0.52]

    ax = axes[1, 1]
    ax.bar(x - w2/2, glob_mmlu, w2, label="原版全局 alpha = 1.0 (8B 至 9B 大幅下降)", color="#EF4444")
    ax.bar(x + w2/2, ours_mmlu, w2, label="本文峰值层残差写入 (无显著退化或正向提升)", color="#059669")
    ax.axhline(0.0, color="#334155", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=18, fontsize=8.8)
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_delta))
    ax.set_ylim(-5.8, 1.35)
    ax.set_ylabel("500 题 MMLU 变化 (百分点)")
    ax.set_title("(d) 500 题 5 样本 MMLU 变化：实现创造力与学科知识协同保持")
    ax.legend(loc="lower left", fontsize=7.8)

    fig.tight_layout(pad=1.7)
    for s in ("fig_six_model_winwin_fm",):
        fig.savefig(ART_DIR / f"{s}.png", dpi=300)
        fig.savefig(WS_FIG_DIR / f"{s}.png", dpi=300)
    fig.savefig(WS_FIG_DIR / "fig_six_model_winwin.pdf")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_depth_inverted_u()
    make_fig2_submodule_ranking()
    make_fig3_causal_ablation()
    make_fig4_six_model_winwin()
    print("Generated all 4 v2 publication figures successfully!")
