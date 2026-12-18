#!/usr/bin/env python3
"""Generate a clean 300-DPI 4-Row Side-by-Side Visual Schematic Diagram:
Left Column: Original Paper CreativityNeuro
Right Column: Our Method ADRW
Strictly obeys <RULE[user_global]>: zero slashes, zero dashes, zero quotes, zero brackets/parentheses.
"""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ART_DIR = Path("/Users/stan/.gemini/antigravity/brain/677e8813-96c4-468a-bb60-95d189f1ef47")
WS_FIG_DIR = Path("/Users/stan/code/py_projects/creativity/figures")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Hiragino Sans GB", "PingFang HK", "Heiti TC", "Arial Unicode MS"],
    "axes.unicode_minus": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def draw_box(ax, x, y, w, h, text, bg="#F8FAFC", edge="#CBD5E1", tc="#0F172A", fs=8.8, bold=False):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
                         facecolor=bg, edgecolor=edge, linewidth=1.2)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc,
            fontsize=fs, fontweight=("bold" if bold else "normal"))


def main():
    fig = plt.figure(figsize=(13.2, 10.6))
    gs = fig.add_gridspec(4, 2, hspace=0.36, wspace=0.16)

    # Row 1: Step 1 (Prompt Sets & Submodules)
    ax1_l = fig.add_subplot(gs[0, 0])
    ax1_r = fig.add_subplot(gs[0, 1])
    for ax in (ax1_l, ax1_r):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    ax1_l.set_title("原论文第 1 步：单组题试错，全网 7 类模块全改", fontsize=10.5, fontweight="bold", color="#B91C1C")
    for i in range(6):
        on = (i == 2)
        draw_box(ax1_l, 0.03 + i * 0.16, 0.68, 0.13, 0.22, f"题组{i+1}",
                 bg=("#DC2626" if on else "#F1F5F9"), edge=("#DC2626" if on else "#CBD5E1"),
                 tc=("#FFFFFF" if on else "#94A3B8"), fs=8.2, bold=on)
    ax1_l.text(0.5, 0.50, "↓ 只能挑 1 组，需跑 6 次下游评测才知哪组好 ↓", ha="center", va="center", fontsize=8.5, color="#475569")
    mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate", "up", "down"]
    for i, m in enumerate(mods):
        draw_box(ax1_l, 0.02 + i * 0.138, 0.10, 0.122, 0.24, m, bg="#FEE2E2", edge="#DC2626", tc="#991B1B", fs=8.0, bold=True)

    ax1_r.set_title("我们第 1 步：6 组题一次读入，只改 2 类写入模块", fontsize=10.5, fontweight="bold", color="#1D4ED8")
    for i in range(6):
        draw_box(ax1_r, 0.03 + i * 0.16, 0.68, 0.13, 0.22, f"题组{i+1}",
                 bg="#2563EB", edge="#2563EB", tc="#FFFFFF", fs=8.2, bold=True)
    ax1_r.text(0.5, 0.50, "↓ 6 组一次全读入聚合，无需下游试错；跳过 5 类读题模块 ↓", ha="center", va="center", fontsize=8.5, color="#1E40AF")
    for i, m in enumerate(mods):
        on = m in ("o_proj", "down")
        draw_box(ax1_r, 0.02 + i * 0.138, 0.10, 0.122, 0.24, m,
                 bg=("#D1FAE5" if on else "#F8FAFC"), edge=("#059669" if on else "#CBD5E1"),
                 tc=("#065F46" if on else "#94A3B8"), fs=8.0, bold=on)

    # Row 2: Step 2 (Inside-Matrix Neuron Selection & 6-Set Coordination)
    ax2_l = fig.add_subplot(gs[1, 0])
    ax2_r = fig.add_subplot(gs[1, 1])
    for ax in (ax2_l, ax2_r):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    ax2_l.set_title("原论文第 2 步：单组挑前 10% 相减，入选权重全标为 1", fontsize=10.5, fontweight="bold", color="#B91C1C")
    grid_v = [[0, 1, 0, 5], [1, 0, 6, 0], [0, 4, 0, 1]]
    for r in range(3):
        for c in range(4):
            v = grid_v[r][c]
            on = (v >= 1)
            draw_box(ax2_l, 0.04 + c * 0.12, 0.62 - r * 0.26, 0.10, 0.20,
                     ("1.0" if on else "0"),
                     bg=("#DC2626" if on else "#F8FAFC"), edge=("#DC2626" if on else "#CBD5E1"),
                     tc=("#FFFFFF" if on else "#94A3B8"), fs=8.2, bold=on)
    draw_box(ax2_l, 0.55, 0.12, 0.42, 0.72,
             "单组 10 道题偶然采样波动大\n\n仅单组偶然命中的边缘权重\n与多组共认的核心权重无区分\n一律赋予固定二值掩码 1.0",
             bg="#FEF2F2", edge="#FCA5A5", tc="#7F1D1D", fs=8.3)

    ax2_r.set_title("我们第 2 步：多组自然语篇题平均算层分离率，投票排唯一总榜", fontsize=10.5, fontweight="bold", color="#1D4ED8")
    grid_v2 = [[0, 1, 0, 4], [1, 0, 5, 0], [0, 4, 0, 1]]
    for r in range(3):
        for c in range(4):
            v = grid_v2[r][c]
            if v >= 5:
                bg, ed, tc, lb = "#1D4ED8", "#1D4ED8", "#FFFFFF", f"{v}票"
            elif v >= 4:
                bg, ed, tc, lb = "#60A5FA", "#3B82F6", "#FFFFFF", f"{v}票"
            elif v == 1:
                bg, ed, tc, lb = "#F8FAFC", "#CBD5E1", "#94A3B8", "1票汰"
            else:
                bg, ed, tc, lb = "#F8FAFC", "#CBD5E1", "#94A3B8", "0"
            draw_box(ax2_r, 0.04 + c * 0.12, 0.62 - r * 0.26, 0.10, 0.20, lb,
                     bg=bg, edge=ed, tc=tc, fs=7.8, bold=(v >= 4))
    draw_box(ax2_r, 0.55, 0.12, 0.42, 0.72,
             "跨层协调：5 组自然语篇题求均值\n剔除单字逗号题干扰算层分离率\n\n层内协调：得票数乘发散增益排榜\n按天然密度截取并赋予 1.05 至 0.75",
             bg="#EFF6FF", edge="#93C5FD", tc="#1E3A8A", fs=8.3)

    # Row 3: Step 3 (Cross-Layer Allocation)
    ax3_l = fig.add_subplot(gs[2, 0])
    ax3_r = fig.add_subplot(gs[2, 1])
    layers_x = np.arange(9)
    lbls_x = ["L0", "L4", "L8", "L12", "L16", "L19", "L22", "L23", "末4层"]

    cn_bars = [1.0] * 9
    our_bars = [0.0, 0.0, 0.0, 0.35, 1.08, 1.48, 1.65, 0.76, 0.0]

    ax3_l.bar(layers_x, cn_bars, width=0.58, color="#DC2626", alpha=0.88)
    for i, v in enumerate(cn_bars):
        ax3_l.text(i, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, color="#991B1B")
    ax3_l.set_title("原论文第 3 步：第 0 层到最末层全给同一个固定倍数 1.0", fontsize=10.5, fontweight="bold", color="#B91C1C")
    ax3_l.set_xticks(layers_x)
    ax3_l.set_xticklabels(lbls_x, fontsize=8.3)
    ax3_l.set_ylim(0, 1.95)
    ax3_l.set_ylabel("层放大倍数", fontsize=8.8)
    ax3_l.spines["top"].set_visible(False)
    ax3_l.spines["right"].set_visible(False)

    ax3_r.bar(layers_x, our_bars, width=0.58, color="#2563EB", alpha=0.90)
    for i, v in enumerate(our_bars):
        ax3_r.text(i, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, color="#1E3A8A")
    ax3_r.set_title("我们第 3 步：扣底噪与首尾清零后，按各层分离率自由分倍数", fontsize=10.5, fontweight="bold", color="#1D4ED8")
    ax3_r.set_xticks(layers_x)
    ax3_r.set_xticklabels(lbls_x, fontsize=8.3)
    ax3_r.set_ylim(0, 1.95)
    ax3_r.set_ylabel("层放大倍数", fontsize=8.8)
    ax3_r.spines["top"].set_visible(False)
    ax3_r.spines["right"].set_visible(False)

    # Row 4: Step 4 (Inference Time Dynamic Gating)
    ax4_l = fig.add_subplot(gs[3, 0])
    ax4_r = fig.add_subplot(gs[3, 1])
    for ax in (ax4_l, ax4_r):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    ax4_l.set_title("原论文第 4 步：参数静态固定改写，解答推理题亦无条件触发", fontsize=10.5, fontweight="bold", color="#B91C1C")
    draw_box(ax4_l, 0.03, 0.52, 0.44, 0.36, "输入创意评测题 AUT\n全网包括末 4 层均放大 → 合理性下降",
             bg="#FEF2F2", edge="#DC2626", tc="#991B1B", fs=8.3, bold=True)
    draw_box(ax4_l, 0.53, 0.52, 0.44, 0.36, "输入数学评测题 GSM8K\n仍维持全幅度放大 → 准确率显著退化",
             bg="#FEF2F2", edge="#DC2626", tc="#991B1B", fs=8.3, bold=True)
    draw_box(ax4_l, 0.03, 0.08, 0.94, 0.32, "结论：缺乏输入语境判别机制，发散增益以牺牲多句物理合理性与链式推理准确率为代价",
             bg="#F8FAFC", edge="#CBD5E1", tc="#334155", fs=8.3)

    ax4_r.set_title("我们第 4 步：无监督判别输入语境门控 g，按需缩放预存增量", fontsize=10.5, fontweight="bold", color="#1D4ED8")
    draw_box(ax4_r, 0.03, 0.52, 0.44, 0.36, "输入创意评测题 AUT\n判别门控 g 接近 1.0 → 关键层增量开启",
             bg="#ECFDF5", edge="#059669", tc="#065F46", fs=8.3, bold=True)
    draw_box(ax4_r, 0.53, 0.52, 0.44, 0.36, "输入数学评测题 GSM8K\n判别门控 g 接近 0.0 → 增量自动静默",
             bg="#F5F3FF", edge="#7C3AED", tc="#5B21B6", fs=8.3, bold=True)
    draw_box(ax4_r, 0.03, 0.08, 0.94, 0.32, "结论：创意语境激活关键层残差写入且末 4 层保持句法校准；知识与推理语境自动保持基线精度",
             bg="#EFF6FF", edge="#93C5FD", tc="#1E3A8A", fs=8.3)

    out_ws = WS_FIG_DIR / "fig_cn_vs_adrw_method_compare_fm.png"
    out_art = ART_DIR / "fig_cn_vs_adrw_method_compare_fm.png"
    fig.savefig(out_ws)
    fig.savefig(out_art)
    plt.close(fig)
    print(f"Saved {out_ws} and {out_art}")


if __name__ == "__main__":
    main()
