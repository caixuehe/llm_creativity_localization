#!/usr/bin/env python3
"""Generate 300-DPI 2x2 Figure for Experiment C (Open-Ended Long-Form Mode Collapse & GSM8K-300 CoT):
(a) 300-Problem Generative GSM8K Chain-of-Thought Math Accuracy Delta (Qwen3 8B & Llama3.1 8B)
(b) Qwen3 8B Open-Ended Task Task & Creative Story Blind-Judge Creativity vs Plausibility
(c) Qwen3-Embedding-8B Dense Paragraph Semantic Homogeneity (Mode Collapse Reduction on Coherent Outputs)
(d) Llama3.1 8B Open-Ended Task Task & Story Plausibility Preservation (CAA Total Collapse vs Weight Steering)
Strictly follows <RULE[user_global]>: zero slashes, zero dashes, zero quotes in Chinese text.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

ART_DIR = Path("/Users/stan/.gemini/antigravity/brain/677e8813-96c4-468a-bb60-95d189f1ef47")
WS_FIG_DIR = Path("/Users/stan/code/py_projects/creativity/figures")
EXP_C_JSON = Path("/Users/stan/code/py_projects/creativity/runs/exp_c_openended_gsm8k/exp_c_summary.json")
WS_FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Hiragino Sans GB", "PingFang HK", "Heiti TC", "Arial Unicode MS"],
    "axes.unicode_minus": False,
    "font.size": 9.6,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.4,
    "legend.fontsize": 7.8,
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
})


def fmt_delta(val, _pos=None):
    if abs(val) < 1e-6:
        return "0.0"
    return f"升{val:.1f}" if val > 0 else f"降{abs(val):.1f}"


def main():
    data = json.loads(EXP_C_JSON.read_text(encoding="utf-8"))
    qc = data["qwen3_8b"]["conditions"]
    lc = data["llama31_8b"]["conditions"]

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.4))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # --- Panel (a): GSM8K-300 Chain-of-Thought Generative Math Accuracy Delta (pp) ---
    conds_a = [
        ("caa_behav_last30_g0.5", "行为 CAA\ng=0.5"),
        ("caa_behav_last30_g1.0", "行为 CAA\ng=1.0"),
        ("orig_global_1.00", "原论文全网\nalpha=1.0"),
        ("midlate_writers_0.5B", "本文峰值层\n双残差写入"),
        ("midlate_down_0.5B", "本文峰值层\ndown_proj"),
    ]
    xa = np.arange(len(conds_a)) * 1.18
    w = 0.38
    q_gsm = [qc[k]["gsm8k_300_cot"]["delta_vs_base_pp"] for k, _ in conds_a]
    l_gsm = [lc[k]["gsm8k_300_cot"]["delta_vs_base_pp"] for k, _ in conds_a]

    ba1 = ax_a.bar(xa - w / 2, q_gsm, w, color="#2563EB", label="Qwen3 8B (基线 93.00%)")
    ba2 = ax_a.bar(xa + w / 2, l_gsm, w, color="#EA580C", label="Llama3.1 8B (基线 88.33%)")
    ax_a.axhline(0.0, color="#334155", linewidth=0.9)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([lbl for _, lbl in conds_a], fontsize=8.2)
    ax_a.yaxis.set_major_formatter(FuncFormatter(fmt_delta))
    ax_a.set_ylabel("300 题 GSM8K 准确率变化 (百分点)")
    ax_a.set_title("(a) 多步生成式数学推理 GSM8K：峰值层写入无退化而 CAA 与全局显著下降")
    ax_a.set_ylim(-8.3, 1.9)
    ax_a.legend(loc="lower right", fontsize=8.0)

    for idx_i in range(len(conds_a)):
        for offset, val, col in [(-w / 2, q_gsm[idx_i], "#1D4ED8"), (w / 2, l_gsm[idx_i], "#C2410C")]:
            txt = "0.00" if abs(val) < 1e-6 else (f"升{val:.2f}" if val > 0 else f"降{abs(val):.2f}")
            y_t = val + 0.24 if val >= 0 else val - 0.35
            ax_a.text(xa[idx_i] + offset, y_t, txt, ha="center", va="center", fontsize=7.2, color=col)

    # --- Panel (b): Qwen3 8B Open-Ended Task Task & Micro-Story Blind-Judge Creativity (1-5) ---
    conds_b = [
        ("base_T1.0", "基线\nT=1.0"),
        ("caa_behav_last30_g0.5", "行为 CAA\ng=0.5"),
        ("caa_behav_last30_g1.0", "行为 CAA\ng=1.0 (超阈值)"),
        ("orig_global_1.00", "原版全网\nalpha=1.0"),
        ("midlate_writers_0.5B", "峰值层两类写入\n(50% 预算)"),
        ("midlate_down_0.5B", "峰值层 down_proj\n(50% 预算)"),
    ]
    xb = np.arange(len(conds_b)) * 1.18
    tt_c_q = [qc[k]["blind_judge_gemma4_12b"]["tt_creativity_1to5"] for k, _ in conds_b]
    st_c_q = [qc[k]["blind_judge_gemma4_12b"]["story_creativity_1to5"] for k, _ in conds_b]

    ax_b.bar(xb - w / 2, tt_c_q, w, color="#0D9488", label="Task Task 挑战设计双盲创造力")
    ax_b.bar(xb + w / 2, st_c_q, w, color="#7C3AED", label="15 主题短篇创意故事双盲创造力")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in conds_b], fontsize=7.9)
    ax_b.set_ylabel("Gemma4 12B 双盲创造力评分 (1 至 5 分)")
    ax_b.set_title("(b) Qwen3 8B 开放式长文本生成：短篇故事创造力最高且保持满分合理性")
    ax_b.set_ylim(3.0, 5.15)
    ax_b.legend(loc="upper left", fontsize=7.8)

    for idx_i in range(len(conds_b)):
        ax_b.text(xb[idx_i] - w / 2, tt_c_q[idx_i] + 0.05, f"{tt_c_q[idx_i]:.2f}", ha="center", va="bottom", fontsize=7.0, color="#0F766E")
        ax_b.text(xb[idx_i] + w / 2, st_c_q[idx_i] + 0.05, f"{st_c_q[idx_i]:.2f}", ha="center", va="bottom", fontsize=7.0, color="#6D28D9")

    # --- Panel (c): Qwen3-Embedding-8B Dense Paragraph Semantic Homogeneity (Lower = Less Mode Collapse) ---
    # Compare coherent weight conditions on Qwen3 8B TT homogeneity & Llama3.1 8B within-prompt Story homogeneity
    coh_items = [
        ("base_T1.0", "基线 T = 1.0", "#94A3B8"),
        ("orig_global_1.00", "原论文全网 alpha = 1.0 (200% 预算)", "#DC2626"),
        ("midlate_writers_0.5B", "本文峰值层两类残差写入 (50% 基准预算)", "#0D9488"),
        ("midlate_down_0.5B", "本文峰值层 mlp.down_proj (50% 基准预算)", "#2563EB"),
    ]
    xc = np.arange(2) * 1.4
    bw_c = 0.24
    for j_idx, (ck, clbl, ccol) in enumerate(coh_items):
        vals = [
            qc[ck]["mode_collapse_and_diversity"]["tt_pairwise_homogeneity_cos"],
            lc[ck]["mode_collapse_and_diversity"]["story_within_prompt_homogeneity_cos"],
        ]
        pos = xc + (j_idx - 1.5) * bw_c
        bars_c = ax_c.bar(pos, vals, bw_c * 0.92, color=ccol, label=clbl)
        for b_item in bars_c:
            hv = b_item.get_height()
            ax_c.text(b_item.get_x() + b_item.get_width() / 2, hv + 0.005, f"{hv:.3f}",
                      ha="center", va="bottom", fontsize=7.0, color="#0F172A")

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(["Qwen3 8B\nTask Task 跨样本同质性", "Llama3.1 8B\n短篇故事同主题内同质性"], fontsize=8.8)
    ax_c.set_ylabel("Qwen3 Embedding 8B 句向量余弦相似度 (越低越多样)")
    ax_c.set_title("(c) 开放式段落抗模式坍缩：峰值层 down_proj 句向量同质性最低")
    ax_c.set_ylim(0.52, 0.76)
    ax_c.legend(loc="upper left", fontsize=7.6)

    # --- Panel (d): Open-Ended Paragraph Plausibility (1-5) on Qwen3 8B & Llama3.1 8B ---
    xd = np.arange(len(conds_b)) * 1.18
    q_mean_p = [
        0.5 * (qc[k]["blind_judge_gemma4_12b"]["tt_plausibility_1to5"] + qc[k]["blind_judge_gemma4_12b"]["story_plausibility_1to5"])
        for k, _ in conds_b
    ]
    l_mean_p = [
        0.5 * (lc[k]["blind_judge_gemma4_12b"]["tt_plausibility_1to5"] + lc[k]["blind_judge_gemma4_12b"]["story_plausibility_1to5"])
        for k, _ in conds_b
    ]
    ax_d.bar(xd - w / 2, q_mean_p, w, color="#2563EB", label="Qwen3 8B (两项长文本平均合理性)")
    ax_d.bar(xd + w / 2, l_mean_p, w, color="#EA580C", label="Llama3.1 8B (两项长文本平均合理性)")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([lbl.replace(" (超阈值)", "") for _, lbl in conds_b], fontsize=7.9)
    ax_d.set_ylabel("双盲连贯与合理性均值 (1 至 5 分)")
    ax_d.set_title("(d) 开放式长文本连贯合理性：CAA 在 Llama3.1 严重退化而峰值层写入保持高分")
    ax_d.set_ylim(0.5, 5.88)
    ax_d.legend(loc="upper right", fontsize=7.8)

    for idx_i in range(len(conds_b)):
        ax_d.text(xd[idx_i] - w / 2, q_mean_p[idx_i] + 0.07, f"{q_mean_p[idx_i]:.2f}", ha="center", va="bottom", fontsize=7.0, color="#1D4ED8")
        ax_d.text(xd[idx_i] + w / 2, l_mean_p[idx_i] + 0.07, f"{l_mean_p[idx_i]:.2f}", ha="center", va="bottom", fontsize=7.0, color="#C2410C")

    fig.tight_layout(pad=1.7)
    stem = "fig_exp_c_openended_gsm8k_fm"
    fig.savefig(ART_DIR / f"{stem}.png", dpi=300)
    fig.savefig(WS_FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(WS_FIG_DIR / "fig_exp_c_openended_gsm8k.pdf")
    plt.close(fig)
    print(f"Saved {ART_DIR / (stem + '.png')}")


if __name__ == "__main__":
    main()
