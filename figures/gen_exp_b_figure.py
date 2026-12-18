#!/usr/bin/env python3
"""Generate 300-DPI 2x2 Figure for Experiment B:
(a) Qwen3 8B Layerwise Logit Lens Open-Ended KL Divergence (showing 3.1x down_proj vs gate+up shift & final-4-layer recalibration)
(b) Llama3.1 8B Layerwise Logit Lens Open-Ended KL & MMLU Factual Margin Preservation
(c) CAA Activation Steering vs Surgical Weight Steering: Cross-Sample Vocabulary Diversity vs AUT Plausibility Redline (Qwen3 8B)
(d) Out-of-Distribution AUT Plausibility Change across 7 CAA Variants vs Surgical Weight Steering (Qwen3 8B & Llama3.1 8B)
Strictly follows <RULE[user_global]>: zero slashes, zero dashes, zero quotes in Chinese text.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

ART_DIR = Path("/Users/stan/.gemini/antigravity/brain/677e8813-96c4-468a-bb60-95d189f1ef47")
WS_FIG_DIR = Path("/Users/stan/code/py_projects/creativity/figures")
RUN_DIR = Path("/Users/stan/code/py_projects/creativity/runs/exp_b_mech_and_caa")
WS_FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Hiragino Sans GB", "PingFang HK", "Heiti TC", "Arial Unicode MS"],
    "axes.unicode_minus": False,
    "font.size": 9.8,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.6,
    "legend.fontsize": 8.0,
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
    "lines.linewidth": 2.1,
})


def fmt_delta(val, _pos=None):
    if abs(val) < 1e-6:
        return "0.0"
    return f"升{val:.1f}" if val > 0 else f"降{abs(val):.1f}"


def main():
    q_sum = json.loads((RUN_DIR / "qwen3_8b/qwen3_8b_exp_b_summary.json").read_text())
    q_jdg = json.loads((RUN_DIR / "qwen3_8b/aut_judge_results.json").read_text())
    l_sum = json.loads((RUN_DIR / "llama31_8b/llama31_8b_exp_b_summary.json").read_text())
    l_jdg = json.loads((RUN_DIR / "llama31_8b/aut_judge_results.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # --- Panel (a): Qwen3 8B Layerwise Open-Ended Logit Lens KL Divergence ---
    q_ll = q_sum["logit_lens_mechanism"]
    layers_q = np.arange(36)
    ax_a.axvspan(20, 31, color="#DBEAFE", alpha=0.50, label="峰值干预窗口 (L20 至 L31)")
    ax_a.axvspan(32, 35, color="#FEE2E2", alpha=0.50, label="末 4 层输出校准禁区 (L32 至 L35)")

    ax_a.plot(layers_q, q_ll["midlate_gate_up_0.5B"]["open_ended_40"]["layer_kl_from_base"],
              color="#64748B", linestyle="--", marker="o", markersize=3.5,
              label="峰值层 gate_proj 加 up_proj (50% 基准预算)")
    ax_a.plot(layers_q, q_ll["midlate_down_0.5B"]["open_ended_40"]["layer_kl_from_base"],
              color="#2563EB", marker="s", markersize=3.8,
              label="峰值层 mlp.down_proj (50% 基准预算)")
    ax_a.plot(layers_q, q_ll["midlate_writers_0.5B"]["open_ended_40"]["layer_kl_from_base"],
              color="#0D9488", marker="^", markersize=3.8,
              label="峰值层 down_proj 加 o_proj (50% 基准预算)")
    ax_a.plot(layers_q, q_ll["orig_global_1.00"]["open_ended_40"]["layer_kl_from_base"],
              color="#DC2626", linestyle="-.", marker="x", markersize=4.0,
              label="原论文全网 alpha = 1.0 (200% 预算)")

    ax_a.set_title("(a) Qwen3 8B 逐层 Logit Lens 开放式分布偏移 (KL 散度)")
    ax_a.set_xlabel("网络层索引 (L0 至 L35)")
    ax_a.set_ylabel("相对基线分布的 KL 散度 (nats)")
    ax_a.set_xlim(0, 35)
    ax_a.legend(loc="upper left", fontsize=7.6)

    # --- Panel (b): Llama3.1 8B Layerwise Open-Ended KL + Final-Layer MMLU Margin Inset/Comparison ---
    l_ll = l_sum["logit_lens_mechanism"]
    layers_l = np.arange(32)
    ax_b.axvspan(18, 27, color="#DBEAFE", alpha=0.50, label="峰值干预窗口 (L18 至 L27)")
    ax_b.axvspan(28, 31, color="#FEE2E2", alpha=0.50, label="末 4 层输出校准区 (L28 至 L31)")

    ax_b.plot(layers_l, l_ll["midlate_gate_up_0.5B"]["open_ended_40"]["layer_kl_from_base"],
              color="#64748B", linestyle="--", marker="o", markersize=3.5,
              label="峰值层 gate_proj 加 up_proj (MMLU 裕度 1.40)")
    ax_b.plot(layers_l, l_ll["midlate_down_0.5B"]["open_ended_40"]["layer_kl_from_base"],
              color="#2563EB", marker="s", markersize=3.8,
              label="峰值层 mlp.down_proj (MMLU 裕度升至 1.53)")
    ax_b.plot(layers_l, l_ll["midlate_writers_0.5B"]["open_ended_40"]["layer_kl_from_base"],
              color="#0D9488", marker="^", markersize=3.8,
              label="峰值层 down_proj 加 o_proj (MMLU 裕度 1.47)")
    ax_b.plot(layers_l, l_ll["orig_global_1.00"]["open_ended_40"]["layer_kl_from_base"],
              color="#DC2626", linestyle="-.", marker="x", markersize=4.0,
              label="原论文全网 alpha = 1.0 (MMLU 裕度跌至 1.22)")

    ax_b.set_title("(b) Llama3.1 8B 逐层 Logit Lens 分布偏移与事实裕度保持")
    ax_b.set_xlabel("网络层索引 (L0 至 L31)")
    ax_b.set_ylabel("相对基线分布的 KL 散度 (nats)")
    ax_b.set_xlim(0, 31)
    ax_b.set_ylim(-0.01, 0.34)
    ax_b.legend(loc="upper left", fontsize=7.5)

    # --- Panel (c): Qwen3 8B Cross-Sample Mode Collapse (Top-10 Cliché Share %) vs MMLU Delta ---
    qb = q_sum["caa_vs_weight_benchmark"]
    c_keys = [
        ("base_T1.0", "基线 T = 1.0", "#94A3B8"),
        ("caa_prompt_last30_g1.0", "提示 CAA 末 30% 层 (g = 1.0)", "#F59E0B"),
        ("caa_behav_last30_g0.5", "行为 CAA 末 30% 层 (g = 0.5)", "#FB923C"),
        ("caa_behav_last30_g1.0", "行为 CAA 末 30% 层 (g = 1.0)", "#EA580C"),
        ("weight_orig_global_1.00", "原论文全网权重 (200% 预算)", "#DC2626"),
        ("weight_midlate_writers_0.5B", "峰值层两类写入权重 (50% 基准预算)", "#0D9488"),
        ("weight_midlate_down_0.5B", "峰值层 mlp.down_proj (50% 基准预算)", "#2563EB"),
    ]
    y_pos = np.arange(len(c_keys))
    top10_vals = [qb[k]["dat"]["top10_word_share_pct"] for k, _, _ in c_keys]
    colors_c = [col for _, _, col in c_keys]
    bars = ax_c.barh(y_pos, top10_vals, color=colors_c, height=0.62, edgecolor="#1E293B", linewidth=0.5)
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels([lbl for _, lbl, _ in c_keys], fontsize=8.6)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("DAT 跨样本前 10 高频词占比 (%, 越低代表抗模式坍缩越强)")
    ax_c.set_title("(c) Qwen3 8B 跨样本词汇坍缩率与 MMLU 变化对比")
    ax_c.set_xlim(0, 76)
    for bar, (k, _, _) in zip(bars, c_keys):
        w = bar.get_width()
        dm = qb[k]["mmlu"]["delta_vs_base_pp"]
        dm_txt = "0.00%" if abs(dm) < 1e-6 else (f"MMLU 升{dm:.2f}%" if dm > 0 else f"MMLU 降{abs(dm):.2f}%")
        ax_c.text(w + 0.8, bar.get_y() + bar.get_height() / 2, f"{w:.1f}% ({dm_txt})",
                  va="center", ha="left", fontsize=7.9, color="#0F172A")

    # --- Panel (d): Out-of-Distribution AUT Plausibility Change (Qwen3 8B & Llama3.1 8B) ---
    d_conds = [
        ("weight_midlate_down_0.5B", "本文峰值层\ndown_proj"),
        ("weight_orig_global_1.00", "原论文全网\nalpha=1.0"),
        ("caa_prompt_last30_g0.5", "提示 CAA\ng=0.5"),
        ("caa_prompt_last30_g1.0", "提示 CAA\ng=1.0"),
        ("caa_behav_last30_g0.5", "行为 CAA\ng=0.5"),
        ("caa_behav_last30_g1.0", "行为 CAA\ng=1.0"),
        ("caa_behav_peak_g1.0", "行为 CAA\n峰值 g=1.0"),
    ]
    x_d = np.arange(len(d_conds)) * 1.15
    width = 0.38
    q_dp = [q_jdg["conditions"][k]["delta_plausibility"] for k, _ in d_conds]
    l_dp = [l_jdg["conditions"][k]["delta_plausibility"] for k, _ in d_conds]

    b1 = ax_d.bar(x_d - width / 2, q_dp, width, color="#2563EB", label="Qwen3 8B")
    b2 = ax_d.bar(x_d + width / 2, l_dp, width, color="#EA580C", label="Llama3.1 8B")
    ax_d.axhline(0.0, color="#334155", linewidth=0.9)
    ax_d.axhline(-0.20, color="#DC2626", linestyle="--", linewidth=1.5, label="物理合理性最大允许下降阈值 (降0.2)")
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([lbl for _, lbl in d_conds], fontsize=8.0)
    ax_d.yaxis.set_major_formatter(FuncFormatter(fmt_delta))
    ax_d.set_ylabel("AUT 双盲合理性变化 (分)")
    ax_d.set_title("(d) 分布外 AUT 跨任务迁移：CAA 合理性退化而峰值层 down_proj 保持稳健")
    ax_d.set_ylim(-3.18, 0.48)
    ax_d.legend(loc="lower left", fontsize=7.9)

    for is_second, bars_grp in enumerate((b1, b2)):
        for bar in bars_grp:
            h = bar.get_height()
            txt = f"升{h:.2f}" if h >= 0 else f"降{abs(h):.2f}"
            if h >= 0:
                y_t = h + (0.19 if is_second == 0 else 0.07)
            else:
                y_t = h - 0.15
            ax_d.text(bar.get_x() + bar.get_width() / 2, y_t, txt,
                      ha="center", va="center", fontsize=6.8, color="#0F172A")

    fig.tight_layout(pad=1.7)
    stem = "fig_exp_b_mechanism_and_caa_fm"
    fig.savefig(ART_DIR / f"{stem}.png", dpi=300)
    fig.savefig(WS_FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(WS_FIG_DIR / "fig_exp_b_mechanism_and_caa.pdf")
    plt.close(fig)
    print(f"Saved {ART_DIR / (stem + '.png')}")


if __name__ == "__main__":
    main()
