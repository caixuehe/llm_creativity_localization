#!/usr/bin/env python3
"""Generate the intuitive ICML Page-2/3 Showcase Figure for FFN Key-Value Memory & Logit Lens:
Directly visualizes:
(a) Open-Ended Prompts (Qwen3 8B): Flattening the Top-1 / Top-10 Cliché Probability Spike & Lifting Long-Tail Valid Tiers
(b) Deterministic Factual MMLU (Qwen3 8B): Preserving Ground-Truth Correct Option Dominance vs 3 Distractors
(c) Layerwise Logit Lens Trajectory (L0 to L35): Where Top-10 Cliché Monopoly is Suppressed Along Depth
(d) Cross-Vendor Replication on Llama3.1 8B: Concrete Cliché ('cloud') Halving, Long-Tail Uplift & MMLU Dominance
Strictly obeys <RULE[user_global]>: zero slashes, zero dashes, zero quotes in Chinese text.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ART_DIR = Path("/Users/stan/.gemini/antigravity/brain/677e8813-96c4-468a-bb60-95d189f1ef47")
WS_FIG_DIR = Path("/Users/stan/code/py_projects/creativity/figures")
JSON_PATH = Path("/Users/stan/code/py_projects/creativity/runs/exp_b_mech_and_caa/kv_cliche_tail_projection.json")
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
    "lines.linewidth": 2.1,
})


def main():
    d = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    q = d["qwen3_8b"]
    l = d["llama31_8b"]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    schemes = [
        ("base_T1.0", "基线模型 (未修改)", "#94A3B8"),
        ("midlate_gate_up_0.5B", "改键匹配 gate 加 up (50% 预算)", "#F59E0B"),
        ("midlate_down_0.5B", "改值写入 mlp.down_proj (50% 预算)", "#2563EB"),
        ("midlate_writers_0.5B", "改两类残差写入 down 加 o_proj (50% 预算)", "#0D9488"),
    ]

    # --- Panel (a): Qwen3 8B Open-Ended Vocabulary Tiers (Spike Flattening & Long-Tail Uplift) ---
    tiers = [
        ("rank_1_cliche", "第 1 名\n首位高频常规词"),
        ("top10_rest", "第 2 至 10 名\n次高频常规词"),
        ("rank_11_to_50_midtail", "第 11 至 50 名\n中长尾候选词"),
        ("rank_51_to_200_longtail", "第 51 至 200 名\n长尾新颖词"),
        ("rank_201_plus_longtail", "第 201 名以后\n远距长尾词群"),
    ]
    xa = np.arange(len(tiers)) * 1.25
    bw = 0.24

    for s_idx, (sk, slbl, scol) in enumerate(schemes):
        bk = q[sk]["open_ended_50_clean"]["buckets_pct"]
        vals = [
            bk["rank_1_cliche"],
            bk["rank_2_to_5_cliche"] + bk["rank_6_to_10_cliche"],
            bk["rank_11_to_50_midtail"],
            bk["rank_51_to_200_longtail"],
            bk["rank_201_plus_longtail"],
        ]
        pos = xa + (s_idx - 1.5) * bw
        bars = ax_a.bar(pos, vals, bw * 0.92, color=scol, label=slbl)
        for b_item in bars:
            hv = b_item.get_height()
            ax_a.text(b_item.get_x() + b_item.get_width() / 2, hv + 0.7, f"{hv:.1f}",
                      ha="center", va="bottom", fontsize=6.6, color="#0F172A")

    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([t[1] for t in tiers], fontsize=8.2)
    ax_a.set_ylabel("词表概率质量占比 (%)")
    ax_a.set_title("(a) 开放式语境 (Qwen3 8B)：降低首位高频词垄断并成倍提升长尾候选词")
    ax_a.set_ylim(0, 73)
    ax_a.legend(loc="upper right", fontsize=7.6)

    # --- Panel (b): Qwen3 8B Deterministic MMLU 4-Choice Probability Distribution ---
    schemes_b = schemes + [("orig_global_1.00", "原论文全网 alpha=1.0 (200% 预算)", "#DC2626")]
    m_cats = [
        ("correct_option", "标准正确选项"),
        ("distractor_1", "第 1 干扰选项"),
        ("distractor_2", "第 2 干扰选项"),
        ("distractor_3", "第 3 干扰选项"),
    ]
    xb = np.arange(len(m_cats)) * 1.30
    bw_b = 0.21

    for s_idx, (sk, slbl, scol) in enumerate(schemes_b):
        mp = q[sk]["mmlu_100_factual"]["final_4choice_probs_pct"]
        vals = [mp[c[0]] for c in m_cats]
        pos = xb + (s_idx - 2.0) * bw_b
        bars = ax_b.bar(pos, vals, bw_b * 0.92, color=scol, label=slbl)
        for b_item in bars:
            hv = b_item.get_height()
            if hv >= 3.0:
                ax_b.text(b_item.get_x() + b_item.get_width() / 2, hv + 0.8, f"{hv:.1f}",
                          ha="center", va="bottom", fontsize=6.4, color="#0F172A")

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([c[1] for c in m_cats], fontsize=8.6)
    ax_b.set_ylabel("选项归一化预测概率 (%)")
    ax_b.set_title("(b) 确定性事实问答 MMLU (Qwen3 8B)：正确选项预测概率保持稳定")
    ax_b.set_ylim(0, 81)
    ax_b.legend(loc="upper right", fontsize=7.4)

    # --- Panel (c): Layerwise Logit Lens Long-Tail Creative Mass (>Rank 10) Trajectory on Qwen3 8B (L16..L35) ---
    layers_focus = np.arange(16, 36)
    ax_c.axvspan(20, 31, color="#DBEAFE", alpha=0.50, label="峰值干预窗口 (L20 至 L31)")
    ax_c.axvspan(32, 35, color="#FEE2E2", alpha=0.45, label="末 4 层语法校准区 (L32 至 L35)")

    for sk, slbl, scol, mk in [
        ("base_T1.0", "基线模型 (末层长尾词仅占 11.5%)", "#64748B", "o"),
        ("midlate_gate_up_0.5B", "改键匹配 gate 加 up (末层长尾词 14.7%)", "#F59E0B", "^"),
        ("midlate_down_0.5B", "改值写入 mlp.down_proj (末层长尾词翻倍至 21.8%)", "#2563EB", "s"),
        ("midlate_writers_0.5B", "改两类残差写入 down 加 o_proj (末层长尾词达 24.1%)", "#0D9488", "D"),
    ]:
        lt_curve = np.array(q[sk]["open_ended_50_clean"]["layer_longtail_mass_pct"])[16:36]
        ax_c.plot(layers_focus, lt_curve, color=scol, marker=mk, markersize=4.2, label=slbl)

    ax_c.set_xticks(np.arange(16, 36, 2))
    ax_c.set_xticklabels([f"L{i}" for i in range(16, 36, 2)], fontsize=8.4)
    ax_c.set_xlabel("网络层索引 (聚焦中后段 L16 至末层 L35)")
    ax_c.set_ylabel("第 11 名以后长尾候选词累计概率 (%)")
    ax_c.set_title("(c) 逐层 Logit Lens 轨迹：峰值层 down_proj 在末层释放双倍长尾词空间")
    ax_c.set_xlim(16, 35.3)
    ax_c.set_ylim(8, 106)
    ax_c.legend(loc="lower left", fontsize=7.4)

    # --- Panel (d): Cross-Vendor Llama3.1 8B (Concrete 'cloud' Cliché Halving + Deep Long-Tail + MMLU) ---
    l_conds = [
        ("base_T1.0", "基线模型", "#94A3B8"),
        ("midlate_gate_up_0.5B", "改键匹配 gate 加 up", "#F59E0B"),
        ("orig_global_1.00", "原论文全网 alpha=1.0", "#DC2626"),
        ("midlate_down_0.5B", "改值写入 mlp.down_proj", "#2563EB"),
    ]
    metrics_d = [
        "高频预测词 cloud 概率\n(越低代表常规偏好越弱)",
        "第 51 名以后远距长尾词占比\n(越高代表新颖度越强)",
        "100 题 MMLU 正确选项概率\n(越高代表事实保持越稳健)",
    ]
    xd = np.arange(len(metrics_d)) * 1.35
    bw_d = 0.25

    for s_idx, (sk, slbl, scol) in enumerate(l_conds):
        op_l = l[sk]["open_ended_50_clean"]
        bk_l = op_l["buckets_pct"]
        cloud_p = op_l["example_ocean_hammer_top10"][0]["prob_pct"]
        deep_tail = bk_l["rank_51_to_200_longtail"] + bk_l["rank_201_plus_longtail"]
        mmlu_c = l[sk]["mmlu_100_factual"]["final_4choice_probs_pct"]["correct_option"]
        vals = [cloud_p, deep_tail, mmlu_c]
        pos = xd + (s_idx - 1.5) * bw_d
        bars = ax_d.bar(pos, vals, bw_d * 0.92, color=scol, label=slbl)
        for b_item in bars:
            hv = b_item.get_height()
            ax_d.text(b_item.get_x() + b_item.get_width() / 2, hv + 0.7, f"{hv:.1f}%",
                      ha="center", va="bottom", fontsize=6.6, color="#0F172A")

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(metrics_d, fontsize=8.3)
    ax_d.set_ylabel("预测概率 (%)")
    ax_d.set_title("(d) Llama3.1 8B 跨厂商验证：峰值层 down_proj 兼顾高频词抑制与事实保持")
    ax_d.set_ylim(0, 69)
    ax_d.legend(loc="upper left", fontsize=7.6)

    fig.tight_layout(pad=1.7)
    stem = "fig_kv_memory_cliche_vs_mmlu_fm"
    fig.savefig(ART_DIR / f"{stem}.png", dpi=300)
    fig.savefig(WS_FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(WS_FIG_DIR / "fig_kv_memory_cliche_vs_mmlu.pdf")
    plt.close(fig)
    print(f"Saved {ART_DIR / (stem + '.png')}")


if __name__ == "__main__":
    main()
