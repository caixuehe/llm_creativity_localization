#!/usr/bin/env python3
"""Generate 300-DPI 2x2 Figure for Experiment A (Scale-Up to 27B & 3rd-Vendor 26B 128-Expert MoE):
(a) Scale & Vendor Extrapolation of Depth Inverted-U + Final-4-Layer Cliff Drop: Qwen3.8 27B (64L) & Gemma-4 26B MoE (30L)
(b) Submodule Separation Ranking in 27B Hybrid (12 types) & 26B 128-Expert MoE (11 types: experts.down_proj 35.01% vs router.proj 5.31%)
(c) Qwen3.8 27B Causal Ablation: Peak Residual Writers vs Peak gate+up, Final-4 Calibration Zone, and Global Uniform
(d) Gemma-4 26B MoE Causal Ablation: Shared-Only (+0.10) vs Routed-Expert Writers (+3.04) & Active-Expert-Scaled Win-Win vs Global (-20% MMLU)
Strictly obeys <RULE[user_global]>: zero slashes, zero dashes, zero quotes in Chinese text.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

ART_DIR = Path("/Users/stan/.gemini/antigravity/brain/677e8813-96c4-468a-bb60-95d189f1ef47")
WS_FIG_DIR = Path("/Users/stan/code/py_projects/creativity/figures")
RUN_ROOT = Path("/Users/stan/code/py_projects/creativity/runs")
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


def fmt_delta(val, _pos=None):
    if abs(val) < 1e-6:
        return "0"
    return f"升{val:.1f}" if val > 0 else f"降{abs(val):.1f}"


def main():
    q27 = json.loads((RUN_ROOT / "exp_a_qwen38_27b/qwen38_27b_summary.json").read_text())
    q27_j = json.loads((RUN_ROOT / "exp_a_qwen38_27b/aut_judge_results.json").read_text())
    g26 = json.loads((RUN_ROOT / "exp_a_gemma4_26b_moe/gemma4_26b_moe_summary.json").read_text())
    g26_j = json.loads((RUN_ROOT / "exp_a_gemma4_26b_moe/aut_judge_results.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.4))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # --- Panel (a): Relative Depth Curves on Qwen3.8 27B (16 groups g0..g15) & Gemma-4 26B MoE (6 zones) ---
    ga_27 = q27["geometry_audit"]["group_audit_g0_to_g15"]
    g_keys_27 = list(ga_27.keys())
    x_27 = np.linspace(3.125, 96.875, 16)
    y_27 = [ga_27[k]["mean6_separation_pct"] for k in g_keys_27]

    za_26 = g26["geometry_audit"]["zone_audit"]
    x_26 = [8.3, 25.0, 45.0, 65.0, 80.0, 93.3]
    y_26_dense = [za_26[k]["dense_mean6_separation_pct"] for k in za_26]

    ax_a.axvspan(56.25, 87.5, color="#DCFCE7", alpha=0.55, label="零调参峰值窗口 (56% 至 88% 深度)")
    ax_a.axvspan(87.5, 100.0, color="#FEE2E2", alpha=0.45, label="末 4 层输出校准区")
    ax_a.plot(x_27, y_27, marker="o", color="#2563EB", markersize=5.0,
              label="Qwen3.8 27B (64 层: g0 至 g15)")
    ax_a.plot(x_26, y_26_dense, marker="s", color="#059669", markersize=5.5,
              label="Gemma4 26B MoE 共享主干 (30 层: L0 至 L29)")
    ax_a.scatter([x_27[-1], x_26[-1]], [y_27[-1], y_26_dense[-1]], color="#DC2626", s=65, zorder=5,
                 label="末 4 层显著回落点 (L60 至 L63 与 L26 至 L29)")
    ax_a.set_title("(a) 27B 稠密混合架构与谷歌 26B MoE 的深度分布及末 4 层回落")
    ax_a.set_xlabel("相对网络深度 (%)")
    ax_a.set_ylabel("6 套提示词平均发散分离率 (%)")
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(5.0, 19.3)
    ax_a.legend(loc="upper left", fontsize=7.6)

    # --- Panel (b): Gemma-4 26B MoE 11-Submodule Separation Ranking (Routed Experts vs Shared vs Router) ---
    sm_26 = g26["geometry_audit"]["submod_mean6_separation_pct"]
    ordered_sm = [
        ("experts.down_proj", "1. experts.down_proj (路由专家写入)", "#1D4ED8"),
        ("experts.up_proj", "2. experts.up_proj (路由专家上投影)", "#93C5FD"),
        ("experts.gate_proj", "3. experts.gate_proj (路由专家门控)", "#BFDBFE"),
        ("self_attn.o_proj", "4. self_attn.o_proj (共享注意力写入)", "#0D9488"),
        ("mlp.down_proj", "5. mlp.down_proj (共享 MLP 写入)", "#14B8A6"),
        ("self_attn.v_proj", "6. self_attn.v_proj (注意力值)", "#CBD5E1"),
        ("mlp.up_proj", "7. mlp.up_proj (共享上投影)", "#CBD5E1"),
        ("mlp.gate_proj", "8. mlp.gate_proj (共享门控)", "#CBD5E1"),
        ("self_attn.q_proj", "9. self_attn.q_proj (注意力查询)", "#E2E8F0"),
        ("self_attn.k_proj", "10. self_attn.k_proj (注意力键)", "#E2E8F0"),
        ("router.proj", "11. router.proj (128 专家路由器)", "#F87171"),
    ]
    yb = np.arange(len(ordered_sm))
    vals_b = [sm_26[k] for k, _, _ in ordered_sm]
    cols_b = [c for _, _, c in ordered_sm]
    bars_b = ax_b.barh(yb, vals_b, color=cols_b, height=0.66, edgecolor="#1E293B", linewidth=0.45)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([lbl for _, lbl, _ in ordered_sm], fontsize=8.0)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 41.5)
    ax_b.set_xlabel("6 套提示词平均发散分离率 (%)")
    ax_b.set_title("(b) 谷歌 Gemma4 26B MoE 全部 11 类模块分离度排序")
    for bar in bars_b:
        w = bar.get_width()
        ax_b.text(w + 0.5, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%",
                  va="center", ha="left", fontsize=7.6, color="#0F172A")

    # --- Panel (c): Qwen3.8 27B Causal Benchmark (DAT Gain, AUT Judge Creativity Gain, MMLU Delta) ---
    b27 = q27["benchmark"]
    c27_items = [
        ("orig_global_0.25", "全网均匀\n(50% 预算)"),
        ("orig_global_1.00", "原版全网\n(200% 超出阈值)"),
        ("last4_all_0.5B", "仅末 4 层\n(L60 至 L63)"),
        ("midlate_gate_up_0.5B", "峰值层读取\ngate 加 up"),
        ("midlate_writers_0.25B", "峰值层三类写入\n(25% 预算)"),
        ("midlate_down_0.25B", "峰值层 down_proj\n(25% 满足约束)"),
    ]
    xc = np.arange(len(c27_items)) * 1.18
    w_c = 0.34
    dat_d_27 = [b27[k]["paired_dat_vs_base"]["delta"] for k, _ in c27_items]
    mmlu_d_27 = [b27[k]["mmlu"]["delta_vs_base_pp"] for k, _ in c27_items]

    bc1 = ax_c.bar(xc - w_c / 2, dat_d_27, w_c, color="#2563EB", label="配对 DAT 提升 (分)")
    bc2 = ax_c.bar(xc + w_c / 2, mmlu_d_27, w_c, color="#F59E0B", label="500 题 MMLU 变化 (百分点)")
    ax_c.axhline(0.0, color="#334155", linewidth=0.9)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in c27_items], fontsize=7.8)
    ax_c.yaxis.set_major_formatter(FuncFormatter(fmt_delta))
    ax_c.set_ylabel("相对基线变化量")
    ax_c.set_title("(c) Qwen3.8 27B 因果消融：峰值层残差写入兼顾创造力与推理")
    ax_c.set_ylim(-5.6, 8.9)
    ax_c.legend(loc="upper right", fontsize=7.8)

    base_c27 = q27_j["conditions"]["base_T1.0"]["judge_creativity_1to5"]
    for idx_i, (k, _) in enumerate(c27_items):
        d1 = dat_d_27[idx_i]
        m1 = mmlu_d_27[idx_i]
        ax_c.text(xc[idx_i] - w_c / 2, d1 + 0.28, f"升{d1:.2f}", ha="center", va="bottom", fontsize=7.0, color="#1D4ED8")
        m_txt = f"升{m1:.2f}" if m1 >= 0 else f"降{abs(m1):.2f}"
        y_m = m1 + 0.25 if m1 >= 0 else m1 - 0.48
        ax_c.text(xc[idx_i] + w_c / 2, y_m, m_txt, ha="center", va="center", fontsize=7.0, color="#B45309")
        jc_d = q27_j["conditions"][k]["judge_creativity_1to5"] - base_c27
        pass_ok = q27_j["conditions"][k]["passes_0.20_drop_redline"]
        tag = f"AUT升{jc_d:.2f}" if jc_d >= 0 else f"AUT降{abs(jc_d):.2f}"
        if not pass_ok:
            tag += "(超阈值)"
        ax_c.text(xc[idx_i], -5.15, tag, ha="center", va="center", fontsize=6.7,
                  color="#059669" if (jc_d > 0 and pass_ok) else "#DC2626")

    # --- Panel (d): Gemma-4 26B MoE Causal Benchmark (Shared-Only vs Routed-Expert Writers & Active-Ratio Scaling) ---
    b26 = g26["benchmark"]
    c26_items = [
        ("orig_global_0.25", "全网均匀\n(50% 预算)"),
        ("orig_global_1.00", "原版全网\n(200% 超出阈值)"),
        ("midlate_gate_up_0.5B", "峰值层读取\ngate 加 up"),
        ("midlate_shared_writers_0.5B", "仅共享写入\n(不含专家)"),
        ("midlate_all_writers_0.5B", "共享加专家写入\n(50% 未折算)"),
        ("midlate_all_writers_0.25B", "共享加专家写入\n(25% 活跃折算)"),
    ]
    xd = np.arange(len(c26_items)) * 1.18
    dat_d_26 = [b26[k]["paired_dat_vs_base"]["delta"] for k, _ in c26_items]
    mmlu_d_26 = [b26[k]["mmlu"]["delta_vs_base_pp"] for k, _ in c26_items]

    ax_d.bar(xd - w_c / 2, dat_d_26, w_c, color="#059669", label="配对 DAT 提升 (分)")
    ax_d.bar(xd + w_c / 2, mmlu_d_26, w_c, color="#EA580C", label="500 题 MMLU 变化 (百分点)")
    ax_d.axhline(0.0, color="#334155", linewidth=0.9)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([lbl for _, lbl in c26_items], fontsize=7.8)
    ax_d.yaxis.set_major_formatter(FuncFormatter(fmt_delta))
    ax_d.set_ylabel("相对基线变化量")
    ax_d.set_title("(d) Gemma4 26B MoE 因果消融：路由专家 down_proj 为核心发散源")
    ax_d.set_ylim(-23.2, 9.5)
    ax_d.legend(loc="lower right", fontsize=7.8)

    for idx_i, (k, _) in enumerate(c26_items):
        d1 = dat_d_26[idx_i]
        m1 = mmlu_d_26[idx_i]
        y_d = d1 + (1.35 if (m1 > 0 and abs(d1 - m1) < 1.2) else 0.35)
        ax_d.text(xd[idx_i] - w_c / 2, y_d, f"升{d1:.2f}", ha="center", va="bottom", fontsize=7.0, color="#047857")
        m_txt = f"升{m1:.2f}" if m1 >= 0 else f"降{abs(m1):.2f}"
        y_m = m1 + 0.55 if m1 >= 0 else m1 - 1.15
        ax_d.text(xd[idx_i] + w_c / 2, y_m, m_txt, ha="center", va="center", fontsize=7.0, color="#C2410C")

    fig.tight_layout(pad=1.7)
    stem = "fig_exp_a_scale_and_moe_fm"
    fig.savefig(ART_DIR / f"{stem}.png", dpi=300)
    fig.savefig(WS_FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(WS_FIG_DIR / "fig_exp_a_scale_and_moe.pdf")
    plt.close(fig)
    print(f"Saved {ART_DIR / (stem + '.png')}")


if __name__ == "__main__":
    main()
