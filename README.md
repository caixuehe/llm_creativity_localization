# 大语言模型创造力敏感权重双层定位与四步自适应动态残差写入方法 ADRW

本仓库归档大语言模型创造力敏感权重分层分布规律、前馈键值记忆残差写入机理，以及四步自适应与动态残差写入引导方法 **ADRW** 的正式实验报告、评测与出图代码及原始定量实验结果。

## 核心文档与目录结构

* **正式完整实验报告**：[formal_experiment_report.md](formal_experiment_report.md)，涵盖横跨阿里 Qwen、Meta Llama 与谷歌 Gemma 三大厂商共 10 款 `3B` 至 `35B` 稠密及异构稀疏混合专家模型、六个阶段共 216 组受控实验的完整分析，以及 **ADRW** 在原论文 **CreativityNeuro** 五大基准上的同条件对比结果。
* **各阶段评测与方法实现脚本**：位于 `scripts` 目录，包含四步自适应与动态残差写入方法核心实现 `scripts/run_adrw_full_cn_bench.py` 与 `scripts/run_adrw_intrinsic_update.py`、词表投影与 `Logit Lens` 及 `CAA` 对比脚本 `scripts/run_exp_b_logit_lens_and_caa.py` 与 `scripts/run_kv_logit_lens_cliche_tail.py`、开放式长文本与多步数学推理评测脚本 `scripts/run_exp_c_openended_and_gsm8k.py`，以及深层稠密与三类异构稀疏混合专家模型验证脚本 `scripts/run_exp_a_scale_and_moe.py` 与 `scripts/run_qwen_dual_moe_validation.py`。
* **原始实验结果数据**：位于 `runs` 目录，按实验阶段分类保存各受测模型的 `JSON` 定量评估汇总、逐层自动配额剖面 `adrw_profile.json` 及跨厂商独立模型双盲评分记录。
* **实验对比图与绘图脚本**：位于 `figures` 目录，包含报告内嵌的全部 11 张 300 DPI 实验结果图与方法机制原理图 `*_fm.png`、矢量图 `*.pdf` 以及对应的可复现绘图脚本 `gen_*.py`。
