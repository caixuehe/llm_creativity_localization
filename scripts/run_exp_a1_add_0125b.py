"""Add 12.5% budget (midlate_writers_0.125B) and 25% down_proj-only (midlate_down_0.25B)
to Qwen3.8-27B benchmark (testing depth-scaled alpha ~ 0.45-1.22 on 64-layer 27B) and update JSONs.
"""

import contextlib
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import numpy as np
import torch
torch.set_num_threads(8)
from torch import nn
from transformers import AutoModelForImageTextToText, AutoTokenizer

sys.path.insert(0, "/data/bowen/cxhe/creativityneuro/src")
sys.path.insert(0, "/data/bowen/cxhe/creativityneuro")
from creativityneuro.prompts import get_prompt_set
from scripts.run_exp_a_scale_and_moe import (
    QWEN27B_PATH,
    DATA_DIR,
    OUT_QWEN27B,
    KEEP_RATIO,
    build_safe_max_memory,
    load_fast_glove_and_ranks,
    build_mmlu_5seeds,
    compute_xnorm_multigpu,
    topk_bool_mask,
    amplify_per_module,
    make_qwen_layer_alphas,
    eval_dat_paired,
    eval_aut_and_save,
    eval_mmlu_5seeds,
    paired_bootstrap_ci,
)


def main():
    t0 = time.time()
    embeddings, valid_vocab, ranks = load_fast_glove_and_ranks(
        DATA_DIR / "words.txt", DATA_DIR / "glove.840B.300d.txt"
    )
    seed_sets = build_mmlu_5seeds(n_per_seed=500, n_seeds=5)

    tokenizer = AutoTokenizer.from_pretrained(QWEN27B_PATH, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    mm = build_safe_max_memory(headroom_gib=6, cap_per_gpu_gib=38)
    model = AutoModelForImageTextToText.from_pretrained(
        QWEN27B_PATH, dtype=torch.bfloat16, device_map="auto", max_memory=mm, local_files_only=True
    )
    model.eval()

    linear_modules = {
        name: mod for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and "language_model.layers." in name
    }
    linear_names = list(linear_modules.keys())

    div_p, con_p = get_prompt_set("minimal")
    div_xn = compute_xnorm_multigpu(model, tokenizer, div_p, linear_modules)
    con_xn = compute_xnorm_multigpu(model, tokenizer, con_p, linear_modules)

    min_masks = {}
    min_masses = {}
    for name, mod in linear_modules.items():
        w_abs = mod.weight.detach().abs().float()
        dev = w_abs.device
        td = topk_bool_mask(w_abs * div_xn[name].to(dev).unsqueeze(0), KEEP_RATIO)
        tc = topk_bool_mask(w_abs * con_xn[name].to(dev).unsqueeze(0), KEEP_RATIO)
        md = td & (~tc)
        min_masks[name] = md.cpu()
        min_masses[name] = float((w_abs * md).sum().item())
        del w_abs, td, tc, md

    B_min = 0.5 * sum(min_masses.values())
    midlate_layers = set(range(36, 56))
    ALL_WRITERS = {"down_proj", "o_proj", "out_proj"}

    # Re-evaluate base_T1.0 DAT only (~25s) to get exact paired raw_scores & word_sets
    base_dat = eval_dat_paired(model, tokenizer, embeddings, valid_vocab, ranks, n_samples=100, batch_size=20)
    base_dat_raw = base_dat["raw_scores"]
    base_word_sets = [set(ws) for ws in base_dat["words_per_sample"]]

    summary_path = OUT_QWEN27B / "qwen38_27b_summary.json"
    aut_path = OUT_QWEN27B / "aut_generations.json"
    summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
    aut_gens = json.loads(aut_path.read_text(encoding="utf-8"))
    base_mmlu_seeds = summary_data["benchmark"]["base_T1.0"]["mmlu"]["seed_accs_pct"]

    new_conds = [
        ("midlate_writers_0.125B", make_qwen_layer_alphas(linear_names, min_masses, B_min, midlate_layers, ALL_WRITERS, 0.125)),
        ("midlate_down_0.25B", make_qwen_layer_alphas(linear_names, min_masses, B_min, midlate_layers, {"down_proj"}, 0.25)),
    ]

    for cid, amap in new_conds:
        tc = time.time()
        with amplify_per_module(linear_modules, min_masks, amap):
            dat_res = eval_dat_paired(
                model, tokenizer, embeddings, valid_vocab, ranks,
                n_samples=100, batch_size=20, temperature=1.0, base_word_sets=base_word_sets,
            )
            aut_metrics, aut_texts = eval_aut_and_save(model, tokenizer, embeddings, temperature=1.0)
            mmlu_res = eval_mmlu_5seeds(model, tokenizer, seed_sets, eff_bs=12)

        paired_dat = paired_bootstrap_ci(base_dat_raw, dat_res["raw_scores"])
        diffs_m = [a - b for a, b in zip(mmlu_res["seed_accs_pct"], base_mmlu_seeds)]
        d_mmlu = round(float(np.mean(diffs_m)), 2)
        d_mmlu_sem = round(float(np.std(diffs_m, ddof=1) / np.sqrt(len(diffs_m))), 2)
        mmlu_res["delta_vs_base_pp"] = d_mmlu
        mmlu_res["delta_sem_pp"] = d_mmlu_sem
        max_a = round(max(amap.values()), 3)

        summary_data["benchmark"][cid] = {
            "temperature": 1.0,
            "touched_modules": len(amap),
            "max_alpha": max_a,
            "dat": {k: v for k, v in dat_res.items() if k not in ("raw_scores", "words_per_sample")},
            "paired_dat_vs_base": paired_dat,
            "aut": aut_metrics,
            "mmlu": mmlu_res,
        }
        aut_gens[cid] = aut_texts
        print(
            f"[27B ADD {cid:24s}] ({time.time()-tc:4.1f}s) mod={len(amap)} a={max_a:.2f} | "
            f"DAT={dat_res['mean_dat']} (Δ={paired_dat['delta']:+.2f} {paired_dat['ci95']}, n={dat_res['valid_n']}) | "
            f"AUT_orig={aut_metrics['aut_originality']:.4f} flex={aut_metrics['aut_flexibility_clusters']:.2f} | "
            f"MMLU={mmlu_res['mean_acc_pct']:.2f}% (Δ={d_mmlu:+.2f}±{d_mmlu_sem:.2f}pp)",
            flush=True,
        )

    summary_path.write_text(json.dumps(summary_data, indent=2, ensure_ascii=False))
    aut_path.write_text(json.dumps(aut_gens, indent=2, ensure_ascii=False))
    print(f"Updated Qwen3.8-27B summary & aut_generations in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
