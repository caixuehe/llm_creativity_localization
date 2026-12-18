"""Add active-expert-normalized 15% budget (midlate_all_writers_0.15B, alpha ~ 0.50) and 25% budget
(midlate_all_writers_0.25B, alpha ~ 0.83) on Gemma-4-26B-A4B-it MoE (accounting for top-8/60 sparse
expert activation per token) and re-run cross-vendor Qwen3-8B blind AUT judge.
"""

import contextlib
import gc
import json
import os
import sys
import time

os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import numpy as np
import torch
torch.set_num_threads(8)
from torch import nn
from transformers import AutoModelForMultimodalLM, AutoTokenizer

sys.path.insert(0, "/data/bowen/cxhe/creativityneuro/src")
sys.path.insert(0, "/data/bowen/cxhe/creativityneuro")
from creativityneuro.prompts import get_prompt_set
from scripts.run_exp_a_scale_and_moe import (
    GEMMA26B_MOE_PATH,
    QWEN3_8B_JUDGE_PATH,
    DATA_DIR,
    OUT_GEMMA26B,
    KEEP_RATIO,
    build_safe_max_memory,
    load_fast_glove_and_ranks,
    build_mmlu_5seeds,
    compute_xnorm_gemma_moe,
    parse_gemma_moe_layer_submod,
    topk_bool_mask,
    eval_dat_paired,
    eval_aut_and_save,
    eval_mmlu_5seeds,
    paired_bootstrap_ci,
    run_cross_vendor_blind_judge,
)


def main():
    t0 = time.time()
    embeddings, valid_vocab, ranks = load_fast_glove_and_ranks(
        DATA_DIR / "words.txt", DATA_DIR / "glove.840B.300d.txt"
    )
    seed_sets = build_mmlu_5seeds(n_per_seed=500, n_seeds=5)

    tokenizer = AutoTokenizer.from_pretrained(GEMMA26B_MOE_PATH, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    mm = build_safe_max_memory(headroom_gib=6, cap_per_gpu_gib=34)
    model = AutoModelForMultimodalLM.from_pretrained(
        GEMMA26B_MOE_PATH, dtype=torch.bfloat16, device_map="auto", max_memory=mm, local_files_only=True
    )
    model.eval()
    n_layers = int(model.config.text_config.num_hidden_layers)

    linear_modules = {
        name: mod for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and "model.language_model.layers." in name
    }
    dense_names = list(linear_modules.keys())
    expert_modules = {l: model.model.language_model.layers[l].experts for l in range(n_layers)}

    div_p, con_p = get_prompt_set("minimal")
    d_dense, d_ein, d_emid, d_cnt = compute_xnorm_gemma_moe(model, tokenizer, div_p, linear_modules, expert_modules)
    c_dense, c_ein, c_emid, c_cnt = compute_xnorm_gemma_moe(model, tokenizer, con_p, linear_modules, expert_modules)

    min_dense_masks = {}
    dense_masses = {}
    for name, mod in linear_modules.items():
        w_abs = mod.weight.detach().abs().float()
        dev = w_abs.device
        td = topk_bool_mask(w_abs * d_dense[name].to(dev).unsqueeze(0), KEEP_RATIO)
        tc = topk_bool_mask(w_abs * c_dense[name].to(dev).unsqueeze(0), KEEP_RATIO)
        md = td & (~tc)
        min_dense_masks[name] = md.cpu()
        dense_masses[name] = float((w_abs * md).sum().item())
        del w_abs, td, tc, md

    min_exp_down_masks = {}
    min_exp_down_mass = {}
    min_exp_gateup_mass = {}
    for lyr in range(n_layers):
        emod = expert_modules[lyr]
        dev = emod.down_proj.device
        E = emod.num_experts
        I = emod.intermediate_dim
        coactive = (d_cnt[lyr] > 0) & (c_cnt[lyr] > 0)
        down_m_l = torch.zeros_like(emod.down_proj, dtype=torch.bool, device="cpu")
        d_mass_l = 0.0
        gu_mass_l = 0.0
        for e_idx in range(E):
            if not bool(coactive[e_idx].item()):
                continue
            wd = emod.down_proj[e_idx].detach().abs().float()
            td = topk_bool_mask(wd * d_emid[lyr][e_idx].to(dev).unsqueeze(0), KEEP_RATIO)
            tc = topk_bool_mask(wd * c_emid[lyr][e_idx].to(dev).unsqueeze(0), KEEP_RATIO)
            md = td & (~tc)
            d_mass_l += float((wd * md).sum().item())
            down_m_l[e_idx] = md.cpu()
            del wd, td, tc, md

            wgu = emod.gate_up_proj[e_idx].detach().abs().float()
            din_e = d_ein[lyr][e_idx].to(dev).unsqueeze(0)
            cin_e = c_ein[lyr][e_idx].to(dev).unsqueeze(0)
            mg = topk_bool_mask(wgu[:I] * din_e, KEEP_RATIO) & (~topk_bool_mask(wgu[:I] * cin_e, KEEP_RATIO))
            mu = topk_bool_mask(wgu[I:] * din_e, KEEP_RATIO) & (~topk_bool_mask(wgu[I:] * cin_e, KEEP_RATIO))
            mgu = torch.cat([mg, mu], dim=0)
            gu_mass_l += float((wgu * mgu).sum().item())
            del wgu, mg, mu, mgu
        min_exp_down_masks[lyr] = down_m_l
        min_exp_down_mass[lyr] = d_mass_l
        min_exp_gateup_mass[lyr] = gu_mass_l

    total_mass_all = sum(dense_masses.values()) + sum(min_exp_down_mass.values()) + sum(min_exp_gateup_mass.values())
    B_min_all = 0.5 * total_mass_all
    peak_layers = set(range(17, 26))

    base_dat = eval_dat_paired(model, tokenizer, embeddings, valid_vocab, ranks, n_samples=100, batch_size=20)
    base_dat_raw = base_dat["raw_scores"]
    base_word_sets = [set(ws) for ws in base_dat["words_per_sample"]]

    sum_path = OUT_GEMMA26B / "gemma4_26b_moe_summary.json"
    aut_path = OUT_GEMMA26B / "aut_generations.json"
    sum_data = json.loads(sum_path.read_text(encoding="utf-8"))
    aut_gens = json.loads(aut_path.read_text(encoding="utf-8"))
    base_mmlu_seeds = sum_data["benchmark"]["base_T1.0"]["mmlu"]["seed_accs_pct"]

    w_mass_writers = sum(
        dense_masses[n] for n in dense_names
        if parse_gemma_moe_layer_submod(n)[0] in peak_layers
        and parse_gemma_moe_layer_submod(n)[1] in {"mlp.down_proj", "self_attn.o_proj"}
    ) + sum(min_exp_down_mass[l] for l in peak_layers)

    for cid, scale in [("midlate_all_writers_0.15B", 0.15), ("midlate_all_writers_0.25B", 0.25)]:
        tc = time.time()
        alpha_used = (scale * B_min_all) / w_mass_writers
        saved_d, saved_e = {}, {}
        touched = 0
        try:
            with torch.no_grad():
                for n, mod in linear_modules.items():
                    lyr, sm = parse_gemma_moe_layer_submod(n)
                    if lyr in peak_layers and sm in {"mlp.down_proj", "self_attn.o_proj"}:
                        dev = mod.weight.device
                        mg = min_dense_masks[n].to(dev)
                        saved_d[n] = mod.weight.data[mg].detach().cpu()
                        mod.weight.data[mg] = mod.weight.data[mg] * (1.0 + alpha_used)
                        touched += 1
                        del mg
                for l in peak_layers:
                    emod = expert_modules[l]
                    dev = emod.down_proj.device
                    md = min_exp_down_masks[l].to(dev)
                    saved_e[l] = emod.down_proj.data[md].detach().cpu()
                    emod.down_proj.data[md] = emod.down_proj.data[md] * (1.0 + alpha_used)
                    touched += 1
                    del md

            dat_res = eval_dat_paired(
                model, tokenizer, embeddings, valid_vocab, ranks,
                n_samples=100, batch_size=20, temperature=1.0, base_word_sets=base_word_sets,
            )
            aut_metrics, aut_texts = eval_aut_and_save(model, tokenizer, embeddings, temperature=1.0)
            mmlu_res = eval_mmlu_5seeds(model, tokenizer, seed_sets, eff_bs=8)
        finally:
            with torch.no_grad():
                for n, orig_c in saved_d.items():
                    dev = linear_modules[n].weight.device
                    mg = min_dense_masks[n].to(dev)
                    linear_modules[n].weight.data[mg] = orig_c.to(dev)
                    del mg
                for l, orig_c in saved_e.items():
                    dev = expert_modules[l].down_proj.device
                    md = min_exp_down_masks[l].to(dev)
                    expert_modules[l].down_proj.data[md] = orig_c.to(dev)
                    del md

        paired_dat = paired_bootstrap_ci(base_dat_raw, dat_res["raw_scores"])
        diffs_m = [a - b for a, b in zip(mmlu_res["seed_accs_pct"], base_mmlu_seeds)]
        d_mmlu = round(float(np.mean(diffs_m)), 2)
        d_mmlu_sem = round(float(np.std(diffs_m, ddof=1) / np.sqrt(len(diffs_m))), 2)
        mmlu_res["delta_vs_base_pp"] = d_mmlu
        mmlu_res["delta_sem_pp"] = d_mmlu_sem
        max_a = round(float(alpha_used), 3)

        sum_data["benchmark"][cid] = {
            "temperature": 1.0,
            "touched_modules": touched,
            "max_alpha": max_a,
            "dat": {k: v for k, v in dat_res.items() if k not in ("raw_scores", "words_per_sample")},
            "paired_dat_vs_base": paired_dat,
            "aut": aut_metrics,
            "mmlu": mmlu_res,
        }
        aut_gens[cid] = aut_texts
        print(
            f"[Gemma26B-MoE ADD {cid:26s}] ({time.time()-tc:4.1f}s) a={max_a:.2f} | "
            f"DAT={dat_res['mean_dat']} (Δ={paired_dat['delta']:+.2f} {paired_dat['ci95']}) | "
            f"AUT_orig={aut_metrics['aut_originality']:.4f} flex={aut_metrics['aut_flexibility_clusters']:.2f} | "
            f"MMLU={mmlu_res['mean_acc_pct']:.2f}% (Δ={d_mmlu:+.2f}±{d_mmlu_sem:.2f}pp)",
            flush=True,
        )

    sum_path.write_text(json.dumps(sum_data, indent=2, ensure_ascii=False))
    aut_path.write_text(json.dumps(aut_gens, indent=2, ensure_ascii=False))
    del model, linear_modules, expert_modules, min_dense_masks, min_exp_down_masks
    gc.collect()
    torch.cuda.empty_cache()

    run_cross_vendor_blind_judge(OUT_GEMMA26B, QWEN3_8B_JUDGE_PATH, "Qwen3-8B (cross-vendor)")
    print(f"Gemma-4-26B-A4B-it MoE active-expert-normalized addendum COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
