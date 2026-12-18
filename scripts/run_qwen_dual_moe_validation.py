"""Cross-Generation & Cross-Paradigm MoE Validation on Alibaba Qwen MoE Flagships:
1) Qwen3-30B-A3B (Qwen3MoeForCausalLM, 48 layers L0..L47, 128 routed experts top-8,
   PURE ROUTED MoE with ZERO shared MLP, full GQA attention):
   - 6-prompt-set weight geometry audit across all 48 layers (12 groups g0..g11) and all 8 submodule types:
     experts.down_proj, self_attn.o_proj, experts.up_proj, experts.gate_proj,
     self_attn.v_proj, self_attn.q_proj, self_attn.k_proj, mlp.gate (128-expert TopK router).
   - Zero-tuning relative-depth peak window (56.25%-87.5% = L27..L41, excluding final 4 layers L44..L47)
     paired causal benchmark across 9 conditions:
     Paired DAT (N=100), Objective AUT (20x5), 5-seed x 500-q 5-shot MMLU.

2) Qwen3.5-35B-A3B (Qwen3_5MoeForConditionalGeneration, 40 layers L0..L39, 3:1 Hybrid Gated-DeltaNet
   Linear-Attention + Full-Attention PLUS 256 routed experts top-8 + gated shared_expert):
   - 6-prompt-set weight geometry audit across all 40 layers (10 groups g0..g9) and all 16 submodule types:
     4 residual writers (experts.down_proj, shared_expert.down_proj, self_attn.o_proj, linear_attn.out_proj),
     4 MLP readers/gates (experts.up_proj, experts.gate_proj, shared_expert.up_proj, shared_expert.gate_proj),
     7 attention projections (self_attn.{v,q,k}_proj, linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b}),
     and 2 MoE routers (mlp.gate 256-expert router, mlp.shared_expert_gate).
   - Zero-tuning relative-depth peak window (55.0%-87.5% = L22..L34, excluding final 4 layers L36..L39)
     paired causal benchmark across 9 conditions.
"""

import argparse
import contextlib
import gc
import json
import os
import re
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import numpy as np
import torch
import torch.nn.functional as F
torch.set_num_threads(8)
from torch import nn
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

sys.path.insert(0, "/data/bowen/cxhe/creativityneuro/src")
sys.path.insert(0, "/data/bowen/cxhe/creativityneuro")
from creativityneuro.prompts import get_prompt_set, list_prompt_sets
from scripts.run_exp_a_scale_and_moe import (
    DATA_DIR,
    KEEP_RATIO,
    CHOICES,
    build_safe_max_memory,
    apply_tpl,
    tokenize_clean,
    topk_bool_mask,
    load_fast_glove_and_ranks,
    build_mmlu_5seeds,
    eval_dat_paired,
    eval_aut_and_save,
    paired_bootstrap_ci,
)

QWEN3_30B_PATH = "/data/bowen/cxhe/models/Qwen3-30B-A3B"
QWEN35_35B_PATH = "/data/bowen/cxhe/models/Qwen3.5-35B-A3B"

OUT_QWEN3_30B = Path("/data/bowen/cxhe/creativityneuro/runs/exp_moe_qwen3_30b_a3b")
OUT_QWEN35_35B = Path("/data/bowen/cxhe/creativityneuro/runs/exp_moe_qwen35_35b_a3b")


def get_backbone(model: nn.Module) -> nn.Module:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    return model.model


@torch.inference_mode()
def eval_mmlu_5seeds_generic(model, tokenizer, seed_sets: List[List[Tuple[str, int]]], eff_bs: int = 8) -> dict:
    backbone = get_backbone(model)
    input_device = model.get_input_embeddings().weight.device
    lm_dev = model.lm_head.weight.device
    space_ids = [tokenizer.encode(" " + c, add_special_tokens=False)[-1] for c in CHOICES]
    bare_ids = [tokenizer.encode(c, add_special_tokens=False)[-1] for c in CHOICES]

    orig_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    unique_prompts: Dict[str, int] = {}
    prompt_list: List[str] = []
    for s_items in seed_sets:
        for p, _ in s_items:
            if p not in unique_prompts:
                unique_prompts[p] = len(prompt_list)
                prompt_list.append(p)

    order_idx = sorted(range(len(prompt_list)), key=lambda idx: len(prompt_list[idx]))
    preds_unique: List[int] = [0] * len(prompt_list)
    for i in range(0, len(order_idx), eff_bs):
        b_idxs = order_idx[i : i + eff_bs]
        batch_p = [prompt_list[j] for j in b_idxs]
        enc = tokenize_clean(
            tokenizer, batch_p, input_device,
            padding=True, truncation=True, max_length=1536, add_special_tokens=True,
        )
        last_h = backbone(**enc, use_cache=False).last_hidden_state[:, -1, :]
        logits = model.lm_head(last_h.to(lm_dev)).float()
        probs = torch.softmax(logits, dim=-1)
        choice_probs = probs[:, space_ids] + probs[:, bare_ids]
        pred = choice_probs.argmax(dim=-1).cpu().tolist()
        for j, pr in zip(b_idxs, pred):
            preds_unique[j] = pr
        del enc, last_h, logits, probs

    tokenizer.padding_side = orig_pad_side
    seed_accs = [
        100.0 * sum(1 for p, ans in s_items if preds_unique[unique_prompts[p]] == ans) / len(s_items)
        for s_items in seed_sets
    ]
    return {
        "mean_acc_pct": round(float(np.mean(seed_accs)), 2),
        "sem_acc_pct": round(float(np.std(seed_accs, ddof=1) / np.sqrt(len(seed_accs))), 2),
        "seed_accs_pct": [round(a, 2) for a in seed_accs],
    }


def parse_qwen_moe_layer_submod(name: str) -> Tuple[int, str]:
    # Matches both model.layers.{l}.* and model.language_model.layers.{l}.*
    m = re.search(r"(?:^|\.)layers\.(\d+)\.(.+)$", name)
    if not m:
        return -1, "other"
    lyr = int(m.group(1))
    rest = m.group(2)
    # Normalize clean submodule identifiers:
    # self_attn.o_proj, linear_attn.out_proj, mlp.gate, mlp.shared_expert_gate, mlp.shared_expert.down_proj -> shared_expert.down_proj
    if rest.startswith("mlp.shared_expert."):
        return lyr, rest.replace("mlp.", "", 1)  # shared_expert.{gate,up,down}_proj
    return lyr, rest  # self_attn.*, linear_attn.*, mlp.gate, mlp.shared_expert_gate


@torch.inference_mode()
def compute_xnorm_qwen_moe(
    model: nn.Module,
    tokenizer,
    prompts: List[str],
    dense_and_router_modules: Dict[str, nn.Module],
    expert_modules: Dict[int, nn.Module],
    batch_size: int = 2,
    max_length: int = 128,
):
    backbone = get_backbone(model)
    xnorm_dense: Dict[str, torch.Tensor] = {}
    exp_in_sq: Dict[int, torch.Tensor] = {}
    exp_mid_sq: Dict[int, torch.Tensor] = {}
    exp_token_counts: Dict[int, torch.Tensor] = {}
    hooks = []

    def make_dense_hook(name: str):
        def hook(module, inputs, outputs):
            x = inputs[0]
            if x.dim() == 3:
                x = x.reshape(-1, x.size(-1))
            elif x.dim() != 2:
                return
            xn = torch.linalg.norm(x.float(), ord=2, dim=0).cpu()
            if name in xnorm_dense:
                xnorm_dense[name].add_(xn)
            else:
                xnorm_dense[name] = xn
        return hook

    def make_expert_hook(lyr: int):
        def hook(module, inputs, outputs):
            hidden_states, top_k_index, _ = inputs
            dev = hidden_states.device
            E = module.num_experts
            H = module.gate_up_proj.shape[2]
            I = module.down_proj.shape[2]
            if lyr not in exp_in_sq:
                exp_in_sq[lyr] = torch.zeros((E, H), dtype=torch.float32, device=dev)
                exp_mid_sq[lyr] = torch.zeros((E, I), dtype=torch.float32, device=dev)
                exp_token_counts[lyr] = torch.zeros(E, dtype=torch.long, device=dev)

            expert_mask = F.one_hot(top_k_index, num_classes=E + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            for eh in expert_hit:
                e_idx = int(eh[0].item())
                if e_idx >= E:
                    continue
                _, token_idx = torch.where(expert_mask[e_idx])
                cur = hidden_states[token_idx]
                exp_token_counts[lyr][e_idx] += cur.shape[0]
                exp_in_sq[lyr][e_idx].add_((cur.float() ** 2).sum(dim=0))
                gate, up = F.linear(cur, module.gate_up_proj[e_idx]).chunk(2, dim=-1)
                mid = module.act_fn(gate) * up
                exp_mid_sq[lyr][e_idx].add_((mid.float() ** 2).sum(dim=0))
        return hook

    for name, mod in dense_and_router_modules.items():
        hooks.append(mod.register_forward_hook(make_dense_hook(name)))
    for lyr, emod in expert_modules.items():
        hooks.append(emod.register_forward_hook(make_expert_hook(lyr)))

    input_device = model.get_input_embeddings().weight.device
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        formatted = [apply_tpl(tokenizer, [{"role": "user", "content": p}]) for p in prompts]
        for i in range(0, len(formatted), batch_size):
            batch = formatted[i : i + batch_size]
            enc = tokenize_clean(
                tokenizer, batch, input_device,
                padding=True, truncation=True, max_length=max_length, add_special_tokens=False,
            )
            backbone(**enc, use_cache=False)
    finally:
        tokenizer.padding_side = orig_side
        for h in hooks:
            h.remove()

    exp_in_norm = {l: torch.sqrt(sq).cpu() for l, sq in exp_in_sq.items()}
    exp_mid_norm = {l: torch.sqrt(sq).cpu() for l, sq in exp_mid_sq.items()}
    exp_cnt_cpu = {l: cnt.cpu() for l, cnt in exp_token_counts.items()}
    return xnorm_dense, exp_in_norm, exp_mid_norm, exp_cnt_cpu


def run_single_qwen_moe(mkey: str, embeddings, valid_vocab, ranks, seed_sets):
    t0 = time.time()
    if mkey == "qwen3_30b_a3b":
        model_path = QWEN3_30B_PATH
        out_dir = OUT_QWEN3_30B
        arch_desc = "Qwen3-30B-A3B (48L Pure Routed 128-Expert top-8 MoE, Zero Shared Expert, Full GQA)"
        submod_list = [
            "experts.down_proj", "self_attn.o_proj",
            "experts.up_proj", "experts.gate_proj",
            "self_attn.v_proj", "self_attn.q_proj", "self_attn.k_proj",
            "mlp.gate",
        ]
        peak_layers = set(range(27, 42))   # 56.25%..87.5% of 48L (15 layers)
        last4_layers = set(range(44, 48))  # g11 (final 4 layers)
        dense_writers = {"self_attn.o_proj"}
        dense_readers = set()
        is_multimodal = False
    elif mkey == "qwen35_35b_a3b":
        model_path = QWEN35_35B_PATH
        out_dir = OUT_QWEN35_35B
        arch_desc = "Qwen3.5-35B-A3B (40L 3:1 Hybrid Linear/Full-Attn + 256 Routed Experts top-8 + Gated Shared Expert)"
        submod_list = [
            "experts.down_proj", "shared_expert.down_proj", "self_attn.o_proj", "linear_attn.out_proj",
            "experts.up_proj", "experts.gate_proj", "shared_expert.up_proj", "shared_expert.gate_proj",
            "linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
            "self_attn.v_proj", "self_attn.q_proj", "self_attn.k_proj",
            "linear_attn.in_proj_a", "linear_attn.in_proj_b",
            "mlp.shared_expert_gate", "mlp.gate",
        ]
        peak_layers = set(range(22, 35))   # 55.0%..87.5% of 40L (13 layers)
        last4_layers = set(range(36, 40))  # g9 (final 4 layers)
        dense_writers = {"shared_expert.down_proj", "self_attn.o_proj", "linear_attn.out_proj"}
        dense_readers = {"shared_expert.gate_proj", "shared_expert.up_proj"}
        is_multimodal = True
    else:
        raise ValueError(mkey)

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n================ Loading {arch_desc} from {model_path} ================", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    mm = build_safe_max_memory(headroom_gib=6, cap_per_gpu_gib=26)
    cls = AutoModelForImageTextToText if is_multimodal else AutoModelForCausalLM
    model = cls.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="auto", max_memory=mm, local_files_only=True
    )
    model.eval()

    backbone = get_backbone(model)
    n_layers = len(backbone.layers)
    n_groups = n_layers // 4

    # Collect all text Linear modules + TopKRouter modules (both have 2D .weight [out, in])
    dense_and_router_modules: Dict[str, nn.Module] = {}
    for name, mod in model.named_modules():
        if is_multimodal and "language_model.layers." not in name:
            continue
        if (not is_multimodal) and "model.layers." not in name:
            continue
        if isinstance(mod, nn.Linear) or "TopKRouter" in type(mod).__name__:
            lyr, sm = parse_qwen_moe_layer_submod(name)
            if 0 <= lyr < n_layers and sm in submod_list:
                dense_and_router_modules[name] = mod

    expert_modules: Dict[int, nn.Module] = {l: backbone.layers[l].mlp.experts for l in range(n_layers)}
    n_exp = expert_modules[0].num_experts
    print(
        f"Loaded {mkey} ({n_layers} layers, {len(dense_and_router_modules)} Linear+Router matrices + "
        f"{n_layers}x{n_exp} routed experts) in {time.time()-t0:.1f}s.",
        flush=True,
    )

    # === PART 1: 6-Prompt-Set Weight Geometry Audit ===
    t_aud = time.time()
    prompt_sets = list_prompt_sets()
    dense_div_masks: Dict[str, Dict[str, torch.Tensor]] = {}
    sep_by_ps_layer_dense: Dict[str, List[float]] = {}
    sep_by_ps_layer_moe: Dict[str, List[float]] = {}
    sep_by_ps_layer_total: Dict[str, List[float]] = {}
    sep_by_ps_submod: Dict[str, Dict[str, float]] = {}
    coactive_by_ps: Dict[str, List[int]] = {}

    min_exp_down_masks: Dict[int, torch.Tensor] = {}
    min_exp_gateup_masks: Dict[int, torch.Tensor] = {}
    min_exp_down_mass: Dict[int, float] = {}
    min_exp_gateup_mass: Dict[int, float] = {}

    for ps in prompt_sets:
        div_p, con_p = get_prompt_set(ps)
        d_den, d_ein, d_emid, d_cnt = compute_xnorm_qwen_moe(model, tokenizer, div_p, dense_and_router_modules, expert_modules)
        c_den, c_ein, c_emid, c_cnt = compute_xnorm_qwen_moe(model, tokenizer, con_p, dense_and_router_modules, expert_modules)

        div_cpu = {}
        ld_k, ld_t = [0] * n_layers, [0] * n_layers
        lm_k, lm_t = [0] * n_layers, [0] * n_layers
        sm_k = {sm: 0 for sm in submod_list}
        sm_t = {sm: 0 for sm in submod_list}
        coact_l = [0] * n_layers

        for name, mod in dense_and_router_modules.items():
            w_abs = mod.weight.detach().abs().float()
            dev = w_abs.device
            td = topk_bool_mask(w_abs * d_den[name].to(dev).unsqueeze(0), KEEP_RATIO)
            tc = topk_bool_mask(w_abs * c_den[name].to(dev).unsqueeze(0), KEEP_RATIO)
            md = td & (~tc)
            div_cpu[name] = md.cpu()

            lyr, sm = parse_qwen_moe_layer_submod(name)
            nd, nt = int(md.sum().item()), int(td.sum().item())
            if 0 <= lyr < n_layers:
                ld_k[lyr] += nd
                ld_t[lyr] += nt
            if sm in sm_k:
                sm_k[sm] += nd
                sm_t[sm] += nt
            del w_abs, td, tc, md

        for lyr in range(n_layers):
            emod = expert_modules[lyr]
            dev = emod.down_proj.device
            E = emod.num_experts
            I = emod.down_proj.shape[2]
            coact = (d_cnt[lyr] > 0) & (c_cnt[lyr] > 0)
            coact_l[lyr] = int(coact.sum().item())

            if ps == "minimal":
                down_m_l = torch.zeros_like(emod.down_proj, dtype=torch.bool, device="cpu")
                gu_m_l = torch.zeros_like(emod.gate_up_proj, dtype=torch.bool, device="cpu")
                d_mass_l = 0.0
                gu_mass_l = 0.0

            for e_idx in range(E):
                if not bool(coact[e_idx].item()):
                    continue
                wd = emod.down_proj[e_idx].detach().abs().float()
                td = topk_bool_mask(wd * d_emid[lyr][e_idx].to(dev).unsqueeze(0), KEEP_RATIO)
                tc = topk_bool_mask(wd * c_emid[lyr][e_idx].to(dev).unsqueeze(0), KEEP_RATIO)
                md = td & (~tc)
                nd_d, nt_d = int(md.sum().item()), int(td.sum().item())
                sm_k["experts.down_proj"] += nd_d
                sm_t["experts.down_proj"] += nt_d
                lm_k[lyr] += nd_d
                lm_t[lyr] += nt_d
                if ps == "minimal":
                    d_mass_l += float((wd * md).sum().item())
                    down_m_l[e_idx] = md.cpu()
                del wd, td, tc, md

                wgu = emod.gate_up_proj[e_idx].detach().abs().float()
                din_e = d_ein[lyr][e_idx].to(dev).unsqueeze(0)
                cin_e = c_ein[lyr][e_idx].to(dev).unsqueeze(0)
                wg, wu = wgu[:I], wgu[I:]
                tgd = topk_bool_mask(wg * din_e, KEEP_RATIO)
                tgc = topk_bool_mask(wg * cin_e, KEEP_RATIO)
                mg = tgd & (~tgc)
                tud = topk_bool_mask(wu * din_e, KEEP_RATIO)
                tuc = topk_bool_mask(wu * cin_e, KEEP_RATIO)
                mu = tud & (~tuc)

                sm_k["experts.gate_proj"] += int(mg.sum().item())
                sm_t["experts.gate_proj"] += int(tgd.sum().item())
                sm_k["experts.up_proj"] += int(mu.sum().item())
                sm_t["experts.up_proj"] += int(tud.sum().item())
                lm_k[lyr] += int(mg.sum().item()) + int(mu.sum().item())
                lm_t[lyr] += int(tgd.sum().item()) + int(tud.sum().item())
                if ps == "minimal":
                    mgu = torch.cat([mg, mu], dim=0)
                    gu_mass_l += float((wgu * mgu).sum().item())
                    gu_m_l[e_idx] = mgu.cpu()
                    del mgu
                del wgu, wg, wu, tgd, tgc, mg, tud, tuc, mu

            if ps == "minimal":
                min_exp_down_masks[lyr] = down_m_l
                min_exp_gateup_masks[lyr] = gu_m_l
                min_exp_down_mass[lyr] = d_mass_l
                min_exp_gateup_mass[lyr] = gu_mass_l

        dense_div_masks[ps] = div_cpu
        sep_by_ps_layer_dense[ps] = [round(100.0 * ld_k[l] / max(1, ld_t[l]), 2) for l in range(n_layers)]
        sep_by_ps_layer_moe[ps] = [round(100.0 * lm_k[l] / max(1, lm_t[l]), 2) for l in range(n_layers)]
        sep_by_ps_layer_total[ps] = [round(100.0 * (ld_k[l] + lm_k[l]) / max(1, ld_t[l] + lm_t[l]), 2) for l in range(n_layers)]
        sep_by_ps_submod[ps] = {sm: round(100.0 * sm_k[sm] / max(1, sm_t[sm]), 2) for sm in submod_list}
        coactive_by_ps[ps] = coact_l
        print(f"  [Audit {mkey}] prompt_set={ps} done (mean co-active experts={np.mean(coact_l):.1f}/{n_exp}).", flush=True)

    pairs = list(combinations(prompt_sets, 2))
    dense_names = list(dense_and_router_modules.keys())
    names_by_layer = [[] for _ in range(n_layers)]
    for n in dense_names:
        lyr, _ = parse_qwen_moe_layer_submod(n)
        if 0 <= lyr < n_layers:
            names_by_layer[lyr].append(n)

    pair_inter = {(p1, p2): [0] * n_layers for p1, p2 in pairs}
    pair_uni = {(p1, p2): [0] * n_layers for p1, p2 in pairs}
    for l in range(n_layers):
        for n in names_by_layer[l]:
            dev = dense_and_router_modules[n].weight.device
            gm = {ps: dense_div_masks[ps][n].to(dev, non_blocking=True) for ps in prompt_sets}
            for p1, p2 in pairs:
                m1, m2 = gm[p1], gm[p2]
                pair_inter[(p1, p2)][l] += int((m1 & m2).sum().item())
                pair_uni[(p1, p2)][l] += int((m1 | m2).sum().item())
            del gm

    mean_jacc_layer = [
        round(sum(100.0 * pair_inter[(p1, p2)][l] / max(1, pair_uni[(p1, p2)][l]) for p1, p2 in pairs) / len(pairs), 2)
        for l in range(n_layers)
    ]

    group_audit = {}
    for g in range(n_groups):
        sl = slice(g * 4, (g + 1) * 4)
        m_den = sum(sum(sep_by_ps_layer_dense[ps][sl]) / 4.0 for ps in prompt_sets) / len(prompt_sets)
        m_moe = sum(sum(sep_by_ps_layer_moe[ps][sl]) / 4.0 for ps in prompt_sets) / len(prompt_sets)
        m_tot = sum(sum(sep_by_ps_layer_total[ps][sl]) / 4.0 for ps in prompt_sets) / len(prompt_sets)
        group_audit[f"g{g}_L{g*4}-{g*4+3}"] = {
            "rel_depth_pct": f"{round(100*g*4/n_layers, 1)}-{round(100*(g*4+4)/n_layers, 1)}%",
            "dense_mean6_separation_pct": round(m_den, 2),
            "moe_experts_mean6_separation_pct": round(m_moe, 2),
            "total_mean6_separation_pct": round(m_tot, 2),
            "dense_mean15_jaccard_pct": round(sum(mean_jacc_layer[sl]) / 4.0, 2),
        }

    submod_mean6 = {
        sm: round(sum(sep_by_ps_submod[ps][sm] for ps in prompt_sets) / len(prompt_sets), 2)
        for sm in submod_list
    }

    geom_payload = {
        "group_audit": group_audit,
        "submod_mean6_separation_pct": submod_mean6,
        "submod_minimal_separation_pct": sep_by_ps_submod["minimal"],
        "layer_dense_mean_jaccard_pct": mean_jacc_layer,
        "layer_dense_separation_by_ps": sep_by_ps_layer_dense,
        "layer_moe_separation_by_ps": sep_by_ps_layer_moe,
        "layer_total_separation_by_ps": sep_by_ps_layer_total,
        "coactive_experts_by_ps": coactive_by_ps,
    }
    (out_dir / f"{mkey}_geometry_only.json").write_text(json.dumps(geom_payload, indent=2, ensure_ascii=False))
    print(f"\n=== [{mkey} Geometry Audit DONE in {time.time()-t_aud:.1f}s] ===", flush=True)
    print("Group Audit:", json.dumps(group_audit, indent=2), flush=True)
    print("Submodule Mean6 Separation (%):", json.dumps(submod_mean6, indent=2), flush=True)

    min_dense_masks = dense_div_masks["minimal"]
    del dense_div_masks
    gc.collect()

    dense_masses = {}
    for n in dense_names:
        wg = dense_and_router_modules[n].weight.detach()
        mg = min_dense_masks[n].to(wg.device, non_blocking=True)
        dense_masses[n] = float(wg[mg].abs().float().sum().item())
        del mg

    total_mass_all = sum(dense_masses.values()) + sum(min_exp_down_mass.values()) + sum(min_exp_gateup_mass.values())
    B_min_all = 0.5 * total_mass_all
    B_min_dense = 0.5 * sum(dense_masses.values())

    @contextlib.contextmanager
    def amplify_qwen_moe(mode: str):
        if mode == "base":
            yield 0.0, 0
            return

        saved_d: Dict[str, torch.Tensor] = {}
        saved_ed: Dict[int, torch.Tensor] = {}
        saved_egu: Dict[int, torch.Tensor] = {}
        touched = 0
        alpha_used = 0.0

        def apply_subset(t_layers: Set[int], d_submods: Set[str], inc_ed: bool, inc_egu: bool, target_B: float):
            nonlocal touched, alpha_used
            w_mass = sum(
                dense_masses[n] for n in dense_names
                if parse_qwen_moe_layer_submod(n)[0] in t_layers
                and parse_qwen_moe_layer_submod(n)[1] in d_submods
            )
            if inc_ed:
                w_mass += sum(min_exp_down_mass[l] for l in t_layers)
            if inc_egu:
                w_mass += sum(min_exp_gateup_mass[l] for l in t_layers)
            assert w_mass > 0, f"Zero mass for mode={mode}"
            alpha_used = target_B / w_mass

            for n, mod in dense_and_router_modules.items():
                lyr, sm = parse_qwen_moe_layer_submod(n)
                if lyr in t_layers and sm in d_submods:
                    dev = mod.weight.device
                    mg = min_dense_masks[n].to(dev)
                    saved_d[n] = mod.weight.data[mg].detach().cpu()
                    mod.weight.data[mg] = mod.weight.data[mg] * (1.0 + alpha_used)
                    touched += 1
                    del mg
            if inc_ed:
                for l in t_layers:
                    emod = expert_modules[l]
                    dev = emod.down_proj.device
                    md = min_exp_down_masks[l].to(dev)
                    saved_ed[l] = emod.down_proj.data[md].detach().cpu()
                    emod.down_proj.data[md] = emod.down_proj.data[md] * (1.0 + alpha_used)
                    touched += 1
                    del md
            if inc_egu:
                for l in t_layers:
                    emod = expert_modules[l]
                    dev = emod.gate_up_proj.device
                    mgu = min_exp_gateup_masks[l].to(dev)
                    saved_egu[l] = emod.gate_up_proj.data[mgu].detach().cpu()
                    emod.gate_up_proj.data[mgu] = emod.gate_up_proj.data[mgu] * (1.0 + alpha_used)
                    touched += 1
                    del mgu

        try:
            with torch.no_grad():
                if mode in ("global_0.25", "global_1.00"):
                    alpha_used = 0.25 if mode == "global_0.25" else 1.00
                    for n, mod in dense_and_router_modules.items():
                        dev = mod.weight.device
                        mg = min_dense_masks[n].to(dev)
                        saved_d[n] = mod.weight.data[mg].detach().cpu()
                        mod.weight.data[mg] = mod.weight.data[mg] * (1.0 + alpha_used)
                        touched += 1
                        del mg
                    for l in range(n_layers):
                        emod = expert_modules[l]
                        dev = emod.down_proj.device
                        md = min_exp_down_masks[l].to(dev)
                        saved_ed[l] = emod.down_proj.data[md].detach().cpu()
                        emod.down_proj.data[md] = emod.down_proj.data[md] * (1.0 + alpha_used)
                        del md
                        mgu = min_exp_gateup_masks[l].to(dev)
                        saved_egu[l] = emod.gate_up_proj.data[mgu].detach().cpu()
                        emod.gate_up_proj.data[mgu] = emod.gate_up_proj.data[mgu] * (1.0 + alpha_used)
                        del mgu
                        touched += 2
                elif mode == "last4_all_0.25B":
                    apply_subset(last4_layers, set(submod_list), True, True, 0.25 * B_min_all)
                elif mode == "peak_gate_up_0.25B":
                    apply_subset(peak_layers, dense_readers, False, True, 0.25 * B_min_all)
                elif mode == "peak_non_expert_writers_0.5B":
                    # Only non-routed writers (self_attn.o_proj on 30B; shared_expert.down_proj + o_proj + out_proj on 35B)
                    apply_subset(peak_layers, dense_writers, False, False, 0.50 * B_min_dense)
                elif mode == "peak_all_writers_0.15B":
                    apply_subset(peak_layers, dense_writers, True, False, 0.15 * B_min_all)
                elif mode == "peak_all_writers_0.25B":
                    apply_subset(peak_layers, dense_writers, True, False, 0.25 * B_min_all)
                elif mode == "peak_experts_down_0.15B":
                    apply_subset(peak_layers, set(), True, False, 0.15 * B_min_all)
                elif mode == "peak_experts_down_0.25B":
                    apply_subset(peak_layers, set(), True, False, 0.25 * B_min_all)
                else:
                    raise ValueError(mode)

            yield round(float(alpha_used), 3), touched
        finally:
            with torch.no_grad():
                for n, orig_c in saved_d.items():
                    dev = dense_and_router_modules[n].weight.device
                    mg = min_dense_masks[n].to(dev)
                    dense_and_router_modules[n].weight.data[mg] = orig_c.to(dev)
                    del mg
                for l, orig_c in saved_ed.items():
                    dev = expert_modules[l].down_proj.device
                    md = min_exp_down_masks[l].to(dev)
                    expert_modules[l].down_proj.data[md] = orig_c.to(dev)
                    del md
                for l, orig_c in saved_egu.items():
                    dev = expert_modules[l].gate_up_proj.device
                    mgu = min_exp_gateup_masks[l].to(dev)
                    expert_modules[l].gate_up_proj.data[mgu] = orig_c.to(dev)
                    del mgu

    cond_list = [
        ("base_T1.0", "base"),
        ("orig_global_0.25", "global_0.25"),
        ("orig_global_1.00", "global_1.00"),
        ("last4_all_0.25B", "last4_all_0.25B"),
        ("midlate_gate_up_0.25B", "peak_gate_up_0.25B"),
        ("midlate_non_expert_writers_0.5B", "peak_non_expert_writers_0.5B"),
        ("midlate_all_writers_0.15B", "peak_all_writers_0.15B"),
        ("midlate_all_writers_0.25B", "peak_all_writers_0.25B"),
        ("midlate_experts_down_0.15B", "peak_experts_down_0.15B"),
        ("midlate_experts_down_0.25B", "peak_experts_down_0.25B"),
    ]

    print(f"\n=== [{mkey} Benchmark] Paired DAT + AUT + 5-seed MMLU across {len(cond_list)} conditions ===", flush=True)
    bench_results = {}
    aut_generations = {}
    base_dat_raw = None
    base_word_sets = None
    base_mmlu_seeds = None

    for cid, mode in cond_list:
        tc = time.time()
        with amplify_qwen_moe(mode) as (max_a, n_mod):
            dat_res = eval_dat_paired(
                model, tokenizer, embeddings, valid_vocab, ranks,
                n_samples=100, batch_size=20, temperature=1.0, base_word_sets=base_word_sets,
            )
            aut_metrics, aut_texts = eval_aut_and_save(model, tokenizer, embeddings, temperature=1.0)
            mmlu_res = eval_mmlu_5seeds_generic(model, tokenizer, seed_sets, eff_bs=8)

        aut_generations[cid] = aut_texts
        if cid == "base_T1.0":
            base_dat_raw = dat_res["raw_scores"]
            base_word_sets = [set(ws) for ws in dat_res["words_per_sample"]]
            base_mmlu_seeds = mmlu_res["seed_accs_pct"]
            paired_dat = {"paired_n": dat_res["valid_n"], "delta": 0.0, "ci95": [0.0, 0.0]}
            d_mmlu, d_mmlu_sem = 0.0, 0.0
        else:
            paired_dat = paired_bootstrap_ci(base_dat_raw, dat_res["raw_scores"])
            diffs_m = [a - b for a, b in zip(mmlu_res["seed_accs_pct"], base_mmlu_seeds)]
            d_mmlu = round(float(np.mean(diffs_m)), 2)
            d_mmlu_sem = round(float(np.std(diffs_m, ddof=1) / np.sqrt(len(diffs_m))), 2)

        mmlu_res["delta_vs_base_pp"] = d_mmlu
        mmlu_res["delta_sem_pp"] = d_mmlu_sem

        bench_results[cid] = {
            "temperature": 1.0,
            "touched_modules": n_mod,
            "max_alpha": max_a,
            "dat": {k: v for k, v in dat_res.items() if k not in ("raw_scores", "words_per_sample")},
            "paired_dat_vs_base": paired_dat,
            "aut": aut_metrics,
            "mmlu": mmlu_res,
        }
        d_str = f"{paired_dat['delta']:+.2f}" if paired_dat["delta"] is not None else "N/A"
        print(
            f"[{mkey} | {cid:32s}] ({time.time()-tc:4.1f}s) mod={n_mod:3d} a={max_a:4.2f} | "
            f"DAT={dat_res['mean_dat']} (Δ={d_str} {paired_dat['ci95']}, n={dat_res['valid_n']}) | "
            f"AUT_orig={aut_metrics['aut_originality']:.4f} flex={aut_metrics['aut_flexibility_clusters']:.2f} | "
            f"MMLU={mmlu_res['mean_acc_pct']:.2f}% (Δ={d_mmlu:+.2f}±{d_mmlu_sem:.2f}pp)",
            flush=True,
        )

    full_payload = {
        "model": model_path,
        "num_layers": n_layers,
        "num_experts": n_exp,
        "architecture": arch_desc,
        "geometry_audit": geom_payload,
        "benchmark": bench_results,
    }
    (out_dir / f"{mkey}_summary.json").write_text(json.dumps(full_payload, indent=2, ensure_ascii=False))
    (out_dir / "aut_generations.json").write_text(json.dumps(aut_generations, indent=2, ensure_ascii=False))
    print(f"=== [{mkey}] Generation & Benchmark COMPLETE in {time.time()-t0:.1f}s! ===", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["qwen3_30b_a3b", "qwen35_35b_a3b"], required=True)
    args = parser.parse_args()

    embeddings, valid_vocab, ranks = load_fast_glove_and_ranks(
        DATA_DIR / "words.txt", DATA_DIR / "glove.840B.300d.txt"
    )
    seed_sets = build_mmlu_5seeds(n_per_seed=500, n_seeds=5)
    run_single_qwen_moe(args.model, embeddings, valid_vocab, ranks, seed_sets)


if __name__ == "__main__":
    main()
