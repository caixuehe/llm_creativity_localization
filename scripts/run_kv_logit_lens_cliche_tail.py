"""Clean BPE word-boundary Logit Lens & Output Vocabulary Projection:
Directly measures:
1) On 50 Open-Ended Divergent Word-Choice Contexts (1st DAT noun + 29 comma-ended 3rd-noun prefixes
   WITHOUT trailing space + 20 '1.'-ended AUT prefixes WITHOUT trailing space):
   - Probability assigned to the Base model's Top-1..Top-10 Cliché Tokens (individually r=1..20 and grouped:
     Rank 1, Ranks 2-5, Ranks 6-10, Ranks 11-50, Ranks 51-200, Ranks 201+)
   - Layer-by-layer Logit Lens probability mass on Base's Top-10 Cliché Tokens across layers l=0..L-1
   - Concrete decoded top tokens on DAT prompt start for human-interpretable inspection.
2) On 100 Deterministic 5-shot MMLU Factual Questions:
   - Mean probability on [Ground-Truth Correct Option, Distractor #1, Distractor #2, Distractor #3]
   - Layer-by-layer Logit Lens probability on Ground-Truth Correct Option across layers l=0..L-1.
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

import numpy as np
import torch
torch.set_num_threads(8)
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/data/bowen/cxhe/creativityneuro/src")
sys.path.insert(0, "/data/bowen/cxhe/creativityneuro")
from scripts.run_exp_b_logit_lens_and_caa import (
    MODELS_CFG,
    CHOICES,
    DAT_PROMPT,
    AUT_SYSTEM,
    AUT_USER_TMPL,
    AUT_OBJECTS_TYPICAL,
    apply_tpl,
    build_mmlu_5seeds,
    compute_minimal_masks_and_masses,
    amplify_per_module,
    make_layer_alphas,
)

OUT_PATH = Path("/data/bowen/cxhe/creativityneuro/runs/exp_b_mech_and_caa/kv_cliche_tail_projection.json")

# 29 clean comma-ended BPE prefixes (NO trailing space, so next token is ' <noun>')
CLEAN_DAT_PREFIXES = [
    "",  # 1st noun right after prompt!
    "ocean, hammer,",
    "apple, clock,",
    "mountain, violin,",
    "table, cloud,",
    "chair, thunder,",
    "book, river,",
    "candle, rocket,",
    "forest, mirror,",
    "bicycle, dream,",
    "compass, honey,",
    "volcano, whisper,",
    "pillow, justice,",
    "lantern, glacier,",
    "feather, engine,",
    "desert, symphony,",
    "anchor, butterfly,",
    "castle, oxygen,",
    "diamond, laughter,",
    "bridge, shadow,",
    "harbor, telescope,",
    "guitar, snow,",
    "carpet, planet,",
    "spoon, storm,",
    "window, courage,",
    "garden, magnet,",
    "bread, comet,",
    "shoe, melody,",
    "stone, silence,",
    "train,sunset,",
]


@torch.inference_mode()
def analyze_model(mkey: str, mmlu_100):
    cfg = MODELS_CFG[mkey]
    t0 = time.time()
    print(f"\n=== Analyzing {cfg['label']} ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg["path"], local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        cfg["path"], dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
    )
    model.eval()
    dev = model.get_input_embeddings().weight.device
    n_layers = cfg["n_layers"]

    linear_modules = {
        name: mod for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and "layers." in name
    }
    linear_names = list(linear_modules.keys())
    min_masks, min_masses = compute_minimal_masks_and_masses(model, tokenizer, linear_modules)
    B_min = 0.5 * sum(min_masses.values())

    # Build 50 clean BPE word-choice open-ended prompts (NO trailing space!)
    dat_base = apply_tpl(tokenizer, [{"role": "user", "content": DAT_PROMPT}])
    open_prompts = [dat_base + pref for pref in CLEAN_DAT_PREFIXES]
    for obj, _ in AUT_OBJECTS_TYPICAL:
        p = apply_tpl(tokenizer, [{"role": "system", "content": AUT_SYSTEM}, {"role": "user", "content": AUT_USER_TMPL.format(obj=obj)}])
        open_prompts.append(p + "1.")

    space_ids = [tokenizer.encode(" " + c, add_special_tokens=False)[-1] for c in CHOICES]
    bare_ids = [tokenizer.encode(c, add_special_tokens=False)[-1] for c in CHOICES]

    configs = [
        ("base_T1.0", {}),
        ("midlate_gate_up_0.5B", make_layer_alphas(linear_names, min_masses, B_min, cfg["peak_layers"], {"gate_proj", "up_proj"}, 0.50)),
        ("midlate_down_0.5B", make_layer_alphas(linear_names, min_masses, B_min, cfg["peak_layers"], {"down_proj"}, 0.50)),
        ("midlate_writers_0.5B", make_layer_alphas(linear_names, min_masses, B_min, cfg["peak_layers"], {"down_proj", "o_proj"}, 0.50)),
        ("orig_global_1.00", {n: 1.00 for n in linear_names}),
    ]

    # Step 1: Under base_T1.0, find the exact sorted token indices at final layer for every open-ended prompt!
    base_sorted_idx = None  # [50, V] or top-1000 indices [50, 1000]
    out_res = {}

    orig_s = tokenizer.padding_side
    tokenizer.padding_side = "left"

    for cid, amap in configs:
        ctx = amplify_per_module(linear_modules, min_masks, amap) if amap else contextlib.nullcontext()
        with ctx:
            # --- A. Open-Ended 50 clean word-choice contexts ---
            rank_probs_top30 = np.zeros(30, dtype=np.float64)
            bucket_probs = {
                "rank_1_cliche": 0.0,
                "rank_2_to_5_cliche": 0.0,
                "rank_6_to_10_cliche": 0.0,
                "top10_cliche_total": 0.0,
                "rank_11_to_50_midtail": 0.0,
                "rank_51_to_200_longtail": 0.0,
                "rank_201_plus_longtail": 0.0,
            }
            layer_base_top10_mass = np.zeros(n_layers, dtype=np.float64)
            layer_longtail_mass = np.zeros(n_layers, dtype=np.float64)
            final_entropy_list = []
            example_top10_words = []

            all_final_probs = []
            all_layer_probs_top10 = [[] for _ in range(n_layers)]

            bs = 10
            for i in range(0, len(open_prompts), bs):
                batch = open_prompts[i : i + bs]
                layer_h = {}
                hooks = []
                for l in range(n_layers):
                    def mh(idx):
                        def fn(m, inp, out):
                            t = out[0] if isinstance(out, tuple) else out
                            layer_h[idx] = t[:, -1, :].detach()
                        return fn
                    hooks.append(model.model.layers[l].register_forward_hook(mh(l)))
                try:
                    enc = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
                    model.model(**enc, use_cache=False)
                finally:
                    for h in hooks:
                        h.remove()

                # Final layer full probabilities
                p_final = torch.softmax(model.lm_head(model.model.norm(layer_h[n_layers - 1])).float(), dim=-1).cpu()
                all_final_probs.append(p_final)

                if cid == "base_T1.0" and i == 0:
                    # Save batch 0layer_h later after base_sorted_idx is set? Better: compute base_sorted_idx right here per batch!
                    pass

                # Store layerwise h on CPU [n_layers, B, H] (~1.4 MB) so we can project base's top-10 tokens per layer!
                for l in range(n_layers):
                    all_layer_probs_top10[l].append(layer_h[l].cpu())

            p_final_all = torch.cat(all_final_probs, dim=0)  # [50, V]
            if cid == "base_T1.0":
                # Sort descending per prompt to define Base's exact Rank 1..200 tokens!
                base_top200_idx = torch.topk(p_final_all, k=200, dim=-1).indices  # [50, 200]

            # Record concrete decoded words on prompt 1 ("ocean, hammer,")
            ex_p_idx = 1
            for r_i in range(10):
                tid = int(base_top200_idx[ex_p_idx, r_i].item())
                example_top10_words.append({
                    "rank": r_i + 1,
                    "token": tokenizer.decode([tid]),
                    "prob_pct": round(100.0 * float(p_final_all[ex_p_idx, tid].item()), 3),
                })

            # Gather probabilities at Base's Rank 1..200 tokens!
            gathered_200 = torch.gather(p_final_all, dim=-1, index=base_top200_idx).numpy() * 100.0  # [50, 200] in %
            rank_probs_top30 = gathered_200[:, :30].mean(axis=0)
            bucket_probs["rank_1_cliche"] = round(float(gathered_200[:, 0].mean()), 2)
            bucket_probs["rank_2_to_5_cliche"] = round(float(gathered_200[:, 1:5].sum(axis=-1).mean()), 2)
            bucket_probs["rank_6_to_10_cliche"] = round(float(gathered_200[:, 5:10].sum(axis=-1).mean()), 2)
            bucket_probs["top10_cliche_total"] = round(float(gathered_200[:, :10].sum(axis=-1).mean()), 2)
            bucket_probs["rank_11_to_50_midtail"] = round(float(gathered_200[:, 10:50].sum(axis=-1).mean()), 2)
            bucket_probs["rank_51_to_200_longtail"] = round(float(gathered_200[:, 50:200].sum(axis=-1).mean()), 2)
            bucket_probs["rank_201_plus_longtail"] = round(float(100.0 - gathered_200.sum(axis=-1).mean()), 2)

            lp_f = torch.log(p_final_all + 1e-12)
            final_ent = float((-(p_final_all * lp_f).sum(dim=-1)).mean().item())

            # Layerwise Logit Lens mass on Base's Top-10 Cliché Tokens vs Long-Tail (Rank > 10)!
            base_top10_gpu = base_top200_idx[:, :10].to(dev)
            for l in range(n_layers):
                h_l_all = torch.cat(all_layer_probs_top10[l], dim=0).to(dev)  # [50, H]
                p_l = torch.softmax(model.lm_head(model.model.norm(h_l_all)).float(), dim=-1)
                top10_m = torch.gather(p_l, dim=-1, index=base_top10_gpu).sum(dim=-1).mean().item() * 100.0
                layer_base_top10_mass[l] = top10_m
                layer_longtail_mass[l] = 100.0 - top10_m
                del h_l_all, p_l

            # --- B. Deterministic MMLU 100 Factual Questions ---
            # Normalize over the 4 options (or raw vocab probability on 4 options AND normalized 4-choice probability)
            corr_norm_prob = np.zeros(n_layers, dtype=np.float64)
            final_4choice_sorted = np.zeros(4, dtype=np.float64)  # [Correct, Distractor1, Distractor2, Distractor3]
            final_raw_corr_prob = 0.0

            for i in range(0, len(mmlu_100), bs):
                b_items = mmlu_100[i : i + bs]
                bp = [it[0] for it in b_items]
                ans = [it[1] for it in b_items]
                lh_m = {}
                hooks = []
                for l in range(n_layers):
                    def mh(idx):
                        def fn(m, inp, out):
                            t = out[0] if isinstance(out, tuple) else out
                            lh_m[idx] = t[:, -1, :].detach()
                        return fn
                    hooks.append(model.model.layers[l].register_forward_hook(mh(l)))
                try:
                    enc = tokenizer(bp, return_tensors="pt", padding=True, truncation=True, max_length=1536, add_special_tokens=True).to(dev)
                    model.model(**enc, use_cache=False)
                finally:
                    for h in hooks:
                        h.remove()

                for l in range(n_layers):
                    logits_l = model.lm_head(model.model.norm(lh_m[l])).float()
                    c_logits = torch.logaddexp(logits_l[:, space_ids], logits_l[:, bare_ids])  # [B, 4]
                    c_probs = torch.softmax(c_logits, dim=-1).cpu().numpy() * 100.0
                    for bi, y_true in enumerate(ans):
                        corr_norm_prob[l] += c_probs[bi, y_true]
                        if l == n_layers - 1:
                            p_all_v = torch.softmax(logits_l[bi], dim=-1)
                            raw_c = float((p_all_v[space_ids[y_true]] + p_all_v[bare_ids[y_true]]).item()) * 100.0
                            final_raw_corr_prob += raw_c
                            others = sorted([c_probs[bi, c_i] for c_i in range(4) if c_i != y_true], reverse=True)
                            final_4choice_sorted[0] += c_probs[bi, y_true]
                            final_4choice_sorted[1] += others[0]
                            final_4choice_sorted[2] += others[1]
                            final_4choice_sorted[3] += others[2]

            N_m = len(mmlu_100)
            corr_norm_prob /= N_m
            final_4choice_sorted /= N_m
            final_raw_corr_prob /= N_m

        out_res[cid] = {
            "open_ended_50_clean": {
                "final_entropy_nats": round(final_ent, 4),
                "buckets_pct": bucket_probs,
                "rank_1_to_30_prob_pct": [round(float(x), 3) for x in rank_probs_top30],
                "layer_base_top10_cliche_mass_pct": [round(float(x), 2) for x in layer_base_top10_mass],
                "layer_longtail_mass_pct": [round(float(x), 2) for x in layer_longtail_mass],
                "example_ocean_hammer_top10": example_top10_words,
            },
            "mmlu_100_factual": {
                "final_4choice_probs_pct": {
                    "correct_option": round(float(final_4choice_sorted[0]), 2),
                    "distractor_1": round(float(final_4choice_sorted[1]), 2),
                    "distractor_2": round(float(final_4choice_sorted[2]), 2),
                    "distractor_3": round(float(final_4choice_sorted[3]), 2),
                },
                "final_raw_vocab_correct_prob_pct": round(float(final_raw_corr_prob), 2),
                "layer_correct_choice_prob_pct": [round(float(x), 2) for x in corr_norm_prob],
            },
        }
        print(
            f"  [{cfg['label']} | {cid:22s}] "
            f"Open BaseTop10={bucket_probs['top10_cliche_total']:5.2f}% | LongTail(>10)={100-bucket_probs['top10_cliche_total']:5.2f}% (H={final_ent:.2f}) || "
            f"MMLU Correct={final_4choice_sorted[0]:5.2f}% (D1={final_4choice_sorted[1]:4.2f}%, D2={final_4choice_sorted[2]:4.2f}%, D3={final_4choice_sorted[3]:4.2f}%)",
            flush=True,
        )

    tokenizer.padding_side = orig_s
    del model, linear_modules, min_masks
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Finished {cfg['label']} in {time.time()-t0:.1f}s.", flush=True)
    return out_res


def main():
    seed_sets = build_mmlu_5seeds(n_per_seed=500, n_seeds=1)
    mmlu_100 = seed_sets[0][:100]
    payload = {
        "qwen3_8b": analyze_model("qwen3_8b", mmlu_100),
        "llama31_8b": analyze_model("llama31_8b", mmlu_100),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
