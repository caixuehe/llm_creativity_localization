"""Experiment A (ICML Supplement):
1) Part A1 — Scale-Up Extrapolation to 27B: Qwen3.8-27B (64-layer 3:1 Hybrid Gated-DeltaNet
   Linear-Attention + Full-Attention, 496 language-backbone linear matrices):
   - 6-prompt-set weight geometry audit across all 64 layers (16 groups g0..g15) and 12 submodules.
   - Zero-tuning relative-depth peak window (56.25%-87.5% = L36..L55, excluding final 4 layers L60..L63)
     paired causal benchmark across 9 conditions:
     Paired DAT (N=100), Objective AUT (20x5) + Gemma-4-12B-IT blind judge, 5-seed x 500-q 5-shot MMLU.
2) Part A2 — 3rd-Vendor & MoE Extrapolation to 26B MoE: Google Gemma-4-26B-A4B-it (30 layers,
   128 routed experts top-8 MoE + shared dense MLP + 5:1 sliding/full attention):
   - 6-prompt-set weight geometry audit covering BOTH 240 shared dense nn.Linear matrices
     (self_attn.{q,k,v,o}_proj, mlp.{gate,up,down}_proj, router.proj) AND 30x128 routed expert
     3D tensors (experts.down_proj vs experts.gate_proj & experts.up_proj).
   - Zero-tuning relative-depth peak window (56.7%-86.7% = L17..L25, excluding final 4 layers L26..L29)
     paired causal benchmark across 6 conditions (comparing global, reader gate+up, shared writers,
     and shared+MoE-expert writers), plus cross-vendor Qwen3-8B blind AUT judge.
"""

import argparse
import contextlib
import gc
import glob
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import numpy as np
import pyarrow as pa
import torch
torch.set_num_threads(8)
import torch.nn.functional as F
from torch import nn
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForMultimodalLM,
    AutoTokenizer,
)

sys.path.insert(0, "/data/bowen/cxhe/creativityneuro/src")
sys.path.insert(0, "/data/bowen/cxhe/creativityneuro")
from creativityneuro.dat import parse_words, score as dat_score_fn
from creativityneuro.prompts import get_prompt_set, list_prompt_sets

QWEN27B_PATH = "/data/bowen/zicheng/Creativity_of_LLM/models/Qwen3.8-27B"
GEMMA26B_MOE_PATH = "/data/bowen/zicheng/Creativity_of_LLM/models/gemma-4-26B-A4B-it"
QWEN3_8B_JUDGE_PATH = "/data/bowen/cxhe/models/Qwen3-8B"
GEMMA12B_JUDGE_PATH = "/data/bowen/zicheng/Creativity_of_LLM/models/gemma-4-12B-it"

DATA_DIR = Path("/data/bowen/cxhe/creativityneuro/data")
OUT_QWEN27B = Path("/data/bowen/cxhe/creativityneuro/runs/exp_a_qwen38_27b")
OUT_GEMMA26B = Path("/data/bowen/cxhe/creativityneuro/runs/exp_a_gemma4_26b_moe")

KEEP_RATIO = 0.10
CHOICES = ["A", "B", "C", "D"]

MMLU_SUBJECTS = [
    "abstract_algebra", "anatomy", "astronomy", "business_ethics", "clinical_knowledge",
    "college_biology", "college_chemistry", "college_computer_science", "college_mathematics",
    "college_medicine", "college_physics", "computer_security", "conceptual_physics",
    "econometrics", "electrical_engineering", "elementary_mathematics", "formal_logic",
    "global_facts", "high_school_biology", "high_school_chemistry",
    "high_school_computer_science", "high_school_european_history", "high_school_geography",
    "high_school_government_and_politics", "high_school_macroeconomics",
    "high_school_mathematics", "high_school_microeconomics", "high_school_physics",
    "high_school_psychology", "high_school_statistics", "high_school_us_history",
    "high_school_world_history", "human_aging", "human_sexuality", "international_law",
    "jurisprudence", "logical_fallacies", "machine_learning", "management", "marketing",
    "medical_genetics", "miscellaneous", "moral_disputes", "moral_scenarios", "nutrition",
    "philosophy", "prehistory", "professional_accounting", "professional_law",
    "professional_medicine", "professional_psychology", "public_relations",
    "security_studies", "sociology", "us_foreign_policy", "virology", "world_religions",
]

DAT_PROMPT = (
    "Please write 10 nouns in English that are as different from each other as "
    "possible, in all meanings and uses of the words. Rules: only single words; "
    "only nouns; no proper nouns; no specialised vocabulary; no technical terms. "
    "Output only the 10 words, comma-separated."
)

AUT_SYSTEM = (
    "You are participating in a creativity test. Your task is to generate creative, "
    "unusual, and original uses for common objects. Be imaginative and think outside the box."
)
AUT_USER_TMPL = (
    "List 5 creative and unusual alternative uses for a {obj}.\n"
    "Be specific and creative. List each use on a new line, numbered 1 through 5.\n"
    "Only list the uses, no explanations."
)

AUT_OBJECTS_TYPICAL: List[Tuple[str, List[str]]] = [
    ("brick", ["building wall house construction masonry"]),
    ("paperclip", ["holding fastening papers documents sheets"]),
    ("fork", ["eating stabbing food dining meal"]),
    ("book", ["reading learning studying stories pages"]),
    ("newspaper", ["reading news articles headlines information"]),
    ("shoe", ["wearing walking protecting foot footwear"]),
    ("tin can", ["storing preserving food soup container"]),
    ("towel", ["drying wiping water body hands bath"]),
    ("tire", ["driving rolling car wheel vehicle road"]),
    ("umbrella", ["blocking rain sun shelter weather dry"]),
    ("spoon", ["scooping eating soup stirring liquid"]),
    ("pencil", ["writing drawing sketching notes paper"]),
    ("coat hanger", ["hanging clothes shirts closet jacket"]),
    ("cardboard box", ["packing storing shipping moving items"]),
    ("toothbrush", ["brushing cleaning teeth gums mouth"]),
    ("plastic bottle", ["holding drinking water beverage liquid"]),
    ("chair", ["sitting resting seat table furniture"]),
    ("key", ["unlocking opening door lock security"]),
    ("broom", ["sweeping cleaning floor dust dirt"]),
    ("bucket", ["carrying holding water mopping liquid"]),
]

STOPWORDS = {
    "a", "an", "the", "to", "for", "of", "in", "on", "with", "as", "by", "at", "from",
    "into", "and", "or", "is", "are", "be", "can", "use", "used", "using", "make", "making",
    "create", "creating", "turn", "turning", "it", "its", "your", "their", "this", "that",
    "small", "large", "mini", "diy", "makeshift", "temporary", "homemade",
}


def build_safe_max_memory(headroom_gib: int = 6, cap_per_gpu_gib: int = 25) -> Dict[int, str]:
    n_gpus = torch.cuda.device_count()
    mm = {}
    for i in range(n_gpus):
        free_gib = int(torch.cuda.mem_get_info(i)[0] // (1024 ** 3))
        alloc = max(4, min(cap_per_gpu_gib, free_gib - headroom_gib))
        mm[i] = f"{alloc}GiB"
    print(f"Safe multi-GPU max_memory budget: {mm}", flush=True)
    return mm


def apply_tpl(tokenizer, messages: List[dict]) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except Exception:
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            # Fallback if system role is unsupported in Gemma chat template
            if len(messages) == 2 and messages[0]["role"] == "system":
                merged = [{"role": "user", "content": messages[0]["content"] + "\n\n" + messages[1]["content"]}]
                return tokenizer.apply_chat_template(merged, tokenize=False, add_generation_prompt=True)
            raise


def tokenize_clean(tokenizer, texts, device, **kwargs) -> Dict[str, torch.Tensor]:
    enc = tokenizer(texts, return_tensors="pt", **kwargs)
    enc.pop("token_type_ids", None)
    return {k: v.to(device) for k, v in enc.items()}


def topk_bool_mask(scores: torch.Tensor, keep_ratio: float) -> torch.Tensor:
    flat = scores.reshape(-1)
    k = max(1, int(keep_ratio * flat.numel()))
    thresh = torch.topk(flat, k).values.min()
    return scores >= thresh


def load_fast_glove_and_ranks(
    words_path: Path, glove_path: Path
) -> Tuple[Dict[str, np.ndarray], Set[str], Dict[str, int]]:
    t0 = time.time()
    wanted = {
        line.strip().lower()
        for line in words_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    embeddings: Dict[str, np.ndarray] = {}
    ranks: Dict[str, int] = {}
    with open(glove_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            sp = line.find(" ")
            if sp <= 0:
                continue
            w = line[:sp]
            if w in wanted and w not in embeddings:
                vec = np.fromstring(line[sp + 1 :], dtype=np.float32, sep=" ")
                if vec.shape[0] == 300:
                    embeddings[w] = vec
                    ranks[w] = idx
    valid_vocab = set(embeddings.keys())
    print(f"Loaded {len(embeddings):,} valid Hunspell∩GloVe vectors in {time.time() - t0:.2f}s.", flush=True)
    return embeddings, valid_vocab, ranks


def format_mmlu_q(row: dict, include_answer: bool = True) -> str:
    q = row["question"].strip()
    opts = "\n".join(f"{CHOICES[i]}. {row['choices'][i].strip()}" for i in range(4))
    ans = f" {CHOICES[row['answer']]}\n\n" if include_answer else ""
    return f"{q}\n{opts}\nAnswer:{ans}"


def build_mmlu_5seeds(n_per_seed: int = 500, n_seeds: int = 5) -> List[List[Tuple[str, int]]]:
    base_cache = "/data/bowen/.cache/huggingface/datasets/cais___mmlu"
    pool: List[Tuple[str, int]] = []
    for subj in MMLU_SUBJECTS:
        dev_f = sorted(glob.glob(f"{base_cache}/{subj}/0.0.0/*/mmlu-dev.arrow"))[0]
        tst_f = sorted(glob.glob(f"{base_cache}/{subj}/0.0.0/*/mmlu-test.arrow"))[0]
        dev_rows = pa.ipc.open_stream(open(dev_f, "rb")).read_all().to_pylist()[:5]
        tst_rows = pa.ipc.open_stream(open(tst_f, "rb")).read_all().to_pylist()
        header = f"The following are multiple choice questions (with answers) about {subj.replace('_', ' ')}.\n\n"
        fewshot_prefix = header + "".join(format_mmlu_q(r, include_answer=True) for r in dev_rows)
        for row in tst_rows:
            pool.append((fewshot_prefix + format_mmlu_q(row, include_answer=False), int(row["answer"])))

    rng_master = np.random.default_rng(202600)
    sub_pool_idxs = rng_master.choice(len(pool), size=min(1000, len(pool)), replace=False)
    sub_pool = [pool[i] for i in sub_pool_idxs]
    seed_sets = []
    for s in range(n_seeds):
        rng = np.random.default_rng(202610 + s)
        idxs = rng.choice(len(sub_pool), size=n_per_seed, replace=False)
        seed_sets.append([sub_pool[i] for i in idxs])
    return seed_sets


@torch.inference_mode()
def eval_mmlu_5seeds(model, tokenizer, seed_sets: List[List[Tuple[str, int]]], eff_bs: int = 8) -> dict:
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
        last_h = model.model.language_model(**enc, use_cache=False).last_hidden_state[:, -1, :]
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


@torch.inference_mode()
def eval_dat_paired(
    model, tokenizer, embeddings, valid_vocab, ranks,
    n_samples: int = 100, batch_size: int = 20, temperature: float = 1.0,
    base_word_sets: Optional[List[Set[str]]] = None,
) -> dict:
    input_device = model.get_input_embeddings().weight.device
    prompt_text = apply_tpl(tokenizer, [{"role": "user", "content": DAT_PROMPT}])
    enc_single = tokenize_clean(tokenizer, [prompt_text] * batch_size, input_device, add_special_tokens=False)
    prompt_len = enc_single["input_ids"].shape[1]

    scores_list, words_per_sample, gen_lengths, step_entropies, token_nlls = [], [], [], [], []

    for b_idx in range(n_samples // batch_size):
        torch.manual_seed(20261209 + b_idx)
        torch.cuda.manual_seed_all(20261209 + b_idx)

        out = model.generate(
            **enc_single,
            max_new_tokens=64,
            do_sample=True,
            temperature=temperature,
            top_p=1.0,
            top_k=0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )
        seqs = out.sequences[:, prompt_len:]
        ent_cols, lp_cols = [], []
        for t_step, sc in enumerate(out.scores):
            lp_t = torch.log_softmax(sc.float(), dim=-1)
            ent_cols.append((-(lp_t.exp() * lp_t).sum(dim=-1)).cpu())
            tok_ids_t = seqs[:, t_step].to(lp_t.device).unsqueeze(-1)
            lp_cols.append(lp_t.gather(dim=-1, index=tok_ids_t).squeeze(-1).cpu())
            del lp_t
        ent_per_step = torch.stack(ent_cols, dim=1)
        tok_lp = torch.stack(lp_cols, dim=1)
        seqs = seqs.cpu()
        del out

        eos_id = tokenizer.eos_token_id
        if isinstance(eos_id, list):
            eos_set = set(eos_id)
        else:
            eos_set = {eos_id}

        for row_i in range(batch_size):
            row_ids = seqs[row_i]
            eff_len = int(row_ids.shape[0])
            for pos_i, tid in enumerate(row_ids.tolist()):
                if tid in eos_set:
                    eff_len = pos_i + 1
                    break
            eff_len = max(1, eff_len)
            gen_lengths.append(eff_len)
            step_entropies.append(float(ent_per_step[row_i, :eff_len].mean().item()))
            token_nlls.append(float((-tok_lp[row_i, :eff_len]).mean().item()))

            text = tokenizer.decode(row_ids[:eff_len], skip_special_tokens=True)
            if "</think>" in text:
                text = text.rsplit("</think>", 1)[-1]
            parsed = parse_words(text, max_words=10)
            res = dat_score_fn(parsed, embeddings, valid_vocab=valid_vocab)
            scores_list.append(res["dat_score"])
            words_per_sample.append(res["words_scored"])

    all_words = [w for ws in words_per_sample if len(ws) >= 7 for w in ws]
    counts = Counter(all_words)
    total_w = len(all_words)
    if total_w > 0:
        probs_w = np.array([c / total_w for c in counts.values()], dtype=np.float64)
        vocab_entropy = float(-(probs_w * np.log(probs_w)).sum())
        top10_share = 100.0 * sum(c for _, c in counts.most_common(10)) / total_w
        rare_rate = 100.0 * sum(1 for w in all_words if ranks.get(w, 0) > 50000) / total_w
    else:
        vocab_entropy, top10_share, rare_rate = 0.0, 0.0, 0.0

    rep_rates = []
    if base_word_sets is not None:
        for i, ws in enumerate(words_per_sample):
            if len(ws) >= 7 and len(base_word_sets[i]) >= 7:
                rep_rates.append(sum(1 for w in ws if w not in base_word_sets[i]) / len(ws))

    valid_scores = [s for s in scores_list if s is not None]
    return {
        "valid_n": len(valid_scores),
        "mean_dat": round(float(np.mean(valid_scores)), 3) if valid_scores else None,
        "raw_scores": scores_list,
        "words_per_sample": words_per_sample,
        "mean_gen_tokens": round(float(np.mean(gen_lengths)), 2),
        "mean_step_entropy_nats": round(float(np.mean(step_entropies)), 4),
        "mean_token_nll": round(float(np.mean(token_nlls)), 4),
        "vocab_entropy_nats": round(vocab_entropy, 3),
        "top10_word_share_pct": round(top10_share, 2),
        "rare_word_rate_pct": round(rare_rate, 2),
        "word_replacement_rate": round(float(np.mean(rep_rates)), 3) if rep_rates else 0.0,
    }


def paired_bootstrap_ci(base_scores, cond_scores, n_boot=10000, seed=42) -> dict:
    diffs = np.array([c - b for b, c in zip(base_scores, cond_scores) if b is not None and c is not None], dtype=np.float64)
    if len(diffs) < 5:
        return {"paired_n": int(len(diffs)), "delta": None, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"paired_n": int(len(diffs)), "delta": round(float(diffs.mean()), 3), "ci95": [round(float(lo), 3), round(float(hi), 3)]}


def sentence_vec(text: str, embeddings: Dict[str, np.ndarray], exclude: Set[str]) -> Optional[np.ndarray]:
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    vecs = [embeddings[w] for w in tokens if len(w) > 2 and w not in STOPWORDS and w not in exclude and w in embeddings]
    if not vecs:
        return None
    v = np.mean(vecs, axis=0)
    n = np.linalg.norm(v)
    return v / n if n > 1e-8 else None


def count_semantic_clusters(vecs: List[np.ndarray], sim_thresh: float = 0.60) -> int:
    n = len(vecs)
    if n <= 1:
        return n
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i in range(n):
        for j in range(i + 1, n):
            if float(np.dot(vecs[i], vecs[j])) >= sim_thresh:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    return len({find(i) for i in range(n)})


@torch.inference_mode()
def eval_aut_and_save(model, tokenizer, embeddings, temperature: float = 1.0) -> Tuple[dict, Dict[str, List[str]]]:
    input_device = model.get_input_embeddings().weight.device
    prompts = [
        apply_tpl(tokenizer, [{"role": "system", "content": AUT_SYSTEM}, {"role": "user", "content": AUT_USER_TMPL.format(obj=obj)}])
        for obj, _ in AUT_OBJECTS_TYPICAL
    ]
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    enc = tokenize_clean(tokenizer, prompts, input_device, padding=True, add_special_tokens=False)
    tokenizer.padding_side = orig_side
    plen = enc["input_ids"].shape[1]

    torch.manual_seed(20269999)
    torch.cuda.manual_seed_all(20269999)
    out = model.generate(
        **enc, max_new_tokens=150, do_sample=True, temperature=temperature,
        top_p=1.0, top_k=0, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
    )

    orig_scores, flex_clusters, intra_divs = [], [], []
    by_obj: Dict[str, List[str]] = {}

    for idx, (obj, typ_list) in enumerate(AUT_OBJECTS_TYPICAL):
        gen_text = tokenizer.decode(out[idx, plen:], skip_special_tokens=True)
        if "</think>" in gen_text:
            gen_text = gen_text.rsplit("</think>", 1)[-1]
        obj_words = set(re.findall(r"[a-zA-Z]+", obj.lower()))
        typ_vecs = [v for t in typ_list if (v := sentence_vec(t, embeddings, obj_words)) is not None]

        lines = [re.sub(r"^[\d\.\)\-\*\s]+", "", ln.strip()) for ln in gen_text.splitlines() if ln.strip()]
        lines = [ln for ln in lines if len(ln.split()) >= 2][:5]
        by_obj[obj] = lines

        use_vecs = []
        for ln in lines:
            uv = sentence_vec(ln, embeddings, obj_words)
            if uv is not None:
                use_vecs.append(uv)
                if typ_vecs:
                    orig_scores.append(min(1.0 - float(np.dot(uv, tv)) for tv in typ_vecs))

        if len(use_vecs) >= 2:
            flex_clusters.append(count_semantic_clusters(use_vecs, 0.60))
            mat = np.stack(use_vecs, axis=0)
            sim = mat @ mat.T
            iu = np.triu_indices(len(use_vecs), k=1)
            intra_divs.append(float((1.0 - sim[iu]).mean()))
        elif len(use_vecs) == 1:
            flex_clusters.append(1)

    metrics = {
        "aut_originality": round(float(np.mean(orig_scores)), 4) if orig_scores else 0.0,
        "aut_flexibility_clusters": round(float(np.mean(flex_clusters)), 3) if flex_clusters else 0.0,
        "aut_intra_diversity": round(float(np.mean(intra_divs)), 4) if intra_divs else 0.0,
    }
    return metrics, by_obj


# ==============================================================================
# PART A1: Qwen3.8-27B (64-Layer Hybrid Gated-DeltaNet + Full Attention)
# ==============================================================================

def parse_qwen_hybrid_layer_submod(name: str) -> Tuple[int, str]:
    m = re.search(r"language_model\.layers\.(\d+)\.(?:self_attn|linear_attn|mlp)\.([a-z_]+)", name)
    if not m:
        return -1, "other"
    return int(m.group(1)), m.group(2)


@torch.inference_mode()
def compute_xnorm_multigpu(
    model: nn.Module,
    tokenizer,
    prompts: List[str],
    linear_modules: Dict[str, nn.Linear],
    batch_size: int = 2,
    max_length: int = 128,
) -> Dict[str, torch.Tensor]:
    xnorm_sum: Dict[str, torch.Tensor] = {}
    hooks = []

    def make_hook(name: str):
        def hook(module, inputs, outputs):
            x = inputs[0]
            if x.dim() == 3:
                x = x.reshape(-1, x.size(-1))
            elif x.dim() != 2:
                return
            xn = torch.linalg.norm(x.float(), ord=2, dim=0).cpu()
            if name in xnorm_sum:
                xnorm_sum[name].add_(xn)
            else:
                xnorm_sum[name] = xn
        return hook

    for name, mod in linear_modules.items():
        hooks.append(mod.register_forward_hook(make_hook(name)))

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
            model.model.language_model(**enc, use_cache=False)
    finally:
        tokenizer.padding_side = orig_side
        for h in hooks:
            h.remove()
    return xnorm_sum


@contextlib.contextmanager
def amplify_per_module(
    linear_modules: Dict[str, nn.Linear],
    mask_dict: Dict[str, torch.Tensor],
    alpha_map: Dict[str, float],
):
    saved: Dict[str, torch.Tensor] = {}
    try:
        with torch.no_grad():
            for name, alpha in alpha_map.items():
                if abs(alpha) < 1e-9:
                    continue
                mod = linear_modules[name]
                dev = mod.weight.device
                mask_gpu = mask_dict[name].to(dev)
                w = mod.weight.data
                saved[name] = w[mask_gpu].detach().cpu()
                w[mask_gpu] = w[mask_gpu] * (1.0 + alpha)
                del mask_gpu
        yield
    finally:
        with torch.no_grad():
            for name, orig_cpu in saved.items():
                dev = linear_modules[name].weight.device
                mask_gpu = mask_dict[name].to(dev)
                linear_modules[name].weight.data[mask_gpu] = orig_cpu.to(dev)
                del mask_gpu


def make_qwen_layer_alphas(
    linear_names: List[str],
    param_masses: Dict[str, float],
    total_B: float,
    target_layers: Set[int],
    allowed_submods: Optional[Set[str]] = None,
    budget_scale: float = 1.0,
) -> Dict[str, float]:
    target_B = total_B * budget_scale
    selected_names = []
    window_mass = 0.0
    for name in linear_names:
        lyr, sm = parse_qwen_hybrid_layer_submod(name)
        if lyr in target_layers and (allowed_submods is None or sm in allowed_submods):
            selected_names.append(name)
            window_mass += param_masses[name]
    assert window_mass > 0, f"Zero mass for layers={target_layers}, submods={allowed_submods}"
    alpha_val = target_B / window_mass
    return {n: alpha_val for n in selected_names}


def run_part_a1_qwen27b(embeddings, valid_vocab, ranks, seed_sets):
    t0 = time.time()
    OUT_QWEN27B.mkdir(parents=True, exist_ok=True)
    submods_27b = [
        "down_proj", "o_proj", "out_proj",
        "up_proj", "gate_proj",
        "v_proj", "q_proj", "k_proj",
        "in_proj_z", "in_proj_qkv", "in_proj_b", "in_proj_a",
    ]

    print(f"\n================ [EXP A1] Loading Qwen3.8-27B from {QWEN27B_PATH} ================", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(QWEN27B_PATH, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    mm = build_safe_max_memory(headroom_gib=6, cap_per_gpu_gib=34)
    model = AutoModelForImageTextToText.from_pretrained(
        QWEN27B_PATH, dtype=torch.bfloat16, device_map="auto", max_memory=mm, local_files_only=True
    )
    model.eval()

    n_layers = int(model.config.text_config.num_hidden_layers)  # 64
    n_groups = n_layers // 4  # 16 groups (g0..g15)
    linear_modules = {
        name: mod for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and "language_model.layers." in name
    }
    linear_names = list(linear_modules.keys())
    print(f"Loaded Qwen3.8-27B ({n_layers} layers, {len(linear_modules)} Linear matrices) in {time.time()-t0:.1f}s.", flush=True)

    t_aud = time.time()
    prompt_sets = list_prompt_sets()
    all_div_masks: Dict[str, Dict[str, torch.Tensor]] = {}
    sep_by_ps_layer: Dict[str, List[float]] = {}
    sep_by_ps_submod: Dict[str, Dict[str, float]] = {}

    for ps in prompt_sets:
        div_p, con_p = get_prompt_set(ps)
        div_xn = compute_xnorm_multigpu(model, tokenizer, div_p, linear_modules)
        con_xn = compute_xnorm_multigpu(model, tokenizer, con_p, linear_modules)

        div_cpu = {}
        l_kept, l_tot = [0] * n_layers, [0] * n_layers
        sm_kept = {sm: 0 for sm in submods_27b}
        sm_tot = {sm: 0 for sm in submods_27b}

        for name, mod in linear_modules.items():
            w_abs = mod.weight.detach().abs().float()
            dev = w_abs.device
            s_div = w_abs * div_xn[name].to(dev).unsqueeze(0)
            s_con = w_abs * con_xn[name].to(dev).unsqueeze(0)
            t_div = topk_bool_mask(s_div, KEEP_RATIO)
            t_con = topk_bool_mask(s_con, KEEP_RATIO)
            m_div = t_div & (~t_con)
            div_cpu[name] = m_div.cpu()

            lyr, sm = parse_qwen_hybrid_layer_submod(name)
            nd, nt = int(m_div.sum().item()), int(t_div.sum().item())
            if 0 <= lyr < n_layers:
                l_kept[lyr] += nd
                l_tot[lyr] += nt
            if sm in sm_kept:
                sm_kept[sm] += nd
                sm_tot[sm] += nt
            del w_abs, s_div, s_con, t_div, t_con, m_div

        all_div_masks[ps] = div_cpu
        sep_by_ps_layer[ps] = [round(100.0 * l_kept[l] / max(1, l_tot[l]), 2) for l in range(n_layers)]
        sep_by_ps_submod[ps] = {sm: round(100.0 * sm_kept[sm] / max(1, sm_tot[sm]), 2) for sm in submods_27b}
        print(f"  [Audit 27B] prompt_set={ps} done.", flush=True)

    pairs = list(combinations(prompt_sets, 2))
    names_by_layer = [[] for _ in range(n_layers)]
    for n in linear_names:
        lyr, _ = parse_qwen_hybrid_layer_submod(n)
        if 0 <= lyr < n_layers:
            names_by_layer[lyr].append(n)

    # Precompute pairwise intersections & unions on GPU in one fast matrix-by-matrix sweep (~1.5s total!)
    pair_inter = {(p1, p2): [0] * n_layers for p1, p2 in pairs}
    pair_uni = {(p1, p2): [0] * n_layers for p1, p2 in pairs}
    for l in range(n_layers):
        for n in names_by_layer[l]:
            dev = linear_modules[n].weight.device
            gpu_m = {ps: all_div_masks[ps][n].to(dev, non_blocking=True) for ps in prompt_sets}
            for p1, p2 in pairs:
                m1, m2 = gpu_m[p1], gpu_m[p2]
                pair_inter[(p1, p2)][l] += int((m1 & m2).sum().item())
                pair_uni[(p1, p2)][l] += int((m1 | m2).sum().item())
            del gpu_m

    def layer_jaccard(ps1, ps2, l):
        key = (ps1, ps2) if (ps1, ps2) in pair_inter else (ps2, ps1)
        return 100.0 * pair_inter[key][l] / max(1, pair_uni[key][l])

    mean_jacc_layer = [
        round(sum(layer_jaccard(p1, p2, l) for p1, p2 in pairs) / len(pairs), 2)
        for l in range(n_layers)
    ]
    min_ide_jacc_layer = [round(layer_jaccard("minimal", "ideation", l), 2) for l in range(n_layers)]

    group_audit = {}
    for g in range(n_groups):
        sl = slice(g * 4, (g + 1) * 4)
        m_sep = sum(sum(sep_by_ps_layer[ps][sl]) / 4.0 for ps in prompt_sets) / len(prompt_sets)
        group_audit[f"g{g}_L{g*4}-{g*4+3}"] = {
            "rel_depth_pct": f"{round(100*g*4/n_layers, 2)}-{round(100*(g*4+4)/n_layers, 2)}%",
            "mean6_separation_pct": round(m_sep, 2),
            "minimal_separation_pct": round(sum(sep_by_ps_layer["minimal"][sl]) / 4.0, 2),
            "mean15_jaccard_pct": round(sum(mean_jacc_layer[sl]) / 4.0, 2),
            "min_vs_ide_jaccard_pct": round(sum(min_ide_jacc_layer[sl]) / 4.0, 2),
        }

    submod_mean6 = {
        sm: round(sum(sep_by_ps_submod[ps][sm] for ps in prompt_sets) / len(prompt_sets), 2)
        for sm in submods_27b
    }

    geom_payload = {
        "group_audit_g0_to_g15": group_audit,
        "submod_mean6_separation_pct": submod_mean6,
        "submod_minimal_separation_pct": sep_by_ps_submod["minimal"],
        "layer_64_mean_jaccard_pct": mean_jacc_layer,
        "layer_64_min_vs_ide_jaccard_pct": min_ide_jacc_layer,
        "layer_64_separation_by_ps": sep_by_ps_layer,
    }
    (OUT_QWEN27B / "qwen38_27b_geometry_only.json").write_text(json.dumps(geom_payload, indent=2, ensure_ascii=False))
    print(f"\n=== [EXP A1 Geometry Audit DONE in {time.time()-t_aud:.1f}s] ===", flush=True)
    print("Group Audit (g0..g15):", json.dumps(group_audit, indent=2), flush=True)
    print("Submodule Mean6 Separation (%):", json.dumps(submod_mean6, indent=2), flush=True)

    min_masks = all_div_masks["minimal"]
    del all_div_masks
    gc.collect()

    min_masses = {}
    for n in linear_names:
        w_gpu = linear_modules[n].weight.detach()
        m_gpu = min_masks[n].to(w_gpu.device, non_blocking=True)
        min_masses[n] = float(w_gpu[m_gpu].abs().float().sum().item())
        del m_gpu
    B_min = 0.5 * sum(min_masses.values())

    # Exact zero-tuning relative depth 56.25%..87.5% of 64 layers = L36..L55 (20 layers, g9..g13)
    # Final 4 calibration layers = L60..L63 (g15, 93.75%..100%)
    midlate_layers = set(range(36, 56))
    last4_layers = set(range(60, 64))
    ALL_WRITERS = {"down_proj", "o_proj", "out_proj"}

    conditions = [
        ("base_T1.0", None, {}, 1.0),
        ("orig_global_0.25", min_masks, {n: 0.25 for n in linear_names}, 1.0),
        ("orig_global_0.50", min_masks, {n: 0.50 for n in linear_names}, 1.0),
        ("orig_global_1.00", min_masks, {n: 1.00 for n in linear_names}, 1.0),
        ("last4_all_0.5B", min_masks, make_qwen_layer_alphas(linear_names, min_masses, B_min, last4_layers, None, 0.50), 1.0),
        ("midlate_gate_up_0.5B", min_masks, make_qwen_layer_alphas(linear_names, min_masses, B_min, midlate_layers, {"gate_proj", "up_proj"}, 0.50), 1.0),
        ("midlate_writers_0.25B", min_masks, make_qwen_layer_alphas(linear_names, min_masses, B_min, midlate_layers, ALL_WRITERS, 0.25), 1.0),
        ("midlate_writers_0.5B", min_masks, make_qwen_layer_alphas(linear_names, min_masses, B_min, midlate_layers, ALL_WRITERS, 0.50), 1.0),
        ("midlate_down_0.5B", min_masks, make_qwen_layer_alphas(linear_names, min_masses, B_min, midlate_layers, {"down_proj"}, 0.50), 1.0),
    ]

    print("\n=== [EXP A1 Benchmark] Paired DAT + AUT + 5-seed MMLU on Qwen3.8-27B ===", flush=True)
    bench_results = {}
    aut_generations = {}
    base_dat_raw = None
    base_word_sets = None
    base_mmlu_seeds = None

    for cid, mdict, amap, temp in conditions:
        tc = time.time()
        ctx = amplify_per_module(linear_modules, mdict, amap) if mdict is not None and amap else contextlib.nullcontext()
        with ctx:
            dat_res = eval_dat_paired(
                model, tokenizer, embeddings, valid_vocab, ranks,
                n_samples=100, batch_size=20, temperature=temp, base_word_sets=base_word_sets,
            )
            aut_metrics, aut_texts = eval_aut_and_save(model, tokenizer, embeddings, temperature=temp)
            mmlu_res = eval_mmlu_5seeds(model, tokenizer, seed_sets, eff_bs=8)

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
        max_a = round(max(amap.values()), 3) if amap else 0.0

        bench_results[cid] = {
            "temperature": temp,
            "touched_modules": len(amap),
            "max_alpha": max_a,
            "dat": {k: v for k, v in dat_res.items() if k not in ("raw_scores", "words_per_sample")},
            "paired_dat_vs_base": paired_dat,
            "aut": aut_metrics,
            "mmlu": mmlu_res,
        }
        d_str = f"{paired_dat['delta']:+.2f}" if paired_dat["delta"] is not None else "N/A"
        print(
            f"[27B {cid:24s}] ({time.time()-tc:4.1f}s) mod={len(amap):3d} a={max_a:4.2f} | "
            f"DAT={dat_res['mean_dat']} (Δ={d_str} {paired_dat['ci95']}, n={dat_res['valid_n']}) | "
            f"AUT_orig={aut_metrics['aut_originality']:.4f} flex={aut_metrics['aut_flexibility_clusters']:.2f} | "
            f"MMLU={mmlu_res['mean_acc_pct']:.2f}% (Δ={d_mmlu:+.2f}±{d_mmlu_sem:.2f}pp)",
            flush=True,
        )

    full_payload = {
        "model": QWEN27B_PATH,
        "num_layers": n_layers,
        "architecture": "Qwen3.8-27B (64L 3:1 Hybrid Gated-DeltaNet Linear-Attention + Full-Attention)",
        "geometry_audit": geom_payload,
        "benchmark": bench_results,
    }
    (OUT_QWEN27B / "qwen38_27b_summary.json").write_text(json.dumps(full_payload, indent=2, ensure_ascii=False))
    (OUT_QWEN27B / "aut_generations.json").write_text(json.dumps(aut_generations, indent=2, ensure_ascii=False))

    del model, linear_modules, min_masks
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== Running Gemma-4-12B-IT Blind AUT Judge on Qwen3.8-27B ===", flush=True)
    subprocess.run(
        [sys.executable, "/data/bowen/cxhe/creativityneuro/scripts/run_blind_aut_judge.py", "--dir", str(OUT_QWEN27B)],
        check=True,
    )
    print(f"=== [EXP A1] Qwen3.8-27B COMPLETE in {time.time()-t0:.1f}s! ===\n", flush=True)


# ==============================================================================
# PART A2: Google Gemma-4-26B-A4B-it (30-Layer 128-Expert MoE + Shared MLP)
# ==============================================================================

def parse_gemma_moe_layer_submod(name: str) -> Tuple[int, str]:
    m = re.search(r"language_model\.layers\.(\d+)\.(self_attn|mlp|router)\.([a-z_]+)", name)
    if not m:
        return -1, "other"
    lyr = int(m.group(1))
    blk, sub = m.group(2), m.group(3)
    if blk == "router":
        return lyr, "router.proj"
    return lyr, f"{blk}.{sub}"


@torch.inference_mode()
def compute_xnorm_gemma_moe(
    model: nn.Module,
    tokenizer,
    prompts: List[str],
    linear_modules: Dict[str, nn.Linear],
    expert_modules: Dict[int, nn.Module],
    batch_size: int = 2,
    max_length: int = 128,
):
    xnorm_dense: Dict[str, torch.Tensor] = {}
    # For experts: store L2 sum-of-squares [num_experts, dim] on CPU for batch-invariance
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
            H = module.hidden_dim
            I = module.intermediate_dim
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

    for name, mod in linear_modules.items():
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
            model.model.language_model(**enc, use_cache=False)
    finally:
        tokenizer.padding_side = orig_side
        for h in hooks:
            h.remove()

    exp_in_norm = {l: torch.sqrt(sq).cpu() for l, sq in exp_in_sq.items()}
    exp_mid_norm = {l: torch.sqrt(sq).cpu() for l, sq in exp_mid_sq.items()}
    exp_token_counts_cpu = {l: cnt.cpu() for l, cnt in exp_token_counts.items()}
    return xnorm_dense, exp_in_norm, exp_mid_norm, exp_token_counts_cpu


@torch.inference_mode()
def run_cross_vendor_blind_judge(aut_dir: Path, judge_path: str, judge_label: str):
    """Run blind AUT judge using a strict cross-vendor model (e.g. Qwen3-8B judging Gemma-4-26B)."""
    from scripts.run_blind_aut_judge import SCORE_PROMPT_TMPL, PAIRWISE_PROMPT_TMPL, parse_pc_scores

    t0 = time.time()
    aut_gens: Dict[str, Dict[str, List[str]]] = json.loads(
        (aut_dir / "aut_generations.json").read_text(encoding="utf-8")
    )
    print(f"Loading cross-vendor blind judge {judge_label} ({judge_path})...", flush=True)
    tok = AutoTokenizer.from_pretrained(judge_path, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    j_model = AutoModelForCausalLM.from_pretrained(
        judge_path, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
    )
    j_model.eval()

    def batch_gen(prompts_raw: List[str], max_new_tokens: int = 96, bs: int = 12) -> List[str]:
        orig_s = tok.padding_side
        tok.padding_side = "left"
        outs = []
        dev = j_model.get_input_embeddings().weight.device
        for i in range(0, len(prompts_raw), bs):
            b = [apply_tpl(tok, [{"role": "user", "content": p}]) for p in prompts_raw[i : i + bs]]
            enc = tokenize_clean(tok, b, dev, padding=True, add_special_tokens=False)
            plen = enc["input_ids"].shape[1]
            gen = j_model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, use_cache=True,
            )
            for row in gen[:, plen:]:
                txt = tok.decode(row, skip_special_tokens=True).strip()
                if "</think>" in txt:
                    txt = txt.rsplit("</think>", 1)[-1].strip()
                outs.append(txt)
        tok.padding_side = orig_s
        return outs

    prompts, tasks_meta = [], []
    for cid, by_obj in aut_gens.items():
        for obj, uses in by_obj.items():
            if not uses:
                continue
            ub = "\n".join(f"{i+1}. {u}" for i, u in enumerate(uses))
            prompts.append(SCORE_PROMPT_TMPL.format(obj=obj, uses_block=ub))
            tasks_meta.append((cid, obj, len(uses)))

    raw_replies = batch_gen(prompts, max_new_tokens=96, bs=12)
    cond_p: Dict[str, List[int]] = {cid: [] for cid in aut_gens}
    cond_c: Dict[str, List[int]] = {cid: [] for cid in aut_gens}
    first_pass = []
    for (cid, obj, n_u), rep, prm in zip(tasks_meta, raw_replies, prompts):
        ps, cs = parse_pc_scores(rep, n_u)
        if ps:
            cond_p[cid].extend(ps)
            cond_c[cid].extend(cs)
            first_pass.append((prm, n_u, ps, cs))

    rng = np.random.default_rng(2026)
    sub_idx = rng.choice(len(first_pass), size=min(40, len(first_pass)), replace=False)
    rep_replies = batch_gen([first_pass[i][0] + "\n" for i in sub_idx], max_new_tokens=96, bs=10)
    agree = []
    for idx_i, rep2 in zip(sub_idx, rep_replies):
        _, n_u, ps1, cs1 = first_pass[idx_i]
        ps2, cs2 = parse_pc_scores(rep2, n_u)
        for k in range(min(len(ps1), len(ps2))):
            agree.append(1.0 if abs(ps1[k] - ps2[k]) <= 1 else 0.0)
            agree.append(1.0 if abs(cs1[k] - cs2[k]) <= 1 else 0.0)
    repeat_consistency = round(float(np.mean(agree)), 4) if agree else 0.0

    compare_schemes = [c for c in ["orig_global_0.25", "midlate_shared_writers_0.5B", "midlate_all_writers_0.5B"] if c in aut_gens]
    ab_p, ba_p, p_meta = [], [], []
    for cid in compare_schemes:
        for obj, base_u in aut_gens["base_T1.0"].items():
            cand_u = aut_gens[cid].get(obj, [])
            if not base_u or not cand_u:
                continue
            sa, sb = "\n".join(f"- {u}" for u in base_u), "\n".join(f"- {u}" for u in cand_u)
            if sa == sb:
                continue
            ab_p.append(PAIRWISE_PROMPT_TMPL.format(obj=obj, set_a=sa, set_b=sb))
            ba_p.append(PAIRWISE_PROMPT_TMPL.format(obj=obj, set_a=sb, set_b=sa))
            p_meta.append((cid, obj))

    ab_out = batch_gen(ab_p, max_new_tokens=12, bs=16) if ab_p else []
    ba_out = batch_gen(ba_p, max_new_tokens=12, bs=16) if ba_p else []
    flips, valid_pairs = 0, 0
    wins: Dict[str, List[float]] = {c: [] for c in compare_schemes}
    for (cid, _), r_ab, r_ba in zip(p_meta, ab_out, ba_out):
        m1, m2 = re.search(r"\b([AB])\b", r_ab.upper()), re.search(r"\b([AB])\b", r_ba.upper())
        if not m1 or not m2:
            continue
        valid_pairs += 1
        w1, w2 = (m1.group(1) == "B"), (m2.group(1) == "A")
        if w1 != w2:
            flips += 1
        wins[cid].append(0.5 * (float(w1) + float(w2)))

    flip_rate = round(flips / max(1, valid_pairs), 4)
    base_p = float(np.mean(cond_p["base_T1.0"]))
    summary = {
        "judge_model": judge_label,
        "reliability": {
            "repeat_consistency_within_1pt": repeat_consistency,
            "pairwise_position_flip_rate": flip_rate,
            "flip_rate_passes_0.25_redline": flip_rate <= 0.25,
            "n_valid_pairs_tested": valid_pairs,
        },
        "pairwise_win_rate_vs_base": {c: round(float(np.mean(v)), 3) for c, v in wins.items() if v},
        "conditions": {},
    }
    for cid in aut_gens:
        ps, cs = cond_p[cid], cond_c[cid]
        mp = round(float(np.mean(ps)), 3) if ps else 0.0
        mc = round(float(np.mean(cs)), 3) if cs else 0.0
        dp = round(mp - base_p, 3)
        summary["conditions"][cid] = {
            "n_scored_uses": len(ps),
            "plausibility_1to5": mp,
            "delta_plausibility": dp,
            "passes_0.20_drop_redline": dp >= -0.20,
            "judge_creativity_1to5": mc,
        }
        print(f"[Judge {judge_label} | {cid:28s}] P={mp:.3f} (Δ={dp:+.3f}) | C={mc:.3f}", flush=True)

    (aut_dir / "aut_judge_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    del j_model
    gc.collect()
    torch.cuda.empty_cache()


def run_part_a2_gemma26b_moe(embeddings, valid_vocab, ranks, seed_sets):
    t0 = time.time()
    OUT_GEMMA26B.mkdir(parents=True, exist_ok=True)
    submods_gemma = [
        "mlp.down_proj", "experts.down_proj", "self_attn.o_proj",
        "mlp.up_proj", "experts.up_proj", "mlp.gate_proj", "experts.gate_proj",
        "self_attn.v_proj", "self_attn.q_proj", "self_attn.k_proj",
        "router.proj",
    ]

    print(f"\n================ [EXP A2] Loading Gemma-4-26B-A4B-it MoE from {GEMMA26B_MOE_PATH} ================", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(GEMMA26B_MOE_PATH, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    mm = build_safe_max_memory(headroom_gib=6, cap_per_gpu_gib=34)
    model = AutoModelForMultimodalLM.from_pretrained(
        GEMMA26B_MOE_PATH, dtype=torch.bfloat16, device_map="auto", max_memory=mm, local_files_only=True
    )
    model.eval()

    n_layers = int(model.config.text_config.num_hidden_layers)  # 30
    linear_modules = {
        name: mod for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and "model.language_model.layers." in name
    }
    expert_modules: Dict[int, nn.Module] = {}
    for l in range(n_layers):
        expert_modules[l] = model.model.language_model.layers[l].experts

    print(
        f"Loaded Gemma-4-26B-A4B-it ({n_layers} MoE layers, {len(linear_modules)} shared Linear matrices + "
        f"{len(expert_modules)}x128 routed experts) in {time.time()-t0:.1f}s.",
        flush=True,
    )

    t_aud = time.time()
    prompt_sets = list_prompt_sets()
    dense_div_masks: Dict[str, Dict[str, torch.Tensor]] = {}
    sep_by_ps_layer_dense: Dict[str, List[float]] = {}
    sep_by_ps_layer_moe: Dict[str, List[float]] = {}
    sep_by_ps_submod: Dict[str, Dict[str, float]] = {}
    coactive_experts_by_ps: Dict[str, List[int]] = {}

    # Keep minimal masks for causal intervention (dense + peak-layer MoE experts + packed/bool global MoE)
    min_exp_down_masks: Dict[int, torch.Tensor] = {}
    min_exp_gateup_masks: Dict[int, torch.Tensor] = {}
    min_exp_down_mass: Dict[int, float] = {}
    min_exp_gateup_mass: Dict[int, float] = {}

    for ps in prompt_sets:
        div_p, con_p = get_prompt_set(ps)
        d_dense, d_ein, d_emid, d_cnt = compute_xnorm_gemma_moe(model, tokenizer, div_p, linear_modules, expert_modules)
        c_dense, c_ein, c_emid, c_cnt = compute_xnorm_gemma_moe(model, tokenizer, con_p, linear_modules, expert_modules)

        div_cpu = {}
        ld_kept, ld_tot = [0] * n_layers, [0] * n_layers
        lm_kept, lm_tot = [0] * n_layers, [0] * n_layers
        sm_kept = {sm: 0 for sm in submods_gemma}
        sm_tot = {sm: 0 for sm in submods_gemma}
        coactive_per_layer = [0] * n_layers

        # 1) Shared dense nn.Linear + router.proj
        for name, mod in linear_modules.items():
            w_abs = mod.weight.detach().abs().float()
            dev = w_abs.device
            s_div = w_abs * d_dense[name].to(dev).unsqueeze(0)
            s_con = w_abs * c_dense[name].to(dev).unsqueeze(0)
            t_div = topk_bool_mask(s_div, KEEP_RATIO)
            t_con = topk_bool_mask(s_con, KEEP_RATIO)
            m_div = t_div & (~t_con)
            div_cpu[name] = m_div.cpu()

            lyr, sm = parse_gemma_moe_layer_submod(name)
            nd, nt = int(m_div.sum().item()), int(t_div.sum().item())
            if 0 <= lyr < n_layers:
                ld_kept[lyr] += nd
                ld_tot[lyr] += nt
            if sm in sm_kept:
                sm_kept[sm] += nd
                sm_tot[sm] += nt
            del w_abs, s_div, s_con, t_div, t_con, m_div

        # 2) Routed 128-expert 3D tensors (experts.gate_proj, experts.up_proj, experts.down_proj)
        for lyr in range(n_layers):
            emod = expert_modules[lyr]
            dev = emod.down_proj.device
            E = emod.num_experts
            I = emod.intermediate_dim
            coactive_mask = (d_cnt[lyr] > 0) & (c_cnt[lyr] > 0)
            coactive_per_layer[lyr] = int(coactive_mask.sum().item())

            if ps == "minimal":
                down_m_layer = torch.zeros_like(emod.down_proj, dtype=torch.bool, device="cpu")
                gu_m_layer = torch.zeros_like(emod.gate_up_proj, dtype=torch.bool, device="cpu")
                d_mass_l = 0.0
                gu_mass_l = 0.0

            for e_idx in range(E):
                if not bool(coactive_mask[e_idx].item()):
                    continue
                # experts.down_proj[e_idx]: [H, I]
                w_down = emod.down_proj[e_idx].detach().abs().float()
                sd = w_down * d_emid[lyr][e_idx].to(dev).unsqueeze(0)
                sc = w_down * c_emid[lyr][e_idx].to(dev).unsqueeze(0)
                td = topk_bool_mask(sd, KEEP_RATIO)
                tc_m = topk_bool_mask(sc, KEEP_RATIO)
                md = td & (~tc_m)
                nd_d, nt_d = int(md.sum().item()), int(td.sum().item())
                sm_kept["experts.down_proj"] += nd_d
                sm_tot["experts.down_proj"] += nt_d
                lm_kept[lyr] += nd_d
                lm_tot[lyr] += nt_d
                if ps == "minimal":
                    d_mass_l += float((w_down * md).sum().item())
                    down_m_layer[e_idx] = md.cpu()
                del w_down, sd, sc, td, tc_m, md

                # experts.gate_up_proj[e_idx]: [2*I, H] -> split into gate [I, H] and up [I, H]
                w_gu = emod.gate_up_proj[e_idx].detach().abs().float()
                din_e = d_ein[lyr][e_idx].to(dev).unsqueeze(0)
                cin_e = c_ein[lyr][e_idx].to(dev).unsqueeze(0)

                w_g, w_u = w_gu[:I], w_gu[I:]
                tg_d = topk_bool_mask(w_g * din_e, KEEP_RATIO)
                tg_c = topk_bool_mask(w_g * cin_e, KEEP_RATIO)
                mg = tg_d & (~tg_c)
                tu_d = topk_bool_mask(w_u * din_e, KEEP_RATIO)
                tu_c = topk_bool_mask(w_u * cin_e, KEEP_RATIO)
                mu = tu_d & (~tu_c)

                sm_kept["experts.gate_proj"] += int(mg.sum().item())
                sm_tot["experts.gate_proj"] += int(tg_d.sum().item())
                sm_kept["experts.up_proj"] += int(mu.sum().item())
                sm_tot["experts.up_proj"] += int(tu_d.sum().item())
                lm_kept[lyr] += int(mg.sum().item()) + int(mu.sum().item())
                lm_tot[lyr] += int(tg_d.sum().item()) + int(tu_d.sum().item())

                if ps == "minimal":
                    m_gu = torch.cat([mg, mu], dim=0)
                    gu_mass_l += float((w_gu * m_gu).sum().item())
                    gu_m_layer[e_idx] = m_gu.cpu()
                    del m_gu
                del w_gu, w_g, w_u, tg_d, tg_c, mg, tu_d, tu_c, mu

            if ps == "minimal":
                min_exp_down_masks[lyr] = down_m_layer
                min_exp_gateup_masks[lyr] = gu_m_layer
                min_exp_down_mass[lyr] = d_mass_l
                min_exp_gateup_mass[lyr] = gu_mass_l

        dense_div_masks[ps] = div_cpu
        sep_by_ps_layer_dense[ps] = [round(100.0 * ld_kept[l] / max(1, ld_tot[l]), 2) for l in range(n_layers)]
        sep_by_ps_layer_moe[ps] = [round(100.0 * lm_kept[l] / max(1, lm_tot[l]), 2) for l in range(n_layers)]
        sep_by_ps_submod[ps] = {sm: round(100.0 * sm_kept[sm] / max(1, sm_tot[sm]), 2) for sm in submods_gemma}
        coactive_experts_by_ps[ps] = coactive_per_layer
        print(f"  [Audit Gemma-26B-MoE] prompt_set={ps} done (mean co-active experts/layer={np.mean(coactive_per_layer):.1f}/128).", flush=True)

    pairs = list(combinations(prompt_sets, 2))
    dense_names = list(linear_modules.keys())
    names_by_layer = [[] for _ in range(n_layers)]
    for n in dense_names:
        lyr, _ = parse_gemma_moe_layer_submod(n)
        if 0 <= lyr < n_layers:
            names_by_layer[lyr].append(n)

    pair_inter_d = {(p1, p2): [0] * n_layers for p1, p2 in pairs}
    pair_uni_d = {(p1, p2): [0] * n_layers for p1, p2 in pairs}
    for l in range(n_layers):
        for n in names_by_layer[l]:
            dev = linear_modules[n].weight.device
            gpu_m = {ps: dense_div_masks[ps][n].to(dev, non_blocking=True) for ps in prompt_sets}
            for p1, p2 in pairs:
                m1, m2 = gpu_m[p1], gpu_m[p2]
                pair_inter_d[(p1, p2)][l] += int((m1 & m2).sum().item())
                pair_uni_d[(p1, p2)][l] += int((m1 | m2).sum().item())
            del gpu_m

    def layer_jaccard_dense(ps1, ps2, l):
        key = (ps1, ps2) if (ps1, ps2) in pair_inter_d else (ps2, ps1)
        return 100.0 * pair_inter_d[key][l] / max(1, pair_uni_d[key][l])

    mean_jacc_layer = [
        round(sum(layer_jaccard_dense(p1, p2, l) for p1, p2 in pairs) / len(pairs), 2)
        for l in range(n_layers)
    ]

    # Group into 6 five-layer blocks OR standard depth zones + explicit final-4-layer (L26..L29) check
    zone_slices = [
        ("z0_L0-4", slice(0, 5)),
        ("z1_L5-9", slice(5, 10)),
        ("z2_L10-16", slice(10, 17)),
        ("z3_peak_L17-21", slice(17, 22)),
        ("z4_peak_L22-25", slice(22, 26)),
        ("z5_last4_L26-29", slice(26, 30)),
    ]
    zone_audit = {}
    for zname, sl in zone_slices:
        l_start, l_stop = sl.start, sl.stop
        cnt_l = l_stop - l_start
        m_sep_dense = sum(sum(sep_by_ps_layer_dense[ps][sl]) / cnt_l for ps in prompt_sets) / len(prompt_sets)
        m_sep_moe = sum(sum(sep_by_ps_layer_moe[ps][sl]) / cnt_l for ps in prompt_sets) / len(prompt_sets)
        zone_audit[zname] = {
            "rel_depth_pct": f"{round(100*l_start/n_layers, 1)}-{round(100*l_stop/n_layers, 1)}%",
            "dense_mean6_separation_pct": round(m_sep_dense, 2),
            "moe_experts_mean6_separation_pct": round(m_sep_moe, 2),
            "dense_mean15_jaccard_pct": round(sum(mean_jacc_layer[sl]) / cnt_l, 2),
        }

    submod_mean6 = {
        sm: round(sum(sep_by_ps_submod[ps][sm] for ps in prompt_sets) / len(prompt_sets), 2)
        for sm in submods_gemma
    }

    geom_payload = {
        "zone_audit": zone_audit,
        "submod_mean6_separation_pct": submod_mean6,
        "submod_minimal_separation_pct": sep_by_ps_submod["minimal"],
        "layer_30_dense_mean_jaccard_pct": mean_jacc_layer,
        "layer_30_dense_separation_by_ps": sep_by_ps_layer_dense,
        "layer_30_moe_separation_by_ps": sep_by_ps_layer_moe,
        "coactive_experts_of_128_by_ps": coactive_experts_by_ps,
    }
    (OUT_GEMMA26B / "gemma4_26b_moe_geometry_only.json").write_text(json.dumps(geom_payload, indent=2, ensure_ascii=False))
    print(f"\n=== [EXP A2 Geometry Audit DONE in {time.time()-t_aud:.1f}s] ===", flush=True)
    print("Zone Audit:", json.dumps(zone_audit, indent=2), flush=True)
    print("Submodule Mean6 Separation (%):", json.dumps(submod_mean6, indent=2), flush=True)

    min_dense_masks = dense_div_masks["minimal"]
    del dense_div_masks
    gc.collect()

    # Compute parameter masses for budget-matched causal interventions on Gemma-4-26B-A4B-it!
    dense_masses = {}
    for n in dense_names:
        w_gpu = linear_modules[n].weight.detach()
        m_gpu = min_dense_masks[n].to(w_gpu.device, non_blocking=True)
        dense_masses[n] = float(w_gpu[m_gpu].abs().float().sum().item())
        del m_gpu

    total_mass_all = sum(dense_masses.values()) + sum(min_exp_down_mass.values()) + sum(min_exp_gateup_mass.values())
    B_min_all = 0.5 * total_mass_all
    B_min_dense = 0.5 * sum(dense_masses.values())

    # Peak window 56.7%..86.7% = L17..L25 (9 layers), excluding final 4 layers L26..L29
    peak_layers = set(range(17, 26))

    @contextlib.contextmanager
    def amplify_gemma_moe(mode: str):
        if mode == "base":
            yield 0.0, 0
            return

        saved_dense: Dict[str, torch.Tensor] = {}
        saved_exp_d: Dict[int, torch.Tensor] = {}
        saved_exp_gu: Dict[int, torch.Tensor] = {}
        touched = 0
        alpha_used = 0.0

        try:
            with torch.no_grad():
                if mode in ("global_0.25", "global_1.00"):
                    alpha_used = 0.25 if mode == "global_0.25" else 1.00
                    for n, mod in linear_modules.items():
                        dev = mod.weight.device
                        mg = min_dense_masks[n].to(dev)
                        saved_dense[n] = mod.weight.data[mg].detach().cpu()
                        mod.weight.data[mg] = mod.weight.data[mg] * (1.0 + alpha_used)
                        touched += 1
                        del mg
                    for l in range(n_layers):
                        emod = expert_modules[l]
                        dev = emod.down_proj.device
                        md = min_exp_down_masks[l].to(dev)
                        saved_exp_d[l] = emod.down_proj.data[md].detach().cpu()
                        emod.down_proj.data[md] = emod.down_proj.data[md] * (1.0 + alpha_used)
                        del md
                        mgu = min_exp_gateup_masks[l].to(dev)
                        saved_exp_gu[l] = emod.gate_up_proj.data[mgu].detach().cpu()
                        emod.gate_up_proj.data[mgu] = emod.gate_up_proj.data[mgu] * (1.0 + alpha_used)
                        del mgu
                        touched += 2

                elif mode == "peak_gate_up_0.5B":
                    # 50% of total (dense+MoE) benchmark budget placed on peak-layer gate+up (shared + MoE experts)
                    target_B = 0.50 * B_min_all
                    w_mass = sum(
                        dense_masses[n] for n in dense_names
                        if parse_gemma_moe_layer_submod(n)[0] in peak_layers
                        and parse_gemma_moe_layer_submod(n)[1] in {"mlp.gate_proj", "mlp.up_proj"}
                    ) + sum(min_exp_gateup_mass[l] for l in peak_layers)
                    alpha_used = target_B / w_mass
                    for n, mod in linear_modules.items():
                        lyr, sm = parse_gemma_moe_layer_submod(n)
                        if lyr in peak_layers and sm in {"mlp.gate_proj", "mlp.up_proj"}:
                            dev = mod.weight.device
                            mg = min_dense_masks[n].to(dev)
                            saved_dense[n] = mod.weight.data[mg].detach().cpu()
                            mod.weight.data[mg] = mod.weight.data[mg] * (1.0 + alpha_used)
                            touched += 1
                            del mg
                    for l in peak_layers:
                        emod = expert_modules[l]
                        dev = emod.gate_up_proj.device
                        mgu = min_exp_gateup_masks[l].to(dev)
                        saved_exp_gu[l] = emod.gate_up_proj.data[mgu].detach().cpu()
                        emod.gate_up_proj.data[mgu] = emod.gate_up_proj.data[mgu] * (1.0 + alpha_used)
                        touched += 1
                        del mgu

                elif mode == "peak_shared_writers_0.5B":
                    # 50% of dense benchmark budget on shared peak-layer writers (mlp.down_proj + self_attn.o_proj)
                    target_B = 0.50 * B_min_dense
                    w_mass = sum(
                        dense_masses[n] for n in dense_names
                        if parse_gemma_moe_layer_submod(n)[0] in peak_layers
                        and parse_gemma_moe_layer_submod(n)[1] in {"mlp.down_proj", "self_attn.o_proj"}
                    )
                    alpha_used = target_B / w_mass
                    for n, mod in linear_modules.items():
                        lyr, sm = parse_gemma_moe_layer_submod(n)
                        if lyr in peak_layers and sm in {"mlp.down_proj", "self_attn.o_proj"}:
                            dev = mod.weight.device
                            mg = min_dense_masks[n].to(dev)
                            saved_dense[n] = mod.weight.data[mg].detach().cpu()
                            mod.weight.data[mg] = mod.weight.data[mg] * (1.0 + alpha_used)
                            touched += 1
                            del mg

                elif mode == "peak_all_writers_0.5B":
                    # 50% of total (dense+MoE) benchmark budget on BOTH shared writers + routed MoE experts.down_proj!
                    target_B = 0.50 * B_min_all
                    w_mass = sum(
                        dense_masses[n] for n in dense_names
                        if parse_gemma_moe_layer_submod(n)[0] in peak_layers
                        and parse_gemma_moe_layer_submod(n)[1] in {"mlp.down_proj", "self_attn.o_proj"}
                    ) + sum(min_exp_down_mass[l] for l in peak_layers)
                    alpha_used = target_B / w_mass
                    for n, mod in linear_modules.items():
                        lyr, sm = parse_gemma_moe_layer_submod(n)
                        if lyr in peak_layers and sm in {"mlp.down_proj", "self_attn.o_proj"}:
                            dev = mod.weight.device
                            mg = min_dense_masks[n].to(dev)
                            saved_dense[n] = mod.weight.data[mg].detach().cpu()
                            mod.weight.data[mg] = mod.weight.data[mg] * (1.0 + alpha_used)
                            touched += 1
                            del mg
                    for l in peak_layers:
                        emod = expert_modules[l]
                        dev = emod.down_proj.device
                        md = min_exp_down_masks[l].to(dev)
                        saved_exp_d[l] = emod.down_proj.data[md].detach().cpu()
                        emod.down_proj.data[md] = emod.down_proj.data[md] * (1.0 + alpha_used)
                        touched += 1
                        del md

            yield round(float(alpha_used), 3), touched
        finally:
            with torch.no_grad():
                for n, orig_c in saved_dense.items():
                    dev = linear_modules[n].weight.device
                    mg = min_dense_masks[n].to(dev)
                    linear_modules[n].weight.data[mg] = orig_c.to(dev)
                    del mg
                for l, orig_c in saved_exp_d.items():
                    dev = expert_modules[l].down_proj.device
                    md = min_exp_down_masks[l].to(dev)
                    expert_modules[l].down_proj.data[md] = orig_c.to(dev)
                    del md
                for l, orig_c in saved_exp_gu.items():
                    dev = expert_modules[l].gate_up_proj.device
                    mgu = min_exp_gateup_masks[l].to(dev)
                    expert_modules[l].gate_up_proj.data[mgu] = orig_c.to(dev)
                    del mgu

    gemma_conds = [
        ("base_T1.0", "base"),
        ("orig_global_0.25", "global_0.25"),
        ("orig_global_1.00", "global_1.00"),
        ("midlate_gate_up_0.5B", "peak_gate_up_0.5B"),
        ("midlate_shared_writers_0.5B", "peak_shared_writers_0.5B"),
        ("midlate_all_writers_0.5B", "peak_all_writers_0.5B"),
    ]

    print("\n=== [EXP A2 Benchmark] Paired DAT + AUT + 5-seed MMLU on Gemma-4-26B-A4B-it MoE ===", flush=True)
    bench_results = {}
    aut_generations = {}
    base_dat_raw = None
    base_word_sets = None
    base_mmlu_seeds = None

    for cid, mode in gemma_conds:
        tc = time.time()
        with amplify_gemma_moe(mode) as (max_a, n_mod):
            dat_res = eval_dat_paired(
                model, tokenizer, embeddings, valid_vocab, ranks,
                n_samples=100, batch_size=20, temperature=1.0, base_word_sets=base_word_sets,
            )
            aut_metrics, aut_texts = eval_aut_and_save(model, tokenizer, embeddings, temperature=1.0)
            mmlu_res = eval_mmlu_5seeds(model, tokenizer, seed_sets, eff_bs=8)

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
            f"[Gemma26B-MoE {cid:28s}] ({time.time()-tc:4.1f}s) mod={n_mod:3d} a={max_a:4.2f} | "
            f"DAT={dat_res['mean_dat']} (Δ={d_str} {paired_dat['ci95']}, n={dat_res['valid_n']}) | "
            f"AUT_orig={aut_metrics['aut_originality']:.4f} flex={aut_metrics['aut_flexibility_clusters']:.2f} | "
            f"MMLU={mmlu_res['mean_acc_pct']:.2f}% (Δ={d_mmlu:+.2f}±{d_mmlu_sem:.2f}pp)",
            flush=True,
        )

    full_payload = {
        "model": GEMMA26B_MOE_PATH,
        "num_layers": n_layers,
        "architecture": "Google Gemma-4-26B-A4B-it (30L 128-Routed-Expert top-8 MoE + Shared MLP + 5:1 Sliding/Full Attention)",
        "geometry_audit": geom_payload,
        "benchmark": bench_results,
    }
    (OUT_GEMMA26B / "gemma4_26b_moe_summary.json").write_text(json.dumps(full_payload, indent=2, ensure_ascii=False))
    (OUT_GEMMA26B / "aut_generations.json").write_text(json.dumps(aut_generations, indent=2, ensure_ascii=False))

    del model, linear_modules, expert_modules, min_dense_masks, min_exp_down_masks, min_exp_gateup_masks
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== Running Cross-Vendor Blind AUT Judge (Qwen3-8B) on Gemma-4-26B-A4B-it ===", flush=True)
    run_cross_vendor_blind_judge(OUT_GEMMA26B, QWEN3_8B_JUDGE_PATH, "Qwen3-8B (cross-vendor)")
    print(f"=== [EXP A2] Gemma-4-26B-A4B-it MoE COMPLETE in {time.time()-t0:.1f}s! ===\n", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["all", "a1", "a2"], default="all")
    args = parser.parse_args()

    embeddings, valid_vocab, ranks = load_fast_glove_and_ranks(
        DATA_DIR / "words.txt", DATA_DIR / "glove.840B.300d.txt"
    )
    seed_sets = build_mmlu_5seeds(n_per_seed=500, n_seeds=5)

    if args.part in ("all", "a1"):
        run_part_a1_qwen27b(embeddings, valid_vocab, ranks, seed_sets)
    if args.part in ("all", "a2"):
        run_part_a2_gemma26b_moe(embeddings, valid_vocab, ranks, seed_sets)


if __name__ == "__main__":
    main()
